"""Claim and record validation against the catalogue.

Every check here reads its rule from the catalogue rather than restating it.
The one exception is temporal safety, which is a cross-field invariant no single
field definition can express: ``date_source = FILE_UPLOAD_DATE`` must never
produce an ``estimated_year``. Phase 1 carries 192 records whose ``year`` is a
Wikimedia upload date -- some of them 2026 -- and without this rule they would
silently become the dataset's view of when those artworks were made.
"""
from __future__ import annotations

import functools
import json
import math
from pathlib import Path
from typing import Any, Iterable

from ..catalogue.dynamic_domains import resolve_dynamic_domain
from ..catalogue.gates import DatasetCapabilities, evaluate_gate
from ..catalogue.loader import Catalogue, FieldSpec, resolve_domain
from ..models.claim import Claim
from ..models.enums import DateSource, Method, Severity
from ..models.values import COMPOSITE_KINDS
from . import findings as F
from .findings import Finding, ValidationReport

#: Columns a usable ImageRecord must carry. Anything else is allowed to be
#: missing -- folk works are frequently anonymous and undated, and demanding
#: more would simply push people to invent values.
MANDATORY_IMAGE_FIELDS = ("image_id", "local_path")


def _err(code: str, msg: str, claim: Claim | None = None, **kw: Any) -> Finding:
    return Finding(
        code=code,
        severity=Severity.ERROR,
        message=msg,
        image_id=claim.image_id if claim else kw.get("image_id"),
        field=claim.field if claim else kw.get("field"),
        claim_id=claim.claim_id if claim else kw.get("claim_id"),
        annotator_id=claim.annotator_id if claim else kw.get("annotator_id"),
    )


def _warn(code: str, msg: str, claim: Claim | None = None, **kw: Any) -> Finding:
    return Finding(
        code=code,
        severity=Severity.WARNING,
        message=msg,
        image_id=claim.image_id if claim else kw.get("image_id"),
        field=claim.field if claim else kw.get("field"),
        claim_id=claim.claim_id if claim else kw.get("claim_id"),
        annotator_id=claim.annotator_id if claim else kw.get("annotator_id"),
    )


# ---------------------------------------------------------------------------
#  Value-domain checks, dispatched on the catalogue's declared kind
# ---------------------------------------------------------------------------
def _check_value(
    spec: FieldSpec, claim: Claim, *, domain_override: tuple[str, ...] | None = None
) -> list[Finding]:
    value = claim.value
    kind = spec.kind
    # `domain_override` is how a dynamic-domain field (currently only
    # motif_tags) gets checked against the resolved-per-image vocabulary
    # instead of spec.domain, which is None for such a field.
    domain = domain_override if domain_override is not None else spec.domain

    if value is None:
        # A null claim is legitimate -- "I looked and could not tell" is data.
        # It carries no value to check.
        return []

    if kind == "bool":
        if not isinstance(value, bool):
            return [_err(F.BAD_VALUE_TYPE, f"expected bool, got {type(value).__name__}", claim)]
        return []

    if kind == "str":
        if not isinstance(value, str):
            return [_err(F.BAD_VALUE_TYPE, f"expected str, got {type(value).__name__}", claim)]
        return []

    if kind == "enum":
        if not isinstance(value, str):
            return [_err(F.BAD_VALUE_TYPE, f"enum value must be str, got {type(value).__name__}", claim)]
        if domain and value not in domain:
            return [_err(
                F.VALUE_NOT_IN_DOMAIN,
                f"{value!r} is not in the domain of {spec.name} "
                f"({len(domain)} allowed values)",
                claim,
            )]
        return []

    if kind == "enum_list":
        if not isinstance(value, list):
            return [_err(F.BAD_VALUE_TYPE, f"expected list, got {type(value).__name__}", claim)]
        out = []
        for v in value:
            if not isinstance(v, str):
                out.append(_err(F.BAD_VALUE_TYPE, f"list element {v!r} is not a str", claim))
            elif domain and v not in domain:
                out.append(_err(F.VALUE_NOT_IN_DOMAIN, f"{v!r} is not in the domain of {spec.name}", claim))
        return out

    if kind == "registry_ref":
        if not isinstance(value, str):
            return [_err(F.BAD_VALUE_TYPE, f"registry ref must be str, got {type(value).__name__}", claim)]
        return []   # membership is checked by _check_registry, which has the catalogue

    if kind in {"int", "year"}:
        if isinstance(value, bool) or not isinstance(value, int):
            return [_err(F.BAD_VALUE_TYPE, f"expected int, got {type(value).__name__}", claim)]
        return _check_range(spec, float(value), claim)

    if kind in {"float", "score_unit", "score_100"}:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return [_err(F.BAD_VALUE_TYPE, f"expected number, got {type(value).__name__}", claim)]
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return [_err(F.BAD_VALUE_TYPE, "value is not finite", claim)]
        return _check_range(spec, float(value), claim)

    if kind in COMPOSITE_KINDS:
        model = COMPOSITE_KINDS[kind]
        if not isinstance(value, list):
            return [_err(F.BAD_VALUE_TYPE, f"{kind} must be a list, got {type(value).__name__}", claim)]
        out = []
        for i, entry in enumerate(value):
            if not isinstance(entry, dict):
                out.append(_err(F.BAD_VALUE_TYPE, f"entry {i} is not an object", claim))
                continue
            try:
                model.model_validate(entry)
            except Exception as exc:  # pydantic ValidationError
                first = str(exc).splitlines()[0] if str(exc) else str(exc)
                out.append(_err(F.BAD_VALUE_TYPE, f"entry {i}: {first}", claim))
        return out

    return [_err(F.BAD_VALUE_TYPE, f"no validator for kind {kind!r}", claim)]


def _check_range(spec: FieldSpec, value: float, claim: Claim) -> list[Finding]:
    if spec.minimum is not None and value < spec.minimum:
        return [_err(F.VALUE_OUT_OF_RANGE, f"{value} < minimum {spec.minimum}", claim)]
    if spec.maximum is not None and value > spec.maximum:
        return [_err(F.VALUE_OUT_OF_RANGE, f"{value} > maximum {spec.maximum}", claim)]
    return []


def _check_registry(spec: FieldSpec, claim: Claim, catalogue: Catalogue) -> list[Finding]:
    if spec.kind != "registry_ref" or not isinstance(claim.value, str):
        return []
    registry = catalogue.registry(spec.registry or "")
    if claim.value not in registry:
        return [_err(
            F.UNKNOWN_REGISTRY_REF,
            f"{claim.value!r} is not in the {spec.registry} registry",
            claim,
        )]
    return []


@functools.lru_cache(maxsize=1)
def _representation_modes() -> tuple[str, ...]:
    return resolve_domain("local://representation_mode", field_name="representation_mode")


def _check_semantic_representation(
    spec: FieldSpec, claim: Claim, catalogue: Catalogue
) -> list[Finding]:
    """representation_mode must come from the catalogue vocabulary.

    Left open, this field fills with free text and the semantic/visual
    separation stops being comparable across images -- which would defeat the
    experiment it exists for.
    """
    if spec.kind != "semantic_entries" or not isinstance(claim.value, list):
        return []
    allowed = _representation_modes()
    out = []
    for i, entry in enumerate(claim.value):
        if not isinstance(entry, dict):
            continue
        mode = entry.get("representation_mode")
        if mode is not None and mode not in allowed:
            out.append(_err(
                F.VALUE_NOT_IN_DOMAIN,
                f"entry {i}: representation_mode {mode!r} is not in the vocabulary",
                claim,
            ))
    return out


@functools.lru_cache(maxsize=1)
def _object_categories() -> tuple[str, ...]:
    return resolve_domain("local://object_category", field_name="object_category")


def _check_semantic_object_category(spec: FieldSpec, claim: Claim) -> list[Finding]:
    """SemanticEntry.category, checked only where it means something.

    ``category`` is a generic sub-field shared by every semantic_* field, but
    only ``semantic_objects`` has a defined vocabulary for it (musical
    instrument / tool / household / ritual / weapon / ...). Checking it
    universally would either reject a harmless category on semantic_animals
    or silently accept an object_category value that a plant or animal entry
    was never meant to carry.
    """
    if spec.name != "semantic_objects" or not isinstance(claim.value, list):
        return []
    allowed = _object_categories()
    out = []
    for i, entry in enumerate(claim.value):
        if not isinstance(entry, dict):
            continue
        category = entry.get("category")
        if category is not None and category not in allowed:
            out.append(_err(
                F.VALUE_NOT_IN_DOMAIN,
                f"entry {i}: category {category!r} is not in the object_category "
                f"vocabulary",
                claim,
            ))
    return out


def _resolve_domain_for_claim(
    spec: FieldSpec, claim: Claim, tradition_of: dict[str, str] | None
) -> tuple[str, ...] | None:
    """The domain to check ``claim`` against, resolving dynamic domains.

    Returns ``None`` when the field has no dynamic domain (the ordinary case);
    ``_check_value`` then falls back to ``spec.domain`` as before.
    """
    if not spec.dynamic_domain:
        return None
    tradition = (tradition_of or {}).get(claim.image_id)
    return resolve_dynamic_domain(spec.dynamic_domain, tradition)


# ---------------------------------------------------------------------------
#  Single-claim validation
# ---------------------------------------------------------------------------
def validate_claim(
    claim: Claim,
    catalogue: Catalogue,
    *,
    known_annotators: set[str] | None = None,
    known_images: set[str] | None = None,
    tradition_of: dict[str, str] | None = None,
) -> list[Finding]:
    out: list[Finding] = []

    spec = catalogue.spec(claim.field)
    if spec is None:
        if claim.field.lower() in catalogue.banned_field_names:
            return [_err(
                F.BANNED_AUTHENTICITY_FIELD,
                f"{claim.field!r} is a banned binary-authenticity field",
                claim,
            )]
        return [_err(F.UNKNOWN_FIELD, f"{claim.field!r} is not in the catalogue", claim)]

    try:
        method = Method(claim.method)
    except ValueError:
        return [_err(F.BAD_METHOD, f"{claim.method!r} is not a valid Method", claim)]

    if not spec.allows(method):
        allowed = ", ".join(sorted(m.value for m in spec.claimable_by))
        out.append(_err(
            F.METHOD_NOT_ALLOWED,
            f"{method.value} may not claim {spec.name}; allowed: {allowed}",
            claim,
        ))

    out += _check_value(
        spec, claim, domain_override=_resolve_domain_for_claim(spec, claim, tradition_of)
    )
    out += _check_registry(spec, claim, catalogue)
    out += _check_semantic_representation(spec, claim, catalogue)
    out += _check_semantic_object_category(spec, claim)

    if spec.evidence_required and claim.value is not None and not (claim.evidence or "").strip():
        out.append(_err(
            F.EVIDENCE_REQUIRED,
            f"{spec.name} requires evidence and none was given",
            claim,
        ))

    if claim.claim_id != claim.computed_id():
        out.append(_err(
            F.CLAIM_ID_MISMATCH,
            "claim_id does not match its deterministic hash -- the record was "
            "edited after creation",
            claim,
        ))

    if claim.confidence is None and method in {Method.MODEL, Method.HUMAN}:
        out.append(_warn(
            F.MISSING_CONFIDENCE,
            "no confidence supplied; the reconciler will treat it as unstated "
            "rather than assuming a value",
            claim,
        ))

    if known_annotators is not None and claim.annotator_id not in known_annotators:
        out.append(_warn(
            F.UNREGISTERED_ANNOTATOR,
            f"{claim.annotator_id!r} is not in the annotator registry; it will "
            f"be weighted as unknown",
            claim,
        ))

    if known_images is not None and claim.image_id not in known_images:
        out.append(_err(F.UNKNOWN_IMAGE, f"no ImageRecord for {claim.image_id!r}", claim))

    return out


# ---------------------------------------------------------------------------
#  Cross-claim checks
# ---------------------------------------------------------------------------
def check_temporal_safety(claims: Iterable[Claim]) -> list[Finding]:
    """Enforce the upload-date quarantine and basic range sanity per image.

    Grouped per (image, annotator): one annotator asserting a catalogue date and
    another asserting an upload date is ordinary disagreement for the reconciler,
    not a contamination error.
    """
    out: list[Finding] = []
    groups: dict[tuple[str, str], dict[str, Claim]] = {}
    for c in claims:
        groups.setdefault((c.image_id, c.annotator_id), {})[c.field] = c

    for (image_id, annotator_id), fields in groups.items():
        ds = fields.get("date_source")
        est = fields.get("estimated_year")
        lo = fields.get("year_min")
        hi = fields.get("year_max")

        if ds is not None and est is not None and est.value is not None:
            if ds.value == DateSource.FILE_UPLOAD_DATE.value:
                out.append(_err(
                    F.TEMPORAL_UPLOAD_DATE_CONTAMINATION,
                    f"estimated_year={est.value} asserted alongside "
                    f"date_source=FILE_UPLOAD_DATE. An upload date is evidence "
                    f"about a photograph, not about the artwork.",
                    est,
                ))

        if lo is not None and hi is not None and lo.value is not None and hi.value is not None:
            if lo.value > hi.value:
                out.append(_err(
                    F.TEMPORAL_RANGE_INVERTED,
                    f"year_min={lo.value} > year_max={hi.value}",
                    lo,
                ))
            elif est is not None and est.value is not None:
                if not (lo.value <= est.value <= hi.value):
                    out.append(_warn(
                        F.TEMPORAL_ESTIMATE_OUTSIDE_RANGE,
                        f"estimated_year={est.value} lies outside "
                        f"[{lo.value}, {hi.value}]",
                        est,
                    ))
    return out


def check_duplicate_claims(claims: Iterable[Claim]) -> list[Finding]:
    """Repeated claim_ids. Idempotent re-writes are expected; the store drops
    them. A duplicate reaching validation means something wrote around the store.
    """
    seen: dict[str, Claim] = {}
    out: list[Finding] = []
    for c in claims:
        if c.claim_id in seen:
            out.append(_warn(
                F.DUPLICATE_CLAIM,
                f"claim_id {c.claim_id[:12]} appears more than once",
                c,
            ))
        else:
            seen[c.claim_id] = c
    return out


def check_impossible_combinations(claims: Iterable[Claim]) -> list[Finding]:
    """Per-annotator internal contradictions.

    Only combinations that cannot both be true of the same picture as judged by
    the same annotator. Two annotators contradicting each other is disagreement,
    which is the system's normal state and never an error.
    """
    out: list[Finding] = []
    groups: dict[tuple[str, str], dict[str, Claim]] = {}
    for c in claims:
        groups.setdefault((c.image_id, c.annotator_id), {})[c.field] = c

    for fields in groups.values():
        border = fields.get("border_usage")
        if border is not None and border.value == "none":
            pass  # 'none' is a legitimate member of the border vocabulary

        # A work cannot both retain tradition wholly and be wholly innovative.
        ret = fields.get("traditional_feature_retention")
        mod = fields.get("modern_feature_introduction")
        if (
            ret is not None and mod is not None
            and isinstance(ret.value, (int, float)) and isinstance(mod.value, (int, float))
            and ret.value >= 0.9 and mod.value >= 0.9
        ):
            out.append(_warn(
                F.IMPOSSIBLE_COMBINATION,
                f"traditional_feature_retention={ret.value} and "
                f"modern_feature_introduction={mod.value} are both near 1.0",
                ret,
            ))

        # Naming a deity-bearing religious tradition while declaring no
        # symbolic content at all.
        cat = fields.get("cultural_theme")
        sym = fields.get("symbolic_elements")
        if (
            cat is not None and cat.value == "mythological-religious"
            and sym is not None and isinstance(sym.value, list) and not sym.value
        ):
            out.append(_warn(
                F.IMPOSSIBLE_COMBINATION,
                "cultural_theme=mythological-religious with an empty "
                "symbolic_elements list",
                cat,
            ))
    return out


def check_capability_gates(
    catalogue: Catalogue, caps: DatasetCapabilities
) -> list[Finding]:
    out: list[Finding] = []
    for name, gate in catalogue.gated_fields().items():
        res = evaluate_gate(gate, caps)
        if not res.met:
            out.append(Finding(
                code=F.CAPABILITY_GATE_UNMET,
                severity=Severity.WARNING,
                message=f"{res.reason_code}: {res.detail}",
                field=name,
            ))
    return out


def check_mandatory_metadata(images: Iterable[Any]) -> list[Finding]:
    out: list[Finding] = []
    for img in images:
        missing = [f for f in MANDATORY_IMAGE_FIELDS if not getattr(img, f, None)]
        if missing:
            out.append(Finding(
                code=F.MISSING_MANDATORY_METADATA,
                severity=Severity.ERROR,
                message=f"missing {', '.join(missing)}",
                image_id=getattr(img, "image_id", None),
            ))
    return out


def check_jsonl_wellformed(path: Path) -> list[Finding]:
    out: list[Finding] = []
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError as exc:
                out.append(Finding(
                    code=F.MALFORMED_JSON,
                    severity=Severity.ERROR,
                    message=f"{path.name} line {n}: {exc}",
                ))
    return out


# ---------------------------------------------------------------------------
#  Whole-dataset entry point
# ---------------------------------------------------------------------------
def validate_dataset(
    claims: list[Claim],
    catalogue: Catalogue,
    *,
    images: list[Any] | None = None,
    capabilities: DatasetCapabilities | None = None,
    known_annotators: set[str] | None = None,
    tradition_of: dict[str, str] | None = None,
) -> ValidationReport:
    """Validate every claim.

    ``tradition_of`` (image_id -> tradition_id) is built from ``images`` when
    not supplied, since that is where the information already lives -- callers
    normally need not pass it explicitly.
    """
    report = ValidationReport()
    known_images = {i.image_id for i in images} if images is not None else None
    if tradition_of is None and images is not None:
        tradition_of = {
            i.image_id: i.tradition_id for i in images if i.tradition_id
        }

    for c in claims:
        report.extend(validate_claim(
            c, catalogue,
            known_annotators=known_annotators,
            known_images=known_images,
            tradition_of=tradition_of,
        ))

    report.extend(check_temporal_safety(claims))
    report.extend(check_duplicate_claims(claims))
    report.extend(check_impossible_combinations(claims))
    if images is not None:
        report.extend(check_mandatory_metadata(images))
    if capabilities is not None:
        report.extend(check_capability_gates(catalogue, capabilities))
    return report
