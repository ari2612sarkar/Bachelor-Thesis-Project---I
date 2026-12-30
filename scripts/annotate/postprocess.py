"""Turn raw model output into a validated annotation record.

Three jobs:

1. **Coerce and validate** model output into the schema envelope, dropping
   out-of-vocabulary values rather than letting a hallucinated enum become a
   new category in the training labels.
2. **Compute** what the model must not be asked for — chiefly the 0-100
   alignment score, summed from four 0-25 axes. A model cannot calibrate an
   unanchored 0-100 scale; it can judge four anchored axes.
3. **Flag for review.** The `needs_review` rules are the safety net that makes a
   mid-tier vision model usable: they route exactly the records where it is
   likely to be wrong to a human, instead of trusting all of them equally.
"""
from __future__ import annotations

from typing import Any

from ..logging_setup import get_logger
from . import schema
from .dataset_index import ImageRecord
from .providers.base import CONFIDENT_DEFAULT

log = get_logger("annotate.post")

#: Below this, a model-sourced field is not trusted without a human look.
LOW_CONFIDENCE = 0.70

#: A deity claim needs at least this many cited, observable attributes.
MIN_DEITY_ATTRIBUTES = 2

#: Scores in this band are the model saying "I am not sure" in numeric form.
ALIGNMENT_MIDBAND = (40, 60)

#: Styles with so few images that a single bad label measurably distorts them.
#: Reviewed at 100% regardless of confidence.
RARE_STYLE_MAX_IMAGES = 20

#: Rough expectation of which measured colours go with which palette family,
#: used only to detect flat contradictions (design rule R2 cross-check).
PALETTE_EXPECTED_COLORS: dict[str, set[str]] = {
    "white-on-earth": {"white", "off-white-cream", "terracotta", "red-ochre",
                       "brown-earth", "dark-brown", "black", "charcoal"},
    "monochrome-ink": {"white", "off-white-cream", "black", "charcoal", "grey"},
    "red-yellow-ochre": {"red-ochre", "madder-red", "vermilion", "terracotta",
                         "ochre-yellow", "mustard", "bright-yellow", "orange",
                         "off-white-cream", "black", "brown-earth"},
    "gold-jewel": {"gold", "ochre-yellow", "mustard", "madder-red", "indigo",
                   "dark-green", "purple", "black", "off-white-cream", "blue"},
}


def _coerce(spec: schema.FieldSpec, value: Any, style: str) -> tuple[Any, str | None]:
    """Coerce one raw model value. Returns (value, rejection_reason)."""
    if value is None:
        return None, None

    allowed = schema.allowed_values(spec, style)

    if spec.kind == "enum":
        v = str(value).strip()
        if not v:
            return None, None
        if allowed and v not in allowed:
            # Tolerate case and separator drift before rejecting.
            norm = {a.lower().replace("_", "-"): a for a in allowed}
            hit = norm.get(v.lower().replace("_", "-").replace(" ", "-"))
            if hit:
                return hit, None
            return None, f"{spec.name}={v!r}"
        return v, None

    if spec.kind == "enum_list":
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return None, f"{spec.name}: not a list"
        kept, dropped = [], []
        norm = {a.lower().replace("_", "-"): a for a in (allowed or [])}
        for item in value:
            s = str(item).strip()
            if not s:
                continue
            if not allowed:
                kept.append(s.lower().replace(" ", "-"))
            elif s in allowed:
                kept.append(s)
            else:
                hit = norm.get(s.lower().replace("_", "-").replace(" ", "-"))
                (kept.append(hit) if hit else dropped.append(s))
        reason = f"{spec.name} dropped {dropped}" if dropped else None
        return kept, reason

    if spec.kind == "bool":
        if isinstance(value, bool):
            return value, None
        s = str(value).strip().lower()
        if s in ("true", "yes", "1"):
            return True, None
        if s in ("false", "no", "0"):
            return False, None
        return None, f"{spec.name}={value!r}"

    if spec.kind in ("int", "float"):
        try:
            num = float(value)
        except (TypeError, ValueError):
            return None, f"{spec.name}={value!r}"
        if spec.minimum is not None:
            num = max(num, spec.minimum)
        if spec.maximum is not None:
            num = min(num, spec.maximum)
        return (int(round(num)) if spec.kind == "int" else round(num, 4)), None

    if spec.kind == "str":
        return str(value).strip(), None

    if spec.kind == "object_list":
        return value, None

    return value, None


def _clean_deities(raw: Any, style: str) -> tuple[list[dict], list[str]]:
    """Keep only deities that exist in the lexicon and cite real attributes."""
    lexicon = schema.load_deities()
    shortlist = set(schema.deity_shortlist(style))
    kept: list[dict] = []
    notes: list[str] = []

    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return [], []

    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip().lower().replace(" ", "-")
        if not name:
            continue
        if name not in lexicon:
            notes.append(f"unknown deity {name!r} dropped")
            continue
        if shortlist and name not in shortlist:
            # Not impossible, just unexpected for this style — keep it but say so.
            notes.append(f"deity {name!r} is off-shortlist for {style}")

        known_attrs = set(lexicon[name].get("attributes", []) or [])
        cited = [a for a in (item.get("attributes_observed") or [])
                 if str(a).strip()]
        # Only attributes that belong to this deity count as evidence.
        real = [a for a in cited if a in known_attrs]

        try:
            conf = max(0.0, min(1.0, float(item.get("confidence", 0.0))))
        except (TypeError, ValueError):
            conf = 0.0

        kept.append({
            "name": name,
            "confidence": round(conf, 3),
            "attributes_observed": cited,
            "attributes_verified": real,
            "vahana": str(item.get("vahana", "") or ""),
            "iconographic_evidence": str(item.get("iconographic_evidence", "") or ""),
        })

    return kept, notes


def apply_model_output(
    record: schema.AnnotationRecord,
    values: dict[str, Any],
    confidences: dict[str, float],
    *,
    field_names: list[str],
    style: str,
) -> list[str]:
    """Write coerced model values onto the record. Returns rejection notes."""
    notes: list[str] = []

    for name in field_names:
        spec = schema.FIELDS_BY_NAME.get(name)
        if spec is None or name not in values:
            continue

        if name == "deities":
            kept, deity_notes = _clean_deities(values[name], style)
            notes.extend(deity_notes)
            record.set(name, kept, "model", float(confidences.get(name, CONFIDENT_DEFAULT)))
            continue

        coerced, reason = _coerce(spec, values[name], style)
        if reason:
            notes.append(reason)
            record.flag("vocab-violation")
        if coerced is None:
            continue
        record.set(name, coerced, "model", float(confidences.get(name, CONFIDENT_DEFAULT)))

    return notes


def compute_alignment(record: schema.AnnotationRecord) -> None:
    """Sum the four 0-25 rubric axes into the 0-100 score.

    Derived, never asked. If any axis is missing the total is left unset rather
    than computed from a partial rubric, which would silently understate it.
    """
    axes = ["line_conformity", "palette_conformity",
            "motif_conformity", "composition_conformity"]
    parts = [record.get(a) for a in axes]
    if any(p is None for p in parts):
        record.flag("low-confidence")
        return
    record.set("style_alignment_score", int(sum(parts)), "derived")


#: Phase 1 authenticity grades mapped onto a numeric prior.
_AUTHENTICITY_PRIOR = {"high": 0.90, "medium": 0.60, "low": 0.30}


def compute_authenticity_confidence(
    record: schema.AnnotationRecord, rec: ImageRecord
) -> None:
    """Blend Phase 1 source trust with how canonical the image actually looks.

    Source trust alone overrates a museum-held item that is stylistically
    atypical; visual conformity alone overrates a well-executed image from an
    untrusted source. Weighted 60/40 toward provenance, because provenance is
    evidence and the visual score is an estimate.
    """
    prior = _AUTHENTICITY_PRIOR.get((rec.authenticity or "").strip().lower(), 0.5)
    score = record.get("style_alignment_score")
    if score is None:
        record.set("authenticity_confidence", round(prior, 3), "derived")
        return
    visual = score / 100.0
    record.set("authenticity_confidence", round(0.6 * prior + 0.4 * visual, 3), "derived")


def apply_review_rules(
    record: schema.AnnotationRecord,
    rec: ImageRecord,
    *,
    style_counts: dict[str, int],
    repaired: bool = False,
) -> None:
    """Decide whether a human must look at this record."""

    # Rare styles: every image carries too much weight to accept unreviewed.
    if style_counts.get(rec.style, 0) <= RARE_STYLE_MAX_IMAGES:
        record.flag("rare-style-full-review")

    if repaired:
        record.flag("json-repaired")

    # Any low-confidence model field.
    for name, raw in record.fields.items():
        if not isinstance(raw, dict):
            continue
        if raw.get("source") == "model" and float(raw.get("confidence", 0)) < LOW_CONFIDENCE:
            record.flag("low-confidence")
            break

    # Deity asserted without enough verifiable evidence.
    for d in record.get("deities", []) or []:
        if len(d.get("attributes_verified", [])) < MIN_DEITY_ATTRIBUTES:
            record.flag("deity-weak-evidence")
            break

    # The model hedging numerically.
    score = record.get("style_alignment_score")
    if score is not None and ALIGNMENT_MIDBAND[0] <= score <= ALIGNMENT_MIDBAND[1]:
        record.flag("alignment-midband")

    # Model palette contradicts what was measured from the pixels.
    family = record.get("palette_family")
    expected = PALETTE_EXPECTED_COLORS.get(family or "")
    if expected:
        measured = {c.get("name") for c in (record.get("dominant_colors") or [])[:3]}
        if measured and not (measured & expected):
            record.flag("palette-contradicts-derived")

    # Claimed to read gender but cited no cue for it.
    if record.get("gender_determinable") is True and not (record.get("gender_cues") or []):
        record.flag("gender-cue-missing")

    # SP3 review rules: interpretive social/cultural fields need extra scrutiny.
    _apply_sp3_review_rules(record)


def _apply_sp3_review_rules(record: schema.AnnotationRecord) -> None:
    """SP3-specific review nudges. These are routing signals, not rejections."""

    # Occupations: any non-trivial value needs expert verification — occupation
    # inferred from visual appearance alone is a known hallucination vector.
    occupations = record.get("occupations_functions")
    if (isinstance(occupations, list)
            and any(o not in (None, "", "unclear") for o in occupations)):
        record.flag("sp3-occupation-review")

    # Interpersonal interaction: all non-null, non-trivial values are
    # interpretations that go beyond direct visual observation.
    interaction = record.get("interpersonal_interaction")
    if interaction and interaction not in ("unclear", "none-depicted"):
        record.flag("sp3-social-interpretation-review")

    # Ritual/formal context without religious_tradition — these two fields
    # usually co-occur; their absence together warrants a look.
    context = record.get("domestic_or_public_context")
    religious = record.get("religious_tradition")
    if context in ("ritual-sacred", "court-formal") and not religious:
        record.flag("sp3-ritual-context-ungrounded")

    # Festival/ceremony claim without any cultural grounding (epic source or
    # religious tradition) — these are the two fields that provide the context
    # within which a festival claim makes sense.
    festival = record.get("festival_or_ceremony")
    epic = record.get("epic_source")
    if (festival and festival not in ("unclear", "none-depicted")
            and not religious and not epic):
        record.flag("sp3-festival-ungrounded")


def finalise(
    record: schema.AnnotationRecord,
    rec: ImageRecord,
    *,
    style_counts: dict[str, int],
    repaired: bool = False,
) -> tuple[dict, list[str]]:
    """Compute derived values, apply review rules, validate. Returns (row, problems)."""
    compute_alignment(record)
    compute_authenticity_confidence(record, rec)
    apply_review_rules(record, rec, style_counts=style_counts, repaired=repaired)

    row = record.to_dict()
    row.update(rec.provenance())

    problems = schema.validate(row, style=rec.style, tradition=rec.tradition)
    if problems:
        log.warning("%s: %d schema problem(s): %s", rec.image_id, len(problems), problems[:3])
        record.flag("vocab-violation")
        row["needs_review"] = True
        row["review_reasons"] = list(record.review_reasons)

    return row, problems
