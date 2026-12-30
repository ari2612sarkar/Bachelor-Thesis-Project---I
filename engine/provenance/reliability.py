"""Calibration: measuring an annotator against a reference annotator.

Priors are guesses. This module replaces them with measurements, per field and
per tradition, by comparing an annotator's claims against a reference set on the
images both covered. The gold set is the reference because it was built before
the model ran -- a reference assembled afterwards is contaminated by having seen
model output and would flatter the model.

Nothing here writes to ``claims.jsonl``. Calibration changes how claims are
*weighted*, never what they say.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field

from ..catalogue.loader import Catalogue
from ..models.annotator import AnnotatorProfile
from ..models.claim import Claim

#: Fields whose values are free text. Two correct descriptions of one painting
#: share no exact string, so scoring them as agreement or disagreement measures
#: wording, not judgement.
FREE_TEXT_KINDS = {"str"}


def values_agree(
    field_kind: str,
    a: object,
    b: object,
    *,
    material_delta: float | None = None,
) -> float | None:
    """Agreement in [0,1], or None when the pair is not comparable."""
    if a is None or b is None:
        return None
    if field_kind in FREE_TEXT_KINDS:
        return None

    if field_kind in {"int", "float", "year", "score_unit", "score_100"}:
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return None
        if material_delta is None:
            return 1.0 if a == b else 0.0
        return 1.0 if abs(float(a) - float(b)) <= material_delta else 0.0

    if field_kind == "enum_list":
        sa = {str(x) for x in a} if isinstance(a, list) else set()
        sb = {str(x) for x in b} if isinstance(b, list) else set()
        if not sa and not sb:
            return 1.0
        union = sa | sb
        return len(sa & sb) / len(union) if union else 1.0

    if field_kind == "semantic_entries":
        # Compare on identity only. representation_mode is the thing the project
        # is trying to learn, so grading an annotator on it against a reference
        # that may itself be uncertain would bake that uncertainty into weights.
        ia = {str(e.get("identity")) for e in a if isinstance(e, dict)} if isinstance(a, list) else set()
        ib = {str(e.get("identity")) for e in b if isinstance(e, dict)} if isinstance(b, list) else set()
        if not ia and not ib:
            return 1.0
        union = ia | ib
        return len(ia & ib) / len(union) if union else 1.0

    if field_kind in {"artist_similarities", "color_entries"}:
        return None

    return 1.0 if a == b else 0.0


@dataclass
class FieldAgreement:
    field: str
    compared: int = 0
    total: float = 0.0

    @property
    def score(self) -> float | None:
        return self.total / self.compared if self.compared else None


@dataclass
class CalibrationResult:
    annotator_id: str
    reference_id: str
    per_field: dict[str, float] = dc_field(default_factory=dict)
    per_tradition: dict[str, float] = dc_field(default_factory=dict)
    n_compared: int = 0
    images_overlapping: int = 0
    note: str = ""


def _latest(claims: list[Claim]) -> Claim:
    """The annotator's most recent claim on a field.

    Earlier claims are never deleted; for calibration we score the opinion the
    annotator currently holds.
    """
    return max(claims, key=lambda c: c.timestamp)


def calibrate_annotator(
    claims: list[Claim],
    *,
    annotator_id: str,
    reference_id: str,
    catalogue: Catalogue,
    tradition_of: dict[str, str] | None = None,
    min_compared: int = 3,
) -> CalibrationResult:
    tradition_of = tradition_of or {}

    subject: dict[tuple[str, str], list[Claim]] = {}
    reference: dict[tuple[str, str], list[Claim]] = {}
    for c in claims:
        key = (c.image_id, c.field)
        if c.annotator_id == annotator_id:
            subject.setdefault(key, []).append(c)
        elif c.annotator_id == reference_id:
            reference.setdefault(key, []).append(c)

    per_field: dict[str, FieldAgreement] = {}
    per_trad: dict[str, FieldAgreement] = {}
    images: set[str] = set()

    for key, subj_claims in subject.items():
        ref_claims = reference.get(key)
        if not ref_claims:
            continue
        image_id, field = key
        spec = catalogue.spec(field)
        if spec is None:
            continue
        agreement = values_agree(
            spec.kind,
            _latest(subj_claims).value,
            _latest(ref_claims).value,
            material_delta=spec.material_delta,
        )
        if agreement is None:
            continue

        images.add(image_id)
        fa = per_field.setdefault(field, FieldAgreement(field))
        fa.compared += 1
        fa.total += agreement

        trad = tradition_of.get(image_id)
        if trad:
            ta = per_trad.setdefault(trad, FieldAgreement(trad))
            ta.compared += 1
            ta.total += agreement

    n = sum(fa.compared for fa in per_field.values())
    return CalibrationResult(
        annotator_id=annotator_id,
        reference_id=reference_id,
        per_field={
            f: fa.score for f, fa in per_field.items()
            if fa.compared >= min_compared and fa.score is not None
        },
        per_tradition={
            t: ta.score for t, ta in per_trad.items()
            if ta.compared >= min_compared and ta.score is not None
        },
        n_compared=n,
        images_overlapping=len(images),
        note=(
            f"Measured against {reference_id} over {len(images)} shared images; "
            f"fields with fewer than {min_compared} comparisons are left "
            f"unmeasured rather than estimated from too little evidence."
        ),
    )


def apply_calibration(
    profile: AnnotatorProfile, result: CalibrationResult
) -> AnnotatorProfile:
    """Return a new profile carrying the measurements. Priors are untouched."""
    return profile.model_copy(update={
        "per_field": dict(result.per_field),
        "per_tradition": dict(result.per_tradition),
        "calibrated": bool(result.per_field or result.per_tradition),
        "calibration_n": result.n_compared,
        "calibration_note": result.note,
    })
