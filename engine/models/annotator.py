"""AnnotatorProfile -- who made a claim and how much it should count.

Weights are never hard-coded in reconciliation logic. A profile ships with
*prior* scores (informed guesses), and calibration against the gold set later
writes *measured* scores into a separate file. Both are visible; neither
overwrites the other, and neither touches a raw claim.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from .enums import HUMAN_TYPES, VERIFIED_EXPERT_TYPES, AnnotatorType


class ReliabilityScores(BaseModel):
    """The six dimensions the project tracks per annotator.

    All default to 0.5 -- an explicit "no evidence either way" rather than an
    optimistic 1.0. An uncalibrated annotator should not outrank a measured one.
    """

    model_config = ConfigDict(extra="forbid")

    expertise_score: float = Field(default=0.5, ge=0.0, le=1.0)
    historical_knowledge_score: float = Field(default=0.5, ge=0.0, le=1.0)
    tradition_specific_score: float = Field(default=0.5, ge=0.0, le=1.0)
    consistency_score: float = Field(default=0.5, ge=0.0, le=1.0)
    agreement_score: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence_calibration: float = Field(default=0.5, ge=0.0, le=1.0)


class AnnotatorProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annotator_id: str
    annotator_type: AnnotatorType
    display_name: str | None = None
    model: str | None = None
    description: str | None = None

    prior_weight: float = Field(
        default=1.0, ge=0.0,
        description="Starting weight before any measurement. Multiplied by "
                    "reliability, never used alone.",
    )
    scores: ReliabilityScores = Field(default_factory=ReliabilityScores)

    #: Per-tradition reliability, filled by calibration. Absent means unmeasured,
    #: which is different from measured-and-poor.
    per_tradition: dict[str, float] = Field(default_factory=dict)
    #: Per-field agreement against gold, filled by calibration.
    per_field: dict[str, float] = Field(default_factory=dict)

    calibrated: bool = False
    calibration_n: int = 0
    calibration_note: str | None = None

    @property
    def is_expert(self) -> bool:
        """Whether this annotator's dissent can raise EXPERT_CONFLICT."""
        return self.annotator_type in VERIFIED_EXPERT_TYPES

    @property
    def is_human(self) -> bool:
        return self.annotator_type in HUMAN_TYPES

    def reliability(self, *, tradition: str | None = None, field: str | None = None) -> float:
        """Composite reliability in [0,1], narrowing to the most specific
        measurement available.

        Field-level agreement beats tradition-level, which beats the general
        scores -- an annotator can be excellent on palette and poor on
        iconography, and a single scalar would hide that.
        """
        if field and field in self.per_field:
            return self.per_field[field]
        if tradition and tradition in self.per_tradition:
            return self.per_tradition[tradition]
        s = self.scores
        return (
            s.expertise_score
            + s.tradition_specific_score
            + s.consistency_score
            + s.agreement_score
        ) / 4.0

    def weight(self, *, tradition: str | None = None, field: str | None = None) -> float:
        return self.prior_weight * self.reliability(tradition=tradition, field=field)


#: Fallback for a claim whose annotator_id is not in the registry. Deliberately
#: low: an unregistered annotator is not trusted, but its claims are still kept.
UNKNOWN_ANNOTATOR = AnnotatorProfile(
    annotator_id="unknown",
    annotator_type=AnnotatorType.UNKNOWN,
    display_name="Unregistered annotator",
    prior_weight=0.25,
    description=(
        "Auto-created for a claim whose annotator is not in the registry. "
        "Typed UNKNOWN rather than GENERAL_ANNOTATOR because an unregistered "
        "id may belong to a model, and treating it as a person would exempt "
        "it from model-conflict detection."
    ),
)
