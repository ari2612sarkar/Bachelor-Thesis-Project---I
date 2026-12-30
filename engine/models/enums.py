"""Closed enumerations for the record core.

These are the only vocabularies expressed in Python. Everything that varies by
tradition, field or project stays in ``engine/catalogue/*.yaml`` -- an enum here
is a structural property of the record model, not a domain vocabulary.
"""
from __future__ import annotations

from enum import Enum


class Method(str, Enum):
    """How a claim came to exist.

    ``claimable_by`` in the field catalogue is expressed in these terms, which
    is what stops a vision model from asserting provenance it cannot observe.
    """

    METADATA = "METADATA"   # copied from a catalogue record (Phase 1)
    DERIVED = "DERIVED"     # computed deterministically from the pixels
    MODEL = "MODEL"         # asserted by a vision/language model
    HUMAN = "HUMAN"         # asserted by a person


class AnnotatorType(str, Enum):
    ART_HISTORIAN = "ART_HISTORIAN"
    TRADITIONAL_ARTIST = "TRADITIONAL_ARTIST"
    DOMAIN_RESEARCHER = "DOMAIN_RESEARCHER"
    TRAINED_ANNOTATOR = "TRAINED_ANNOTATOR"
    ML_RESEARCHER = "ML_RESEARCHER"
    GENERAL_ANNOTATOR = "GENERAL_ANNOTATOR"
    AI_ASSISTANT = "AI_ASSISTANT"
    DETERMINISTIC = "DETERMINISTIC"   # a measurement routine, not a person
    CATALOGUE = "CATALOGUE"           # a museum/source record
    UNKNOWN = "UNKNOWN"               # unregistered; neither trusted nor
                                      # assumed human


#: Annotator types whose dissent can raise EXPERT_CONFLICT. Being human is not
#: sufficient; a general annotator disagreeing is ordinary disagreement.
VERIFIED_EXPERT_TYPES: frozenset[AnnotatorType] = frozenset({
    AnnotatorType.ART_HISTORIAN,
    AnnotatorType.TRADITIONAL_ARTIST,
    AnnotatorType.DOMAIN_RESEARCHER,
})

#: Annotator types that count as "human" for conflict classification.
HUMAN_TYPES: frozenset[AnnotatorType] = frozenset({
    AnnotatorType.ART_HISTORIAN,
    AnnotatorType.TRADITIONAL_ARTIST,
    AnnotatorType.DOMAIN_RESEARCHER,
    AnnotatorType.TRAINED_ANNOTATOR,
    AnnotatorType.ML_RESEARCHER,
    AnnotatorType.GENERAL_ANNOTATOR,
})


class Status(str, Enum):
    """Resolution outcome for one field of one image."""

    ACCEPTED = "ACCEPTED"
    REVIEW = "REVIEW"
    HUMAN_REQUIRED = "HUMAN_REQUIRED"
    ADJUDICATION_REQUIRED = "ADJUDICATION_REQUIRED"
    EXPERT_REVIEW_REQUIRED = "EXPERT_REVIEW_REQUIRED"
    UNKNOWN_INSUFFICIENT_EVIDENCE = "UNKNOWN_INSUFFICIENT_EVIDENCE"


class ResolutionMethod(str, Enum):
    """How the resolver arrived at the value -- recorded for auditability."""

    WEIGHTED_CONSENSUS = "WEIGHTED_CONSENSUS"
    EXPERT_RESOLUTION = "EXPERT_RESOLUTION"
    SINGLE_HIGH_CONFIDENCE = "SINGLE_HIGH_CONFIDENCE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    MODEL_CONFLICT = "MODEL_CONFLICT"
    EXPERT_CONFLICT = "EXPERT_CONFLICT"
    CAPABILITY_GATE = "CAPABILITY_GATE"
    UNKNOWN = "UNKNOWN"


class MembershipCategory(str, Enum):
    """Category A-E, orthogonal to the tradition label.

    ``tradition=<t>, category=TRADITION_INSPIRED_NON_MEMBER`` is a valid and
    meaningful combination: it names the tradition the work gestures at while
    denying membership in it.
    """

    CORE_TRADITIONAL = "CORE_TRADITIONAL"
    CONTEMPORARY_TRADITIONAL = "CONTEMPORARY_TRADITIONAL"
    CONTEMPORARY_INNOVATION = "CONTEMPORARY_INNOVATION"
    TRADITION_INSPIRED_NON_MEMBER = "TRADITION_INSPIRED_NON_MEMBER"
    UNKNOWN_INSUFFICIENT_EVIDENCE = "UNKNOWN_INSUFFICIENT_EVIDENCE"


class DateSource(str, Enum):
    """Where a date came from. The distinction is load-bearing.

    ``FILE_UPLOAD_DATE`` is when someone uploaded a photograph, which says
    nothing about when the artwork was made. It may never populate
    ``estimated_year``.
    """

    CATALOGUE_DATE = "CATALOGUE_DATE"
    INSCRIPTION = "INSCRIPTION"
    SCHOLARLY_SOURCE = "SCHOLARLY_SOURCE"
    STYLISTIC_INFERENCE = "STYLISTIC_INFERENCE"
    FILE_UPLOAD_DATE = "FILE_UPLOAD_DATE"
    UNKNOWN = "UNKNOWN"


#: Date sources that are evidence about the artwork itself.
ARTWORK_DATE_SOURCES: frozenset[DateSource] = frozenset({
    DateSource.CATALOGUE_DATE,
    DateSource.INSCRIPTION,
    DateSource.SCHOLARLY_SOURCE,
    DateSource.STYLISTIC_INFERENCE,
})


class Severity(str, Enum):
    ERROR = "ERROR"       # the claim or catalogue is rejected
    WARNING = "WARNING"   # accepted, but recorded for review
    INFO = "INFO"
