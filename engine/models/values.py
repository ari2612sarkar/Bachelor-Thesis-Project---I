"""Composite claim value types.

A claim's value is usually a scalar drawn from a catalogue vocabulary. These
are the exceptions -- structured values whose *shape* is part of the research
design and therefore belongs in code rather than in a YAML domain.

Several of these types enforce "cultural interpretation must have evidence"
and "never hallucinate gender/age/occupation/symbolism" as Pydantic validators,
not as documentation. A ``SemanticEntry`` naming a ``symbolic_role`` with no
``symbolic_role_evidence``, a ``FigureEntry`` asserting ``gender_presentation``
with no cited evidence and confidence, or a ``DeityEntry`` naming a deity from
fewer than two observed attributes, all fail construction outright and are
reported as rejected claims -- the same path any other malformed composite
value already takes through ``engine.validation``.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SemanticEntry(BaseModel):
    """One depicted thing, with identity and depiction held apart.

    This separation is the Mughal-horse experiment. A horse rendered with
    modelled flanks and a cast shadow, and a horse rendered as two triangles and
    a line, share an ``identity`` and differ entirely in ``representation_mode``.
    Collapsing the pair into a single "style" label destroys exactly the signal
    the project exists to study, so the pair is never flattened.

    ``count``, ``action``, ``category`` and ``symbolic_role`` are additions for
    the canonical annotation schema (animals, objects). All default to
    ``None``/empty, so every claim written under the original four-field shape
    (identity, identity_confidence, representation_mode, representation_evidence)
    remains valid without modification -- this extension is purely additive.
    """

    model_config = ConfigDict(extra="forbid")

    identity: str = Field(description="What is depicted: 'horse', 'tree', 'drum'")
    identity_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    representation_mode: str | None = Field(
        default=None,
        description="How it is drawn: a member of the catalogue's "
                    "representation_mode vocabulary",
    )
    representation_evidence: str | None = Field(
        default=None,
        description="Observable features supporting the representation_mode",
    )

    count: int | None = Field(
        default=None, ge=0,
        description="How many of this entity are depicted, when countable "
                    "(e.g. '2 bulls'). Null when not counted or uncountable.",
    )
    action: str | None = Field(
        default=None,
        description="What the entity is doing, in short free text (e.g. "
                    "'grazing', 'in procession'). Observation, not interpretation.",
    )
    category: str | None = Field(
        default=None,
        description="A sub-classification, meaningful only for some semantic_* "
                    "fields (e.g. local://object_category for semantic_objects: "
                    "musical-instrument, tool, household, ritual, weapon, "
                    "architectural-element, other). Validated contextually by "
                    "the field it appears on, not universally.",
    )
    symbolic_role: str | None = Field(
        default=None,
        description="An interpreted symbolic/ritual function for this entity "
                    "(e.g. a tree standing for a Palaghata ritual arrangement). "
                    "Inference, never asserted without symbolic_role_evidence.",
    )
    symbolic_role_evidence: str | None = Field(
        default=None,
        description="What is observed that supports symbolic_role. Required "
                    "whenever symbolic_role is set.",
    )

    @model_validator(mode="after")
    def _symbolic_role_requires_evidence(self) -> "SemanticEntry":
        if self.symbolic_role is not None and not (self.symbolic_role_evidence or "").strip():
            raise ValueError(
                "symbolic_role is an interpretation and requires "
                "symbolic_role_evidence -- cultural interpretation must have "
                "evidence"
            )
        return self


class FigureEntry(BaseModel):
    """One person or group of visually similar people.

    Kept separate from ``SemanticEntry``/``semantic_people`` on purpose:
    ``semantic_people`` answers "how is a person visually rendered" (the same
    style-comparison question asked of every other depicted entity), while this
    answers "what does this figure display" -- pose, attire, apparent role, and,
    only when the image actually supports it, gender presentation and age
    group. Conflating the two would blur exactly the SEMANTIC/SOCIAL distinction
    the project is built around.

    ``gender_presentation``, ``age_group`` and ``apparent_role`` are the most
    sensitive fields in the schema. Each has a paired ``*_evidence`` field, and
    the pairing is enforced below: a claim asserting one without the other is
    rejected at construction, not merely discouraged by convention. Leaving all
    three null is the ordinary, expected, unpenalised state for an abstracted
    figure (an abstracted two-triangle depiction, for instance) that gives no visual
    cue at all.
    """

    model_config = ConfigDict(extra="forbid")

    group_size: int | None = Field(
        default=None, ge=1,
        description="How many figures this entry describes, when several "
                    "share the same description (e.g. a line of 12 dancers).",
    )
    pose_action: str | None = Field(
        default=None,
        description="Dominant pose/action, a member of "
                    "vocab://common.figure_activity",
    )
    clothing: list[str] = Field(
        default_factory=list,
        description="Observed attire, members of local://attire. Empty list "
                    "is the correct answer when no attire is rendered.",
    )
    accessories: list[str] = Field(
        default_factory=list,
        description="Observed carried or worn items, members of "
                    "local://accessory.",
    )

    apparent_role: str | None = Field(
        default=None,
        description="Interpreted social/functional role (e.g. 'ritual dancer'). "
                    "Inference, not observation -- requires "
                    "apparent_role_evidence.",
    )
    apparent_role_evidence: str | None = Field(default=None)

    gender_presentation: str | None = Field(
        default=None,
        description="local://gender_presentation. Never guessed: null is the "
                    "correct, expected answer whenever the depiction carries no "
                    "visible gender cue. Requires both "
                    "gender_presentation_evidence and "
                    "gender_presentation_confidence when set. The resolver "
                    "additionally never lets this sub-field clear REVIEW "
                    "automatically, regardless of confidence -- see "
                    "resolver.yaml's never_auto_accept list.",
    )
    gender_presentation_evidence: str | None = Field(default=None)
    gender_presentation_confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    age_group: str | None = Field(
        default=None,
        description="local://age_group. Requires age_group_evidence when set; "
                    "also never clears REVIEW automatically.",
    )
    age_group_evidence: str | None = Field(default=None)

    @model_validator(mode="after")
    def _interpretation_requires_evidence(self) -> "FigureEntry":
        if self.apparent_role is not None and not (self.apparent_role_evidence or "").strip():
            raise ValueError(
                "apparent_role is an interpretation and requires "
                "apparent_role_evidence"
            )
        if self.gender_presentation is not None:
            if not (self.gender_presentation_evidence or "").strip():
                raise ValueError(
                    "gender_presentation requires gender_presentation_evidence "
                    "-- never assert a gender presentation without a cited cue"
                )
            if self.gender_presentation_confidence is None:
                raise ValueError(
                    "gender_presentation requires gender_presentation_confidence"
                )
        if self.age_group is not None and not (self.age_group_evidence or "").strip():
            raise ValueError("age_group requires age_group_evidence")
        return self


class DeityEntry(BaseModel):
    """One deity identification, confirm-or-reject against a per-style shortlist.

    Phase 2's design rule, carried over verbatim: *"deity identification is
    confirm-or-reject against a per-style shortlist rather than open recall --
    with at least two visible, cited attributes required before a deity may be
    named."* ``attributes_observed`` enforces the count as a hard Pydantic
    constraint (``min_length=2``): a DeityEntry naming a deity from one
    attribute fails construction and is rejected, the same way a malformed
    enum value is rejected -- it never reaches ``claims.jsonl``.

    Not every religious/cultural observation needs to become a DeityEntry.
    ``religious_tradition`` and general iconography belong on their own fields;
    this type exists only for a specific, named deity identification.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        description="Deity key, matched against "
                    "scripts/annotate/vocab/deities.yaml"
    )
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    attributes_observed: list[str] = Field(
        min_length=2,
        description="Cited, observable attributes supporting this "
                    "identification. Must name at least two -- enforced here, "
                    "not just documented.",
    )
    vahana: str | None = Field(
        default=None, description="Mount/vehicle, if depicted and identifiable"
    )
    iconographic_evidence: str = Field(
        description="What was observed and why it supports this reading. "
                    "Required: a deity is never named on style/context alone."
    )


class ArtistSimilarity(BaseModel):
    """One candidate artist and how strongly the work resembles their hand."""

    model_config = ConfigDict(extra="forbid")

    artist_id: str
    score: float = Field(ge=0.0, le=1.0)
    basis: str | None = Field(
        default=None, description="What the similarity rests on: line, palette, motif"
    )
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class ColorEntry(BaseModel):
    """One cluster from the deterministic colour pass."""

    model_config = ConfigDict(extra="forbid")

    hex: str
    name: str | None = None
    coverage_pct: float | None = Field(default=None, ge=0.0, le=100.0)


#: Registry of composite kinds, consulted by the catalogue validator. Keys are
#: the ``kind`` strings usable in fields.yaml.
COMPOSITE_KINDS: dict[str, type[BaseModel]] = {
    "semantic_entries": SemanticEntry,
    "figure_entries": FigureEntry,
    "deity_entries": DeityEntry,
    "artist_similarities": ArtistSimilarity,
    "color_entries": ColorEntry,
}
