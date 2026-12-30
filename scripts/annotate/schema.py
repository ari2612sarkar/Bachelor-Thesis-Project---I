"""Annotation schema: field specs, vocabulary loading, validation.

Every annotatable field is stored as a small object rather than a bare value::

    "line_style": {"value": "thin-uniform", "source": "model", "confidence": 0.82}

`source` records where the value came from — ``metadata`` (copied from Phase 1),
``derived`` (computed deterministically), ``model`` (vision model) or ``human``
(reviewer). This is what makes the finished table auditable: a reader can see
which claims a machine made and which a person stood behind. It mirrors what
Phase 1 did for images, where every row carries its provenance and authenticity.

The vocabularies live in ``vocab/*.yaml`` so the schema can be widened without
touching code. `validate()` is strict about vocabulary membership on purpose —
a hallucinated enum value should fail loudly here rather than quietly become a
new category in the training data.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

VOCAB_DIR = Path(__file__).parent / "vocab"

FieldSource = Literal["metadata", "derived", "model", "human"]

#: Sections of the schema, in serialisation order.
SECTION_IDENTITY = "identity"
SECTION_DERIVED = "derived"
SECTION_FORM = "form"
SECTION_CONTENT = "content"
SECTION_SCORING = "scoring"
SECTION_ANNOTATION = "annotation"
SECTION_SP3 = "sp3"


# ---------------------------------------------------------------------------
#  Vocabulary loading
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def load_common() -> dict[str, Any]:
    return yaml.safe_load((VOCAB_DIR / "common.yaml").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def load_canonical() -> dict[str, Any]:
    """SP3 canonical vocabulary mirror of engine/catalogue/vocabularies.yaml."""
    return yaml.safe_load((VOCAB_DIR / "canonical.yaml").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def load_styles() -> dict[str, Any]:
    return yaml.safe_load((VOCAB_DIR / "styles.yaml").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def load_deities() -> dict[str, Any]:
    return yaml.safe_load((VOCAB_DIR / "deities.yaml").read_text(encoding="utf-8"))


def vocab(name: str) -> list[str]:
    """A closed vocabulary list from common.yaml, with canonical.yaml as fallback."""
    v = load_common().get(name)
    if v is not None:
        return list(v)
    v = load_canonical().get(name)
    if v is not None:
        return list(v)
    raise KeyError(f"Unknown vocabulary '{name}' in common.yaml or canonical.yaml")


def style_block(style: str) -> dict[str, Any]:
    """The canon block for a style, or an empty block for an unknown style."""
    return load_styles().get(style, {}) or {}


def motif_vocab(style: str) -> list[str]:
    return list(style_block(style).get("motifs", []) or [])


def deity_shortlist(style: str) -> list[str]:
    """Deity keys plausible for this style (design rule R3)."""
    return list(style_block(style).get("deities", []) or [])


def all_deity_keys() -> list[str]:
    return sorted(load_deities().keys())


# ---------------------------------------------------------------------------
#  Field specification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FieldSpec:
    name: str
    section: str
    kind: str                       # enum | enum_list | bool | float | int | str | object_list
    vocab_key: str | None = None    # key into common.yaml, or "motifs" (per-style)
    default_source: FieldSource = "model"
    minimum: float | None = None
    maximum: float | None = None
    mughal_only: bool = False
    description: str = ""


def _f(name, section, kind, **kw) -> FieldSpec:
    return FieldSpec(name=name, section=section, kind=kind, **kw)


# --- Section A: identity, copied verbatim from Phase 1 -----------------------
IDENTITY_FIELDS: list[str] = [
    "image_id", "filename", "local_path", "tradition", "style", "substyle",
    "era", "year", "century", "historical_period", "region", "state", "country",
    "museum", "collection", "title", "artist", "source", "source_url",
    "license", "authenticity", "phash",
]

# --- Section B: deterministic, computed (design rule R2) --------------------
DERIVED_FIELDS: list[FieldSpec] = [
    _f("dominant_colors", SECTION_DERIVED, "object_list", default_source="derived",
       description="Five k-means clusters: {hex, name, coverage_pct}"),
    _f("color_count_bucket", SECTION_DERIVED, "str", default_source="derived"),
    _f("mean_saturation", SECTION_DERIVED, "float", default_source="derived", minimum=0.0, maximum=1.0),
    _f("mean_value", SECTION_DERIVED, "float", default_source="derived", minimum=0.0, maximum=1.0),
    _f("is_low_chroma", SECTION_DERIVED, "bool", default_source="derived"),
    _f("edge_density", SECTION_DERIVED, "float", default_source="derived", minimum=0.0, maximum=1.0),
    _f("aspect_ratio", SECTION_DERIVED, "float", default_source="derived", minimum=0.0),
    _f("width", SECTION_DERIVED, "int", default_source="derived", minimum=0),
    _f("height", SECTION_DERIVED, "int", default_source="derived", minimum=0),
]

# --- Section C: visual form and technique (model, pass A) -------------------
FORM_FIELDS: list[FieldSpec] = [
    _f("support_medium", SECTION_FORM, "enum", vocab_key="support_medium"),
    _f("pigment_type", SECTION_FORM, "enum", vocab_key="pigment_type"),
    _f("line_style", SECTION_FORM, "enum", vocab_key="line_style"),
    _f("line_weight_uniformity", SECTION_FORM, "float", minimum=0.0, maximum=1.0),
    _f("fill_technique", SECTION_FORM, "enum", vocab_key="fill_technique"),
    _f("palette_family", SECTION_FORM, "enum", vocab_key="palette_family"),
    _f("background_treatment", SECTION_FORM, "enum", vocab_key="background_treatment"),
    _f("composition", SECTION_FORM, "enum", vocab_key="composition"),
    _f("symmetry", SECTION_FORM, "enum", vocab_key="symmetry"),
    _f("border_present", SECTION_FORM, "bool"),
    _f("border_style", SECTION_FORM, "enum", vocab_key="border_style"),
    _f("figure_stylisation", SECTION_FORM, "enum", vocab_key="figure_stylisation"),
    _f("perspective", SECTION_FORM, "enum", vocab_key="perspective"),
    _f("detail_density", SECTION_FORM, "enum", vocab_key="detail_density"),
    _f("form_notes", SECTION_FORM, "str"),
]

# --- Section D: content and iconography (model, pass B) ---------------------
CONTENT_FIELDS: list[FieldSpec] = [
    _f("subject_category", SECTION_CONTENT, "enum", vocab_key="subject_category"),
    _f("human_figure_count_bucket", SECTION_CONTENT, "enum", vocab_key="human_figure_count_bucket"),
    _f("figure_genders", SECTION_CONTENT, "object_list",
       description="Counts: {male, female, ambiguous, child}"),
    _f("gender_cues", SECTION_CONTENT, "enum_list", vocab_key="gender_cues"),
    _f("gender_determinable", SECTION_CONTENT, "bool",
       description="False for Warli/Saura/Bhil triangle figures — the model MUST "
                   "be allowed to decline rather than guess"),
    _f("figure_activity", SECTION_CONTENT, "enum_list", vocab_key="figure_activity"),
    _f("religious_tradition", SECTION_CONTENT, "enum", vocab_key="religious_tradition"),
    _f("deities", SECTION_CONTENT, "object_list",
       description="{name, confidence, attributes_observed[], vahana, iconographic_evidence}"),
    _f("epic_source", SECTION_CONTENT, "enum", vocab_key="epic_source"),
    _f("narrative_episode", SECTION_CONTENT, "str"),
    _f("animals", SECTION_CONTENT, "enum_list", vocab_key=None),
    _f("flora", SECTION_CONTENT, "enum_list", vocab_key=None),
    _f("objects", SECTION_CONTENT, "enum_list", vocab_key=None),
    _f("architecture", SECTION_CONTENT, "enum_list", vocab_key=None),
    _f("motif_tags", SECTION_CONTENT, "enum_list", vocab_key="motifs"),
    _f("ritual_function", SECTION_CONTENT, "enum", vocab_key="ritual_function"),
    _f("content_notes", SECTION_CONTENT, "str"),
]

# --- Section E: scoring ------------------------------------------------------
SCORING_FIELDS: list[FieldSpec] = [
    _f("line_conformity", SECTION_SCORING, "int", minimum=0, maximum=25),
    _f("palette_conformity", SECTION_SCORING, "int", minimum=0, maximum=25),
    _f("motif_conformity", SECTION_SCORING, "int", minimum=0, maximum=25),
    _f("composition_conformity", SECTION_SCORING, "int", minimum=0, maximum=25),
    # Summed in code from the four axes above — never asked of the model.
    _f("style_alignment_score", SECTION_SCORING, "int", default_source="derived",
       minimum=0, maximum=100),
    _f("canonical_deviation_notes", SECTION_SCORING, "str"),
    _f("authenticity_confidence", SECTION_SCORING, "float", default_source="derived",
       minimum=0.0, maximum=1.0),
    _f("condition_flags", SECTION_SCORING, "enum_list", vocab_key="condition_flags"),
]

# --- Section G: Mughal-only extension ---------------------------------------
MUGHAL_FIELDS: list[FieldSpec] = [
    _f("school", SECTION_FORM, "enum", vocab_key=None, mughal_only=True),
    _f("atelier", SECTION_FORM, "str", mughal_only=True),
    _f("folio_format", SECTION_FORM, "enum", vocab_key=None, mughal_only=True),
    _f("margin_treatment", SECTION_FORM, "enum", vocab_key=None, mughal_only=True),
    _f("calligraphy_present", SECTION_FORM, "bool", mughal_only=True),
    _f("script", SECTION_FORM, "enum", vocab_key=None, mughal_only=True),
    _f("gold_leaf_use", SECTION_FORM, "bool", mughal_only=True),
    _f("portrait_type", SECTION_CONTENT, "enum", vocab_key=None, mughal_only=True),
    _f("hierarchy_of_scale", SECTION_CONTENT, "bool", mughal_only=True),
    _f("persian_influence_markers", SECTION_CONTENT, "enum_list", vocab_key=None, mughal_only=True),
    _f("european_influence_markers", SECTION_CONTENT, "enum_list", vocab_key=None, mughal_only=True),
]

#: Vocabularies for the Mughal-only enums, kept here rather than in common.yaml
#: because nothing else in the project uses them.
MUGHAL_VOCAB: dict[str, list[str]] = {
    "school": ["Akbari", "Jahangiri", "Shah-Jahani", "Aurangzeb-period",
               "Deccani", "Provincial-Mughal", "Company-style", "unknown"],
    "folio_format": ["album-muraqqa", "manuscript-illustration", "single-sheet", "unknown"],
    "margin_treatment": ["illuminated", "plain", "gold-flecked", "floral-arabesque",
                         "calligraphic", "none"],
    "script": ["nastaliq", "naskh", "devanagari", "none"],
    "portrait_type": ["durbar", "hunt-shikar", "equestrian", "nimbus-portrait",
                      "battle", "romance", "genre-scene", "none"],
}

# ---------------------------------------------------------------------------
#  SP3 Pass C — scene / environment / people / social / cultural
# ---------------------------------------------------------------------------
#  Vocabulary keys map to canonical.yaml (which mirrors engine vocabularies.yaml).
#  Engine field names are used directly: what the model outputs is ingested
#  without renaming. The four alias corrections from the SP3 audit are already
#  applied here:
#    density_level    -> vegetation_density  (field name; vocab_key stays density_level)
#    interaction_type -> interpersonal_interaction  (field name; vocab_key stays interaction_type)
#    occupation_tags  -> occupations_functions  (field name; vocab_key stays occupation)
#    context_scope    -> domestic_or_public_context  (field name; vocab_key stays context_scope)

SCENE_FIELDS: list[FieldSpec] = [
    _f("scene_description", SECTION_SP3, "str",
       description="One-sentence description of the overall scene depicted."),
    _f("setting_environment", SECTION_SP3, "enum", vocab_key="setting_environment"),
    _f("depicted_activities", SECTION_SP3, "enum_list", vocab_key="figure_activity",
       description="Activities visible in the scene. Reuses common.yaml figure_activity."),
    _f("event_occasion", SECTION_SP3, "enum", vocab_key="event_occasion",
       description="Type of occasion depicted; evidence_required in engine."),
]

ENV_FIELDS: list[FieldSpec] = [
    _f("landscape_type", SECTION_SP3, "enum", vocab_key="landscape_type"),
    _f("vegetation_density", SECTION_SP3, "enum", vocab_key="density_level",
       description="Engine field: vegetation_density. Vocab key: density_level."),
    _f("architecture_present", SECTION_SP3, "bool"),
]

PEOPLE_FIELDS: list[FieldSpec] = [
    _f("person_count_bucket", SECTION_SP3, "enum", vocab_key="human_figure_count_bucket",
       description="Count of visible human figures. Reuses common.yaml vocab."),
]

SOCIAL_FIELDS: list[FieldSpec] = [
    _f("group_activity", SECTION_SP3, "enum", vocab_key="group_activity"),
    _f("interpersonal_interaction", SECTION_SP3, "enum", vocab_key="interaction_type",
       description="Engine field: interpersonal_interaction. Vocab key: interaction_type."),
    _f("occupations_functions", SECTION_SP3, "enum_list", vocab_key="occupation",
       description="Engine field: occupations_functions. Vocab key: occupation. evidence_required."),
    _f("domestic_or_public_context", SECTION_SP3, "enum", vocab_key="context_scope",
       description="Engine field: domestic_or_public_context. Vocab key: context_scope."),
    _f("collective_activity_present", SECTION_SP3, "bool"),
    _f("gender_role_interpretation", SECTION_SP3, "str",
       description="Most sensitive SP3 field. Never auto-accept. Evidence required."),
]

CULTURAL_SP3_FIELDS: list[FieldSpec] = [
    _f("festival_or_ceremony", SECTION_SP3, "enum", vocab_key="festival_ceremony",
       description="Evidence_required in engine."),
    _f("traditional_practices_notes", SECTION_SP3, "str"),
]

#: All Pass C field names, in serialisation order.
PASS_C_FIELDS: list[str] = [
    f.name for f in (
        SCENE_FIELDS + ENV_FIELDS + PEOPLE_FIELDS
        + SOCIAL_FIELDS + CULTURAL_SP3_FIELDS
    )
]

ALL_FIELDS: list[FieldSpec] = (
    DERIVED_FIELDS + FORM_FIELDS + CONTENT_FIELDS + SCORING_FIELDS + MUGHAL_FIELDS
    + SCENE_FIELDS + ENV_FIELDS + PEOPLE_FIELDS + SOCIAL_FIELDS + CULTURAL_SP3_FIELDS
)

FIELDS_BY_NAME: dict[str, FieldSpec] = {f.name: f for f in ALL_FIELDS}

#: Fields the vision model fills in pass A (form) and pass B (iconography).
#:
#: `subject_category` is a content field but is decided in pass A, because pass A
#: is what decides whether pass B runs at all. Left in pass B it was always None
#: at the branch point, so the "skip iconography for non-figural images" saving
#: never fired — and the wasted calls are exactly the ones most likely to invent
#: a deity for a picture of a tree.
PASS_A_FIELDS: list[str] = [f.name for f in FORM_FIELDS] + [
    "subject_category",
    "line_conformity", "palette_conformity", "motif_conformity",
    "composition_conformity", "canonical_deviation_notes", "condition_flags",
]
PASS_B_FIELDS: list[str] = [
    f.name for f in CONTENT_FIELDS if f.name != "subject_category"
]


# ---------------------------------------------------------------------------
#  Field values
# ---------------------------------------------------------------------------
def make_field(value: Any, source: FieldSource = "model", confidence: float = 0.0) -> dict:
    """Wrap a raw value in the {value, source, confidence} envelope."""
    if source in ("metadata", "derived", "human"):
        confidence = 1.0
    return {"value": value, "source": source, "confidence": round(float(confidence), 3)}


def field_value(record: dict, name: str, default: Any = None) -> Any:
    """Unwrap a field, tolerating both wrapped and bare values."""
    v = record.get(name)
    if isinstance(v, dict) and "value" in v:
        return v["value"]
    return default if v is None else v


@dataclass
class AnnotationRecord:
    """In-memory annotation under construction."""

    key: str
    tradition: str
    style: str
    fields: dict[str, Any] = field(default_factory=dict)
    review_reasons: list[str] = field(default_factory=list)

    def set(self, name: str, value: Any, source: FieldSource = "model",
            confidence: float = 0.0) -> None:
        self.fields[name] = make_field(value, source, confidence)

    def get(self, name: str, default: Any = None) -> Any:
        return field_value(self.fields, name, default)

    def flag(self, reason: str) -> None:
        if reason not in self.review_reasons:
            self.review_reasons.append(reason)

    def to_dict(self) -> dict:
        out = dict(self.fields)
        out["needs_review"] = bool(self.review_reasons)
        out["review_reasons"] = list(self.review_reasons)
        return out


# ---------------------------------------------------------------------------
#  Validation
# ---------------------------------------------------------------------------
def allowed_values(spec: FieldSpec, style: str) -> list[str] | None:
    """The closed vocabulary for a field, resolved for a given style."""
    if spec.vocab_key is None:
        # Mughal enums carry their vocabulary in MUGHAL_VOCAB; other
        # vocab-less list fields (animals, flora, ...) are open by design.
        return MUGHAL_VOCAB.get(spec.name)
    if spec.vocab_key == "motifs":
        return motif_vocab(style)
    return vocab(spec.vocab_key)


def validate(record: dict, *, style: str, tradition: str) -> list[str]:
    """Return a list of human-readable violations. Empty means valid.

    Deliberately strict on vocabulary membership: an out-of-vocabulary enum is
    a model hallucination, and silently admitting it creates a phantom category
    in the training labels.
    """
    problems: list[str] = []

    for name, raw in record.items():
        if name in ("needs_review", "review_reasons") or name in IDENTITY_FIELDS:
            continue
        spec = FIELDS_BY_NAME.get(name)
        if spec is None:
            continue  # annotation-provenance keys etc.

        if spec.mughal_only and tradition != "court":
            problems.append(f"{name}: Mughal-only field present on a {tradition} record")
            continue

        if not isinstance(raw, dict) or "value" not in raw:
            problems.append(f"{name}: not wrapped in {{value, source, confidence}}")
            continue

        src = raw.get("source")
        if src not in vocab("field_sources"):
            problems.append(f"{name}: bad source {src!r}")

        value = raw["value"]
        if value in (None, "", []):
            continue

        allowed = allowed_values(spec, style)

        if spec.kind == "enum":
            if allowed and value not in allowed:
                problems.append(f"{name}: {value!r} not in vocabulary")
        elif spec.kind == "enum_list":
            if not isinstance(value, list):
                problems.append(f"{name}: expected a list")
            elif allowed:
                for v in value:
                    if v not in allowed:
                        problems.append(f"{name}: {v!r} not in vocabulary")
        elif spec.kind == "bool":
            if not isinstance(value, bool):
                problems.append(f"{name}: expected bool, got {type(value).__name__}")
        elif spec.kind in ("int", "float"):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                problems.append(f"{name}: expected a number")
            else:
                if spec.minimum is not None and value < spec.minimum:
                    problems.append(f"{name}: {value} below minimum {spec.minimum}")
                if spec.maximum is not None and value > spec.maximum:
                    problems.append(f"{name}: {value} above maximum {spec.maximum}")
        elif spec.kind == "object_list":
            if not isinstance(value, (list, dict)):
                problems.append(f"{name}: expected a list or object")

    # Deity names must exist in the lexicon — the whole point of the shortlist.
    known = set(all_deity_keys())
    for d in field_value(record, "deities", []) or []:
        if isinstance(d, dict) and d.get("name") and d["name"] not in known:
            problems.append(f"deities: unknown deity key {d['name']!r}")

    return problems
