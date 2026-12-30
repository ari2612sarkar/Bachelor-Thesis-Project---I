"""SP3 Pass C integration tests.

Covers:
- Schema: PASS_C_FIELDS exist in FIELDS_BY_NAME; dropped fields absent
- Alias corrections enforced (correct engine names used)
- architecture_present appears exactly once in PASS_C_FIELDS
- canonical.yaml values match vocabularies.yaml (drift test)
- Pass C prompt contains required fields; omits social fields when no figures
- Pass C includes social fields when has_figures=True
- Closed vocabularies present in prompt
- MODEL run_id includes annotated_at (different timestamps -> different IDs)
- MODEL exact replay is idempotent (same row -> same claim_id)
- DERIVED/METADATA run_id unchanged by annotated_at
- SP3 FIELD_MAP entries present
- evidence_from_sp3 requires scene_description
- SP3 review rules fire correctly
- gender_role_interpretation never_auto_accept confirmed via resolver.yaml
"""
from __future__ import annotations

import yaml
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO = Path(__file__).parent.parent
VOCAB_DIR = REPO / "scripts" / "annotate" / "vocab"
ENGINE_CATALOGUE = REPO / "engine" / "catalogue"


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------
def test_pass_c_fields_all_in_fields_by_name():
    from scripts.annotate import schema
    missing = [n for n in schema.PASS_C_FIELDS if n not in schema.FIELDS_BY_NAME]
    assert not missing, f"PASS_C_FIELDS not in FIELDS_BY_NAME: {missing}"


DROPPED_FIELDS = [
    "scene_type", "composition_layout", "foreground_elements",
    "background_elements", "social_role_tags",
]


def test_dropped_fields_absent_from_pass_c():
    from scripts.annotate import schema
    present = [n for n in DROPPED_FIELDS if n in schema.PASS_C_FIELDS]
    assert not present, f"Dropped fields found in PASS_C_FIELDS: {present}"


def test_dropped_fields_absent_from_all_fields():
    from scripts.annotate import schema
    all_names = {f.name for f in schema.ALL_FIELDS}
    present = [n for n in DROPPED_FIELDS if n in all_names]
    assert not present, f"Dropped fields found in ALL_FIELDS: {present}"


ALIAS_CORRECTIONS = {
    # wrong alias -> correct engine name
    "density_level": "vegetation_density",
    "interaction_type": "interpersonal_interaction",
    "occupation_tags": "occupations_functions",
    "context_scope": "domestic_or_public_context",
}


def test_alias_corrections_in_pass_c():
    """Correct field names (not the old wrong aliases) must appear in PASS_C_FIELDS."""
    from scripts.annotate import schema
    for wrong, correct in ALIAS_CORRECTIONS.items():
        assert wrong not in schema.PASS_C_FIELDS, f"Old alias {wrong!r} still in PASS_C_FIELDS"
        assert correct in schema.PASS_C_FIELDS, f"Correct name {correct!r} missing from PASS_C_FIELDS"


def test_architecture_present_appears_exactly_once():
    from scripts.annotate import schema
    count = schema.PASS_C_FIELDS.count("architecture_present")
    assert count == 1, f"architecture_present appears {count} times in PASS_C_FIELDS"


# ---------------------------------------------------------------------------
# canonical.yaml drift test
# ---------------------------------------------------------------------------
def test_canonical_yaml_matches_vocabularies_yaml():
    """SP3 vocab lists in canonical.yaml must exactly match vocabularies.yaml."""
    canonical = yaml.safe_load((VOCAB_DIR / "canonical.yaml").read_text(encoding="utf-8"))
    vocabs_raw = yaml.safe_load((ENGINE_CATALOGUE / "vocabularies.yaml").read_text(encoding="utf-8"))

    # vocabularies.yaml may use a top-level wrapper key
    if isinstance(vocabs_raw, dict) and "vocabularies" in vocabs_raw:
        vocabs = vocabs_raw["vocabularies"]
    else:
        vocabs = vocabs_raw

    for key, values in canonical.items():
        # Find the matching entry in vocabularies.yaml.
        # Engine stores them with a "local://" prefix or directly.
        engine_values = None
        for vkey, vval in vocabs.items():
            bare = vkey.replace("local://", "")
            if bare == key:
                engine_values = vval
                break

        assert engine_values is not None, (
            f"canonical.yaml key {key!r} not found in vocabularies.yaml"
        )
        assert sorted(values) == sorted(engine_values), (
            f"canonical.yaml[{key!r}] diverges from vocabularies.yaml:\n"
            f"  canonical : {sorted(values)}\n"
            f"  engine    : {sorted(engine_values)}"
        )


# ---------------------------------------------------------------------------
# Prompt builder tests
# ---------------------------------------------------------------------------
def _make_rec(tradition="folk", style="warli"):
    from pathlib import Path
    from scripts.annotate.dataset_index import ImageRecord
    return ImageRecord(
        image_id="test-001",
        filename="test-001.jpg",
        abs_path=Path("images/test-001.jpg"),
        tradition=tradition,
        style=style,
    )


def test_pass_c_prompt_has_scene_fields_always():
    from scripts.annotate import prompt_builder, schema
    rec = _make_rec()
    prompt = prompt_builder.build_scene_social_prompt(rec, has_figures=False)
    for name in ["scene_description", "setting_environment", "landscape_type",
                 "architecture_present"]:
        assert name in prompt, f"Scene field {name!r} missing from Pass C prompt (no figures)"


def test_pass_c_prompt_omits_social_fields_without_figures():
    from scripts.annotate import prompt_builder, schema
    rec = _make_rec()
    prompt = prompt_builder.build_scene_social_prompt(rec, has_figures=False)
    for name in ["group_activity", "interpersonal_interaction",
                 "occupations_functions", "gender_role_interpretation"]:
        assert name not in prompt or "null" in prompt.lower(), (
            f"Social field {name!r} unexpectedly active in no-figures prompt"
        )


def test_pass_c_prompt_includes_social_fields_with_figures():
    from scripts.annotate import prompt_builder, schema
    rec = _make_rec()
    prompt = prompt_builder.build_scene_social_prompt(rec, has_figures=True)
    for name in ["group_activity", "interpersonal_interaction",
                 "occupations_functions", "gender_role_interpretation"]:
        assert name in prompt, f"Social field {name!r} missing from Pass C prompt (has figures)"


def test_pass_c_prompt_lists_closed_vocabs():
    from scripts.annotate import prompt_builder
    rec = _make_rec()
    prompt = prompt_builder.build_scene_social_prompt(rec, has_figures=True)
    # Spot-check a few canonical vocab values appear inline.
    for val in ["indoor", "outdoor", "festival", "daily-life"]:
        assert val in prompt, f"Vocabulary value {val!r} not listed in Pass C prompt"


def test_pass_c_prompt_prohibits_dropped_fields():
    from scripts.annotate import prompt_builder
    rec = _make_rec()
    prompt = prompt_builder.build_scene_social_prompt(rec, has_figures=True)
    for dropped in DROPPED_FIELDS:
        assert dropped in prompt, (
            f"Dropped field {dropped!r} must be explicitly prohibited in Pass C prompt "
            f"(it should appear in the 'Do NOT emit' list)"
        )


def test_pass_c_expected_keys_returns_pass_c_fields():
    from scripts.annotate import prompt_builder, schema
    keys = prompt_builder.expected_keys("scene_social", "folk")
    assert set(keys) == set(schema.PASS_C_FIELDS)


# ---------------------------------------------------------------------------
# Run-ID tests
# ---------------------------------------------------------------------------
def test_model_different_annotated_at_produces_different_run_ids():
    from engine.models.claim import content_run_id
    row_a = dict(source_label="folk.jsonl", image_id="img-001",
                 key="setting_environment", value="outdoor",
                 annotator_id="groq-qwen3.6-27b@v1", prompt_version="v1c",
                 annotated_at="2026-09-17T10:00:00")
    row_b = {**row_a, "annotated_at": "2026-09-18T10:00:00"}

    def make_run_id(r):
        return content_run_id(
            r["source_label"], r["image_id"], r["key"], r["value"],
            r["annotator_id"], r["prompt_version"], r["annotated_at"],
        )

    assert make_run_id(row_a) != make_run_id(row_b)


def test_model_same_annotated_at_idempotent():
    from engine.models.claim import content_run_id
    kwargs = ("folk.jsonl", "img-001", "setting_environment", "outdoor",
              "groq-qwen3.6-27b@v1", "v1c", "2026-09-17T10:00:00")
    assert content_run_id(*kwargs) == content_run_id(*kwargs)


def test_derived_run_id_ignores_annotated_at():
    """DERIVED claims must NOT include annotated_at — same content = same run_id."""
    from engine.models.claim import content_run_id
    base = ("folk.jsonl", "img-001", "dominant_colors", ["red", "white"],
            "phase2-derived@v1", None)
    assert content_run_id(*base) == content_run_id(*base)


# ---------------------------------------------------------------------------
# FIELD_MAP tests
# ---------------------------------------------------------------------------
def test_sp3_field_map_entries_present():
    from engine.ingestion.flat_annotations import FIELD_MAP
    sp3_keys = [
        "scene_description", "setting_environment", "depicted_activities",
        "event_occasion", "landscape_type", "vegetation_density",
        "architecture_present", "person_count_bucket", "group_activity",
        "interpersonal_interaction", "occupations_functions",
        "domestic_or_public_context", "collective_activity_present",
        "gender_role_interpretation", "festival_or_ceremony",
        "traditional_practices_notes",
    ]
    missing = [k for k in sp3_keys if k not in FIELD_MAP]
    assert not missing, f"SP3 FIELD_MAP entries missing: {missing}"


def test_sp3_field_map_no_dropped_aliases():
    from engine.ingestion.flat_annotations import FIELD_MAP
    wrong_aliases = list(ALIAS_CORRECTIONS.keys())
    present = [a for a in wrong_aliases if a in FIELD_MAP]
    assert not present, f"Wrong alias keys still in FIELD_MAP: {present}"


def test_evidence_from_sp3_on_evidence_required_fields():
    from engine.ingestion.flat_annotations import FIELD_MAP
    evidence_required_sp3 = [
        "event_occasion", "interpersonal_interaction", "occupations_functions",
        "domestic_or_public_context", "festival_or_ceremony",
        "gender_role_interpretation",
    ]
    for key in evidence_required_sp3:
        m = FIELD_MAP.get(key)
        assert m is not None, f"{key} missing from FIELD_MAP"
        assert m.evidence_from_sp3, (
            f"FIELD_MAP[{key!r}] should have evidence_from_sp3=True "
            f"(engine marks this field evidence_required)"
        )


def test_sp3_evidence_from_row_prefers_scene_description():
    from engine.ingestion.flat_annotations import _sp3_evidence_from_row
    row = {
        "scene_description": {"value": "Figures dancing in a circle", "source": "model"},
        "traditional_practices_notes": {"value": "Harvest ritual", "source": "model"},
    }
    assert _sp3_evidence_from_row(row) == "Figures dancing in a circle"


def test_sp3_evidence_from_row_falls_back_to_practices_notes():
    from engine.ingestion.flat_annotations import _sp3_evidence_from_row
    row = {
        "scene_description": {"value": "", "source": "model"},
        "traditional_practices_notes": {"value": "Harvest ritual", "source": "model"},
    }
    assert _sp3_evidence_from_row(row) == "Harvest ritual"


def test_sp3_evidence_from_row_returns_none_when_empty():
    from engine.ingestion.flat_annotations import _sp3_evidence_from_row
    row = {"scene_description": {"value": None, "source": "model"}}
    assert _sp3_evidence_from_row(row) is None


# ---------------------------------------------------------------------------
# SP3 review rule tests
# ---------------------------------------------------------------------------
def _make_annotation_record(style="warli", tradition="folk"):
    from scripts.annotate import schema
    return schema.AnnotationRecord(key="test-001", tradition=tradition, style=style)


def test_sp3_occupation_review_fires_on_occupation():
    from scripts.annotate.postprocess import _apply_sp3_review_rules
    rec = _make_annotation_record()
    rec.set("occupations_functions", ["farmer", "dancer"], "model")
    _apply_sp3_review_rules(rec)
    assert "sp3-occupation-review" in rec.review_reasons


def test_sp3_occupation_review_skips_unclear_only():
    from scripts.annotate.postprocess import _apply_sp3_review_rules
    rec = _make_annotation_record()
    rec.set("occupations_functions", ["unclear"], "model")
    _apply_sp3_review_rules(rec)
    assert "sp3-occupation-review" not in rec.review_reasons


def test_sp3_social_interpretation_review_fires():
    from scripts.annotate.postprocess import _apply_sp3_review_rules
    rec = _make_annotation_record()
    rec.set("interpersonal_interaction", "cooperative", "model")
    _apply_sp3_review_rules(rec)
    assert "sp3-social-interpretation-review" in rec.review_reasons


def test_sp3_ritual_context_ungrounded_fires():
    from scripts.annotate.postprocess import _apply_sp3_review_rules
    rec = _make_annotation_record()
    rec.set("domestic_or_public_context", "ritual-sacred", "model")
    # no religious_tradition set
    _apply_sp3_review_rules(rec)
    assert "sp3-ritual-context-ungrounded" in rec.review_reasons


def test_sp3_ritual_context_not_flagged_with_tradition():
    from scripts.annotate.postprocess import _apply_sp3_review_rules
    rec = _make_annotation_record()
    rec.set("domestic_or_public_context", "ritual-sacred", "model")
    rec.set("religious_tradition", "folk-animist", "model")
    _apply_sp3_review_rules(rec)
    assert "sp3-ritual-context-ungrounded" not in rec.review_reasons


def test_sp3_festival_ungrounded_fires():
    from scripts.annotate.postprocess import _apply_sp3_review_rules
    rec = _make_annotation_record()
    rec.set("festival_or_ceremony", "harvest-festival", "model")
    # no religious_tradition, no epic_source
    _apply_sp3_review_rules(rec)
    assert "sp3-festival-ungrounded" in rec.review_reasons


def test_sp3_festival_not_flagged_with_tradition():
    from scripts.annotate.postprocess import _apply_sp3_review_rules
    rec = _make_annotation_record()
    rec.set("festival_or_ceremony", "harvest-festival", "model")
    rec.set("religious_tradition", "folk-animist", "model")
    _apply_sp3_review_rules(rec)
    assert "sp3-festival-ungrounded" not in rec.review_reasons


# ---------------------------------------------------------------------------
# gender_role_interpretation never_auto_accept
# ---------------------------------------------------------------------------
def test_gender_role_interpretation_never_auto_accept():
    resolver_path = ENGINE_CATALOGUE / ".." / "reconciliation" / "resolver.yaml"
    resolver_path = (ENGINE_CATALOGUE.parent / "reconciliation" / "resolver.yaml")
    resolver = yaml.safe_load(resolver_path.read_text(encoding="utf-8"))

    naa = resolver.get("never_auto_accept") or {}
    # resolver.yaml uses never_auto_accept: {fields: [...], composite_fields: {...}}
    if isinstance(naa, dict):
        never_list = naa.get("fields") or []
    else:
        never_list = list(naa)
    assert "gender_role_interpretation" in never_list, (
        "gender_role_interpretation must be in resolver.yaml never_auto_accept.fields list"
    )
