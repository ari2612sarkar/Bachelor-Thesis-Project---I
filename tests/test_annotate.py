"""Tests for the Phase 2 annotation layer.

Focused on the three things most likely to silently corrupt the dataset:
response parsing (the model wraps answers in a reasoning block), vocabulary
enforcement (a hallucinated enum must not become a new category), and score
derivation (the 0-100 total must never be taken from the model directly).

Run with:  python -m pytest tests/test_annotate.py -v
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.annotate import postprocess, schema
from scripts.annotate.dataset_index import ImageRecord
from scripts.annotate.providers.base import (
    CONFIDENT_DEFAULT,
    UNCERTAIN_VALUE,
    extract_json,
    split_confidence,
    strip_reasoning,
)

ROOT = Path(__file__).resolve().parent.parent


def _rec(style="warli", tradition="folk", authenticity="High") -> ImageRecord:
    return ImageRecord(
        image_id=f"{style}_0001",
        filename=f"{style}_0001.jpg",
        abs_path=ROOT / "dataset" / style / f"{style}_0001.jpg",
        tradition=tradition,
        style=style,
        authenticity=authenticity,
    )


# ---------------------------------------------------------------------------
#  Response parsing — the <think> block is not hypothetical
# ---------------------------------------------------------------------------
class TestResponseParsing:
    def test_strips_closed_think_block(self):
        raw = '<think>Let me look. It seems folk.</think>{"line_style": "thin-uniform"}'
        assert extract_json(raw) == {"line_style": "thin-uniform"}

    def test_strips_unterminated_think_block(self):
        # Observed shape when the model runs out of tokens mid-scratchpad.
        raw = '{"a": 1}\n<think>I should also consider whether'
        assert extract_json(raw) == {"a": 1}

    def test_think_only_response_yields_none(self):
        # Exactly what happened on the first live call: the whole budget went
        # to reasoning and no JSON was ever emitted.
        raw = "<think>The user wants a JSON object describing the image.</think>"
        assert extract_json(raw) is None

    def test_strips_markdown_fence(self):
        raw = 'Here you go:\n```json\n{"palette_family": "white-on-earth"}\n```'
        assert extract_json(raw) == {"palette_family": "white-on-earth"}

    def test_extracts_from_surrounding_prose(self):
        raw = 'I observed the following. {"symmetry": "none"} Hope that helps.'
        assert extract_json(raw) == {"symmetry": "none"}

    def test_malformed_json_returns_none(self):
        assert extract_json('{"line_style": ') is None

    def test_empty_returns_none(self):
        assert extract_json("") is None

    def test_strip_reasoning_leaves_clean_text_alone(self):
        assert strip_reasoning('{"a":1}') == '{"a":1}'


class TestConfidenceSidecar:
    def test_splits_and_clamps(self):
        data = {"line_style": "thin-uniform", "_confidence": {"line_style": 1.4}}
        values, conf = split_confidence(data)
        assert values == {"line_style": "thin-uniform"}
        assert conf["line_style"] == 1.0

    def test_uncertain_list_marks_named_fields(self):
        values, conf = split_confidence({
            "line_style": "thin-uniform",
            "pigment_type": "unknown",
            "_uncertain": ["pigment_type"],
        })
        assert values == {"line_style": "thin-uniform", "pigment_type": "unknown"}
        assert conf["pigment_type"] == UNCERTAIN_VALUE
        assert conf["line_style"] == CONFIDENT_DEFAULT

    def test_missing_sidecar_defaults_to_confident(self):
        # Regression: defaulting to 0.5 put every field below the review
        # threshold, so `low-confidence` fired on 100% of records and told
        # the reviewer nothing.
        _, conf = split_confidence({"a": 1, "b": 2})
        assert conf == {"a": CONFIDENT_DEFAULT, "b": CONFIDENT_DEFAULT}
        assert CONFIDENT_DEFAULT > postprocess.LOW_CONFIDENCE

    def test_explicit_confidence_beats_uncertain_list(self):
        _, conf = split_confidence({
            "x": 1, "_uncertain": ["x"], "_confidence": {"x": 0.9},
        })
        assert conf["x"] == 0.9

    def test_non_numeric_confidence_falls_back_to_default(self):
        _, conf = split_confidence({"x": 1, "_confidence": {"x": "high"}})
        assert conf["x"] == CONFIDENT_DEFAULT

    def test_uncertain_accepts_a_bare_string(self):
        _, conf = split_confidence({"x": 1, "_uncertain": "x"})
        assert conf["x"] == UNCERTAIN_VALUE


# ---------------------------------------------------------------------------
#  Vocabulary enforcement
# ---------------------------------------------------------------------------
class TestVocabularyEnforcement:
    def test_accepts_in_vocabulary_enum(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
        notes = postprocess.apply_model_output(
            rec, {"line_style": "thin-uniform"}, {"line_style": 0.9},
            field_names=["line_style"], style="warli",
        )
        assert rec.get("line_style") == "thin-uniform"
        assert not notes

    def test_rejects_out_of_vocabulary_enum(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
        notes = postprocess.apply_model_output(
            rec, {"line_style": "swirly-invented"}, {},
            field_names=["line_style"], style="warli",
        )
        assert rec.get("line_style") is None
        assert notes and "vocab-violation" in rec.review_reasons

    def test_tolerates_case_and_separator_drift(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
        postprocess.apply_model_output(
            rec, {"line_style": "Thin_Uniform"}, {},
            field_names=["line_style"], style="warli",
        )
        assert rec.get("line_style") == "thin-uniform"

    def test_motif_vocabulary_is_per_style(self):
        # A Pichwai motif is not valid on a Warli record.
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
        postprocess.apply_model_output(
            rec, {"motif_tags": ["tarpa-dance-spiral", "srinathji-raised-arm"]}, {},
            field_names=["motif_tags"], style="warli",
        )
        assert rec.get("motif_tags") == ["tarpa-dance-spiral"]

    def test_numeric_fields_are_clamped(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
        postprocess.apply_model_output(
            rec, {"line_conformity": 99}, {},
            field_names=["line_conformity"], style="warli",
        )
        assert rec.get("line_conformity") == 25


# ---------------------------------------------------------------------------
#  Deity evidence
# ---------------------------------------------------------------------------
class TestDeityEvidence:
    def test_unknown_deity_is_dropped(self):
        kept, notes = postprocess._clean_deities(
            [{"name": "zeus", "attributes_observed": ["thunderbolt"]}], "madhubani"
        )
        assert kept == []
        assert notes

    def test_only_real_attributes_count_as_evidence(self):
        kept, _ = postprocess._clean_deities(
            [{"name": "krishna",
              "attributes_observed": ["flute", "blue-or-dark-skin", "wearing-a-hat"],
              "confidence": 0.8}],
            "pichwai",
        )
        assert kept[0]["attributes_verified"] == ["flute", "blue-or-dark-skin"]

    def test_weak_evidence_is_flagged_for_review(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="pichwai")
        rec.set("deities", [{"name": "krishna", "attributes_verified": ["flute"]}])
        postprocess.apply_review_rules(rec, _rec(style="pichwai"), style_counts={"pichwai": 100})
        assert "deity-weak-evidence" in rec.review_reasons

    def test_sufficient_evidence_is_not_flagged(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="pichwai")
        rec.set("deities", [{"name": "krishna",
                             "attributes_verified": ["flute", "cows"]}])
        postprocess.apply_review_rules(rec, _rec(style="pichwai"), style_counts={"pichwai": 100})
        assert "deity-weak-evidence" not in rec.review_reasons


# ---------------------------------------------------------------------------
#  Derived scoring
# ---------------------------------------------------------------------------
class TestScoring:
    def test_alignment_is_summed_from_axes(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
        for axis, v in (("line_conformity", 20), ("palette_conformity", 22),
                        ("motif_conformity", 19), ("composition_conformity", 18)):
            rec.set(axis, v)
        postprocess.compute_alignment(rec)
        assert rec.get("style_alignment_score") == 79

    def test_partial_rubric_leaves_score_unset(self):
        # A total summed from a partial rubric would silently understate it.
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
        rec.set("line_conformity", 20)
        postprocess.compute_alignment(rec)
        assert rec.get("style_alignment_score") is None
        assert "low-confidence" in rec.review_reasons

    def test_alignment_score_is_marked_derived_not_model(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
        for axis in ("line_conformity", "palette_conformity",
                     "motif_conformity", "composition_conformity"):
            rec.set(axis, 10)
        postprocess.compute_alignment(rec)
        assert rec.fields["style_alignment_score"]["source"] == "derived"

    def test_authenticity_blends_provenance_and_visual(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
        rec.set("style_alignment_score", 80, "derived")
        postprocess.compute_authenticity_confidence(rec, _rec(authenticity="High"))
        # 0.6 * 0.90 + 0.4 * 0.80
        assert rec.get("authenticity_confidence") == pytest.approx(0.86, abs=1e-3)

    def test_medium_source_scores_lower_than_high(self):
        out = []
        for grade in ("High", "Medium"):
            rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
            rec.set("style_alignment_score", 80, "derived")
            postprocess.compute_authenticity_confidence(rec, _rec(authenticity=grade))
            out.append(rec.get("authenticity_confidence"))
        assert out[0] > out[1]


# ---------------------------------------------------------------------------
#  Review rules
# ---------------------------------------------------------------------------
class TestReviewRules:
    def test_rare_style_always_reviewed(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="bhil")
        postprocess.apply_review_rules(rec, _rec(style="bhil"), style_counts={"bhil": 3})
        assert "rare-style-full-review" in rec.review_reasons

    def test_common_style_not_auto_flagged(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="kalighat")
        postprocess.apply_review_rules(rec, _rec(style="kalighat"), style_counts={"kalighat": 100})
        assert "rare-style-full-review" not in rec.review_reasons

    def test_low_confidence_field_flags(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="kalighat")
        rec.set("line_style", "bold-outline", "model", 0.4)
        postprocess.apply_review_rules(rec, _rec(style="kalighat"), style_counts={"kalighat": 100})
        assert "low-confidence" in rec.review_reasons

    def test_derived_field_low_value_does_not_flag(self):
        # Derived fields are measured, so their confidence is 1.0 by definition.
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="kalighat")
        rec.set("edge_density", 0.02, "derived")
        postprocess.apply_review_rules(rec, _rec(style="kalighat"), style_counts={"kalighat": 100})
        assert "low-confidence" not in rec.review_reasons

    def test_midband_alignment_flags(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="kalighat")
        rec.set("style_alignment_score", 50, "derived")
        postprocess.apply_review_rules(rec, _rec(style="kalighat"), style_counts={"kalighat": 100})
        assert "alignment-midband" in rec.review_reasons

    def test_palette_contradiction_flags(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
        rec.set("palette_family", "white-on-earth")
        rec.set("dominant_colors", [{"name": "indigo", "coverage_pct": 60},
                                    {"name": "teal", "coverage_pct": 30}], "derived")
        postprocess.apply_review_rules(rec, _rec(), style_counts={"warli": 100})
        assert "palette-contradicts-derived" in rec.review_reasons

    def test_consistent_palette_does_not_flag(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
        rec.set("palette_family", "white-on-earth")
        rec.set("dominant_colors", [{"name": "terracotta", "coverage_pct": 70},
                                    {"name": "white", "coverage_pct": 25}], "derived")
        postprocess.apply_review_rules(rec, _rec(), style_counts={"warli": 100})
        assert "palette-contradicts-derived" not in rec.review_reasons

    def test_gender_claimed_without_cue_flags(self):
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="madhubani")
        rec.set("gender_determinable", True)
        rec.set("gender_cues", [])
        postprocess.apply_review_rules(rec, _rec(style="madhubani"),
                                       style_counts={"madhubani": 58})
        assert "gender-cue-missing" in rec.review_reasons

    def test_declining_to_judge_gender_is_not_an_error(self):
        # The correct answer for abstract Warli figures.
        rec = schema.AnnotationRecord(key="k", tradition="folk", style="warli")
        rec.set("gender_determinable", False)
        rec.set("gender_cues", [])
        postprocess.apply_review_rules(rec, _rec(), style_counts={"warli": 100})
        assert "gender-cue-missing" not in rec.review_reasons


# ---------------------------------------------------------------------------
#  Schema validation
# ---------------------------------------------------------------------------
class TestSchemaValidation:
    def test_valid_record_passes(self):
        row = {
            "line_style": schema.make_field("thin-uniform", "model", 0.9),
            "border_present": schema.make_field(True, "model", 0.8),
            "line_conformity": schema.make_field(20, "model", 0.7),
        }
        assert schema.validate(row, style="warli", tradition="folk") == []

    def test_unwrapped_value_is_a_violation(self):
        row = {"line_style": "thin-uniform"}
        problems = schema.validate(row, style="warli", tradition="folk")
        assert any("not wrapped" in p for p in problems)

    def test_out_of_range_number_is_a_violation(self):
        row = {"line_conformity": schema.make_field(99, "model", 0.5)}
        problems = schema.validate(row, style="warli", tradition="folk")
        assert any("above maximum" in p for p in problems)

    def test_mughal_field_on_folk_record_is_a_violation(self):
        row = {"school": schema.make_field("Akbari", "model", 0.9)}
        problems = schema.validate(row, style="warli", tradition="folk")
        assert any("Mughal-only" in p for p in problems)

    def test_mughal_field_on_court_record_is_fine(self):
        row = {"school": schema.make_field("Akbari", "model", 0.9)}
        assert schema.validate(row, style="mughal", tradition="court") == []

    def test_unknown_deity_key_is_a_violation(self):
        row = {"deities": schema.make_field([{"name": "zeus"}], "model", 0.5)}
        problems = schema.validate(row, style="madhubani", tradition="folk")
        assert any("unknown deity" in p for p in problems)

    def test_metadata_sourced_field_gets_full_confidence(self):
        f = schema.make_field("warli", "metadata", 0.1)
        assert f["confidence"] == 1.0


# ---------------------------------------------------------------------------
#  Vocabulary files are internally consistent
# ---------------------------------------------------------------------------
class TestVocabularyIntegrity:
    def test_every_style_in_config_has_a_canon_block(self):
        import yaml
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        styles = schema.load_styles()
        missing = [s for s in cfg["styles"] if s not in styles]
        assert not missing, f"styles.yaml missing canon for: {missing}"

    def test_mughal_has_a_canon_block(self):
        assert "mughal" in schema.load_styles()

    def test_every_style_deity_exists_in_the_lexicon(self):
        lexicon = set(schema.load_deities())
        for style in schema.load_styles():
            for key in schema.deity_shortlist(style):
                assert key in lexicon, f"{style} references unknown deity {key!r}"

    def test_every_deity_has_at_least_two_attributes(self):
        # Fewer than two makes the two-attribute evidence rule unsatisfiable.
        for key, d in schema.load_deities().items():
            assert len(d.get("attributes") or []) >= 2, f"{key} has too few attributes"

    def test_expected_values_are_in_the_shared_vocabulary(self):
        for style, block in schema.load_styles().items():
            for field_name, values in (block.get("expected") or {}).items():
                spec = schema.FIELDS_BY_NAME.get(field_name)
                if spec is None or spec.vocab_key is None:
                    continue
                allowed = set(schema.vocab(spec.vocab_key))
                bad = [v for v in values if v not in allowed]
                assert not bad, f"{style}.expected.{field_name} has unknown values {bad}"

    def test_style_motifs_are_unique_within_a_style(self):
        for style in schema.load_styles():
            motifs = schema.motif_vocab(style)
            assert len(motifs) == len(set(motifs)), f"{style} has duplicate motifs"

    def test_all_vocab_keys_are_lowercase(self):
        # metadata_mughal.csv stores the style as "Mughal"; styles.yaml keys it
        # "mughal". dataset_index normalises to lower case, so the vocabulary
        # side must stay lower case or canon lookup silently returns nothing.
        for key in schema.load_styles():
            assert key == key.lower(), f"style key {key!r} must be lower case"
        for key in schema.load_deities():
            assert key == key.lower(), f"deity key {key!r} must be lower case"


@pytest.mark.skipif(not (ROOT / "metadata.csv").exists(), reason="metadata.csv absent")
class TestDatasetIndex:
    def test_court_style_is_normalised_to_lowercase(self):
        # Regression: the Mughal CSV says "Mughal", so without normalisation
        # every court image gets an empty canon block and loses its style
        # context entirely — the exact failure design rule R1 guards against.
        from scripts.annotate import dataset_index as di
        rep = di.load_mughal(ROOT)
        if not rep.records:
            pytest.skip("no Mughal records")
        assert {r.style for r in rep.records} == {"mughal"}

    def test_every_indexed_style_resolves_to_a_canon_block(self):
        from scripts.annotate import dataset_index as di
        for rep in di.load_all(ROOT).values():
            for style in rep.counts_by_style():
                assert schema.style_block(style), f"no canon block for {style!r}"

    def test_indexed_records_point_at_files_that_exist(self):
        from scripts.annotate import dataset_index as di
        for rep in di.load_all(ROOT).values():
            for r in rep.records[:50]:
                assert r.abs_path.exists(), f"{r.image_id} -> {r.abs_path}"


# ---------------------------------------------------------------------------
#  Determinism of the measured pass
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (ROOT / "dataset").exists(), reason="dataset/ not present"
)
class TestColorStatsDeterminism:
    def _first_image(self):
        for p in sorted((ROOT / "dataset").rglob("*.jpg")):
            return p
        return None

    def test_identical_across_runs(self):
        from scripts.annotate import color_stats
        img = self._first_image()
        if img is None:
            pytest.skip("no images")
        a = color_stats.analyse(img)
        b = color_stats.analyse(img)
        assert a == b, "color_stats must be deterministic"

    def test_returns_expected_keys(self):
        from scripts.annotate import color_stats
        img = self._first_image()
        if img is None:
            pytest.skip("no images")
        stats = color_stats.analyse(img)
        for key in ("dominant_colors", "mean_saturation", "edge_density",
                    "aspect_ratio", "width", "height"):
            assert key in stats

    def test_unreadable_file_returns_empty(self, tmp_path):
        from scripts.annotate import color_stats
        bad = tmp_path / "not_an_image.jpg"
        bad.write_text("definitely not a JPEG", encoding="utf-8")
        assert color_stats.analyse(bad) == {}


# ---------------------------------------------------------------------------
#  Prompt construction honours design rule R1
# ---------------------------------------------------------------------------
class TestPromptBuilder:
    def test_form_prompt_states_the_style_as_given(self):
        from scripts.annotate import prompt_builder
        p = prompt_builder.build_form_prompt(_rec(), {"dominant_colors": [], "edge_density": 0.1})
        assert "Do NOT question or re-identify the style" in p
        assert "Warli" in p

    def test_form_prompt_never_asks_which_style(self):
        from scripts.annotate import prompt_builder
        p = prompt_builder.build_form_prompt(_rec(), {"dominant_colors": []}).lower()
        assert "which style" not in p
        assert "identify the style" not in p.replace("re-identify the style", "")

    def test_iconography_prompt_lists_only_style_deities(self):
        from scripts.annotate import prompt_builder
        p = prompt_builder.build_iconography_prompt(_rec(style="warli"), {})
        assert "palaghata" in p
        # Srinathji belongs to Pichwai and must not be offered on a Warli image.
        assert "srinathji" not in p

    def test_iconography_skipped_for_non_figural_subjects(self):
        from scripts.annotate import prompt_builder
        assert not prompt_builder.should_run_iconography({"subject_category": "abstract-decorative"})
        assert not prompt_builder.should_run_iconography({"subject_category": "nature-flora-fauna"})
        assert prompt_builder.should_run_iconography({"subject_category": "mythological-religious"})

    def test_subject_category_is_decided_in_pass_a(self):
        # Regression: subject_category gates whether pass B runs, so pass A must
        # produce it. Left in pass B it was always None at the branch point and
        # the skip never fired.
        from scripts.annotate import prompt_builder
        assert "subject_category" in schema.PASS_A_FIELDS
        assert "subject_category" not in schema.PASS_B_FIELDS
        assert "subject_category" in prompt_builder.expected_keys("form", "folk")
        p = prompt_builder.build_form_prompt(_rec(), {"dominant_colors": []})
        assert "subject_category" in p

    def test_court_prompt_includes_mughal_fields(self):
        from scripts.annotate import prompt_builder
        p = prompt_builder.build_form_prompt(
            _rec(style="mughal", tradition="court"), {"dominant_colors": []}
        )
        assert "school" in p and "margin_treatment" in p


# ---------------------------------------------------------------------------
#  Rate-limit header parsing
# ---------------------------------------------------------------------------
class TestDurationParsing:
    @pytest.mark.parametrize("raw,expected", [
        ("2.5", 2.5),
        ("2.5s", 2.5),
        ("1m30s", 90.0),
        ("1h", 3600.0),
    ])
    def test_parses_groq_duration_formats(self, raw, expected):
        from scripts.annotate.providers.groq_vision import _parse_duration
        assert _parse_duration(raw) == pytest.approx(expected)

    def test_unparseable_returns_none(self):
        from scripts.annotate.providers.groq_vision import _parse_duration
        assert _parse_duration("soon") is None
