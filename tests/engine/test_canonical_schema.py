"""Phase B/C canonical annotation schema: composite types, validation,
ingestion mapping, and the never-auto-accept resolver policy, exercised
together rather than only unit-by-unit.

Scoped separately from test_validation.py / test_reconciliation.py /
test_ingestion.py because these are cross-cutting acceptance tests for the
2026-09-12 schema follow-up -- each one is closer to "does the approved
behaviour actually hold end to end" than "does this one function work".
"""
from __future__ import annotations

import json

import pytest

from engine.catalogue.dynamic_domains import resolve_dynamic_domain
from engine.ingestion.flat_annotations import (
    DERIVED_ANNOTATOR,
    MODEL_ANNOTATOR,
    ingest_flat_jsonl,
)
from engine.models import Claim, DeityEntry, FigureEntry, SemanticEntry
from engine.models.enums import Method, Status
from engine.reconciliation.reconciler import Reconciler


# ---------------------------------------------------------------------------
#  FigureEntry
# ---------------------------------------------------------------------------
class TestFigureEntry:
    def test_all_null_is_valid_and_expected(self):
        """The ordinary, unpenalised state for an abstracted figure."""
        f = FigureEntry()
        assert f.gender_presentation is None
        assert f.age_group is None
        assert f.apparent_role is None
        assert f.clothing == []
        assert f.accessories == []

    def test_group_size_describes_several_similar_figures(self):
        f = FigureEntry(group_size=12, pose_action="dancing")
        assert f.group_size == 12

    @pytest.mark.parametrize("field,evidence_field", [
        ("apparent_role", "apparent_role_evidence"),
        ("age_group", "age_group_evidence"),
    ])
    def test_interpretation_without_evidence_is_rejected(self, field, evidence_field):
        with pytest.raises(Exception):
            FigureEntry(**{field: "something"})

    def test_gender_presentation_requires_evidence_and_confidence_together(self):
        with pytest.raises(Exception):
            FigureEntry(gender_presentation="feminine-presenting",
                       gender_presentation_evidence="sari")  # missing confidence
        with pytest.raises(Exception):
            FigureEntry(gender_presentation="feminine-presenting",
                       gender_presentation_confidence=0.8)  # missing evidence

    def test_fully_specified_gender_presentation_is_valid(self):
        f = FigureEntry(
            gender_presentation="feminine-presenting",
            gender_presentation_evidence="sari, bangles",
            gender_presentation_confidence=0.75,
        )
        assert f.gender_presentation == "feminine-presenting"


# ---------------------------------------------------------------------------
#  DeityEntry
# ---------------------------------------------------------------------------
class TestDeityEntryMinimumAttributes:
    def test_two_attributes_is_the_floor(self):
        DeityEntry(name="x", attributes_observed=["a", "b"], iconographic_evidence="e")

    def test_one_attribute_is_rejected(self):
        with pytest.raises(Exception):
            DeityEntry(name="x", attributes_observed=["a"], iconographic_evidence="e")

    def test_zero_attributes_is_rejected(self):
        with pytest.raises(Exception):
            DeityEntry(name="x", attributes_observed=[], iconographic_evidence="e")

    def test_iconographic_evidence_is_mandatory(self):
        with pytest.raises(Exception):
            DeityEntry(name="x", attributes_observed=["a", "b"])

    def test_vahana_is_optional(self):
        d = DeityEntry(name="x", attributes_observed=["a", "b"], iconographic_evidence="e")
        assert d.vahana is None
        d2 = DeityEntry(name="x", attributes_observed=["a", "b"],
                        iconographic_evidence="e", vahana="lion")
        assert d2.vahana == "lion"


# ---------------------------------------------------------------------------
#  SemanticEntry backward compatibility and new fields
# ---------------------------------------------------------------------------
class TestSemanticEntryBackwardCompatibility:
    def test_original_four_field_shape_still_validates(self):
        e = SemanticEntry(identity="horse", identity_confidence=0.9,
                          representation_mode="geometric-symbolic",
                          representation_evidence="triangular body")
        assert e.count is None
        assert e.category is None

    def test_extension_fields_default_to_absent(self):
        e = SemanticEntry(identity="tree")
        assert e.count is None
        assert e.action is None
        assert e.category is None
        assert e.symbolic_role is None

    def test_count_and_action_are_observational_no_evidence_required(self):
        e = SemanticEntry(identity="bull", count=2, action="grazing")
        assert e.count == 2

    def test_symbolic_role_requires_evidence(self):
        with pytest.raises(Exception):
            SemanticEntry(identity="tree", symbolic_role="ritual-marker")

    def test_symbolic_role_with_evidence_is_valid(self):
        e = SemanticEntry(identity="tree", symbolic_role="ritual-marker",
                          symbolic_role_evidence="central position, flanked by figures")
        assert e.symbolic_role == "ritual-marker"


# ---------------------------------------------------------------------------
#  Dynamic motif domain, exercised via validate_claim (see also
#  test_validation.py for the lower-level resolver unit tests)
# ---------------------------------------------------------------------------
class TestMotifDomainIntegration:
    def test_resolve_dynamic_domain_is_a_pure_function_of_tradition(self):
        a = resolve_dynamic_domain("phase2_style_motifs", "warli")
        b = resolve_dynamic_domain("phase2_style_motifs", "warli")
        assert a == b
        assert len(a) > 0

    def test_two_traditions_have_different_motif_sets(self):
        a = set(resolve_dynamic_domain("phase2_style_motifs", "warli"))
        b = set(resolve_dynamic_domain("phase2_style_motifs", "gond"))
        assert a != b

    def test_unknown_tradition_yields_the_union(self):
        union = set(resolve_dynamic_domain("phase2_style_motifs", None))
        warli = set(resolve_dynamic_domain("phase2_style_motifs", "warli"))
        gond = set(resolve_dynamic_domain("phase2_style_motifs", "gond"))
        assert warli <= union
        assert gond <= union


# ---------------------------------------------------------------------------
#  Ingestion mapping for previously-unmapped Phase 2 fields
# ---------------------------------------------------------------------------
class TestNewFieldMappings:
    def _flat(self, tmp_path, record, name="flat.jsonl"):
        path = tmp_path / name
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        return path

    def test_motif_tags_maps_directly(self, tmp_path, catalogue):
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "motif_tags": {"value": ["tarpa-dance-spiral", "triangle-figure"],
                          "source": "model", "confidence": 0.85},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert claims[0].field == "motif_tags"
        assert claims[0].value == ["tarpa-dance-spiral", "triangle-figure"]

    def test_human_figure_count_bucket_maps_to_person_count_bucket(self, tmp_path, catalogue):
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "human_figure_count_bucket": {"value": "16+", "source": "model",
                                          "confidence": 0.85},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert claims[0].field == "person_count_bucket"
        assert claims[0].value == "16+"

    def test_content_notes_and_form_notes_go_to_distinct_fields(self, tmp_path, catalogue):
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "content_notes": {"value": "cultural observation", "source": "model",
                              "confidence": 0.85},
            "form_notes": {"value": "technique observation", "source": "model",
                           "confidence": 0.85},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        by_field = {c.field: c.value for c in claims}
        assert by_field["cultural_notes"] == "cultural observation"
        assert by_field["visual_notes"] == "technique observation"

    def test_religious_tradition_gets_evidence_from_narrative_episode(self, tmp_path, catalogue):
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "narrative_episode": {"value": "a wedding procession scene",
                                  "source": "model", "confidence": 0.85},
            "religious_tradition": {"value": "folk-animist", "source": "model",
                                    "confidence": 0.85},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        rt = [c for c in claims if c.field == "religious_tradition"]
        assert len(rt) == 1
        assert "wedding procession" in rt[0].evidence

    def test_religious_tradition_without_any_sibling_text_is_not_claimed(
        self, tmp_path, catalogue
    ):
        """Cultural interpretation must have evidence -- no evidence, no claim."""
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "religious_tradition": {"value": "folk-animist", "source": "model",
                                    "confidence": 0.85},
        })
        claims, stats = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert claims == []
        assert any("religious_tradition" in k for k in stats.fields_unmapped)

    def test_deities_below_the_attribute_minimum_produce_no_claim(self, tmp_path, catalogue):
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "deities": {"value": [{"name": "x", "confidence": 0.7,
                                   "attributes_observed": ["one thing"],
                                   "iconographic_evidence": "e"}],
                       "source": "model", "confidence": 0.85},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert claims == []

    def test_deities_at_the_attribute_minimum_produce_a_deity_entries_claim(
        self, tmp_path, catalogue
    ):
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "deities": {"value": [{"name": "x", "confidence": 0.7,
                                   "attributes_observed": ["central tree", "flanking figures"],
                                   "vahana": None, "iconographic_evidence": "e"}],
                       "source": "model", "confidence": 0.85},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert len(claims) == 1
        assert claims[0].field == "deities"
        assert len(claims[0].value[0]["attributes_observed"]) == 2

    def test_gender_determinable_false_produces_no_gender_presentation(
        self, tmp_path, catalogue
    ):
        """The common, correct case: an abstracted figure with no visible cue."""
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "gender_determinable": {"value": False, "source": "model", "confidence": 0.9},
            "gender_cues": {"value": ["none-visible"], "source": "model", "confidence": 0.9},
            "figure_activity": {"value": ["dancing"], "source": "model", "confidence": 0.85},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        fd = [c for c in claims if c.field == "figure_details"]
        assert len(fd) == 1
        assert fd[0].value[0].get("gender_presentation") is None
        assert fd[0].value[0]["pose_action"] == "dancing"

    def test_unambiguous_gender_breakdown_synthesises_a_presentation(
        self, tmp_path, catalogue
    ):
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "gender_determinable": {"value": True, "source": "model", "confidence": 0.9},
            "gender_cues": {"value": ["attire-sari", "jewellery"], "source": "model",
                           "confidence": 0.9},
            "figure_genders": {"value": {"male": 0, "female": 5, "ambiguous": 0, "child": 0},
                              "source": "model", "confidence": 0.9},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        fd = [c for c in claims if c.field == "figure_details"]
        assert fd[0].value[0]["gender_presentation"] == "feminine-presenting"
        assert "sari" in fd[0].value[0]["gender_presentation_evidence"]

    def test_mixed_gender_breakdown_does_not_synthesise_a_single_presentation(
        self, tmp_path, catalogue
    ):
        """A mixed group cannot be honestly collapsed into one label."""
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "gender_determinable": {"value": True, "source": "model", "confidence": 0.9},
            "gender_cues": {"value": ["attire-sari"], "source": "model", "confidence": 0.9},
            "figure_genders": {"value": {"male": 3, "female": 5, "ambiguous": 0, "child": 0},
                              "source": "model", "confidence": 0.9},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        fd = [c for c in claims if c.field == "figure_details"]
        if fd:
            assert fd[0].value[0].get("gender_presentation") is None

    def test_gender_source_fields_are_not_reported_as_unmapped(self, tmp_path, catalogue):
        """They are deliberately consumed into figure_details, not overlooked."""
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "gender_determinable": {"value": False, "source": "model", "confidence": 0.9},
            "gender_cues": {"value": ["none-visible"], "source": "model", "confidence": 0.9},
            "figure_genders": {"value": {}, "source": "model", "confidence": 0.9},
        })
        _, stats = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert "gender_determinable" not in stats.fields_unmapped
        assert "gender_cues" not in stats.fields_unmapped
        assert "figure_genders" not in stats.fields_unmapped

    def test_bookkeeping_fields_are_skipped_not_reported_unmapped(self, tmp_path, catalogue):
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "annotator_id": {"value": "model:groq", "source": "derived", "confidence": 1.0},
            "model_id": {"value": "qwen/qwen3.6-27b", "source": "derived", "confidence": 1.0},
        })
        claims, stats = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert claims == []
        assert "annotator_id" not in stats.fields_unmapped
        assert "model_id" not in stats.fields_unmapped


# ---------------------------------------------------------------------------
#  Never-auto-accept resolver policy, end to end from ingestion through
#  resolution
# ---------------------------------------------------------------------------
class TestNeverAutoAcceptEndToEnd:
    def test_synthesised_figure_details_with_no_confidence_needs_a_human(
        self, catalogue, registry
    ):
        c = Claim(
            image_id="i1", field="figure_details",
            value=[{"pose_action": "dancing"}],
            confidence=None, method=Method.MODEL.value,
            annotator_id=MODEL_ANNOTATOR, run_id="r",
        )
        rf = Reconciler(catalogue, registry).resolve_field("figure_details", [c])
        assert rf.status is Status.HUMAN_REQUIRED

    def test_gender_role_interpretation_never_exceeds_review_even_when_corroborated(
        self, catalogue, registry
    ):
        a = Claim(image_id="i1", field="gender_role_interpretation",
                 value="women lead the ritual", confidence=0.95,
                 evidence="women centrally placed near the shrine",
                 method=Method.MODEL.value, annotator_id="model-a", run_id="r")
        b = Claim(image_id="i1", field="gender_role_interpretation",
                 value="women lead the ritual", confidence=0.9,
                 evidence="same reading, independently",
                 method=Method.HUMAN.value, annotator_id="human-gold@v1", run_id="r")
        rf = Reconciler(catalogue, registry).resolve_field(
            "gender_role_interpretation", [a, b]
        )
        assert rf.status is not Status.ACCEPTED
        assert "never_auto_accept" in rf.resolution_reason

    def test_figure_details_without_sensitive_subfields_is_not_capped(
        self, catalogue, registry
    ):
        c = Claim(
            image_id="i1", field="figure_details",
            value=[{"pose_action": "dancing", "clothing": [], "accessories": []}],
            confidence=0.9, method=Method.MODEL.value,
            annotator_id="model-a", run_id="r",
        )
        rf = Reconciler(catalogue, registry).resolve_field("figure_details", [c])
        assert rf.status is Status.ACCEPTED
