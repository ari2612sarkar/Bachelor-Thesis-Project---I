"""End-to-end: claims on disk, resolution, regeneration, statistics.

The centrepiece is `TestThreeAnnotatorScenario`, the acceptance case SP1 was
required to demonstrate: two annotators disagree, an expert sides with one of
them, and every raw claim survives with the resolution fully explained.
"""
from __future__ import annotations

import json

import pytest

from engine.catalogue.gates import build_capabilities
from engine.models.enums import Method, ResolutionMethod, Status
from engine.models.image import ImageRecord
from engine.provenance.reliability import apply_calibration, calibrate_annotator
from engine.reconciliation.reconciler import Reconciler
from engine.statistics.stats import build_statistics
from engine.storage.claim_store import ClaimStore, group_by_image
from engine.storage.views import build_view


@pytest.fixture
def scenario(claim_factory):
    """A: bold-outline. B: thin-uniform. Expert: bold-outline, with evidence."""
    return {
        "a": claim_factory("line_quality", "bold-outline",
                           annotator="model-a", confidence=0.91),
        "b": claim_factory("line_quality", "thin-uniform",
                           annotator="model-b", confidence=0.88),
        "expert": claim_factory(
            "line_quality", "bold-outline", annotator="expert-a",
            method=Method.HUMAN, confidence=0.95,
            evidence="single sweeping brush contour, pressure varying along the "
                     "stroke; no rice-paste uniformity",
        ),
    }


class TestThreeAnnotatorScenario:
    """The required acceptance demonstration."""

    def test_all_three_claims_persist_unchanged(self, tmp_path, scenario):
        store = ClaimStore(tmp_path / "claims.jsonl")
        store.extend(scenario.values())
        stored = {c.claim_id: c for c in ClaimStore(tmp_path / "claims.jsonl").load()}
        assert len(stored) == 3
        for c in scenario.values():
            assert stored[c.claim_id].value == c.value
            assert stored[c.claim_id].annotator_id == c.annotator_id

    def test_the_dissenting_claim_is_preserved(self, reconciler, scenario):
        rf = reconciler.resolve_field("line_quality", list(scenario.values()))
        assert scenario["b"].claim_id in rf.dissenting

    def test_the_agreeing_claims_are_recorded_as_support(self, reconciler, scenario):
        rf = reconciler.resolve_field("line_quality", list(scenario.values()))
        assert set(rf.supporting) == {
            scenario["a"].claim_id, scenario["expert"].claim_id
        }

    def test_expert_evidence_survives_verbatim(self, tmp_path, scenario):
        store = ClaimStore(tmp_path / "claims.jsonl")
        store.extend(scenario.values())
        reloaded = {c.claim_id: c for c in store.load()}
        assert reloaded[scenario["expert"].claim_id].evidence == \
            scenario["expert"].evidence

    def test_a_resolved_field_is_produced(self, reconciler, scenario):
        rf = reconciler.resolve_field("line_quality", list(scenario.values()))
        assert rf is not None
        assert rf.value == "bold-outline"

    def test_the_status_is_justified(self, reconciler, scenario):
        """The expert's reading is corroborated by model-a, so this resolves as
        EXPERT_RESOLUTION at ACCEPTED -- model-b's dissent is real but too
        light a minority (weight share well under the noise floor) to hold up
        acceptance. The reason names both the expert and the dissenter, so a
        reader never has to cross-reference `dissenting` to learn a materially
        different value was asserted."""
        rf = reconciler.resolve_field("line_quality", list(scenario.values()))
        assert rf.status is Status.ACCEPTED
        assert rf.resolution_method is ResolutionMethod.EXPERT_RESOLUTION
        assert "expert-a" in rf.resolution_reason
        assert "model-b" in rf.resolution_reason

    def test_every_claim_considered_is_named(self, reconciler, scenario):
        rf = reconciler.resolve_field("line_quality", list(scenario.values()))
        assert set(rf.source_claim_ids) == {c.claim_id for c in scenario.values()}

    def test_weights_are_recorded_for_the_audit(self, reconciler, scenario):
        rf = reconciler.resolve_field("line_quality", list(scenario.values()))
        assert set(rf.weights_used) == {c.claim_id for c in scenario.values()}
        assert rf.weights_used[scenario["expert"].claim_id] > \
            rf.weights_used[scenario["b"].claim_id]

    def test_resolver_version_is_recorded(self, reconciler, scenario):
        rf = reconciler.resolve_field("line_quality", list(scenario.values()))
        assert rf.resolver_version == reconciler.version
        assert rf.resolved_at is not None

    def test_removing_the_corroborator_escalates_to_the_expert_queue(
        self, reconciler, scenario
    ):
        """The same expert, now standing alone against model-b."""
        rf = reconciler.resolve_field(
            "line_quality", [scenario["b"], scenario["expert"]]
        )
        assert rf.status is Status.EXPERT_REVIEW_REQUIRED
        assert rf.resolution_method is ResolutionMethod.EXPERT_CONFLICT

    def test_raw_claims_are_identical_after_both_resolutions(
        self, reconciler, scenario
    ):
        before = {k: c.model_dump(mode="json") for k, c in scenario.items()}
        reconciler.resolve_field("line_quality", list(scenario.values()))
        reconciler.resolve_field("line_quality", [scenario["b"], scenario["expert"]])
        after = {k: c.model_dump(mode="json") for k, c in scenario.items()}
        assert before == after


class TestDerivedViewRegeneration:
    def test_resolution_is_rebuilt_from_claims_alone(
        self, tmp_path, catalogue, registry, scenario
    ):
        store = ClaimStore(tmp_path / "claims.jsonl")
        store.extend(scenario.values())

        first = Reconciler(catalogue, registry).resolve_image("img-1", store.load())
        # Throw the derived state away entirely and rebuild it.
        second = Reconciler(catalogue, registry).resolve_image(
            "img-1", ClaimStore(tmp_path / "claims.jsonl").load()
        )
        a, b = first.fields["line_quality"], second.fields["line_quality"]
        assert (a.value, a.status, a.supporting, a.dissenting) == \
               (b.value, b.status, b.supporting, b.dissenting)

    def test_the_view_separates_its_four_sections(
        self, catalogue, registry, scenario
    ):
        rec = Reconciler(catalogue, registry).resolve_image(
            "img-1", list(scenario.values())
        )
        view = build_view(
            ImageRecord(image_id="img-1", local_path="dataset/x/a.jpg"),
            list(scenario.values()), rec, {},
        )
        assert set(view) >= {"_derived", "identity", "claims", "resolved",
                             "capability_gates", "counts"}
        assert len(view["claims"]) == 3
        assert view["counts"]["fields_with_dissent"] == 1

    def test_the_view_declares_itself_derived(self, catalogue, registry, scenario):
        rec = Reconciler(catalogue, registry).resolve_image(
            "img-1", list(scenario.values())
        )
        view = build_view(ImageRecord(image_id="img-1"), list(scenario.values()), rec, {})
        assert "claims.jsonl" in view["_derived"]["note"]

    def test_the_view_is_json_serialisable(self, catalogue, registry, scenario):
        rec = Reconciler(catalogue, registry).resolve_image(
            "img-1", list(scenario.values())
        )
        view = build_view(ImageRecord(image_id="img-1"), list(scenario.values()), rec, {})
        assert json.loads(json.dumps(view))


class TestCalibration:
    def test_calibration_measures_agreement(self, catalogue, claim_factory):
        claims = []
        for i in range(5):
            agree = i < 4
            claims.append(claim_factory(
                "line_quality", "bold-outline", annotator="model-a",
                image_id=f"i{i}",
            ))
            claims.append(claim_factory(
                "line_quality", "bold-outline" if agree else "thin-uniform",
                annotator="expert-a", method=Method.HUMAN, image_id=f"i{i}",
            ))
        result = calibrate_annotator(
            claims, annotator_id="model-a", reference_id="expert-a",
            catalogue=catalogue, min_compared=3,
        )
        assert result.per_field["line_quality"] == pytest.approx(0.8)

    def test_calibration_does_not_touch_claims(self, catalogue, claim_factory):
        claims = [
            claim_factory("line_quality", "bold-outline", annotator="model-a",
                          image_id=f"i{i}") for i in range(4)
        ] + [
            claim_factory("line_quality", "bold-outline", annotator="expert-a",
                          method=Method.HUMAN, image_id=f"i{i}") for i in range(4)
        ]
        before = [c.model_dump(mode="json") for c in claims]
        calibrate_annotator(claims, annotator_id="model-a", reference_id="expert-a",
                            catalogue=catalogue, min_compared=3)
        assert [c.model_dump(mode="json") for c in claims] == before

    def test_thin_evidence_is_left_unmeasured(self, catalogue, claim_factory):
        """Two comparisons is not a measurement."""
        claims = [
            claim_factory("line_quality", "bold-outline", annotator="model-a",
                          image_id="i0"),
            claim_factory("line_quality", "bold-outline", annotator="expert-a",
                          method=Method.HUMAN, image_id="i0"),
        ]
        result = calibrate_annotator(
            claims, annotator_id="model-a", reference_id="expert-a",
            catalogue=catalogue, min_compared=3,
        )
        assert result.per_field == {}

    def test_calibration_changes_weight_not_claims(self, catalogue, registry,
                                                   claim_factory):
        profile = registry.get("model-a")
        before_weight = profile.weight(field="line_quality")
        poor = apply_calibration(profile, calibrate_annotator(
            [
                *[claim_factory("line_quality", "bold-outline", annotator="model-a",
                                image_id=f"i{i}") for i in range(4)],
                *[claim_factory("line_quality", "thin-uniform", annotator="expert-a",
                                method=Method.HUMAN, image_id=f"i{i}")
                  for i in range(4)],
            ],
            annotator_id="model-a", reference_id="expert-a",
            catalogue=catalogue, min_compared=3,
        ))
        assert poor.per_field["line_quality"] == 0.0
        assert poor.weight(field="line_quality") < before_weight


class TestStatisticsThreeWaySplit:
    def _stats(self, catalogue, registry, claims, images, caps):
        reconciler = Reconciler(catalogue, registry, capabilities=caps)
        resolved = reconciler.resolve_all(group_by_image(claims))
        return build_statistics(
            images=images, claims=claims, resolved=resolved,
            catalogue=catalogue, registry=registry,
            gates=reconciler.gate_results(),
            resolver_version=reconciler.version,
        )

    def test_the_three_states_are_distinguished(
        self, catalogue, registry, claim_factory
    ):
        images = [ImageRecord(image_id="img-1", local_path="p", artist_id="solo")]
        claims = [
            # resolved
            claim_factory("line_quality", "bold-outline", confidence=0.95),
            # available but unresolved
            claim_factory("symmetry", "radial", annotator="model-a", confidence=0.3),
            # capability-gated
            claim_factory("artist_similarity_scores",
                          [{"artist_id": "solo", "score": 0.9}], confidence=0.95),
        ]
        caps = build_capabilities(artist_ids=["solo"], total_images=1)
        stats = self._stats(catalogue, registry, claims, images, caps)
        by_field = stats["field_availability"]["by_field"]

        assert by_field["line_quality"]["state"] == "resolved"
        assert by_field["symmetry"]["state"] == "available_but_unresolved"
        assert by_field["artist_similarity_scores"]["state"] == \
            "unsupported_capability_gate"
        # A field nobody has claimed is a fourth, separate fact.
        assert by_field["brush_characteristics"]["state"] == "not_available"

    def test_unsupported_objectives_carry_a_reason_code(
        self, catalogue, registry, claim_factory
    ):
        images = [ImageRecord(image_id="img-1", local_path="p", artist_id="solo")]
        claims = [claim_factory("line_quality", "bold-outline", confidence=0.95)]
        caps = build_capabilities(artist_ids=["solo"], total_images=1)
        stats = self._stats(catalogue, registry, claims, images, caps)
        unsup = stats["capability_gates"]["unsupported_objectives"]
        assert "artist_similarity_scores" in unsup
        assert unsup["artist_similarity_scores"]["reason_code"]

    def test_agreement_is_reported_between_annotators(
        self, catalogue, registry, claim_factory
    ):
        images = [ImageRecord(image_id="img-1", local_path="p")]
        claims = [
            claim_factory("line_quality", "bold-outline", annotator="model-a"),
            claim_factory("line_quality", "thin-uniform", annotator="model-b"),
        ]
        stats = self._stats(catalogue, registry, claims, images,
                            build_capabilities(artist_ids=[]))
        pairs = stats["agreement"]["pairs"]
        assert any(v["disagreement"] == 1.0 for v in pairs.values())

    def test_conflicts_are_counted(self, catalogue, registry, claim_factory):
        images = [ImageRecord(image_id="img-1", local_path="p")]
        claims = [
            claim_factory("line_quality", "bold-outline", annotator="model-a"),
            claim_factory("line_quality", "thin-uniform", annotator="model-b"),
        ]
        stats = self._stats(catalogue, registry, claims, images,
                            build_capabilities(artist_ids=[]))
        assert stats["resolution"]["conflicts"] >= 1
