"""Reconciliation: conflict classification, dissent preservation, regeneration."""
from __future__ import annotations

import copy

from engine.catalogue.gates import build_capabilities
from engine.models.enums import Method, ResolutionMethod, Status
from engine.reconciliation.reconciler import Reconciler, load_config


class TestExpertConflictDistinction:
    """Modification 3: an expert disagreeing is not automatically a conflict."""

    def test_same_value_different_confidence_is_not_a_conflict(
        self, reconciler, claim_factory
    ):
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", "thin-uniform",
                          annotator="model-a", confidence=0.91),
            claim_factory("line_quality", "thin-uniform", annotator="expert-a",
                          method=Method.HUMAN, confidence=0.60, evidence="rice line"),
        ])
        assert rf.resolution_method is ResolutionMethod.EXPERT_RESOLUTION
        assert rf.status is Status.ACCEPTED
        assert rf.value == "thin-uniform"

    def test_different_value_is_a_conflict(self, reconciler, claim_factory):
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", "bold-outline",
                          annotator="model-a", confidence=0.91),
            claim_factory("line_quality", "thin-uniform", annotator="expert-a",
                          method=Method.HUMAN, confidence=0.95, evidence="rice line"),
        ])
        assert rf.resolution_method is ResolutionMethod.EXPERT_CONFLICT
        assert rf.status is Status.EXPERT_REVIEW_REQUIRED

    def test_conflict_fires_even_when_the_expert_outweighs_everything(
        self, reconciler, claim_factory
    ):
        """The expert is normally the heaviest claim, so a test phrased as
        'does the expert dissent from the winner' would find nothing here."""
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", "bold-outline",
                          annotator="model-a", confidence=0.40),
            claim_factory("line_quality", "thin-uniform", annotator="expert-a",
                          method=Method.HUMAN, confidence=0.99, evidence="rice line"),
        ])
        assert rf.resolution_method is ResolutionMethod.EXPERT_CONFLICT

    def test_a_novice_disagreeing_is_not_an_expert_conflict(
        self, reconciler, claim_factory
    ):
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", "bold-outline",
                          annotator="model-a", confidence=0.91),
            claim_factory("line_quality", "thin-uniform", annotator="novice",
                          method=Method.HUMAN, confidence=0.5),
        ])
        assert rf.resolution_method is not ResolutionMethod.EXPERT_CONFLICT

    def test_numeric_gap_inside_tolerance_is_agreement(self, reconciler, claim_factory):
        rf = reconciler.resolve_field("visual_grammar_alignment", [
            claim_factory("visual_grammar_alignment", 0.70, annotator="model-a"),
            claim_factory("visual_grammar_alignment", 0.78, annotator="expert-a",
                          method=Method.HUMAN, evidence="close reading"),
        ])
        assert rf.resolution_method is not ResolutionMethod.EXPERT_CONFLICT

    def test_numeric_gap_beyond_tolerance_is_a_conflict(self, reconciler, claim_factory):
        rf = reconciler.resolve_field("visual_grammar_alignment", [
            claim_factory("visual_grammar_alignment", 0.20, annotator="model-a"),
            claim_factory("visual_grammar_alignment", 0.95, annotator="expert-a",
                          method=Method.HUMAN, evidence="close reading"),
        ])
        assert rf.resolution_method is ResolutionMethod.EXPERT_CONFLICT

    def test_two_experts_disagreeing_is_an_expert_conflict(
        self, reconciler, claim_factory
    ):
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", "thin-uniform", annotator="expert-a",
                          method=Method.HUMAN, confidence=0.9, evidence="a"),
            claim_factory("line_quality", "bold-outline", annotator="expert-b",
                          method=Method.HUMAN, confidence=0.9, evidence="b"),
        ])
        assert rf.status is Status.EXPERT_REVIEW_REQUIRED


class TestModelConflict:
    def test_two_models_disagreeing_needs_adjudication(self, reconciler, claim_factory):
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", "bold-outline", annotator="model-a"),
            claim_factory("line_quality", "thin-uniform", annotator="model-b"),
        ])
        assert rf.resolution_method is ResolutionMethod.MODEL_CONFLICT
        assert rf.status is Status.ADJUDICATION_REQUIRED

    def test_two_models_agreeing_does_not(self, reconciler, claim_factory):
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", "bold-outline", annotator="model-a"),
            claim_factory("line_quality", "bold-outline", annotator="model-b"),
        ])
        assert rf.status is Status.ACCEPTED

    def test_a_human_siding_with_one_model_is_not_a_model_conflict(
        self, reconciler, claim_factory
    ):
        """Two machines disagree, but a human -- not necessarily a verified
        expert -- has already weighed in on one side. That is no longer an
        unadjudicated machine dispute: a person looked at it. Routing this to
        ADJUDICATION_REQUIRED would be misleading, since its own resolution
        text claims 'no human claim is present to break the tie', which would
        be false here."""
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", "bold-outline", annotator="model-a"),
            claim_factory("line_quality", "thin-uniform", annotator="model-b"),
            claim_factory("line_quality", "bold-outline", annotator="novice",
                          method=Method.HUMAN, confidence=0.7),
        ])
        assert rf.resolution_method is not ResolutionMethod.MODEL_CONFLICT
        assert rf.status is not Status.ADJUDICATION_REQUIRED


class TestConfidenceRouting:
    def test_high_confidence_accepts(self, reconciler, claim_factory):
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", "bold-outline", confidence=0.95),
        ])
        assert rf.status is Status.ACCEPTED

    def test_low_confidence_needs_a_human(self, reconciler, claim_factory):
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", "bold-outline", confidence=0.30),
        ])
        assert rf.status is Status.HUMAN_REQUIRED

    def test_mid_confidence_goes_to_review(self, reconciler, claim_factory):
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", "bold-outline", confidence=0.70),
            claim_factory("line_quality", "bold-outline", annotator="model-b",
                          confidence=0.70),
        ])
        assert rf.status is Status.REVIEW

    def test_a_measurement_resolves_without_confidence(self, reconciler, claim_factory):
        rf = reconciler.resolve_field("saturation", [
            claim_factory("saturation", 0.42, annotator="measure",
                          method=Method.DERIVED, confidence=None),
        ])
        assert rf.status is Status.ACCEPTED
        assert rf.resolution_method is ResolutionMethod.SINGLE_HIGH_CONFIDENCE

    def test_all_null_claims_resolve_to_unknown(self, reconciler, claim_factory):
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", None, confidence=None),
        ])
        assert rf.status is Status.UNKNOWN_INSUFFICIENT_EVIDENCE
        assert rf.resolution_method is ResolutionMethod.INSUFFICIENT_EVIDENCE

    def test_no_claims_emits_no_field(self, reconciler):
        """'Nobody looked' differs from 'somebody looked and could not tell'."""
        assert reconciler.resolve_field("line_quality", []) is None


class TestDissentPreservation:
    def test_dissent_is_recorded(self, reconciler, claim_factory):
        loser = claim_factory("line_quality", "bold-outline", annotator="model-a")
        winner = claim_factory("line_quality", "thin-uniform", annotator="expert-a",
                               method=Method.HUMAN, evidence="rice line")
        rf = reconciler.resolve_field("line_quality", [loser, winner])
        assert loser.claim_id in rf.dissenting
        assert winner.claim_id in rf.supporting

    def test_every_claim_considered_is_listed(self, reconciler, claim_factory):
        cs = [
            claim_factory("line_quality", "bold-outline", annotator="model-a"),
            claim_factory("line_quality", "thin-uniform", annotator="model-b"),
            claim_factory("line_quality", "bold-outline", annotator="novice",
                          method=Method.HUMAN),
        ]
        rf = reconciler.resolve_field("line_quality", cs)
        assert set(rf.source_claim_ids) == {c.claim_id for c in cs}

    def test_weights_are_recorded_for_every_claim(self, reconciler, claim_factory):
        cs = [
            claim_factory("line_quality", "bold-outline", annotator="model-a"),
            claim_factory("line_quality", "thin-uniform", annotator="expert-a",
                          method=Method.HUMAN, evidence="x"),
        ]
        rf = reconciler.resolve_field("line_quality", cs)
        assert set(rf.weights_used) == {c.claim_id for c in cs}
        assert all(w > 0 for w in rf.weights_used.values())

    def test_a_resolution_always_explains_itself(self, reconciler, claim_factory):
        rf = reconciler.resolve_field("line_quality", [
            claim_factory("line_quality", "bold-outline"),
        ])
        assert rf.resolution_reason
        assert rf.resolver_version
        assert rf.resolved_at


class TestRawClaimsNeverChange:
    """The load-bearing guarantee: resolution is derived, claims are permanent."""

    def test_resolving_does_not_mutate_claims(self, reconciler, claim_factory):
        cs = [
            claim_factory("line_quality", "bold-outline", annotator="model-a"),
            claim_factory("line_quality", "thin-uniform", annotator="expert-a",
                          method=Method.HUMAN, evidence="rice line"),
        ]
        before = [c.model_dump(mode="json") for c in cs]
        reconciler.resolve_field("line_quality", cs)
        assert [c.model_dump(mode="json") for c in cs] == before

    def test_changing_the_resolver_changes_no_claim(
        self, catalogue, registry, claim_factory
    ):
        cs = [
            claim_factory("line_quality", "bold-outline", annotator="model-a",
                          confidence=0.70),
            claim_factory("line_quality", "bold-outline", annotator="model-b",
                          confidence=0.70),
        ]
        before = [c.model_dump(mode="json") for c in cs]

        lenient = copy.deepcopy(load_config())
        lenient["resolver_version"] = "r-test-lenient"
        lenient["confidence"]["accept_at"] = 0.60

        strict = copy.deepcopy(load_config())
        strict["resolver_version"] = "r-test-strict"
        strict["confidence"]["accept_at"] = 0.99

        a = Reconciler(catalogue, registry, config=lenient).resolve_field("line_quality", cs)
        b = Reconciler(catalogue, registry, config=strict).resolve_field("line_quality", cs)

        assert a.status is Status.ACCEPTED
        assert b.status is not Status.ACCEPTED
        assert a.resolver_version != b.resolver_version
        assert [c.model_dump(mode="json") for c in cs] == before

    def test_resolution_is_reproducible(self, catalogue, registry, claim_factory):
        cs = [claim_factory("line_quality", "bold-outline", confidence=0.9)]
        a = Reconciler(catalogue, registry).resolve_field("line_quality", cs)
        b = Reconciler(catalogue, registry).resolve_field("line_quality", cs)
        for f in ("value", "status", "supporting", "dissenting",
                  "weights_used", "resolution_method", "resolver_version"):
            assert getattr(a, f) == getattr(b, f), f


class TestCapabilityGateInResolution:
    def _gated(self, catalogue, registry):
        caps = build_capabilities(artist_ids=["solo"], total_images=1)
        return Reconciler(catalogue, registry, capabilities=caps)

    def test_gated_field_resolves_to_unknown(self, catalogue, registry, claim_factory):
        rf = self._gated(catalogue, registry).resolve_field(
            "artist_similarity_scores",
            [claim_factory("artist_similarity_scores",
                           [{"artist_id": "chokha", "score": 0.9}], confidence=0.95)],
        )
        assert rf.status is Status.UNKNOWN_INSUFFICIENT_EVIDENCE
        assert rf.value is None

    def test_gated_field_reports_a_reason_code(self, catalogue, registry, claim_factory):
        rf = self._gated(catalogue, registry).resolve_field(
            "artist_similarity_scores",
            [claim_factory("artist_similarity_scores", [], confidence=0.95)],
        )
        assert rf.reason_code == "CAPABILITY_GATE_ARTIST_REGISTRY_TOO_SMALL"

    def test_gated_field_still_retains_its_claims(self, catalogue, registry, claim_factory):
        c = claim_factory("artist_similarity_scores",
                          [{"artist_id": "chokha", "score": 0.9}])
        rf = self._gated(catalogue, registry).resolve_field(
            "artist_similarity_scores", [c]
        )
        assert c.claim_id in rf.source_claim_ids


class TestOrthogonalAxes:
    def test_tradition_and_category_resolve_independently(
        self, catalogue, registry, claim_factory
    ):
        caps = build_capabilities(
            artist_ids=["a"] * 5 + ["b"] * 5 + ["c"] * 5,
            category_values=["CORE_TRADITIONAL"] * 5
            + ["CONTEMPORARY_TRADITIONAL"] * 5
            + ["CONTEMPORARY_INNOVATION"] * 5
            + ["TRADITION_INSPIRED_NON_MEMBER"] * 5,
            total_images=20,
        )
        rec = Reconciler(catalogue, registry, capabilities=caps).resolve_image("i", [
            claim_factory("tradition_id", "warli", method=Method.METADATA,
                          annotator="cat"),
            claim_factory("membership_category", "TRADITION_INSPIRED_NON_MEMBER",
                          method=Method.HUMAN, annotator="expert-a",
                          evidence="acrylic on canvas, gallery provenance"),
        ])
        assert rec.value("tradition_id") == "warli"
        assert rec.value("membership_category") == "TRADITION_INSPIRED_NON_MEMBER"

    def test_unknown_tradition_with_a_known_category_is_representable(
        self, catalogue, registry, claim_factory
    ):
        caps = build_capabilities(
            artist_ids=[], category_values=["CONTEMPORARY_INNOVATION"] * 5,
            total_images=5,
        )
        rec = Reconciler(catalogue, registry, capabilities=caps).resolve_image("i", [
            claim_factory("tradition_id", "unknown", method=Method.METADATA,
                          annotator="cat"),
        ])
        assert rec.value("tradition_id") == "unknown"
