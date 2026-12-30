"""Claim identity, immutability and the append-only guarantee."""
from __future__ import annotations

import pytest

from engine.models.claim import Claim, canonical_value, make_claim_id
from engine.models.enums import Method
from engine.storage.claim_store import AppendOnlyViolation, ClaimStore


class TestClaimIdentity:
    def test_identical_claim_is_idempotent(self, claim_factory):
        a = claim_factory("line_quality", "thin-uniform")
        b = claim_factory("line_quality", "thin-uniform")
        assert a.claim_id == b.claim_id

    def test_different_annotators_coexist(self, claim_factory):
        a = claim_factory("line_quality", "thin-uniform", annotator="expert-a")
        b = claim_factory("line_quality", "thin-uniform", annotator="model-a")
        assert a.claim_id != b.claim_id

    def test_different_values_coexist(self, claim_factory):
        a = claim_factory("line_quality", "thin-uniform")
        b = claim_factory("line_quality", "bold-outline")
        assert a.claim_id != b.claim_id

    def test_changing_your_mind_in_a_later_run_is_a_new_claim(self, claim_factory):
        a = claim_factory("line_quality", "thin-uniform", run_id="run-1")
        b = claim_factory("line_quality", "bold-outline", run_id="run-2")
        assert a.claim_id != b.claim_id

    def test_id_ignores_timestamp(self, claim_factory):
        """Otherwise the same assertion twice would be two claims."""
        import time
        a = claim_factory("symmetry", "radial")
        time.sleep(0.01)
        b = claim_factory("symmetry", "radial")
        assert a.timestamp != b.timestamp
        assert a.claim_id == b.claim_id

    def test_id_ignores_confidence(self, claim_factory):
        """Certainty is not part of what was asserted.

        Two claims naming the same value at different confidence are the same
        assertion held more or less firmly, and the reconciler treats them so.
        """
        a = claim_factory("symmetry", "radial", confidence=0.9)
        b = claim_factory("symmetry", "radial", confidence=0.4)
        assert a.claim_id == b.claim_id

    def test_schema_version_participates(self):
        args = dict(image_id="i", field="f", value="v",
                    annotator_id="a", run_id="r")
        assert make_claim_id(**args, schema_version="sp1.0") != \
               make_claim_id(**args, schema_version="sp2.0")


class TestCanonicalValue:
    def test_dict_key_order_is_irrelevant(self):
        assert canonical_value({"a": 1, "b": 2}) == canonical_value({"b": 2, "a": 1})

    def test_float_noise_is_normalised(self):
        assert canonical_value(0.8500000000001) == canonical_value(0.85)

    def test_nested_structures_normalise(self):
        a = [{"identity": "horse", "identity_confidence": 0.90000000001}]
        b = [{"identity_confidence": 0.9, "identity": "horse"}]
        assert canonical_value(a) == canonical_value(b)

    def test_list_order_is_significant(self):
        """Order can carry meaning -- dominant colours are ranked by coverage."""
        assert canonical_value([1, 2]) != canonical_value([2, 1])


class TestImmutability:
    def test_claim_is_frozen(self, claim_factory):
        c = claim_factory("symmetry", "radial")
        with pytest.raises(Exception):
            c.value = "bilateral"

    def test_store_refuses_a_tampered_claim(self, tmp_path, claim_factory):
        c = claim_factory("symmetry", "radial")
        tampered = Claim.model_construct(
            **{**c.model_dump(), "value": "bilateral"}
        )
        store = ClaimStore(tmp_path / "claims.jsonl")
        with pytest.raises(AppendOnlyViolation):
            store.append(tampered)


class TestAppendOnlyStore:
    def test_duplicate_append_is_a_noop(self, tmp_path, claim_factory):
        store = ClaimStore(tmp_path / "claims.jsonl")
        c = claim_factory("symmetry", "radial")
        assert store.append(c) is True
        assert store.append(c) is False
        assert len(store.load()) == 1

    def test_disagreement_is_stored_side_by_side(self, tmp_path, claim_factory):
        store = ClaimStore(tmp_path / "claims.jsonl")
        store.append(claim_factory("line_quality", "thin-uniform", annotator="expert-a"))
        store.append(claim_factory("line_quality", "bold-outline", annotator="model-a"))
        values = {c.value for c in store.load()}
        assert values == {"thin-uniform", "bold-outline"}

    def test_store_has_no_mutating_api(self):
        """The guarantee is structural: there is nothing to call."""
        for forbidden in ("update", "delete", "remove", "replace", "set"):
            assert not hasattr(ClaimStore, forbidden)

    def test_reingest_appends_nothing_new(self, tmp_path, claim_factory):
        store = ClaimStore(tmp_path / "claims.jsonl")
        batch = [
            claim_factory("symmetry", "radial"),
            claim_factory("line_quality", "thin-uniform"),
        ]
        assert store.extend(batch) == (2, 0)
        assert ClaimStore(tmp_path / "claims.jsonl").extend(batch) == (0, 2)


class TestMissingData:
    def test_missing_confidence_is_preserved_as_none(self, claim_factory):
        c = claim_factory("symmetry", "radial", confidence=None)
        assert c.confidence is None

    def test_null_value_is_a_legitimate_claim(self, claim_factory):
        """'I looked and could not tell' is data, not an empty record."""
        c = claim_factory("symmetry", None, confidence=0.3)
        assert c.value is None
        assert c.claim_id

    def test_method_is_recorded_verbatim(self, claim_factory):
        c = claim_factory("saturation", 0.5, method=Method.DERIVED)
        assert c.method == "DERIVED"
