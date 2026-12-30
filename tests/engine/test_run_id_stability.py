"""Deterministic ingestion must not create extra evidential weight.

Regression coverage for a real bug found in this project's own data: `ingest`
was run three times, and because the default run_id was wall-clock-derived,
every claim from every source got re-asserted under a fresh run_id each time
-- 5,366 claims became 16,098, all differing only in run_id. The reconciler
sums weight per canonical value across every claim on a field, so this
silently tripled the evidential weight behind every metadata and model claim
in the dataset, and diluted the minority share needed to trigger a conflict.

The fix: claim identity for a deterministic replay (a CSV row, a Phase 2
JSONL record) is derived from the content itself via `content_run_id`, not
from when the ingestion command happened to run.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from engine.ingestion.flat_annotations import ingest_flat_jsonl
from engine.ingestion.metadata_source import ingest_metadata_csv
from engine.models.claim import content_run_id


MUSEUM_ROW = {
    "image_id": "x_0001", "filename": "x_0001.jpg", "local_path": "dataset/x/x_0001.jpg",
    "style": "warli", "artist": "Chokha", "artist_known": True,
    "year": 1810, "century": "19th century", "source": "cleveland",
    "source_type": "Official Museum API", "authenticity": "High",
    "region": "Maharashtra",
}


class TestContentRunId:
    def test_identical_content_produces_identical_run_id(self):
        a = content_run_id("file.csv", "img-1", "line_quality", "thin-uniform")
        b = content_run_id("file.csv", "img-1", "line_quality", "thin-uniform")
        assert a == b

    def test_different_value_produces_different_run_id(self):
        a = content_run_id("file.csv", "img-1", "line_quality", "thin-uniform")
        b = content_run_id("file.csv", "img-1", "line_quality", "bold-outline")
        assert a != b

    def test_different_source_label_produces_different_run_id(self):
        """The same fact from two different files must not collide by accident."""
        a = content_run_id("folk.jsonl", "img-1", "line_quality", "thin-uniform")
        b = content_run_id("gold.jsonl", "img-1", "line_quality", "thin-uniform")
        assert a != b

    def test_is_independent_of_call_order_and_time(self):
        """No wall-clock, counter, or process state leaks in."""
        import time
        a = content_run_id("file.csv", "img-1", "field", "value")
        time.sleep(0.01)
        b = content_run_id("file.csv", "img-1", "field", "value")
        assert a == b


class TestMetadataIngestionIsIdempotent:
    def _csv(self, tmp_path):
        path = tmp_path / "metadata.csv"
        pd.DataFrame([MUSEUM_ROW]).to_csv(path, index=False)
        return path

    def test_two_calls_with_different_run_id_produce_identical_claim_ids(
        self, tmp_path, catalogue
    ):
        path = self._csv(tmp_path)
        _, first, _ = ingest_metadata_csv(
            path, catalogue, run_id="session-A", project_root=tmp_path
        )
        _, second, _ = ingest_metadata_csv(
            path, catalogue, run_id="session-B-totally-different", project_root=tmp_path
        )
        assert {c.claim_id for c in first} == {c.claim_id for c in second}
        assert len(first) == len(second) > 0

    def test_reingesting_through_the_store_writes_nothing_new(
        self, tmp_path, catalogue
    ):
        from engine.storage.claim_store import ClaimStore

        path = self._csv(tmp_path)
        store = ClaimStore(tmp_path / "claims.jsonl")

        _, first, _ = ingest_metadata_csv(
            path, catalogue, run_id="run-1", project_root=tmp_path
        )
        written1, dup1 = store.extend(first)

        _, second, _ = ingest_metadata_csv(
            path, catalogue, run_id="run-2-different-label", project_root=tmp_path
        )
        written2, dup2 = ClaimStore(tmp_path / "claims.jsonl").extend(second)

        assert written1 > 0
        assert written2 == 0
        assert dup2 == written1
        assert len(ClaimStore(tmp_path / "claims.jsonl").load()) == written1

    def test_three_repeats_do_not_triple_the_weight(self, tmp_path, catalogue, registry):
        """The exact failure mode found in production: re-ingesting 3x must not
        give a value 3x the reconciliation weight of a single assertion."""
        from engine.reconciliation.reconciler import Reconciler
        from engine.storage.claim_store import ClaimStore, group_by_image

        path = self._csv(tmp_path)
        store = ClaimStore(tmp_path / "claims.jsonl")
        for label in ("run-1", "run-2", "run-3"):
            _, claims, _ = ingest_metadata_csv(
                path, catalogue, run_id=label, project_root=tmp_path
            )
            store.extend(claims)

        all_claims = store.load()
        by_field = [c for c in all_claims if c.field == "tradition_id"]
        assert len(by_field) == 1, "three ingests must yield exactly one claim, not three"

        rf = Reconciler(catalogue, registry).resolve_field("tradition_id", by_field)
        assert len(rf.source_claim_ids) == 1
        assert list(rf.weights_used.values())[0] == pytest.approx(
            rf.weights_used[by_field[0].claim_id]
        )


class TestFlatIngestionIsIdempotent:
    def _flat(self, tmp_path, record):
        path = tmp_path / "flat.jsonl"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        return path

    def test_two_calls_with_different_run_id_produce_identical_claim_ids(
        self, tmp_path, catalogue
    ):
        path = self._flat(tmp_path, {
            "image_id": "i1",
            "line_style": {"value": "thin-uniform", "source": "model", "confidence": 0.85},
        })
        first, _ = ingest_flat_jsonl(path, catalogue, run_id="session-A", source_label="f")
        second, _ = ingest_flat_jsonl(path, catalogue, run_id="session-B", source_label="f")
        assert {c.claim_id for c in first} == {c.claim_id for c in second}
        assert len(first) == 1

    def test_a_changed_prompt_version_is_a_new_claim(self, tmp_path, catalogue):
        """The one case where a re-ingest SHOULD add a new claim: the record
        itself changed because a genuinely new annotation pass produced it."""
        p1 = self._flat(tmp_path, {
            "image_id": "i1", "prompt_version": {"value": "v1"},
            "line_style": {"value": "thin-uniform", "source": "model", "confidence": 0.85},
        })
        first, _ = ingest_flat_jsonl(p1, catalogue, run_id="r", source_label="f")

        p2 = tmp_path / "flat2.jsonl"
        p2.write_text(json.dumps({
            "image_id": "i1", "prompt_version": {"value": "v2"},
            "line_style": {"value": "thin-uniform", "source": "model", "confidence": 0.85},
        }) + "\n", encoding="utf-8")
        second, _ = ingest_flat_jsonl(p2, catalogue, run_id="r", source_label="f")

        # Different source_label (a different file) already guarantees this in
        # practice, but the point being tested is that prompt_version
        # participates in identity: a real re-annotation is not silently
        # collapsed into the original claim.
        assert {c.claim_id for c in first} != {c.claim_id for c in second}
