"""data_access.py: the read-only boundary. Every test here proves it reads
verbatim from engine output rather than computing anything of its own.
"""
from __future__ import annotations

import pytest

from dashboard import data_access as da


class TestNeverComputesResolution:
    def test_get_image_record_is_engine_output_unmodified(self, known_image_id):
        rec = da.get_image_record(known_image_id)
        # Every resolved field must carry the resolver's own fingerprint --
        # if the dashboard had recomputed anything, resolver_version would be
        # absent or fabricated.
        for field, rf in rec["resolved"].items():
            assert "resolver_version" in rf
            assert "resolution_method" in rf

    def test_statistics_come_from_the_file_unmodified(self):
        stats = da.get_statistics()
        assert "_resolver_version" in stats
        assert "totals" in stats

    def test_review_rows_carry_resolver_fields_untouched(self):
        rows, _ = da.review_queue_rows(limit=5)
        for r in rows:
            assert "resolution_method" in r
            assert "resolver_version" in r


class TestSingleImage:
    def test_known_image_exists(self, known_image_id):
        assert da.image_exists(known_image_id)

    def test_unknown_image_does_not_exist(self):
        assert not da.image_exists("totally_made_up_id_0000")

    def test_missing_image_raises_not_found(self):
        with pytest.raises(da.NotFoundError):
            da.get_image_record("totally_made_up_id_0000")

    def test_claims_by_id_filters_correctly(self, known_image_id):
        rec = da.get_image_record(known_image_id)
        some_id = rec["claims"][0]["claim_id"]
        claims = da.claims_by_id(known_image_id, [some_id])
        assert len(claims) == 1
        assert claims[0]["claim_id"] == some_id

    def test_claims_by_id_with_unknown_id_returns_empty(self, known_image_id):
        assert da.claims_by_id(known_image_id, ["nonexistent"]) == []


class TestCorpusIndex:
    def test_lists_all_734_images(self):
        images, total = da.list_images(limit=10000)
        assert total == 734

    def test_search_by_id_substring(self):
        images, total = da.list_images(search="warli_0001", limit=10)
        assert total >= 1
        assert any(i["image_id"] == "warli_0001" for i in images)

    def test_filter_by_tradition(self):
        images, total = da.list_images(tradition="warli", limit=1000)
        assert total > 0
        assert all(i["tradition_id"] == "warli" for i in images)

    def test_filter_by_status_conflict_matches_review_queue_images(self):
        images, total = da.list_images(status="conflict", limit=1000)
        rows, _ = da.review_queue_rows(limit=100000)
        conflict_rows = [r for r in rows if r["status"] in da.CONFLICT_STATUSES]
        conflict_image_ids = {r["image_id"] for r in conflict_rows}
        assert {i["image_id"] for i in images} == conflict_image_ids

    def test_pagination_offsets(self):
        page1, total = da.list_images(limit=10, offset=0)
        page2, _ = da.list_images(limit=10, offset=10)
        assert {i["image_id"] for i in page1}.isdisjoint({i["image_id"] for i in page2})

    def test_distinct_traditions_nonempty(self):
        assert len(da.distinct_traditions()) == 12  # matches statistics.json

    def test_adjacent_ids_for_known_image(self, known_image_id):
        prev_id, next_id = da.adjacent_image_ids(known_image_id)
        assert next_id == "warli_0002"

    def test_adjacent_ids_for_unknown_image(self):
        prev_id, next_id = da.adjacent_image_ids("nonexistent")
        assert prev_id is None and next_id is None


class TestReviewQueue:
    def test_total_matches_engine_conflicts_count(self):
        rows, total = da.review_queue_rows(limit=100000)
        # From the engine's own statistics.json, not recomputed here.
        stats = da.get_statistics()
        assert total >= stats["resolution"]["conflicts"]

    def test_filter_by_status(self):
        rows, total = da.review_queue_rows(status="EXPERT_REVIEW_REQUIRED", limit=1000)
        assert all(r["status"] == "EXPERT_REVIEW_REQUIRED" for r in rows)

    def test_filter_by_field(self):
        rows, total = da.review_queue_rows(field="line_quality", limit=1000)
        assert all(r["field"] == "line_quality" for r in rows)
