"""JSON API: the clean, directly-testable data-access boundary (Phase 2)."""
from __future__ import annotations


class TestApiImage:
    def test_known_image_returns_engine_record_verbatim(self, client, known_image_id):
        r = client.get(f"/api/image/{known_image_id}")
        assert r.status_code == 200
        body = r.json()
        assert body["identity"]["image_id"] == known_image_id
        assert "resolved" in body
        assert "claims" in body
        assert "capability_gates" in body

    def test_unknown_image_returns_404_json(self, client):
        r = client.get("/api/image/does_not_exist_0001")
        assert r.status_code == 404

    def test_response_carries_resolver_provenance(self, client, known_image_id):
        r = client.get(f"/api/image/{known_image_id}")
        body = r.json()
        some_field = next(iter(body["resolved"].values()))
        assert "resolver_version" in some_field
        assert "resolution_method" in some_field


class TestApiImages:
    def test_returns_paginated_list(self, client):
        r = client.get("/api/images?limit=5")
        assert r.status_code == 200
        body = r.json()
        assert len(body["images"]) == 5
        assert body["total"] == 734

    def test_filters_by_tradition(self, client):
        r = client.get("/api/images?tradition=warli&limit=1000")
        body = r.json()
        assert all(i["tradition_id"] == "warli" for i in body["images"])


class TestApiStats:
    def test_returns_statistics_json_verbatim(self, client):
        from dashboard import data_access as da
        r = client.get("/api/stats")
        assert r.status_code == 200
        assert r.json() == da.get_statistics()


class TestApiReview:
    def test_returns_queue_rows(self, client):
        r = client.get("/api/review?limit=10")
        assert r.status_code == 200
        body = r.json()
        assert "rows" in body
        assert body["total"] >= len(body["rows"])

    def test_filters_by_status(self, client):
        r = client.get("/api/review?status=EXPERT_REVIEW_REQUIRED&limit=1000")
        body = r.json()
        assert all(row["status"] == "EXPERT_REVIEW_REQUIRED" for row in body["rows"])
