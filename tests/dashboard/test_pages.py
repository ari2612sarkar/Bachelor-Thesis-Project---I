"""Dashboard page tests: starts, renders warli_0001, handles missing data,
provenance, filters, and the nonexistent-image case.
"""
from __future__ import annotations

import pytest


class TestDashboardStarts:
    def test_root_redirects_to_explorer(self, client):
        r = client.get("/", follow_redirects=False)
        assert r.status_code in (302, 307)
        assert r.headers["location"] == "/images"

    def test_explorer_loads(self, client):
        r = client.get("/images")
        assert r.status_code == 200
        assert "Corpus explorer" in r.text

    def test_stats_loads(self, client):
        r = client.get("/stats")
        assert r.status_code == 200

    def test_review_loads(self, client):
        r = client.get("/review")
        assert r.status_code == 200


class TestImageLookup:
    def test_known_image_returns_200(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert r.status_code == 200

    def test_nonexistent_image_returns_404(self, client):
        r = client.get("/image/does_not_exist_0001")
        assert r.status_code == 404
        assert "not found" in r.text.lower() or "no image" in r.text.lower()

    def test_nonexistent_image_does_not_500(self, client):
        """A bad id must degrade to a clean 404 page, never an unhandled error."""
        for bad_id in ("../../etc/passwd", "'; DROP TABLE x", "", "🎨"):
            r = client.get(f"/image/{bad_id}")
            assert r.status_code in (404, 422), bad_id


class TestWarli0001Rendering:
    """The primary worked example named throughout the brief."""

    def test_title_and_id_appear(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert known_image_id in r.text

    def test_tradition_appears(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "warli" in r.text.lower()

    def test_scene_section_present(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "What it depicts" in r.text

    def test_people_section_present(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "People / characters" in r.text

    def test_animals_section_present(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "Animals" in r.text

    def test_objects_section_present(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "Objects" in r.text

    def test_environment_section_present(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "Environment" in r.text

    def test_colour_visual_section_present(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "Colour" in r.text or "Color" in r.text

    def test_social_section_present(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "Social" in r.text

    def test_cultural_section_present(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "Cultural" in r.text

    def test_artistic_section_present(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "Artistic" in r.text

    def test_tradition_style_section_present(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "Tradition / style" in r.text

    def test_motif_tags_render(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "tarpa-dance-spiral" in r.text

    def test_figure_details_shows_human_required(self, client, known_image_id):
        """The specific, named acceptance case: no confidence, so gated.

        `id="sec-2"` is the People/characters *card*, not the section-nav link
        of the same name that appears earlier on the page.
        """
        r = client.get(f"/image/{known_image_id}")
        idx = r.text.find('id="sec-2"')
        assert idx != -1
        section = r.text[idx: idx + 3000]
        assert "Human required" in section

    def test_artwork_image_tag_present(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "<img" in r.text
        assert "/media/dataset/" in r.text


class TestMissingAndNullValues:
    def test_a_field_with_no_claims_reads_not_available(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        # deities is resolved on this image (gold-set), but plenty of fields
        # genuinely have no claim at all on any given image -- the template
        # must render that state rather than error.
        assert "Not available" in r.text

    def test_no_stack_trace_leaks_into_any_page(self, client, known_image_id):
        for path in ("/images", "/stats", "/review", f"/image/{known_image_id}"):
            r = client.get(path)
            assert "Traceback" not in r.text


class TestProvenanceRendering:
    def test_provenance_page_loads_for_a_resolved_field(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}/provenance/tradition_id")
        assert r.status_code == 200
        assert "warli" in r.text.lower()

    def test_provenance_page_lists_raw_claims(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}/provenance/tradition_id")
        assert "phase1-metadata@v1" in r.text

    def test_provenance_for_unresolved_field_is_404(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}/provenance/artist_similarity_scores")
        assert r.status_code == 404

    def test_provenance_link_appears_on_detail_page(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert f"/image/{known_image_id}/provenance/tradition_id" in r.text


class TestStatusRendering:
    def test_status_badges_appear_on_detail_page(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "badge" in r.text
        assert "Accepted" in r.text

    def test_conflict_image_shows_conflict_badge(self, client):
        """bhil_0002 has an EXPERT_CONFLICT-resolved gender_presentation claim."""
        r = client.get("/image/bhil_0002")
        assert r.status_code == 200
        assert "Adjudication required" in r.text or "Expert review required" in r.text


class TestExplorerFilters:
    def test_search_by_image_id(self, client):
        r = client.get("/images?q=warli_0001")
        assert r.status_code == 200
        assert "warli_0001" in r.text

    def test_filter_by_tradition(self, client):
        r = client.get("/images?tradition=warli")
        assert r.status_code == 200

    def test_filter_by_status_conflict(self, client):
        r = client.get("/images?status=conflict")
        assert r.status_code == 200

    def test_filter_by_status_review(self, client):
        r = client.get("/images?status=review")
        assert r.status_code == 200

    def test_pagination_second_page(self, client):
        r = client.get("/images?page=2")
        assert r.status_code == 200

    def test_next_previous_navigation_present(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "warli_0002" in r.text  # the known next neighbour


class TestReviewFilters:
    def test_filter_by_status(self, client):
        r = client.get("/review?status=EXPERT_REVIEW_REQUIRED")
        assert r.status_code == 200

    def test_filter_by_field(self, client):
        r = client.get("/review?field=line_quality")
        assert r.status_code == 200

    def test_conflicts_are_visible(self, client):
        r = client.get("/review")
        assert "Conflict" in r.text or "conflict" in r.text


class TestStatsRendering:
    def test_totals_match_statistics_json(self, client):
        from dashboard import data_access as da
        stats = da.get_statistics()
        r = client.get("/stats")
        assert str(stats["totals"]["images"]) in r.text
        assert str(stats["totals"]["claims"]) in r.text

    def test_capability_gates_shown(self, client):
        r = client.get("/stats")
        assert "Capability gates" in r.text
