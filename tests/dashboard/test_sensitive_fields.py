"""The critical status rule, tested directly against the render layer.

gender_presentation, age_group and gender_role_interpretation must never be
renderable without their status attached -- not "usually shown with a
badge", but structurally incapable of appearing bare through the functions
templates actually call. Tested at the render.py level (where the guarantee
is enforced) and again through rendered HTML (where a regression would
actually be visible to a user).
"""
from __future__ import annotations

import re

import pytest

from dashboard import data_access as da
from dashboard import render


class TestSensitiveFieldsAreConfiguredCorrectly:
    def test_gender_role_interpretation_is_sensitive(self):
        assert da.is_sensitive_field("gender_role_interpretation")

    def test_ordinary_fields_are_not_sensitive(self):
        assert not da.is_sensitive_field("line_quality")
        assert not da.is_sensitive_field("palette_family")

    def test_figure_details_declares_gender_and_age_as_sensitive_subfields(self):
        subs = da.sensitive_subfields_for("figure_details")
        assert "gender_presentation" in subs
        assert "age_group" in subs

    def test_sensitivity_is_read_from_resolver_config_not_hardcoded(self):
        """If resolver.yaml's never_auto_accept block changed, this set must
        change with it -- proven by re-loading it independently here and
        comparing, rather than asserting a literal the dashboard also hardcodes.
        """
        from engine.reconciliation.reconciler import load_config
        cfg = load_config()["never_auto_accept"]
        assert da.SENSITIVE_TOP_LEVEL_FIELDS == frozenset(cfg["fields"])


class TestFieldRowAlwaysCarriesStatus:
    def test_sensitive_field_row_has_status_when_available(self):
        resolved = {"gender_role_interpretation": {
            "value": "a reading", "status": "REVIEW", "confidence": 0.7,
            "resolution_method": "X", "resolution_reason": "y",
            "supporting": [], "dissenting": [], "weights_used": {},
        }}
        row = render.field_row("gender_role_interpretation", resolved)
        assert row["is_sensitive"] is True
        assert row["status"] == "REVIEW"
        assert row["status_label"]

    def test_ordinary_field_row_still_carries_status(self):
        """Not just the sensitive ones -- status is never withheld from
        anything the dashboard renders."""
        resolved = {"line_quality": {
            "value": "bold-outline", "status": "ACCEPTED", "confidence": 0.9,
            "resolution_method": "X", "resolution_reason": "y",
            "supporting": [], "dissenting": [], "weights_used": {},
        }}
        row = render.field_row("line_quality", resolved)
        assert row["status"] == "ACCEPTED"


class TestEntryRowsNeverBareSensitiveValue:
    def test_gender_presentation_entry_carries_the_field_status(self):
        resolved = {"figure_details": {
            "status": "EXPERT_REVIEW_REQUIRED", "value": [{
                "gender_presentation": "feminine-presenting",
                "gender_presentation_evidence": "sari",
                "gender_presentation_confidence": 0.8,
            }],
            "confidence": None, "resolution_method": "X", "resolution_reason": "y",
            "supporting": [], "dissenting": [],
        }}
        ef = render.entry_rows("figure_details", resolved)
        gp_row = next(r for r in ef["entries"][0] if r["key"] == "gender_presentation")
        assert gp_row["is_sensitive"] is True
        assert gp_row["status"] == "EXPERT_REVIEW_REQUIRED"
        assert gp_row["status_label"]

    def test_age_group_entry_carries_the_field_status(self):
        resolved = {"figure_details": {
            "status": "HUMAN_REQUIRED", "value": [{
                "age_group": "adult", "age_group_evidence": "build",
            }],
            "confidence": None, "resolution_method": "X", "resolution_reason": "y",
            "supporting": [], "dissenting": [],
        }}
        ef = render.entry_rows("figure_details", resolved)
        age_row = next(r for r in ef["entries"][0] if r["key"] == "age_group")
        assert age_row["status"] == "HUMAN_REQUIRED"

    def test_non_sensitive_entry_keys_carry_no_status(self):
        """Only the genuinely sensitive sub-keys get a status glued on --
        an ordinary key like pose_action is not falsely flagged."""
        resolved = {"figure_details": {
            "status": "ACCEPTED", "value": [{"pose_action": "dancing"}],
            "confidence": 0.9, "resolution_method": "X", "resolution_reason": "y",
            "supporting": [], "dissenting": [],
        }}
        ef = render.entry_rows("figure_details", resolved)
        pose_row = next(r for r in ef["entries"][0] if r["key"] == "pose_action")
        assert pose_row["is_sensitive"] is False
        assert pose_row["status"] is None

    def test_null_gender_presentation_is_simply_absent_not_a_bare_value(self):
        """None is filtered out entirely by entry_rows -- there is no code
        path that renders 'gender_presentation: None' as if it were a fact."""
        resolved = {"figure_details": {
            "status": "ACCEPTED", "value": [{"pose_action": "dancing",
                                             "gender_presentation": None}],
            "confidence": 0.9, "resolution_method": "X", "resolution_reason": "y",
            "supporting": [], "dissenting": [],
        }}
        ef = render.entry_rows("figure_details", resolved)
        keys = {r["key"] for r in ef["entries"][0]}
        assert "gender_presentation" not in keys


class TestRenderedHtmlNeverShowsBareSensitiveValues:
    """End-to-end: scan the actual VALUE-RENDERING markup (the
    entry-field-row / field-row that presents the value itself) for the value
    appearing without its status badge in the same fragment.

    Deliberately scoped to those rows rather than the whole page: prose
    elsewhere (an expert-conflict's resolution_reason sentence, or this
    page's own explanatory caption) may legitimately mention a value in
    passing without repeating a badge next to it -- that is not the same as
    presenting the value as a bare, unqualified fact, which is the thing the
    critical status rule actually forbids.
    """

    def test_bhil_0002_gender_presentation_row_has_a_badge(self, client):
        r = client.get("/image/bhil_0002")
        html = r.text
        rows = re.findall(
            r'<span class="label">Gender presentation</span>.*?</div>\s*</div>',
            html, re.DOTALL,
        )
        assert rows, "expected at least one Gender presentation entry row"
        for row in rows:
            assert "badge" in row, (
                "gender_presentation entry row rendered without a status badge:\n" + row
            )

    def test_gender_role_interpretation_field_row_has_a_badge_when_available(
        self, client, known_image_id
    ):
        r = client.get(f"/image/{known_image_id}")
        html = r.text
        label = render.humanize("gender_role_interpretation")
        idx = html.find(f'>{label}<')
        if idx == -1:
            pytest.skip("gender_role_interpretation carries no claims in the "
                       "current corpus, so the field-row branch under test "
                       "(available) is not reachable on this image")
        row = html[idx: idx + 500]
        assert "value-wrap" in row
        assert "badge" in row

    def test_gender_role_interpretation_end_to_end_through_the_real_page(
        self, client, known_image_id, monkeypatch
    ):
        """The corpus currently has no gender_role_interpretation claims (it's
        a new field with no legacy source to map from), so the branch above
        can only be exercised by injecting a record through the same
        get_image_record() seam pages.py itself calls -- proving the full
        pages.py -> render.py -> template pipeline honours the rule, not just
        that real data happens not to trigger it.
        """
        real = da.get_image_record(known_image_id)
        injected = {**real, "resolved": {
            **real["resolved"],
            "gender_role_interpretation": {
                "field": "gender_role_interpretation",
                "value": "a contested reading", "status": "REVIEW",
                "confidence": 0.7, "resolution_method": "WEIGHTED_CONSENSUS",
                "resolution_reason": "test", "supporting": [], "dissenting": [],
                "weights_used": {}, "reason_code": None,
            },
        }}
        monkeypatch.setattr(da, "get_image_record", lambda image_id: injected)
        r = client.get(f"/image/{known_image_id}")
        idx = r.text.find("a contested reading")
        assert idx != -1
        window = r.text[max(0, idx - 200): idx + 300]
        assert "badge" in window


class TestAuthenticityLabelledAsSignal:
    def test_label_is_authenticity_signal(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "Authenticity signal" in r.text

    def test_never_says_probability(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "authenticity probability" not in r.text.lower()
        assert "probability authentic" not in r.text.lower()

    def test_never_says_verified_authenticity(self, client, known_image_id):
        r = client.get(f"/image/{known_image_id}")
        assert "verified authenticity" not in r.text.lower()
        assert "verified authentic" not in r.text.lower()

    def test_render_label_override_is_the_single_source(self):
        """The label comes from one place -- render.LABEL_OVERRIDES -- not
        duplicated (and potentially drifted) across templates."""
        assert render.humanize("authenticity_confidence") == "Authenticity signal"
