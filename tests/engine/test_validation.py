"""Validation: the catalogue is the authority, and the bans are real."""
from __future__ import annotations

import pytest
import yaml

from engine.catalogue.gates import build_capabilities, evaluate_gate
from engine.catalogue.loader import CatalogueError, load_catalogue
from engine.models.enums import Method, Severity
from engine.validation import findings as F
from engine.validation.validators import (
    check_capability_gates,
    check_duplicate_claims,
    check_temporal_safety,
    validate_claim,
)


def codes(results) -> set[str]:
    return {f.code for f in results}


class TestFieldDomain:
    def test_valid_enum_passes(self, catalogue, claim_factory):
        assert validate_claim(
            claim_factory("line_quality", "thin-uniform"), catalogue
        ) == []

    def test_value_outside_domain_is_rejected(self, catalogue, claim_factory):
        r = validate_claim(claim_factory("line_quality", "squiggly"), catalogue)
        assert F.VALUE_NOT_IN_DOMAIN in codes(r)

    def test_unknown_field_is_rejected(self, catalogue, claim_factory):
        r = validate_claim(claim_factory("vibe", "good"), catalogue)
        assert F.UNKNOWN_FIELD in codes(r)

    def test_score_out_of_range_is_rejected(self, catalogue, claim_factory):
        r = validate_claim(claim_factory("saturation", 1.7, method=Method.DERIVED),
                           catalogue)
        assert F.VALUE_OUT_OF_RANGE in codes(r)

    def test_wrong_type_is_rejected(self, catalogue, claim_factory):
        r = validate_claim(claim_factory("saturation", "high", method=Method.DERIVED),
                           catalogue)
        assert F.BAD_VALUE_TYPE in codes(r)

    def test_unknown_registry_reference_is_rejected(self, catalogue, claim_factory):
        r = validate_claim(
            claim_factory("tradition_id", "atlantean", method=Method.METADATA),
            catalogue,
        )
        assert F.UNKNOWN_REGISTRY_REF in codes(r)

    def test_known_registry_reference_passes(self, catalogue, claim_factory):
        r = validate_claim(
            claim_factory("tradition_id", "warli", method=Method.METADATA),
            catalogue,
        )
        assert F.UNKNOWN_REGISTRY_REF not in codes(r)

    def test_enum_list_checks_every_element(self, catalogue, claim_factory):
        r = validate_claim(
            claim_factory("condition_flags", ["cropped", "invented-flag"]), catalogue
        )
        assert F.VALUE_NOT_IN_DOMAIN in codes(r)

    def test_null_value_needs_no_domain_check(self, catalogue, claim_factory):
        r = validate_claim(claim_factory("line_quality", None), catalogue)
        assert F.VALUE_NOT_IN_DOMAIN not in codes(r)


class TestSemanticEntries:
    def test_valid_entry_passes(self, catalogue, claim_factory):
        r = validate_claim(claim_factory("semantic_animals", [
            {"identity": "horse", "representation_mode": "geometric-symbolic"}
        ]), catalogue)
        assert r == []

    def test_same_identity_different_representation_both_valid(
        self, catalogue, claim_factory
    ):
        """The Mughal/folk horse comparison must be representable."""
        for mode in ("naturalistic-modelled", "geometric-symbolic"):
            r = validate_claim(claim_factory("semantic_animals", [
                {"identity": "horse", "representation_mode": mode}
            ]), catalogue)
            assert r == [], mode

    def test_unknown_representation_mode_is_rejected(self, catalogue, claim_factory):
        r = validate_claim(claim_factory("semantic_animals", [
            {"identity": "horse", "representation_mode": "impressionistic"}
        ]), catalogue)
        assert F.VALUE_NOT_IN_DOMAIN in codes(r)

    def test_entry_missing_identity_is_rejected(self, catalogue, claim_factory):
        r = validate_claim(
            claim_factory("semantic_animals", [{"representation_mode": "stylised-flat"}]),
            catalogue,
        )
        assert F.BAD_VALUE_TYPE in codes(r)


class TestClaimableBy:
    def test_model_may_not_claim_a_metadata_field(self, catalogue, claim_factory):
        r = validate_claim(
            claim_factory("date_source", "CATALOGUE_DATE", method=Method.MODEL),
            catalogue,
        )
        assert F.METHOD_NOT_ALLOWED in codes(r)

    def test_metadata_may_claim_it(self, catalogue, claim_factory):
        r = validate_claim(
            claim_factory("date_source", "CATALOGUE_DATE", method=Method.METADATA),
            catalogue,
        )
        assert F.METHOD_NOT_ALLOWED not in codes(r)

    def test_model_may_not_claim_provenance_strength(self, catalogue, claim_factory):
        """Inferring provenance from style is the error the schema exists to stop."""
        r = validate_claim(
            claim_factory("provenance_strength", "strong", method=Method.MODEL),
            catalogue,
        )
        assert F.METHOD_NOT_ALLOWED in codes(r)

    def test_model_may_not_claim_artist_identity(self, catalogue, claim_factory):
        """Visual similarity is not authorship."""
        r = validate_claim(
            claim_factory("artist_id", "chokha", method=Method.MODEL), catalogue
        )
        assert F.METHOD_NOT_ALLOWED in codes(r)

    def test_derived_only_field_rejects_a_model_claim(self, catalogue, claim_factory):
        r = validate_claim(
            claim_factory("saturation", 0.5, method=Method.MODEL), catalogue
        )
        assert F.METHOD_NOT_ALLOWED in codes(r)


class TestEvidence:
    def test_required_evidence_missing_is_rejected(self, catalogue, claim_factory):
        r = validate_claim(
            claim_factory("authenticity_assessment", "consistent-with-tradition"),
            catalogue,
        )
        assert F.EVIDENCE_REQUIRED in codes(r)

    def test_required_evidence_present_passes(self, catalogue, claim_factory):
        r = validate_claim(
            claim_factory("authenticity_assessment", "consistent-with-tradition",
                          evidence="rice-paste line, white on earth ground"),
            catalogue,
        )
        assert F.EVIDENCE_REQUIRED not in codes(r)

    def test_missing_confidence_warns_but_does_not_reject(self, catalogue, claim_factory):
        r = validate_claim(claim_factory("line_quality", "thin-uniform",
                                         confidence=None), catalogue)
        assert F.MISSING_CONFIDENCE in codes(r)
        assert all(f.severity is Severity.WARNING for f in r)


class TestTemporalSafety:
    def test_upload_date_may_not_produce_a_year(self, claim_factory):
        claims = [
            claim_factory("date_source", "FILE_UPLOAD_DATE", method=Method.METADATA,
                          annotator="cat"),
            claim_factory("estimated_year", 2026, method=Method.METADATA,
                          annotator="cat"),
        ]
        assert F.TEMPORAL_UPLOAD_DATE_CONTAMINATION in codes(check_temporal_safety(claims))

    def test_catalogue_date_may_produce_a_year(self, claim_factory):
        claims = [
            claim_factory("date_source", "CATALOGUE_DATE", method=Method.METADATA,
                          annotator="cat"),
            claim_factory("estimated_year", 1875, method=Method.METADATA,
                          annotator="cat"),
        ]
        assert check_temporal_safety(claims) == []

    def test_two_annotators_disagreeing_about_the_source_is_not_contamination(
        self, claim_factory
    ):
        """One saying 'upload date' and another 'catalogue date' is disagreement,
        which the reconciler settles -- not a validation error."""
        claims = [
            claim_factory("date_source", "FILE_UPLOAD_DATE", method=Method.METADATA,
                          annotator="cat"),
            claim_factory("date_source", "CATALOGUE_DATE", method=Method.HUMAN,
                          annotator="expert-a"),
            claim_factory("estimated_year", 1875, method=Method.HUMAN,
                          annotator="expert-a"),
        ]
        assert F.TEMPORAL_UPLOAD_DATE_CONTAMINATION not in codes(check_temporal_safety(claims))

    def test_inverted_range_is_rejected(self, claim_factory):
        claims = [
            claim_factory("year_min", 1900, method=Method.METADATA, annotator="cat"),
            claim_factory("year_max", 1800, method=Method.METADATA, annotator="cat"),
        ]
        assert F.TEMPORAL_RANGE_INVERTED in codes(check_temporal_safety(claims))

    def test_estimate_outside_its_range_warns(self, claim_factory):
        claims = [
            claim_factory("year_min", 1800, method=Method.METADATA, annotator="cat"),
            claim_factory("year_max", 1850, method=Method.METADATA, annotator="cat"),
            claim_factory("estimated_year", 1990, method=Method.METADATA, annotator="cat"),
        ]
        assert F.TEMPORAL_ESTIMATE_OUTSIDE_RANGE in codes(check_temporal_safety(claims))


class TestAuthenticityBans:
    @pytest.mark.parametrize("banned", ["authenticated", "is_authentic", "is_genuine"])
    def test_banned_field_name_fails_at_catalogue_load(self, tmp_path, banned):
        doc = {
            "schema_version": "test",
            "banned_field_names": ["authenticated", "is_authentic", "is_genuine"],
            "fields": [{
                "name": banned, "block": "X", "kind": "bool",
                "claimable_by": ["HUMAN"],
            }],
        }
        path = tmp_path / "fields.yaml"
        path.write_text(yaml.safe_dump(doc), encoding="utf-8")
        with pytest.raises(CatalogueError, match="banned authenticity"):
            load_catalogue(path)

    def test_no_boolean_authenticity_field_exists(self, catalogue):
        for name, spec in catalogue.fields.items():
            if "authentic" in name or "genuine" in name:
                assert spec.kind != "bool", f"{name} must not be a boolean"

    def test_the_replacement_fields_exist(self, catalogue):
        for name in ("visual_lineage_consistency", "historical_consistency",
                     "artist_consistency", "provenance_strength"):
            assert catalogue.spec(name) is not None

    def test_a_banned_name_is_rejected_as_a_claim(self, catalogue, claim_factory):
        r = validate_claim(claim_factory("is_authentic", True), catalogue)
        assert F.BANNED_AUTHENTICITY_FIELD in codes(r)


class TestCapabilityGates:
    def test_gate_unmet_when_registry_too_small(self, catalogue):
        caps = build_capabilities(artist_ids=["a", "a", "b"], total_images=3)
        gate = catalogue.spec("artist_similarity_scores").capability_gate
        result = evaluate_gate(gate, caps)
        assert not result.met
        assert result.reason_code == "CAPABILITY_GATE_ARTIST_REGISTRY_TOO_SMALL"

    def test_gate_met_when_registry_is_large_enough(self, catalogue):
        caps = build_capabilities(
            artist_ids=["a"] * 5 + ["b"] * 5 + ["c"] * 5, total_images=15
        )
        gate = catalogue.spec("artist_similarity_scores").capability_gate
        assert evaluate_gate(gate, caps).met

    def test_placeholder_artist_does_not_count(self, catalogue):
        caps = build_capabilities(artist_ids=["unknown"] * 50, total_images=50)
        assert caps.named_artists == 0

    def test_unevaluatable_requirement_fails_closed(self):
        from engine.catalogue.loader import CapabilityGate
        gate = CapabilityGate(requires={"min_unicorns": 3}, reason_code="X")
        result = evaluate_gate(gate, build_capabilities(artist_ids=[]))
        assert not result.met
        assert "failing closed" in result.detail

    def test_unmet_gate_is_reported(self, catalogue):
        caps = build_capabilities(artist_ids=["a"], total_images=1)
        assert F.CAPABILITY_GATE_UNMET in codes(check_capability_gates(catalogue, caps))


class TestDuplicates:
    def test_repeated_claim_id_is_flagged(self, claim_factory):
        c = claim_factory("symmetry", "radial")
        assert F.DUPLICATE_CLAIM in codes(check_duplicate_claims([c, c]))

    def test_distinct_claims_are_not_flagged(self, claim_factory):
        a = claim_factory("symmetry", "radial", annotator="expert-a")
        b = claim_factory("symmetry", "bilateral", annotator="model-a")
        assert check_duplicate_claims([a, b]) == []


class TestCatalogueIntegrity:
    def test_engine_source_names_no_tradition(self):
        """The engine must stay tradition-agnostic.

        Tradition names belong in YAML, data, tests and registry entries -- never
        in the code that processes them.
        """
        import re
        from pathlib import Path
        root = Path(__file__).resolve().parents[2] / "engine"
        offenders = []
        pattern = re.compile(r"\b(warli|madhubani|gond|bhil|pattachitra|kalighat|"
                             r"pichwai|cheriyal|kalamkari|phad|saura)\b", re.I)
        for path in root.rglob("*.py"):
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if pattern.search(line):
                    offenders.append(f"{path.name}:{n}: {line.strip()}")
        assert not offenders, "tradition names in engine source:\n" + "\n".join(offenders)

    def test_every_field_declares_who_may_claim_it(self, catalogue):
        for name, spec in catalogue.fields.items():
            assert spec.claimable_by, f"{name} has no claimable_by"

    def test_every_enum_field_has_a_resolved_domain(self, catalogue):
        """Every enum/enum_list field must be checkable somehow -- either a
        fixed domain resolved at load time, or (for a field whose valid values
        depend on the image, currently only motif_tags) a registered dynamic
        domain resolver. A field with neither would silently accept anything.
        """
        from engine.catalogue.dynamic_domains import _RESOLVERS

        for name, spec in catalogue.fields.items():
            if spec.kind in {"enum", "enum_list"}:
                assert spec.domain or spec.dynamic_domain, f"{name} has no domain"
                if spec.dynamic_domain:
                    assert spec.dynamic_domain in _RESOLVERS, (
                        f"{name} declares dynamic_domain={spec.dynamic_domain!r} "
                        f"with no registered resolver"
                    )
