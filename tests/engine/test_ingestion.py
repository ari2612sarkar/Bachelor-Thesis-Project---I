"""Ingestion: faithful provenance, refused attribution, quarantined dates."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from engine.ingestion.artists import derive_artist_registry
from engine.ingestion.flat_annotations import (
    DERIVED_ANNOTATOR,
    DERIVED_GOLD_ANNOTATOR,
    GOLD_ANNOTATOR,
    MODEL_ANNOTATOR,
    ingest_flat_jsonl,
)
from engine.ingestion.metadata_source import (
    artist_id_for,
    ingest_metadata_csv,
    is_museum_record,
    load_exclusions,
)
from engine.models.enums import DateSource, Method


MUSEUM_ROW = {
    "image_id": "x_0001", "filename": "x_0001.jpg", "local_path": "dataset/x/x_0001.jpg",
    "style": "warli", "artist": "Chokha", "artist_known": True,
    "year": 1810, "century": "19th century", "source": "cleveland",
    "source_type": "Official Museum API", "authenticity": "High",
    "region": "Maharashtra",
}
COMMONS_ROW = {
    "image_id": "x_0002", "filename": "x_0002.jpg", "local_path": "dataset/x/x_0002.jpg",
    "style": "warli", "artist": "SpeakingArch", "artist_known": True,
    "year": 2026, "century": "21st century", "source": "wikimedia",
    "source_type": "Wikimedia Commons", "authenticity": "Medium",
    "region": "Maharashtra",
}


def write_csv(tmp_path, rows):
    path = tmp_path / "metadata.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def claims_for(claims, field):
    return [c for c in claims if c.field == field]


class TestArtistAttribution:
    def test_museum_attribution_is_accepted(self):
        assert artist_id_for(MUSEUM_ROW) == "chokha"

    def test_upload_site_attribution_is_refused(self):
        """A Commons 'Artist' field names the uploader, not the painter."""
        assert artist_id_for(COMMONS_ROW) == "unknown"

    def test_placeholder_name_is_refused(self):
        row = {**MUSEUM_ROW, "artist": "Unknown authorUnknown author"}
        assert artist_id_for(row) == "unknown"

    def test_artist_known_false_is_refused(self):
        assert artist_id_for({**MUSEUM_ROW, "artist_known": False}) == "unknown"

    def test_museum_record_detection(self):
        assert is_museum_record(MUSEUM_ROW)
        assert not is_museum_record(COMMONS_ROW)

    def test_registry_excludes_placeholders(self, tmp_path, catalogue):
        from engine.ingestion.metadata_source import read_images
        path = write_csv(tmp_path, [MUSEUM_ROW, COMMONS_ROW])
        images = read_images(path, project_root=tmp_path)
        registry = derive_artist_registry(images)
        assert set(registry) == {"chokha"}


class TestTemporalQuarantine:
    def test_commons_year_never_becomes_an_estimate(self, tmp_path, catalogue):
        path = write_csv(tmp_path, [COMMONS_ROW])
        _, claims, _ = ingest_metadata_csv(
            path, catalogue, run_id="t", project_root=tmp_path
        )
        assert claims_for(claims, "estimated_year") == []

    def test_commons_row_records_the_upload_date_source(self, tmp_path, catalogue):
        path = write_csv(tmp_path, [COMMONS_ROW])
        _, claims, _ = ingest_metadata_csv(
            path, catalogue, run_id="t", project_root=tmp_path
        )
        ds = claims_for(claims, "date_source")[0]
        assert ds.value == DateSource.FILE_UPLOAD_DATE.value

    def test_commons_row_has_zero_temporal_confidence(self, tmp_path, catalogue):
        path = write_csv(tmp_path, [COMMONS_ROW])
        _, claims, _ = ingest_metadata_csv(
            path, catalogue, run_id="t", project_root=tmp_path
        )
        assert claims_for(claims, "temporal_confidence")[0].value == 0.0

    def test_museum_row_does_produce_an_estimate(self, tmp_path, catalogue):
        path = write_csv(tmp_path, [MUSEUM_ROW])
        _, claims, _ = ingest_metadata_csv(
            path, catalogue, run_id="t", project_root=tmp_path
        )
        assert claims_for(claims, "estimated_year")[0].value == 1810

    def test_the_excluded_row_is_still_ingested(self, tmp_path, catalogue):
        """Nothing is ever deleted -- an excluded image is flagged and kept."""
        path = write_csv(tmp_path, [COMMONS_ROW])
        images, _, _ = ingest_metadata_csv(
            path, catalogue, run_id="t", project_root=tmp_path,
            exclusions={"x_0002": "documentary photograph"},
        )
        assert images[0].excluded is True
        assert images[0].exclusion_reason == "documentary photograph"


class TestProvenanceRouting:
    def _write_flat(self, tmp_path, record):
        path = tmp_path / "flat.jsonl"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        return path

    def test_derived_fields_are_not_attributed_to_the_model(self, tmp_path, catalogue):
        path = self._write_flat(tmp_path, {
            "image_id": "i1",
            "mean_saturation": {"value": 0.6, "source": "derived", "confidence": 1.0},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert claims[0].method == Method.DERIVED.value
        assert claims[0].annotator_id != MODEL_ANNOTATOR

    def test_model_fields_are_attributed_to_the_model(self, tmp_path, catalogue):
        path = self._write_flat(tmp_path, {
            "image_id": "i1",
            "line_style": {"value": "thin-uniform", "source": "model", "confidence": 0.85},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert claims[0].annotator_id == MODEL_ANNOTATOR
        assert claims[0].model == "qwen/qwen3.6-27b"

    def test_gold_human_fields_become_expert_claims(self, tmp_path, catalogue):
        path = self._write_flat(tmp_path, {
            "image_id": "i1",
            "line_style": {"value": "thin-uniform", "source": "human", "confidence": 1.0},
        })
        claims, _ = ingest_flat_jsonl(
            path, catalogue, run_id="t", source_label="gold",
            force_annotator=GOLD_ANNOTATOR,
        )
        assert claims[0].annotator_id == GOLD_ANNOTATOR
        assert claims[0].method == Method.HUMAN.value

    def test_unfilled_worksheet_is_not_a_human_judgement(self, tmp_path, catalogue):
        """24 of 32 gold records are blank templates. Recording their nulls as
        HUMAN claims would manufacture expert opinions nobody held."""
        path = self._write_flat(tmp_path, {
            "image_id": "i1",
            "line_style": {"value": None, "source": "human", "confidence": 1.0},
        })
        claims, _ = ingest_flat_jsonl(
            path, catalogue, run_id="t", source_label="gold",
            force_annotator=GOLD_ANNOTATOR,
        )
        assert claims == []

    def test_no_disagreement_is_synthesised(self, tmp_path, catalogue):
        """A flat record holds one opinion per field, so one claim per field."""
        path = self._write_flat(tmp_path, {
            "image_id": "i1",
            "line_style": {"value": "thin-uniform", "source": "model", "confidence": 0.85},
            "symmetry": {"value": "radial", "source": "model", "confidence": 0.85},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert len(claims) == 2
        assert len({c.field for c in claims}) == 2

    def test_unmapped_fields_are_reported_not_dropped(self, tmp_path, catalogue):
        path = self._write_flat(tmp_path, {
            "image_id": "i1",
            "edge_density": {"value": 0.2, "source": "derived", "confidence": 1.0},
        })
        _, stats = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert "edge_density" in stats.fields_unmapped

    def test_gold_derived_fields_get_a_distinct_annotator_by_default(
        self, tmp_path, catalogue
    ):
        """Same field, same computation, but summed over different (gold vs
        model) rubric inputs -- attributing both to one annotator id would make
        a legitimate difference in inputs look like a measurement contradicting
        itself."""
        path = self._write_flat(tmp_path, {
            "image_id": "i1",
            "style_alignment_score": {"value": 24, "source": "derived",
                                      "confidence": 1.0},
        })
        claims, _ = ingest_flat_jsonl(
            path, catalogue, run_id="t", source_label="gold",
            force_annotator=GOLD_ANNOTATOR, derived_annotator=DERIVED_GOLD_ANNOTATOR,
        )
        assert claims[0].annotator_id == DERIVED_GOLD_ANNOTATOR
        assert claims[0].annotator_id != DERIVED_ANNOTATOR

    def test_model_run_derived_fields_keep_the_default_annotator(
        self, tmp_path, catalogue
    ):
        path = self._write_flat(tmp_path, {
            "image_id": "i1",
            "style_alignment_score": {"value": 63, "source": "derived",
                                      "confidence": 1.0},
        })
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert claims[0].annotator_id == DERIVED_ANNOTATOR


class TestSemanticTransform:
    def test_bare_strings_become_semantic_entries(self, tmp_path, catalogue):
        path = tmp_path / "f.jsonl"
        path.write_text(json.dumps({
            "image_id": "i1",
            "animals": {"value": ["horse", "bull"], "source": "model", "confidence": 0.85},
        }) + "\n", encoding="utf-8")
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        entry = claims[0].value[0]
        assert entry["identity"] == "horse"
        # Phase 2 recorded what was depicted, not how. Leaving the depiction
        # unstated is accurate; guessing it would not be.
        assert "representation_mode" not in entry

    def test_rubric_axes_are_rescaled_with_provenance(self, tmp_path, catalogue):
        path = tmp_path / "f.jsonl"
        path.write_text(json.dumps({
            "image_id": "i1",
            "line_conformity": {"value": 20, "source": "model", "confidence": 0.85},
        }) + "\n", encoding="utf-8")
        claims, _ = ingest_flat_jsonl(path, catalogue, run_id="t", source_label="f")
        assert claims[0].field == "technique_alignment"
        assert claims[0].value == 0.8
        assert "rescaled" in claims[0].evidence


class TestExclusionsFile:
    def test_missing_file_is_not_an_error(self, tmp_path):
        assert load_exclusions(tmp_path / "nope.txt") == {}

    def test_reasons_are_parsed(self, tmp_path):
        p = tmp_path / "exclusions.txt"
        p.write_text("# comment\nbhil_0002 Mewar court painting\nsaura_0004\n",
                     encoding="utf-8")
        out = load_exclusions(p)
        assert out["bhil_0002"] == "Mewar court painting"
        assert "saura_0004" in out
