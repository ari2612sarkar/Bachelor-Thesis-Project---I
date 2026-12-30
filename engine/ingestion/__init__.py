"""Ingestion of existing Phase 1 and Phase 2 artefacts into claims."""
from .artists import derive_artist_registry, load_generated_artists, write_artist_registry
from .flat_annotations import FIELD_MAP, ingest_flat_jsonl
from .metadata_source import (
    artist_id_for,
    ingest_metadata_csv,
    is_museum_record,
    load_exclusions,
    read_images,
    slugify,
)
from .pipeline import run_ingestion
from .report import IngestionReport, SourceStats

__all__ = [
    "FIELD_MAP",
    "artist_id_for",
    "derive_artist_registry",
    "is_museum_record",
    "load_generated_artists",
    "read_images",
    "write_artist_registry",
    "IngestionReport",
    "SourceStats",
    "ingest_flat_jsonl",
    "ingest_metadata_csv",
    "load_exclusions",
    "run_ingestion",
    "slugify",
]
