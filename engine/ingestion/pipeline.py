"""Ingestion orchestration: sources in, validated claims on disk.

Order matters. Claims are validated *before* they reach the store, so
``claims.jsonl`` never contains a claim that violates the catalogue -- the
append-only file stays trustworthy because nothing invalid was ever appended,
not because something was cleaned up afterwards.

A rejected claim is not lost either: it is counted and described in the
ingestion report, so a field domain that is too narrow shows up as a pile of
rejections rather than as silence.
"""
from __future__ import annotations

from pathlib import Path

from ..catalogue.loader import Catalogue
from ..models.claim import Claim
from ..models.image import ImageRecord
from ..provenance.registry import AnnotatorRegistry
from ..storage.claim_store import ClaimStore, ImageStore
from ..validation.validators import validate_claim
from .flat_annotations import DERIVED_GOLD_ANNOTATOR, GOLD_ANNOTATOR, ingest_flat_jsonl
from .metadata_source import ingest_metadata_csv, load_exclusions, read_images
from .artists import derive_artist_registry, write_artist_registry
from .report import IngestionReport, SourceStats


def _persist(
    claims: list[Claim],
    stats: SourceStats,
    store: ClaimStore,
    catalogue: Catalogue,
    report: IngestionReport,
    *,
    known_annotators: set[str],
    known_images: set[str] | None,
    tradition_of: dict[str, str] | None = None,
) -> None:
    for claim in claims:
        problems = validate_claim(
            claim, catalogue,
            known_annotators=known_annotators,
            known_images=known_images,
            tradition_of=tradition_of,
        )
        errors = [p for p in problems if p.severity.value == "ERROR"]
        if errors:
            stats.claims_rejected += 1
            report.rejections.extend(errors)
            continue
        if store.append(claim):
            stats.claims_written += 1
        else:
            stats.claims_duplicate += 1
    report.sources.append(stats)


def run_ingestion(
    *,
    project_root: Path,
    out_dir: Path,
    catalogue: Catalogue,
    registry: AnnotatorRegistry,
    run_id: str,
) -> IngestionReport:
    report = IngestionReport()
    out_dir.mkdir(parents=True, exist_ok=True)

    claim_store = ClaimStore(out_dir / "claims.jsonl")
    image_store = ImageStore(out_dir / "images.jsonl")
    known_annotators = registry.ids()

    exclusions = load_exclusions(project_root / "annotations" / "audit" / "exclusions.txt")
    if exclusions:
        report.notes.append(
            f"{len(exclusions)} image(s) are listed in the audit's exclusions "
            f"file. They are ingested and flagged `excluded=true`, never "
            f"deleted -- removing a line reinstates an image."
        )
    else:
        report.notes.append(
            "No exclusions.txt found. Phase 2's audit flagged suspects but the "
            "exclusion list has not been written yet (`--audit-apply`), so no "
            "image is currently marked excluded."
        )

    # --- 1. Catalogue metadata --------------------------------------------
    #  Read every image first. The artist registry is derived from the records
    #  themselves, so it has to exist before any artist_id claim can be
    #  validated against it.
    csv_paths = [
        p for p in (
            project_root / "metadata.csv",
            project_root / "Mughal" / "metadata" / "metadata_mughal.csv",
        ) if p.exists()
    ]

    images: list[ImageRecord] = []
    for csv_path in csv_paths:
        images.extend(read_images(csv_path, project_root=project_root,
                                  exclusions=exclusions))
    report.images_read += len(images)

    # Deduplicate across the two CSVs by image_id, keeping the first.
    seen: set[str] = set()
    unique: list[ImageRecord] = []
    for img in images:
        if img.image_id in seen:
            continue
        seen.add(img.image_id)
        unique.append(img)

    derived_artists = derive_artist_registry(unique)
    registry_path = write_artist_registry(derived_artists)
    catalogue = catalogue.with_artists(derived_artists)
    report.notes.append(
        f"{len(derived_artists)} artist(s) recognised from museum catalogue "
        f"records and written to {registry_path.name}. Attribution from "
        f"upload-site 'Artist' fields is refused: that field names the "
        f"photographer or uploader, not the painter."
    )

    # For dynamic-domain validation (currently only motif_tags): the
    # catalogue's own filing of each image's tradition, the same signal the
    # reconciler falls back to when no tradition_id claim is present yet.
    # Built here, before any claim is validated, since even the metadata pass
    # below needs it.
    tradition_of = {i.image_id: i.tradition_id for i in unique if i.tradition_id}

    for csv_path in csv_paths:
        _, claims, stats = ingest_metadata_csv(
            csv_path, catalogue,
            run_id=run_id, project_root=project_root, exclusions=exclusions,
        )
        _persist(
            claims, stats, claim_store, catalogue, report,
            known_annotators=known_annotators, known_images=None,
            tradition_of=tradition_of,
        )

    report.images_written = image_store.write(unique)
    report.images_excluded = sum(1 for i in unique if i.excluded)
    known_images = seen

    # --- 2. Phase 2 model and derived annotations --------------------------
    for path, label in (
        (project_root / "annotations" / "folk.jsonl", "annotations/folk.jsonl"),
        (project_root / "annotations" / "mughal.jsonl", "annotations/mughal.jsonl"),
    ):
        if not path.exists():
            continue
        claims, stats = ingest_flat_jsonl(
            path, catalogue, run_id=run_id, source_label=label
        )
        _persist(
            claims, stats, claim_store, catalogue, report,
            known_annotators=known_annotators, known_images=known_images,
            tradition_of=tradition_of,
        )

    # --- 3. Gold set --------------------------------------------------------
    for path, label in (
        (project_root / "annotations" / "gold" / "folk_gold.jsonl",
         "annotations/gold/folk_gold.jsonl"),
        (project_root / "annotations" / "gold" / "mughal_gold.jsonl",
         "annotations/gold/mughal_gold.jsonl"),
    ):
        if not path.exists():
            continue
        claims, stats = ingest_flat_jsonl(
            path, catalogue,
            run_id=run_id, source_label=label, force_annotator=GOLD_ANNOTATOR,
            derived_annotator=DERIVED_GOLD_ANNOTATOR,
        )
        _persist(
            claims, stats, claim_store, catalogue, report,
            known_annotators=known_annotators, known_images=known_images,
            tradition_of=tradition_of,
        )

    report.notes.append(
        "Flat Phase 2 records carry one opinion per field, so each field became "
        "exactly one claim. No disagreement was synthesised; where the model and "
        "the gold set differ, that disagreement was already present in two files "
        "that had no way to be compared."
    )
    return report
