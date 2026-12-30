"""Ingesting Phase 1 catalogue metadata into ImageRecords and METADATA claims.

The delicate part is dates. Phase 1's ``year`` column means two different things
depending on the source: for a museum record it is the curator's date for the
artwork, and for a Wikimedia Commons record it is when someone uploaded a
photograph. 192 of 369 rows are the second kind, and some of them say 2025 or
2026.

So this module never copies ``year`` into ``estimated_year`` without first
establishing where the date came from. A Commons row produces
``date_source = FILE_UPLOAD_DATE``, ``temporal_confidence = 0.0`` and no
``estimated_year`` at all. The row stays in the dataset and stays usable for
every other purpose; it simply cannot contaminate temporal analysis.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ..catalogue.loader import Catalogue
from ..models.claim import Claim, content_run_id
from ..models.enums import AnnotatorType, DateSource, Method
from ..models.image import ImageRecord
from .report import SourceStats

ANNOTATOR_ID = "phase1-metadata@v1"

#: Sources whose date field describes the artwork. Everything else is treated
#: as describing the file, which is the safe default: a mistake in this
#: direction loses a date, a mistake the other way invents one.
ARTWORK_DATE_SOURCES = frozenset({"met_museum", "cleveland", "art_institute",
                                  "va_museum", "smithsonian"})

MUSEUM_SOURCES = ARTWORK_DATE_SOURCES

#: `source_type` strings that denote a curated catalogue rather than a
#: user-upload repository.
MUSEUM_SOURCE_TYPES = frozenset({"official museum api", "museum", "museum api"})

#: Names that are certainly not a painter. Phase 1's folk collector already
#: refused to record a Commons "Artist" as the artwork's creator, for the good
#: reason that the field holds the photographer or uploader. The Mughal
#: collector did not apply that rule: 354 of its 365 rows carry
#: artist_known=True while 361 come from Commons, so its "artists" include
#: SpeakingArch, sailko and TheSanDiegoMuseumofArtCollection.
#:
#: Rather than curate a blocklist of usernames -- which would be endless and
#: would still admit the ones nobody recognised -- attribution is accepted only
#: from a museum catalogue. These patterns catch the remainder.
NON_ARTIST_PATTERNS = (
    "unknown", "anonymous", "author", "photographer", "uploader",
    "collection", "museum", "commons", "patron:", "after ", "attributed to workshop",
)

CENTURY_TO_PERIOD = {
    "15th century": "pre-16th-century",
    "16th century": "16th-century",
    "17th century": "17th-century",
    "18th century": "18th-century",
    "19th century": "19th-century",
    "20th century": "late-20th-century",
    "21st century": "21st-century",
}

AUTHENTICITY_TO_PROVENANCE = {
    "high": "strong",
    "medium": "weak",
    "low": "none",
}


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(text).strip().lower()).strip("-")
    return s or "unknown"


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _int_or_none(value: Any) -> int | None:
    v = _clean(value)
    if v is None:
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def load_exclusions(path: Path) -> dict[str, str]:
    """image_id -> reason, from the audit's exclusions file.

    An excluded image is flagged, never removed: Phase 2's audit was explicit
    that deleting a line reinstates an image and that no Phase 1 artefact is
    touched. The same discipline applies here.
    """
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        out[parts[0]] = parts[1].strip() if len(parts) > 1 else "listed in exclusions.txt"
    return out


def _date_source_for(source: str | None, year: int | None) -> DateSource:
    src = (source or "").strip().lower()
    if src in ARTWORK_DATE_SOURCES:
        return DateSource.CATALOGUE_DATE if year is not None else DateSource.UNKNOWN
    if year is not None:
        # Commons and anything else unrecognised: the date describes the file.
        return DateSource.FILE_UPLOAD_DATE
    return DateSource.UNKNOWN


def _temporal_bucket(year: int | None, date_source: DateSource) -> str | None:
    """A bucket only where a date about the artwork exists.

    Returning None means no claim is made at all, which is deliberately
    different from claiming 'unknown'. "Nobody could tell" and "nobody looked"
    are distinct facts and the resolver reports them differently.
    """
    if date_source not in {DateSource.CATALOGUE_DATE, DateSource.INSCRIPTION,
                           DateSource.SCHOLARLY_SOURCE} or year is None:
        return None
    now = datetime.now(timezone.utc).year
    if year < 1800:
        return "pre-1800"
    if year <= now - 50:
        return "fifty-plus-years"
    return None


def is_museum_record(row: dict[str, Any]) -> bool:
    """Whether this row came from a curated catalogue rather than an upload site."""
    src = str(_clean(row.get("source")) or "").strip().lower()
    stype = str(_clean(row.get("source_type")) or "").strip().lower()
    return src in MUSEUM_SOURCES or stype in MUSEUM_SOURCE_TYPES


def artist_id_for(row: dict[str, Any]) -> str:
    """The artwork's creator, or 'unknown'.

    Three conditions, all required. The source must be a museum catalogue,
    because a Commons "Artist" field names whoever took or uploaded the
    photograph. The row must assert artist_known. And the name must not read as
    a placeholder.

    Erring toward 'unknown' is the right asymmetry here: an unrecorded artist
    costs a little coverage, while a photographer recorded as a painter
    contaminates every artist-similarity result computed afterwards.
    """
    artist = _clean(row.get("artist"))
    if not artist:
        return "unknown"
    known = str(_clean(row.get("artist_known")) or "").strip().lower() in {"true", "1", "yes"}
    if not known or not is_museum_record(row):
        return "unknown"
    lowered = str(artist).lower()
    if any(pat in lowered for pat in NON_ARTIST_PATTERNS):
        return "unknown"
    return slugify(artist)


#: Directories searched for an image whose CSV has no local_path column. The
#: Mughal collector recorded filenames but not paths; rather than teach the
#: engine that collector's layout, the file is located once and the resolved
#: path stored, so a later change of layout is a re-ingest and not a code edit.
IMAGE_SEARCH_ROOTS = ("dataset", "Mughal/dataset")

_PATH_INDEX: dict[Path, dict[str, str]] = {}


def _filename_index(project_root: Path) -> dict[str, str]:
    """filename -> project-relative path, built once per root."""
    key = project_root.resolve()
    if key in _PATH_INDEX:
        return _PATH_INDEX[key]
    index: dict[str, str] = {}
    for rel in IMAGE_SEARCH_ROOTS:
        base = project_root / rel
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file():
                index.setdefault(path.name, path.relative_to(project_root).as_posix())
    _PATH_INDEX[key] = index
    return index


def image_from_row(row: dict[str, Any], *, project_root: Path) -> ImageRecord:
    local = _clean(row.get("local_path"))
    filename = _clean(row.get("filename"))
    if local:
        local = str(local)
    elif filename:
        local = _filename_index(project_root).get(str(filename))
    return ImageRecord(
        image_id=str(row["image_id"]),
        filename=_clean(row.get("filename")),
        local_path=local,
        tradition_id=slugify(_clean(row.get("style")) or "unknown"),
        artist_id=artist_id_for(row),
        source=_clean(row.get("source")),
        source_type=_clean(row.get("source_type")),
        source_url=_clean(row.get("source_url")),
        museum=_clean(row.get("museum")),
        collection=_clean(row.get("collection")),
        license=_clean(row.get("license")),
        title=_clean(row.get("title")),
        width=_int_or_none(row.get("width")),
        height=_int_or_none(row.get("height")),
        file_size=_int_or_none(row.get("file_size")),
        format=_clean(row.get("format")),
        sha256=_clean(row.get("sha256")),
        phash=_clean(row.get("phash")),
        ahash=_clean(row.get("ahash")),
        dhash=_clean(row.get("dhash")),
    )


def claims_from_row(
    row: dict[str, Any],
    image: ImageRecord,
    catalogue: Catalogue,
    *,
    run_id: str,
    source_label: str = "metadata_csv",
    stats: SourceStats | None = None,
) -> list[Claim]:
    """Build METADATA claims for one catalogue row.

    ``run_id`` is accepted for call-site compatibility but is NOT what ends up
    on the claim: ingesting a CSV row is a deterministic replay of a fixed
    file, not a new observation, so each claim's ``run_id`` is instead derived
    from ``content_run_id(source_label, image_id, field, value, annotator)``.
    Re-ingesting the same row -- from this call or a later one, whatever
    ``run_id`` the caller happens to pass -- reproduces the same content
    run_id, hence the same claim_id, and the append-only store's dedup makes
    the repeat a true no-op instead of a second, weight-inflating assertion of
    the same fact.
    """
    out: list[Claim] = []
    source = _clean(row.get("source"))
    year = _int_or_none(row.get("year")) or _int_or_none(row.get("estimated_year"))
    date_source = _date_source_for(source, year)

    def add(field: str, value: Any, *, evidence: str | None = None,
            confidence: float | None = None) -> None:
        if value is None:
            return
        if catalogue.spec(field) is None:
            if stats:
                stats.note_unmapped(field)
            return
        out.append(Claim(
            image_id=image.image_id,
            field=field,
            value=value,
            confidence=confidence,
            evidence=evidence,
            method=Method.METADATA.value,
            annotator_id=ANNOTATOR_ID,
            annotator_type=AnnotatorType.CATALOGUE.value,
            run_id=content_run_id(source_label, image.image_id, field, value,
                                  ANNOTATOR_ID),
        ))

    catalogue_ref = f"{source or 'unknown source'} record {image.source_url or ''}".strip()

    # --- tradition and attribution -----------------------------------------
    if image.tradition_id in catalogue.traditions:
        add("tradition_id", image.tradition_id,
            evidence=f"filed under this tradition by {catalogue_ref}")
        add("claimed_tradition", image.tradition_id,
            evidence=f"asserted by {catalogue_ref}")
    if image.artist_id and image.artist_id != "unknown":
        if image.artist_id in catalogue.artists:
            add("artist_id", image.artist_id,
                evidence=f"attributed by {catalogue_ref} (museum catalogue "
                         f"attribution; upload-site 'artist' fields are refused)")
        elif stats:
            stats.note_unmapped(f"artist_id:{image.artist_id} (not in registry)")

    # --- temporal -----------------------------------------------------------
    add("date_source", date_source.value,
        evidence=(
            f"source is {source!r}; its date field describes the artwork"
            if date_source is DateSource.CATALOGUE_DATE
            else f"source is {source!r}; its date field describes the uploaded "
                 f"file, not the artwork"
        ))

    if date_source is DateSource.CATALOGUE_DATE and year is not None:
        add("estimated_year", year, confidence=0.7,
            evidence=f"catalogue date from {catalogue_ref}")
        add("temporal_confidence", 0.7,
            evidence="a curatorial date, but often a range or a century rather "
                     "than a precise year")
        period = CENTURY_TO_PERIOD.get(str(_clean(row.get("century")) or "").lower())
        add("historical_period", period, confidence=0.7,
            evidence=f"derived from catalogue century {_clean(row.get('century'))!r}")
        bucket = _temporal_bucket(year, date_source)
        add("temporal_bucket", bucket, confidence=0.7,
            evidence=f"derived from catalogue year {year}")
    elif date_source is DateSource.FILE_UPLOAD_DATE:
        add("temporal_confidence", 0.0,
            evidence=(
                f"the only date available is the file's upload date "
                f"({year}); it is evidence about a photograph, not about the "
                f"artwork, so no estimated_year is claimed"
            ))

    # --- cultural / provenance ---------------------------------------------
    add("source_context",
        "museum-collection" if is_museum_record(row) else "online-repository",
        evidence=f"collected from {source!r} by the Phase 1 pipeline")

    region = _clean(row.get("region")) or _clean(row.get("state"))
    add("geographic_context", str(region) if region else None,
        evidence=f"region recorded by {catalogue_ref}")

    auth = str(_clean(row.get("authenticity")) or "").lower()
    add("provenance_strength", AUTHENTICITY_TO_PROVENANCE.get(auth),
        evidence=(
            f"Phase 1 graded provenance {auth!r} from the source's trust tier. "
            f"This describes documentation, not the artwork."
        ))

    return out


def read_images(
    csv_path: Path,
    *,
    project_root: Path,
    exclusions: dict[str, str] | None = None,
) -> list[ImageRecord]:
    """First pass: ImageRecords only.

    Separate from claim building because the artist registry is derived from
    these records and must exist before any artist_id claim can be validated
    against it.
    """
    exclusions = exclusions or {}
    df = pd.read_csv(csv_path)
    df = df.where(pd.notna(df), None)

    out: list[ImageRecord] = []
    seen: set[str] = set()
    for raw in df.to_dict(orient="records"):
        if not raw.get("image_id"):
            continue
        image_id = str(raw["image_id"])
        if image_id in seen:
            continue
        seen.add(image_id)
        image = image_from_row(raw, project_root=project_root)
        if image_id in exclusions:
            image = image.model_copy(update={
                "excluded": True, "exclusion_reason": exclusions[image_id],
            })
        out.append(image)
    return out


def ingest_metadata_csv(
    csv_path: Path,
    catalogue: Catalogue,
    *,
    run_id: str,
    project_root: Path,
    exclusions: dict[str, str] | None = None,
) -> tuple[list[ImageRecord], list[Claim], SourceStats]:
    """Ingest one Phase 1 catalogue CSV into ImageRecords and METADATA claims.

    ``run_id`` is accepted for call-site compatibility only -- see
    ``claims_from_row``'s docstring for why claim identity is content-derived
    instead. Two calls against the same unchanged file, whatever run_id they
    are given, produce byte-identical claims.
    """
    stats = SourceStats(source=csv_path.name, annotator_id=ANNOTATOR_ID)
    exclusions = exclusions or {}

    df = pd.read_csv(csv_path)
    df = df.where(pd.notna(df), None)

    images: list[ImageRecord] = []
    claims: list[Claim] = []
    seen: set[str] = set()

    for raw in df.to_dict(orient="records"):
        if not raw.get("image_id"):
            stats.records_skipped += 1
            continue
        image_id = str(raw["image_id"])
        if image_id in seen:
            # A duplicate image_id in the source CSV. Skipped rather than
            # merged: silently merging two rows would hide a Phase 1 bug.
            stats.records_skipped += 1
            continue
        seen.add(image_id)
        stats.records_read += 1

        image = image_from_row(raw, project_root=project_root)
        if image_id in exclusions:
            image = image.model_copy(update={
                "excluded": True, "exclusion_reason": exclusions[image_id],
            })
        images.append(image)

        row_claims = claims_from_row(
            raw, image, catalogue, run_id=run_id,
            source_label=csv_path.name, stats=stats,
        )
        stats.claims_built += len(row_claims)
        stats.fields_seen.update(c.field for c in row_claims)
        claims.extend(row_claims)

    return images, claims, stats
