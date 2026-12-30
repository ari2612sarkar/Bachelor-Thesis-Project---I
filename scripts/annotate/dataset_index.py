"""Resolve Phase 1 metadata into a single annotatable image index.

The two collections were built by separate pipelines and have different CSV
schemas: the folk-art master CSV carries ``local_path``/``era``/``phash``, while
``metadata_mughal.csv`` has neither a path column nor an era split (every Mughal
image sits under ``dataset/mughal/historical/``) and names its hash column
``image_hash``. This module hides that difference behind one ``ImageRecord`` so
nothing downstream has to know which collection a row came from.

Provenance fields are *copied, never re-derived* — Phase 1 is the authority for
them (design rule R2: deterministic before probabilistic).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..logging_setup import get_logger

log = get_logger("annotate.index")

# Tradition keys. `folk` = the 11 village/tribal styles, `court` = Mughal
# atelier painting. Kept as data (not a bool) so a third tradition can be added.
TRADITION_FOLK = "folk"
TRADITION_COURT = "court"


@dataclass
class ImageRecord:
    """One annotatable image plus the Phase 1 provenance we trust."""

    image_id: str
    filename: str
    abs_path: Path
    tradition: str
    style: str

    substyle: str = ""
    era: str = ""
    year: str = ""
    century: str = ""
    historical_period: str = ""
    region: str = ""
    state: str = ""
    country: str = ""
    museum: str = ""
    collection: str = ""
    title: str = ""
    artist: str = ""
    artist_known: str = ""
    source: str = ""
    source_type: str = ""
    source_url: str = ""
    license: str = ""
    authenticity: str = ""
    phash: str = ""
    width: str = ""
    height: str = ""

    #: Populated only when the file named by the metadata is missing on disk.
    missing: bool = False

    @property
    def key(self) -> str:
        """Stable identity used for resume and for joining annotation tables."""
        return f"{self.tradition}:{self.image_id}"

    def provenance(self) -> dict[str, str]:
        """Section A of the annotation schema — copied verbatim from Phase 1."""
        return {
            "image_id": self.image_id,
            "filename": self.filename,
            "local_path": self.abs_path.as_posix(),
            "tradition": self.tradition,
            "style": self.style,
            "substyle": self.substyle,
            "era": self.era,
            "year": self.year,
            "century": self.century,
            "historical_period": self.historical_period,
            "region": self.region,
            "state": self.state,
            "country": self.country,
            "museum": self.museum,
            "collection": self.collection,
            "title": self.title,
            "artist": self.artist,
            "source": self.source,
            "source_url": self.source_url,
            "license": self.license,
            "authenticity": self.authenticity,
            "phash": self.phash,
        }


@dataclass
class IndexReport:
    """Pre-flight result: what resolved, what did not, what is unreferenced."""

    records: list[ImageRecord] = field(default_factory=list)
    missing_files: list[ImageRecord] = field(default_factory=list)
    orphan_files: list[Path] = field(default_factory=list)
    duplicate_ids: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing_files or self.duplicate_ids)

    def counts_by_style(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self.records:
            counts[r.style] = counts.get(r.style, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Read-as-string then blank out NaN, so no field is ever the float nan."""
    return df.astype(str).replace({"nan": "", "None": "", "<NA>": ""}).fillna("")


def _get(row: dict, *names: str) -> str:
    """First non-empty value among `names` — absorbs the schema drift."""
    for n in names:
        v = str(row.get(n, "") or "").strip()
        if v:
            return v
    return ""


def load_folk(project_root: Path) -> IndexReport:
    """Index the 11-style folk-art collection from the root ``metadata.csv``."""
    root = Path(project_root)
    csv_path = root / "metadata.csv"
    dataset_dir = root / "dataset"
    return _load(
        csv_path=csv_path,
        dataset_dir=dataset_dir,
        tradition=TRADITION_FOLK,
        project_root=root,
        # Folk rows carry an explicit dataset-relative path.
        path_resolver=lambda row, _root: _folk_path(row, root),
    )


def load_mughal(project_root: Path) -> IndexReport:
    """Index the Mughal collection from ``Mughal/metadata/metadata_mughal.csv``.

    That CSV has no path column and no era split — every file lives in
    ``Mughal/dataset/mughal/historical/`` — so the path is reconstructed from
    the filename.
    """
    root = Path(project_root)
    base = root / "Mughal"
    csv_path = base / "metadata" / "metadata_mughal.csv"
    dataset_dir = base / "dataset"
    return _load(
        csv_path=csv_path,
        dataset_dir=dataset_dir,
        tradition=TRADITION_COURT,
        project_root=root,
        path_resolver=lambda row, _root: _mughal_path(row, base),
    )


def _folk_path(row: dict, root: Path) -> Path:
    rel = _get(row, "local_path")
    if rel:
        return (root / rel).resolve()
    # Fallback: dataset/<style>/[era/]<filename>
    style, fname, era = _get(row, "style"), _get(row, "filename"), _get(row, "era")
    base = root / "dataset" / style
    return ((base / era / fname) if era else (base / fname)).resolve()


def _mughal_path(row: dict, base: Path) -> Path:
    fname = _get(row, "filename")
    style = _get(row, "style") or "mughal"
    era = _get(row, "era") or "historical"
    return (base / "dataset" / style / era / fname).resolve()


def _load(
    *,
    csv_path: Path,
    dataset_dir: Path,
    tradition: str,
    project_root: Path,
    path_resolver,
) -> IndexReport:
    report = IndexReport()

    if not csv_path.exists():
        log.error("Metadata CSV not found: %s", csv_path)
        return report

    df = _clean(pd.read_csv(csv_path, dtype=str))
    log.info("%s: read %d rows from %s", tradition, len(df), csv_path.name)

    seen_ids: set[str] = set()
    referenced: set[Path] = set()

    for row in df.to_dict("records"):
        image_id = _get(row, "image_id")
        if not image_id:
            continue
        if image_id in seen_ids:
            report.duplicate_ids.append(image_id)
            continue
        seen_ids.add(image_id)

        path = path_resolver(row, project_root)
        referenced.add(path)

        rec = ImageRecord(
            image_id=image_id,
            filename=_get(row, "filename"),
            abs_path=path,
            tradition=tradition,
            # Normalised to lower case: metadata_mughal.csv stores "Mughal"
            # while vocab/styles.yaml (and config.yaml) key it "mughal". Without
            # this, every court image would silently get an empty canon block
            # and be prompted with no style context at all — precisely the
            # failure mode design rule R1 exists to prevent.
            style=_get(row, "style").lower(),
            substyle=_get(row, "substyle"),
            # Mughal rows have no era column; they are all historical.
            era=_get(row, "era") or ("historical" if tradition == TRADITION_COURT else ""),
            year=_get(row, "year", "estimated_year"),
            century=_get(row, "century"),
            historical_period=_get(row, "historical_period"),
            region=_get(row, "region"),
            state=_get(row, "state"),
            country=_get(row, "country"),
            museum=_get(row, "museum"),
            collection=_get(row, "collection"),
            title=_get(row, "title"),
            artist=_get(row, "artist"),
            artist_known=_get(row, "artist_known"),
            source=_get(row, "source", "source_type"),
            source_type=_get(row, "source_type"),
            source_url=_get(row, "source_url"),
            license=_get(row, "license"),
            authenticity=_get(row, "authenticity"),
            # Folk CSV: `phash`. Mughal CSV: `image_hash`.
            phash=_get(row, "phash", "image_hash"),
            width=_get(row, "width"),
            height=_get(row, "height"),
            missing=not path.exists(),
        )

        if rec.missing:
            report.missing_files.append(rec)
        else:
            report.records.append(rec)

    # Files present on disk that no metadata row points at.
    if dataset_dir.exists():
        for f in dataset_dir.rglob("*"):
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}:
                if f.resolve() not in referenced:
                    report.orphan_files.append(f)

    log.info(
        "%s: %d annotatable, %d missing, %d orphan, %d duplicate ids",
        tradition,
        len(report.records),
        len(report.missing_files),
        len(report.orphan_files),
        len(report.duplicate_ids),
    )
    return report


def load_all(project_root: Path) -> dict[str, IndexReport]:
    """Both collections, keyed by tradition."""
    return {
        TRADITION_FOLK: load_folk(project_root),
        TRADITION_COURT: load_mughal(project_root),
    }
