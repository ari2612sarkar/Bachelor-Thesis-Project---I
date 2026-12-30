"""Data models and metadata schema for the folk-art dataset.

`Candidate` is what a source adapter yields (provenance + a downloadable image
URL). After download + quality checks + hashing it is enriched into a full
metadata row whose column order is `METADATA_FIELDS`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Canonical metadata column order for every CSV the pipeline writes.
# Superset of the fields required by the brief plus provenance/hashes.
METADATA_FIELDS: list[str] = [
    "image_id",
    "filename",
    "style",
    "substyle",
    "era",
    "artist",
    "artist_known",
    "title",
    "year",
    "estimated_year",
    "century",
    "historical_period",
    "region",
    "state",
    "country",
    "museum",
    "collection",
    "source",
    "source_type",
    "source_url",
    "image_url",
    "license",
    "authenticity",
    "resolution",
    "width",
    "height",
    "file_size",
    "format",
    "sha256",
    "phash",
    "ahash",
    "dhash",
    "download_date",
    "local_path",
    "notes",
]


@dataclass
class Candidate:
    """A single downloadable image proposed by a source adapter."""

    source: str            # adapter name, e.g. "met_museum"
    source_id: str         # unique id within that source
    style: str             # folk-art style key, e.g. "kalighat"
    image_url: str         # highest-resolution image URL available
    source_url: str = ""   # human-facing object/record page
    title: str = ""
    artist: str = ""
    year_raw: str = ""     # raw date string from the source
    year: int | None = None
    substyle: str = ""
    region: str = ""
    state: str = ""
    country: str = ""
    museum: str = ""
    collection: str = ""
    license: str = ""
    source_type: str = ""
    authenticity_hint: str = ""
    notes: str = ""
    query_term: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Stable identity used for resume / de-dup-of-record."""
        return f"{self.source}:{self.source_id}"


# ---------------------------------------------------------------------------
#  Date / period helpers
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"(1\d{3}|20\d{2})")
_CENTURY_RE = re.compile(r"(\d{1,2})(?:st|nd|rd|th)\s*century", re.IGNORECASE)


def parse_year(raw: str) -> int | None:
    """Best-effort extraction of a representative year from a date string.

    Handles plain years, ranges ("1880-1890" -> midpoint) and
    "19th century" style descriptions (-> mid-century).
    """
    if not raw:
        return None
    raw = str(raw).strip()

    years = [int(y) for y in _YEAR_RE.findall(raw)]
    if len(years) >= 2:
        return round(sum(years[:2]) / 2)
    if len(years) == 1:
        return years[0]

    m = _CENTURY_RE.search(raw)
    if m:
        c = int(m.group(1))
        # Mid-point of the century in CE, e.g. 19th century -> 1850.
        return (c - 1) * 100 + 50

    return None


def century_of(year: int | None) -> str:
    if not year:
        return ""
    c = (year - 1) // 100 + 1
    suffix = "th"
    if c % 100 not in (11, 12, 13):
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(c % 10, "th")
    return f"{c}{suffix} century"


def historical_period(year: int | None) -> str:
    """Coarse Indian-context period label for a year."""
    if not year:
        return ""
    if year < 1526:
        return "Pre-Mughal / Early"
    if year < 1757:
        return "Mughal era"
    if year < 1858:
        return "East India Company / Late Mughal"
    if year < 1947:
        return "British colonial"
    return "Post-Independence"


def classify_era(year: int | None, *, before: int, unknown_bucket: str) -> str:
    """historical vs modern bucket for era-split styles."""
    if year is None:
        return unknown_bucket
    return "historical" if year <= before else "modern"
