"""Authenticity scoring — maps source reliability to High / Medium / Low.

Rules follow the brief:
    Government / official museum collection  -> High
    Official artist / artisan organisation   -> High
    Research paper / academic repository     -> High
    Wikimedia Commons (with cited source)    -> Medium
    Unknown / uncited                        -> Low
"""
from __future__ import annotations

from .models import Candidate

_ORDER = {"High": 3, "Medium": 2, "Low": 1, "": 0}


def score(cand: Candidate, source_cfg: dict) -> str:
    """Return the authenticity grade for a candidate.

    Starts from the source's configured baseline, then applies evidence-based
    adjustments (e.g. a Commons file with no cited origin drops to Low).
    """
    base = source_cfg.get("authenticity", "Low")
    source_type = source_cfg.get("source_type", "unknown")

    if source_type == "museum":
        # Trusted institutional collection.
        return "High"

    if source_type in ("research", "academic"):
        return "High"

    if source_type == "commons":
        # Medium only when an original source is credited, else Low.
        credited = bool(cand.raw.get("_source_credited"))
        return "Medium" if credited else "Low"

    if source_type in ("artist", "artisan_org", "government"):
        return "High"

    return base if base in _ORDER else "Low"


def rank(grade: str) -> int:
    """Numeric rank so High-authenticity records can be preferred on ties."""
    return _ORDER.get(grade, 0)
