"""Abstract base class shared by all source adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

from ..downloader import Downloader
from ..logging_setup import get_logger
from ..models import Candidate


class SourceAdapter(ABC):
    """Turns a folk-art style query into downloadable, provenance-tagged items.

    Concrete adapters implement `search`. They must NOT download the image
    bytes themselves — they only resolve the highest-resolution image URL and
    fill in as much metadata as the source exposes. The pipeline handles the
    download, filtering, hashing and persistence.
    """

    #: adapter key, must match the key used in config.yaml `sources:`
    name: str = "base"

    def __init__(self, downloader: Downloader, source_cfg: dict):
        self.http = downloader
        self.cfg = source_cfg
        self.log = get_logger(self.name)

    @abstractmethod
    def search(self, style_key: str, style_cfg: dict, max_candidates: int) -> Iterator[Candidate]:
        """Yield up to `max_candidates` relevant candidates for one style."""
        raise NotImplementedError

    # -- shared helpers ----------------------------------------------------
    @staticmethod
    def is_relevant(text: str, keywords: list[str]) -> bool:
        """True if any style keyword appears in `text` (case-insensitive)."""
        if not keywords:
            return True
        low = (text or "").lower()
        return any(k.lower() in low for k in keywords)

    def base_fields(self) -> dict:
        """Provenance defaults pulled from the source's config block.

        Does NOT include `source` — adapters pass that explicitly as the first
        Candidate argument, so keeping it out avoids a duplicate-kwarg clash.
        """
        return {
            "source_type": self.cfg.get("source_type", "unknown"),
            "museum": self.cfg.get("museum", ""),
            "authenticity_hint": self.cfg.get("authenticity", ""),
        }
