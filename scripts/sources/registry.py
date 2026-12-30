"""Maps a source key from config.yaml to its adapter class.

To add a source: implement a SourceAdapter subclass in this package, import it
here, and register it in `_ADAPTERS`. Then enable it in config.yaml.
"""
from __future__ import annotations

from ..downloader import Downloader
from ..logging_setup import get_logger
from .art_institute import ArtInstituteSource
from .base import SourceAdapter
from .cleveland import ClevelandSource
from .met_museum import MetMuseumSource
from .smithsonian import SmithsonianSource
from .va_museum import VAMuseumSource
from .wikimedia import WikimediaSource

log = get_logger("registry")

_ADAPTERS: dict[str, type[SourceAdapter]] = {
    MetMuseumSource.name: MetMuseumSource,
    ClevelandSource.name: ClevelandSource,
    ArtInstituteSource.name: ArtInstituteSource,
    SmithsonianSource.name: SmithsonianSource,
    VAMuseumSource.name: VAMuseumSource,
    WikimediaSource.name: WikimediaSource,
}


def build_enabled_sources(sources_cfg: dict, downloader: Downloader) -> list[SourceAdapter]:
    """Instantiate every enabled, known source adapter (priority order)."""
    adapters: list[SourceAdapter] = []
    # Sort by star rating desc so trusted museums are queried first.
    ordered = sorted(
        sources_cfg.items(),
        key=lambda kv: kv[1].get("stars", 0),
        reverse=True,
    )
    for key, cfg in ordered:
        if not cfg.get("enabled"):
            continue
        cls = _ADAPTERS.get(key)
        if cls is None:
            log.warning("Unknown source '%s' in config — no adapter registered.", key)
            continue
        adapters.append(cls(downloader, cfg))
        log.info("Enabled source: %s (stars=%d)", key, cfg.get("stars", 0))
    return adapters
