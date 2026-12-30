"""Cleveland Museum of Art — Open Access API (free, no key).

Docs: https://openaccess-api.clevelandart.org/
Returns only CC0 / open-access works that carry a usable image.
"""
from __future__ import annotations

from typing import Iterator

from ..models import Candidate, parse_year
from .base import SourceAdapter

SEARCH_URL = "https://openaccess-api.clevelandart.org/api/artworks/"
_OPEN = {"cc0", "open access", "public domain"}


class ClevelandSource(SourceAdapter):
    name = "cleveland"

    def search(self, style_key: str, style_cfg: dict, max_candidates: int) -> Iterator[Candidate]:
        emitted = 0
        seen: set[str] = set()
        keywords = style_cfg.get("keywords", [])

        for term in style_cfg.get("queries", []):
            if emitted >= max_candidates:
                break
            data = self.http.get_json(
                SEARCH_URL,
                params={"q": term, "has_image": 1, "limit": 100, "skip": 0},
            )
            if not data or not data.get("data"):
                self.log.debug("Cleveland: no hits for '%s'", term)
                continue

            for art in data["data"]:
                if emitted >= max_candidates:
                    break
                art_id = str(art.get("id", ""))
                if not art_id or art_id in seen:
                    continue
                seen.add(art_id)

                license_status = str(art.get("share_license_status", "")).lower()
                if license_status not in _OPEN:
                    continue

                images = art.get("images") or {}
                image_url = ""
                # Prefer the "print" derivative (high-res, ~1500-3000px) over the
                # original "full" scan (can be 10000px+ and multi-tens of MB).
                # Still far above the 512px floor. "full" kept as last resort.
                for key in ("print", "web", "full"):
                    node = images.get(key)
                    if node and node.get("url"):
                        image_url = node["url"]
                        break
                if not image_url:
                    continue

                culture = art.get("culture") or []
                culture_txt = " ".join(culture) if isinstance(culture, list) else str(culture)
                haystack = " ".join([
                    str(art.get("title", "")),
                    culture_txt,
                    str(art.get("technique", "")),
                    str(art.get("type", "")),
                    str(art.get("department", "")),
                    str(art.get("tombstone", "")),
                ])
                if not self.is_relevant(haystack, keywords):
                    continue

                creators = art.get("creators") or []
                artist = creators[0].get("description", "") if creators else ""
                # Trim trailing life-dates from "Name (Indian, 1900-1970)".
                artist = artist.split("(")[0].strip()

                cand = Candidate(
                    source=self.name,
                    source_id=art_id,
                    style=style_key,
                    image_url=image_url,
                    source_url=art.get("url", ""),
                    title=str(art.get("title", "")).strip(),
                    artist=artist,
                    year_raw=str(art.get("creation_date", "")),
                    year=parse_year(str(art.get("creation_date", ""))),
                    region=culture_txt or style_cfg.get("region", ""),
                    state=style_cfg.get("state", ""),
                    country=style_cfg.get("country", ""),
                    collection=str(art.get("department", "")),
                    license="Public Domain (CC0)",
                    query_term=term,
                    notes=str(art.get("tombstone", "")),
                    raw={"technique": art.get("technique", "")},
                    **self.base_fields(),
                )
                emitted += 1
                yield cand
