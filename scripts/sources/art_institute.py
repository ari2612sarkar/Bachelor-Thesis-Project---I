"""Art Institute of Chicago — public API (free, no key).

Docs: https://api.artic.edu/docs/
Images are served via IIIF; only public-domain works are returned.
"""
from __future__ import annotations

from typing import Iterator

from ..models import Candidate, parse_year
from .base import SourceAdapter

SEARCH_URL = "https://api.artic.edu/api/v1/artworks/search"
DEFAULT_IIIF = "https://www.artic.edu/iiif/2"
# Width requested from IIIF; comfortably above the 512px minimum, still light.
IIIF_WIDTH = 1686

_FIELDS = ",".join([
    "id", "title", "artist_display", "date_display", "date_start", "date_end",
    "place_of_origin", "medium_display", "classification_title",
    "department_title", "is_public_domain", "image_id", "credit_line",
])


class ArtInstituteSource(SourceAdapter):
    name = "art_institute"

    def search(self, style_key: str, style_cfg: dict, max_candidates: int) -> Iterator[Candidate]:
        emitted = 0
        seen: set[str] = set()
        keywords = style_cfg.get("keywords", [])

        for term in style_cfg.get("queries", []):
            if emitted >= max_candidates:
                break
            data = self.http.get_json(
                SEARCH_URL,
                params={"q": term, "fields": _FIELDS, "limit": 100},
            )
            if not data or not data.get("data"):
                self.log.debug("AIC: no hits for '%s'", term)
                continue

            iiif = (data.get("config") or {}).get("iiif_url", DEFAULT_IIIF)

            for art in data["data"]:
                if emitted >= max_candidates:
                    break
                art_id = str(art.get("id", ""))
                if not art_id or art_id in seen:
                    continue
                seen.add(art_id)

                if not art.get("is_public_domain"):
                    continue
                image_id = art.get("image_id")
                if not image_id:
                    continue

                haystack = " ".join(
                    str(art.get(k, ""))
                    for k in ("title", "medium_display", "classification_title",
                              "department_title", "place_of_origin", "artist_display")
                )
                if not self.is_relevant(haystack, keywords):
                    continue

                image_url = f"{iiif}/{image_id}/full/{IIIF_WIDTH},/0/default.jpg"

                year = None
                if art.get("date_start") and art.get("date_end"):
                    try:
                        year = round((int(art["date_start"]) + int(art["date_end"])) / 2)
                    except (TypeError, ValueError):
                        year = None
                if not year:
                    year = parse_year(str(art.get("date_display", "")))

                cand = Candidate(
                    source=self.name,
                    source_id=art_id,
                    style=style_key,
                    image_url=image_url,
                    source_url=f"https://www.artic.edu/artworks/{art_id}",
                    title=str(art.get("title", "")).strip(),
                    artist=str(art.get("artist_display", "")).split("\n")[0].strip(),
                    year_raw=str(art.get("date_display", "")),
                    year=year,
                    region=str(art.get("place_of_origin", "")) or style_cfg.get("region", ""),
                    state=style_cfg.get("state", ""),
                    country=str(art.get("place_of_origin", "")) or style_cfg.get("country", ""),
                    collection=str(art.get("department_title", "")),
                    license="Public Domain (CC0)",
                    query_term=term,
                    notes=str(art.get("credit_line", "")),
                    raw={"medium": art.get("medium_display", "")},
                    **self.base_fields(),
                )
                emitted += 1
                yield cand
