"""Metropolitan Museum of Art — Open Access API (free, no key).

Docs: https://metmuseum.github.io/
Only public-domain (CC0) objects that carry a primary image are returned.
"""
from __future__ import annotations

from typing import Iterator

from ..models import Candidate, parse_year
from .base import SourceAdapter

SEARCH_URL = "https://collectionapi.metmuseum.org/public/collection/v1/search"
OBJECT_URL = "https://collectionapi.metmuseum.org/public/collection/v1/objects/{id}"

# Met search is fuzzy and can return hundreds of loosely-matching object IDs for
# rare terms. Since each ID needs a separate detail fetch, cap how many of the
# (relevance-ordered) IDs we inspect per query term to keep runtime bounded.
# Relevant Met results cluster at the top of the ranking, so a modest cap keeps
# nearly all real hits while cutting a lot of wasted detail fetches.
_MAX_DETAIL_FETCHES_PER_TERM = 25


class MetMuseumSource(SourceAdapter):
    name = "met_museum"

    def search(self, style_key: str, style_cfg: dict, max_candidates: int) -> Iterator[Candidate]:
        seen_ids: set[int] = set()
        emitted = 0
        keywords = style_cfg.get("keywords", [])

        for term in style_cfg.get("queries", []):
            if emitted >= max_candidates:
                break
            data = self.http.get_json(SEARCH_URL, params={"q": term, "hasImages": "true"})
            if not data or not data.get("objectIDs"):
                self.log.debug("Met: no hits for '%s'", term)
                continue

            inspected = 0
            for obj_id in data["objectIDs"]:
                if emitted >= max_candidates or inspected >= _MAX_DETAIL_FETCHES_PER_TERM:
                    break
                if obj_id in seen_ids:
                    continue
                seen_ids.add(obj_id)
                inspected += 1

                obj = self.http.get_json(OBJECT_URL.format(id=obj_id))
                if not obj:
                    continue

                image_url = obj.get("primaryImage") or ""
                if not image_url or not obj.get("isPublicDomain"):
                    continue

                haystack = " ".join(
                    str(obj.get(k, ""))
                    for k in ("title", "culture", "medium", "classification",
                              "department", "objectName", "creditLine", "country", "region")
                )
                if not self.is_relevant(haystack, keywords):
                    continue

                year = None
                if obj.get("objectBeginDate") and obj.get("objectEndDate"):
                    try:
                        year = round((int(obj["objectBeginDate"]) + int(obj["objectEndDate"])) / 2)
                    except (TypeError, ValueError):
                        year = None
                if not year:
                    year = parse_year(obj.get("objectDate", ""))

                artist = obj.get("artistDisplayName", "").strip()
                cand = Candidate(
                    source=self.name,
                    source_id=str(obj_id),
                    style=style_key,
                    image_url=image_url,
                    source_url=obj.get("objectURL", ""),
                    title=obj.get("title", "").strip(),
                    artist=artist,
                    year_raw=obj.get("objectDate", ""),
                    year=year,
                    region=obj.get("region", "") or style_cfg.get("region", ""),
                    state=style_cfg.get("state", ""),
                    country=obj.get("country", "") or style_cfg.get("country", ""),
                    collection=obj.get("department", ""),
                    license="Public Domain (CC0)",
                    query_term=term,
                    notes=obj.get("creditLine", ""),
                    raw={"culture": obj.get("culture", ""), "medium": obj.get("medium", "")},
                    **self.base_fields(),
                )
                emitted += 1
                yield cand
