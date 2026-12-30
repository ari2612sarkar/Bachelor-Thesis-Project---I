"""Victoria and Albert Museum (V&A) — public collections API v2 (free, no key).

Docs: https://developers.vam.ac.uk/
The V&A collection is NOT blanket-CC0, so — unlike the Met/Cleveland/AIC
open-access adapters — this source is restricted to **out-of-copyright works
produced before `public_domain_before`** (default 1900). Those are in the public
domain by age, which keeps the dataset's licensing defensible while adding
high-authenticity *historical* folk art (and some named artists), strengthening
the collection's coverage of the 19th century.

V&A search is fuzzy (a "Warli" query returns thousands of unrelated prints), so
each candidate's rich detail record is fetched and the style keyword must appear
in it (objectType / titles / categories / styles / description) before the item
is accepted.
"""
from __future__ import annotations

import json
from typing import Iterator

from ..models import Candidate, parse_year
from .base import SourceAdapter

SEARCH_URL = "https://api.vam.ac.uk/v2/objects/search"
OBJECT_URL = "https://api.vam.ac.uk/v2/object/{sn}"
ITEM_PAGE = "https://collections.vam.ac.uk/item/{sn}/"
IIIF_TEMPLATE = "https://framemark.vam.ac.uk/collections/{img}/full/!2200,2200/0/default.jpg"

# Cap detail fetches per query term (each candidate needs one) so a fuzzy term
# doesn't trigger thousands of requests. Relevant hits cluster near the top.
_MAX_DETAIL_FETCHES_PER_TERM = 40

# Relevance haystack uses only the object's *identity* fields — its own style,
# type, title, categories and technique — NOT free-text description/history.
# This is deliberate: V&A's historical Indian holdings include Mughal/Rajput
# court paintings that *depict* tribal communities (a Gond queen, a Bhil hunt)
# but are not in the folk-art style. Those mention the community only in the
# description, so keying on identity fields keeps genuine in-style works
# (Kalamkari textiles, Kalighat drawings) and drops subject-not-style pieces.
_HAYSTACK_FIELDS = (
    "objectType", "titles", "categories", "styles", "materialsAndTechniques",
)


class VAMuseumSource(SourceAdapter):
    name = "va_museum"

    def __init__(self, downloader, source_cfg):
        super().__init__(downloader, source_cfg)
        self.pd_before = int(source_cfg.get("public_domain_before", 1900))
        # Restrict to styles whose pre-1900 V&A holdings are genuinely in-style
        # (technique/school-defined). Empty list => all styles allowed.
        self.styles_allow = set(source_cfg.get("styles_allow") or [])

    def search(self, style_key: str, style_cfg: dict, max_candidates: int) -> Iterator[Candidate]:
        if self.styles_allow and style_key not in self.styles_allow:
            self.log.debug("V&A: style '%s' not in allowlist — skipping.", style_key)
            return

        emitted = 0
        seen: set[str] = set()
        keywords = style_cfg.get("keywords", [])
        cap = min(max_candidates, _MAX_DETAIL_FETCHES_PER_TERM)

        for term in style_cfg.get("queries", []):
            if emitted >= max_candidates:
                break
            data = self.http.get_json(SEARCH_URL, params={
                "q": term,
                "page_size": 100,
                "images_exist": 1,
                "year_made_to": self.pd_before - 1,   # out-of-copyright by age
            })
            records = (data or {}).get("records") or []
            if not records:
                self.log.debug("V&A: no pre-%d hits for '%s'", self.pd_before, term)
                continue

            inspected = 0
            for rec in records:
                if emitted >= max_candidates or inspected >= cap:
                    break
                sn = rec.get("systemNumber")
                if not sn or sn in seen:
                    continue
                seen.add(sn)
                inspected += 1

                image_url = self._image_url(rec)
                if not image_url:
                    continue

                detail = self.http.get_json(OBJECT_URL.format(sn=sn)) or {}
                record = detail.get("record", {})
                haystack = self._haystack(rec, record)
                if not self.is_relevant(haystack, keywords):
                    continue

                maker = (rec.get("_primaryMaker") or {}).get("name", "").strip()
                if maker.lower() in ("unknown", "unknown maker", ""):
                    maker = ""
                place = rec.get("_primaryPlace", "") or _first_place(record)
                date_raw = rec.get("_primaryDate", "") or _first_date(record)

                cand = Candidate(
                    source=self.name,
                    source_id=str(sn),
                    style=style_key,
                    image_url=image_url,
                    source_url=ITEM_PAGE.format(sn=sn),
                    title=(rec.get("_primaryTitle") or record.get("briefDescription", "")).strip(),
                    artist=maker,
                    year_raw=date_raw,
                    year=parse_year(date_raw),
                    region=place or style_cfg.get("region", ""),
                    state=style_cfg.get("state", ""),
                    country=style_cfg.get("country", ""),
                    collection=rec.get("objectType", ""),
                    license="Public domain — out of copyright (produced pre-%d; V&A collection)" % self.pd_before,
                    query_term=term,
                    notes="Image courtesy of the Victoria and Albert Museum, London",
                    raw={"styles": record.get("styles", [])},
                    **self.base_fields(),
                )
                emitted += 1
                yield cand

    # ------------------------------------------------------------------
    def _image_url(self, rec: dict) -> str:
        base = (rec.get("_images") or {}).get("_iiif_image_base_url", "")
        if base:
            return base.rstrip("/") + "/full/!2200,2200/0/default.jpg"
        img = rec.get("_primaryImageId")
        return IIIF_TEMPLATE.format(img=img) if img else ""

    @staticmethod
    def _haystack(rec: dict, record: dict) -> str:
        parts = [str(rec.get("_primaryTitle", "")), str(rec.get("objectType", "")),
                 str(rec.get("_primaryPlace", ""))]
        for f in _HAYSTACK_FIELDS:
            v = record.get(f)
            if v:
                parts.append(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
        return " ".join(parts)


def _first_place(record: dict) -> str:
    places = record.get("placesOfOrigin") or []
    if places and isinstance(places[0], dict):
        return (places[0].get("place") or {}).get("text", "")
    return ""


def _first_date(record: dict) -> str:
    dates = record.get("productionDates") or []
    if dates and isinstance(dates[0], dict):
        return (dates[0].get("date") or {}).get("text", "")
    return ""
