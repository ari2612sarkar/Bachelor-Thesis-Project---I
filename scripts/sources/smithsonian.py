"""Smithsonian Institution — Open Access API (free key required).

Docs: https://edan.si.edu/openaccess/apidocs/  (sign up: https://api.data.gov/signup/)
Disabled by default in config.yaml — set `enabled: true` and add `api_key`.
Only CC0 media are returned.
"""
from __future__ import annotations

from typing import Iterator

from ..models import Candidate, parse_year
from .base import SourceAdapter

SEARCH_URL = "https://api.si.edu/openaccess/api/v1.0/search"


class SmithsonianSource(SourceAdapter):
    name = "smithsonian"

    def search(self, style_key: str, style_cfg: dict, max_candidates: int) -> Iterator[Candidate]:
        api_key = self.cfg.get("api_key", "").strip()
        if not api_key:
            self.log.warning("Smithsonian enabled but no api_key set — skipping.")
            return

        emitted = 0
        seen: set[str] = set()
        keywords = style_cfg.get("keywords", [])

        for term in style_cfg.get("queries", []):
            if emitted >= max_candidates:
                break
            data = self.http.get_json(SEARCH_URL, params={
                "api_key": api_key,
                "q": f'{term} AND online_media_type:"Images"',
                "rows": 100,
            })
            rows = (((data or {}).get("response") or {}).get("rows")) or []
            if not rows:
                self.log.debug("Smithsonian: no hits for '%s'", term)
                continue

            for row in rows:
                if emitted >= max_candidates:
                    break
                rid = str(row.get("id", ""))
                if not rid or rid in seen:
                    continue
                seen.add(rid)

                content = row.get("content") or {}
                dnr = content.get("descriptiveNonRepeating") or {}
                media = ((dnr.get("online_media") or {}).get("media")) or []

                image_url = ""
                for m in media:
                    if m.get("type") != "Images":
                        continue
                    if str((m.get("usage") or {}).get("access", "")).upper() != "CC0":
                        continue
                    image_url = m.get("content", "") or _largest_resource(m)
                    if image_url:
                        break
                if not image_url:
                    continue

                title = _first(row.get("title", "")) or _first(dnr.get("title", {}).get("content", ""))
                freetext = content.get("freetext") or {}
                haystack = " ".join([title, term, _join_freetext(freetext)])
                if not self.is_relevant(haystack, keywords):
                    continue

                date_raw = _first_note(freetext, "date")
                artist = _first_note(freetext, "name")

                cand = Candidate(
                    source=self.name,
                    source_id=rid,
                    style=style_key,
                    image_url=image_url,
                    source_url=dnr.get("record_link", "") or f"https://www.si.edu/object/{rid}",
                    title=title.strip(),
                    artist=artist,
                    year_raw=date_raw,
                    year=parse_year(date_raw),
                    region=style_cfg.get("region", ""),
                    state=style_cfg.get("state", ""),
                    country=style_cfg.get("country", ""),
                    collection=_first(dnr.get("data_source", "")),
                    license="Public Domain (CC0)",
                    query_term=term,
                    raw={},
                    **self.base_fields(),
                )
                emitted += 1
                yield cand


def _first(value):
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value or "")


def _largest_resource(media: dict) -> str:
    resources = media.get("resources") or []
    if resources:
        return resources[-1].get("url", "")
    return ""


def _join_freetext(freetext: dict) -> str:
    parts: list[str] = []
    for entries in freetext.values():
        if isinstance(entries, list):
            for e in entries:
                parts.append(str(e.get("content", "")))
    return " ".join(parts)


def _first_note(freetext: dict, key: str) -> str:
    entries = freetext.get(key) or []
    if isinstance(entries, list) and entries:
        return str(entries[0].get("content", ""))
    return ""
