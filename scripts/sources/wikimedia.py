"""Wikimedia Commons — MediaWiki API (free, no key).

Priority tier ★★: used only as a fallback for styles the museums under-cover,
and every file must carry a cited original source (`require_source_credit`).
Only free licences (CC0 / CC BY / CC BY-SA / Public Domain) are accepted.
Authenticity for these records is Medium (or Low if the credit gate is relaxed).
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Iterator

from ..models import Candidate, parse_year
from .base import SourceAdapter

API_URL = "https://commons.wikimedia.org/w/api.php"
_ALLOWED_MIME = {"image/jpeg", "image/png", "image/tiff", "image/webp"}
_FREE_LICENCE_HINTS = ("cc0", "cc-by", "cc by", "public domain", "pd-", "pdmark")

# --- Relevance hardening for the low-trust ★★ Commons source ------------------
# Many folk-art style names are ALSO place / community names (Cheriyal is a town
# with a fort and temples; French "gond" means door-hinge; "Gond"/"Bhil" name
# tribes whose dance/festival photos are not art). A Commons candidate is only
# accepted when it names the style AND reads as artwork AND is not obviously a
# building / music / event photo. Museum sources are curated and skip this.
_ART_TOKENS = {
    "painting", "paintings", "art", "arts", "artwork", "artworks", "painted",
    "painter", "painters", "artist", "artists", "artisan", "scroll", "scrolls",
    "mural", "murals", "drawing", "drawings", "motif", "motifs", "canvas",
    "handpainted", "patachitra", "pattachitra", "madhubani", "mithila",
    "kalamkari", "pichwai", "pichhwai", "kalighat", "phad",
}
_NON_ART_TOKENS = {
    "fort", "temple", "temples", "gopuram", "mosque", "church", "shrine",
    "manuscript", "compositeur", "composer", "sonata", "piano", "partition",
    "music", "song", "map", "coin", "banknote", "currency", "stamp", "dance",
    "dancer", "dancers", "festival", "procession", "rally", "protest",
    "building", "buildings", "architecture", "monument", "ruins", "tomb",
    "palace", "railway", "bridge", "stadium", "airport", "portrait", "selfie",
    # geographic / foreign-collision & non-art scene words seen in practice
    "marais", "morin", "marsh", "angouleme", "train", "trains", "tram",
    "subway", "metro", "station", "skate", "rink", "park", "noodles", "noodle",
    "ramen", "curry", "sushi", "thai", "restaurant", "adventure", "hankyu",
    "asakusa",
}
_WORD_RE = re.compile(r"[a-zA-Z]+")

# A style keyword must appear within this many word-positions of an art word for
# the file to count as artwork (defeats "Marais de Saint-Gond" + stray "art").
_PROXIMITY = 3


class _Stripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data):
        self.parts.append(data)

    def text(self):
        return re.sub(r"\s+", " ", "".join(self.parts)).strip()


def _strip_html(value: str) -> str:
    if not value:
        return ""
    s = _Stripper()
    s.feed(str(value))
    return s.text()


class WikimediaSource(SourceAdapter):
    name = "wikimedia"

    def _is_relevant_art(self, haystack: str, keywords: list[str]) -> bool:
        """Commons candidate must name the style *close to* an art word, and not
        be a building / music / event / foreign-scene photo.

        Proximity is the key guard: short style names collide with place, person
        and food names across languages ("Saint-Gond" marsh, a Japanese uploader
        "nakashi", "Phad" Thai). Requiring the style word within a few words of
        an art word ("Gond painting", category "Gond paintings") keeps genuine
        art while rejecting a stray "art" elsewhere in an unrelated file.
        """
        words = _WORD_RE.findall(haystack.lower())
        if not words:
            return False

        kw = {k.lower() for k in keywords}
        if set(words) & _NON_ART_TOKENS:
            return False

        kw_pos = [i for i, w in enumerate(words)
                  if w in kw or any(len(k) >= 4 and k in w for k in kw)]
        art_pos = [i for i, w in enumerate(words) if w in _ART_TOKENS]
        if not kw_pos or not art_pos:
            return False

        return any(abs(i - j) <= _PROXIMITY for i in kw_pos for j in art_pos)

    def search(self, style_key: str, style_cfg: dict, max_candidates: int) -> Iterator[Candidate]:
        emitted = 0
        seen: set[str] = set()
        keywords = style_cfg.get("keywords", [])
        require_credit = self.cfg.get("require_source_credit", True)

        for term in style_cfg.get("queries", []):
            if emitted >= max_candidates:
                break
            data = self.http.get_json(API_URL, params={
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": term,
                "gsrnamespace": 6,           # File: namespace
                "gsrlimit": 60,
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
            })
            pages = ((data or {}).get("query") or {}).get("pages") or {}
            if not pages:
                self.log.debug("Commons: no hits for '%s'", term)
                continue

            for page in pages.values():
                if emitted >= max_candidates:
                    break
                pid = str(page.get("pageid", page.get("title", "")))
                if pid in seen:
                    continue
                seen.add(pid)

                info_list = page.get("imageinfo") or []
                if not info_list:
                    continue
                info = info_list[0]

                mime = str(info.get("mime", "")).lower()
                if mime not in _ALLOWED_MIME:
                    continue

                width, height = info.get("width", 0), info.get("height", 0)
                # Use the ORIGINAL static file. Requesting a rendered /thumb/ URL
                # (iiurlwidth) makes upload.wikimedia.org generate it on the fly,
                # which is heavily rate-limited (HTTP 429). Originals are cached
                # static objects and download cleanly.
                image_url = info.get("url", "")
                if not image_url or not width or not height:
                    continue

                ext = info.get("extmetadata") or {}

                def field(name: str) -> str:
                    return _strip_html((ext.get(name) or {}).get("value", ""))

                licence = field("LicenseShortName") or field("License")
                usage = field("UsageTerms")
                lic_blob = f"{licence} {usage}".lower()
                if not any(h in lic_blob for h in _FREE_LICENCE_HINTS):
                    continue  # non-free / unclear licence -> reject

                title = page.get("title", "").replace("File:", "")
                description = field("ImageDescription")
                categories = field("Categories")
                haystack = " ".join([title, description, categories])
                if not self._is_relevant_art(haystack, keywords):
                    continue

                # The Commons "Artist" field is ambiguous — usually the
                # photographer / uploader, not the artwork's creator. For a folk
                # dataset that will feed artist-authenticity analysis we must NOT
                # misattribute it: record it as a contributor note and leave the
                # artist unknown (folk works are typically anonymous/communal).
                contributor = field("Artist")
                credit = field("Credit")
                credited = bool(credit) or bool(contributor)
                if require_credit and not credited:
                    continue  # brief: Commons only when original source cited

                date_raw = field("DateTimeOriginal") or field("DateTime")
                note_bits = []
                if contributor:
                    note_bits.append(f"commons_contributor: {contributor[:120]}")
                if credit:
                    note_bits.append(f"credit: {credit[:120]}")

                cand = Candidate(
                    source=self.name,
                    source_id=pid,
                    style=style_key,
                    image_url=image_url,
                    source_url=f"https://commons.wikimedia.org/wiki/{page.get('title','').replace(' ', '_')}",
                    title=title.rsplit(".", 1)[0],
                    artist="",  # unreliable on Commons; intentionally left unknown
                    year_raw=date_raw,
                    year=parse_year(date_raw),
                    region=style_cfg.get("region", ""),
                    state=style_cfg.get("state", ""),
                    country=style_cfg.get("country", ""),
                    collection="Wikimedia Commons",
                    license=licence or "Free licence (Commons)",
                    query_term=term,
                    notes=" | ".join(note_bits),
                    raw={"_source_credited": credited, "width": width, "height": height,
                         "description": description[:200]},
                    **self.base_fields(),
                )
                emitted += 1
                yield cand
