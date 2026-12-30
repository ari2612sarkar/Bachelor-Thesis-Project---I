"""Capability gates -- evaluating whether the corpus can answer a field at all.

A gate asks a question about the *dataset*, not about an image: are there enough
attributed artists to rank stylistic resemblance? Are there enough members of a
membership category to draw the contrast? When the answer is no, the field
resolves to UNKNOWN_INSUFFICIENT_EVIDENCE with a reason code, and statistics
report the objective as unsupported.

This is the mechanism that keeps an ambitious schema honest. Every field in the
research design exists in the catalogue from day one, so the engine is ready the
moment the data arrives -- but nothing fabricates a value in the meantime.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .loader import CapabilityGate, Catalogue


@dataclass(frozen=True)
class DatasetCapabilities:
    """What the current corpus can actually support.

    Built once per run from the images and claims on hand, then consulted by the
    reconciler for every field. Cheap to compute and cheap to report, which is
    the point: the limits of the dataset should be a number in a file, not
    folklore.
    """

    #: artist_id -> number of images attributed to that artist. The 'unknown'
    #: placeholder is excluded; it is not an artist.
    works_per_artist: dict[str, int]
    #: membership category -> number of images carrying it
    images_per_category: dict[str, int]
    #: tradition_id -> number of images
    images_per_tradition: dict[str, int]
    total_images: int = 0

    @property
    def named_artists(self) -> int:
        return len(self.works_per_artist)

    def artists_with_at_least(self, n: int) -> int:
        return sum(1 for c in self.works_per_artist.values() if c >= n)


PLACEHOLDER_ARTIST_IDS = frozenset({"unknown", "", "none", "unattributed"})


def build_capabilities(
    *,
    artist_ids: Iterable[str | None],
    category_values: Iterable[str | None] = (),
    tradition_ids: Iterable[str | None] = (),
    total_images: int = 0,
) -> DatasetCapabilities:
    works: dict[str, int] = {}
    for a in artist_ids:
        if not a or str(a).strip().lower() in PLACEHOLDER_ARTIST_IDS:
            continue
        works[str(a)] = works.get(str(a), 0) + 1

    cats: dict[str, int] = {}
    for c in category_values:
        if not c:
            continue
        cats[str(c)] = cats.get(str(c), 0) + 1

    trads: dict[str, int] = {}
    for t in tradition_ids:
        if not t:
            continue
        trads[str(t)] = trads.get(str(t), 0) + 1

    return DatasetCapabilities(
        works_per_artist=works,
        images_per_category=cats,
        images_per_tradition=trads,
        total_images=total_images,
    )


@dataclass(frozen=True)
class GateResult:
    met: bool
    reason_code: str | None = None
    detail: str = ""


def evaluate_gate(gate: CapabilityGate, caps: DatasetCapabilities) -> GateResult:
    """Evaluate one gate. Unmet requirements are reported, not silently passed.

    An unrecognised requirement key fails closed: a gate the engine cannot
    evaluate must not be read as satisfied, or a typo in YAML would quietly
    re-enable a field the data cannot support.
    """
    req = gate.requires
    unmet: list[str] = []

    min_artists = req.get("min_artists")
    min_works = req.get("min_works_per_artist", 1)
    if min_artists is not None:
        qualifying = caps.artists_with_at_least(int(min_works))
        if qualifying < int(min_artists):
            unmet.append(
                f"needs {min_artists} artists with >={min_works} works, "
                f"have {qualifying} (registry names {caps.named_artists})"
            )

    min_per_cat = req.get("min_images_per_category")
    if min_per_cat is not None:
        wanted = req.get("categories") or list(caps.images_per_category)
        short = [
            f"{c}={caps.images_per_category.get(c, 0)}"
            for c in wanted
            if caps.images_per_category.get(c, 0) < int(min_per_cat)
        ]
        if short:
            unmet.append(
                f"needs >={min_per_cat} images per category; short: {', '.join(short)}"
            )

    min_per_trad = req.get("min_images_per_tradition")
    if min_per_trad is not None:
        short = [
            f"{t}={n}" for t, n in caps.images_per_tradition.items() if n < int(min_per_trad)
        ]
        if short:
            unmet.append(
                f"needs >={min_per_trad} images per tradition; short: {', '.join(short)}"
            )

    known = {
        "min_artists", "min_works_per_artist", "min_images_per_category",
        "categories", "min_images_per_tradition",
    }
    unknown_keys = set(req) - known
    if unknown_keys:
        unmet.append(
            f"unevaluatable requirement(s) {sorted(unknown_keys)} -- failing closed"
        )

    if unmet:
        return GateResult(met=False, reason_code=gate.reason_code, detail="; ".join(unmet))
    return GateResult(met=True)


def evaluate_all(
    catalogue: Catalogue, caps: DatasetCapabilities
) -> dict[str, GateResult]:
    return {
        name: evaluate_gate(gate, caps)
        for name, gate in catalogue.gated_fields().items()
    }


def unsupported_objectives(results: dict[str, GateResult]) -> dict[str, dict[str, Any]]:
    """The subset of gates that are unmet, shaped for statistics.json."""
    return {
        field: {"reason_code": r.reason_code, "detail": r.detail}
        for field, r in results.items()
        if not r.met
    }
