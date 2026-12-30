"""Dynamic, per-image domains.

Almost every field's valid values are fixed once and for all at catalogue-load
time. Motifs are the one exception: one tradition's motif vocabulary is not
another's, and the engine must stay tradition-agnostic in source, so a field
cannot simply hardcode a fixed motif list. This module is the one place that reads
Phase 2's per-tradition ``styles.yaml`` at *validate* time, keyed by whatever
tradition string the image being checked actually carries -- no tradition name
appears in this file's logic, only in the data it reads.

When an image's tradition is unresolved (no claim, or ``tradition_id`` itself
unknown), a claim cannot be checked against a vocabulary it has no tradition to
look up -- rather than reject every motif outright, or accept anything, the
fallback is the **union** of every tradition's motifs. That still catches an
invented motif that appears nowhere in the corpus; it just cannot catch a
motif specific to one tradition claimed under an unresolved tradition, which the resolver's
own agreement/statistics layer is the right place to flag, not a hard
validation error made without evidence of which tradition is in play.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Callable

import yaml

PHASE2_VOCAB_DIR = Path(__file__).resolve().parents[2] / "scripts" / "annotate" / "vocab"

#: Registry of dynamic-domain resolvers, keyed by the `dynamic_domain` string
#: a field declares in fields.yaml.
_RESOLVERS: dict[str, Callable[[str | None], tuple[str, ...]]] = {}


class DynamicDomainError(ValueError):
    """A dynamic_domain name has no registered resolver."""


@functools.lru_cache(maxsize=1)
def _load_styles() -> dict[str, Any]:
    path = PHASE2_VOCAB_DIR / "styles.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _style_motifs(tradition_id: str) -> tuple[str, ...]:
    block = _load_styles().get(tradition_id) or {}
    return tuple(block.get("motifs") or ())


@functools.lru_cache(maxsize=1)
def _all_motifs_union() -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for block in _load_styles().values():
        for m in (block or {}).get("motifs") or ():
            seen[m] = None
    return tuple(seen)


def resolve_phase2_style_motifs(tradition_id: str | None) -> tuple[str, ...]:
    """The motif vocabulary for one tradition, or the union when unresolved."""
    if not tradition_id or tradition_id == "unknown":
        return _all_motifs_union()
    motifs = _style_motifs(tradition_id)
    # A registered tradition with no motif list of its own (or a typo'd id)
    # falls back to the union too, rather than silently rejecting every motif
    # claimed on that image -- an empty vocabulary is a data gap in
    # styles.yaml, not evidence that no motif is valid there.
    return motifs or _all_motifs_union()


_RESOLVERS["phase2_style_motifs"] = resolve_phase2_style_motifs


def resolve_dynamic_domain(name: str, tradition_id: str | None) -> tuple[str, ...]:
    resolver = _RESOLVERS.get(name)
    if resolver is None:
        raise DynamicDomainError(f"no dynamic domain resolver registered for {name!r}")
    return resolver(tradition_id)
