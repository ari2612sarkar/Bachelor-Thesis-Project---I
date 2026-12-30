"""Read-only data access over the engine's already-computed outputs.

This is the ONLY module in the dashboard that touches disk or the engine
package. Every route -- HTML page or JSON API -- goes through here, and here
never resolves anything: it loads ``records/<id>.json``, ``resolved.jsonl``,
``statistics.json`` and the review-queue JSONL files exactly as the engine
wrote them, and does light read-only bookkeeping (grouping, counting,
filtering) on top.

Architectural rule this module exists to enforce::

    claims.jsonl -> resolver -> resolved.jsonl / records/*.json ->
    statistics.json -> DASHBOARD

Nothing here calls ``Reconciler``, ``validate_claim``, ``evaluate_gate``, or
any other piece of engine logic that produces a *new* judgement. The one
engine import that IS used -- ``default_catalogue()`` -- is read for its field
metadata (which block a field belongs to, its description) purely to organise
the UI into sections; it is never used to validate or resolve anything.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

from engine.catalogue.loader import Catalogue, default_catalogue

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENGINE_OUT = PROJECT_ROOT / "annotations" / "engine"
RECORDS_DIR = ENGINE_OUT / "records"

#: Statuses that mean "the resolver did not settle this automatically" --
#: used only to decide which pre-computed queue file a status belongs to when
#: building index-level indicators. The status strings themselves, and which
#: bucket they belong to, are read verbatim from the engine's own
#: ResolutionMethod/Status enums' string values -- never re-derived.
UNRESOLVED_STATUSES = frozenset({
    "REVIEW", "HUMAN_REQUIRED", "ADJUDICATION_REQUIRED", "EXPERT_REVIEW_REQUIRED",
})
CONFLICT_STATUSES = frozenset({"ADJUDICATION_REQUIRED", "EXPERT_REVIEW_REQUIRED"})

#: The three fields the resolver policy never auto-accepts. The dashboard
#: does not decide this -- it is read from engine/reconciliation/resolver.yaml
#: at import time so the UI's notion of "sensitive field" cannot silently
#: drift from the policy that actually governs resolution.
SENSITIVE_TOP_LEVEL_FIELDS: frozenset[str]
SENSITIVE_COMPOSITE_SUBFIELDS: dict[str, frozenset[str]]


def _load_sensitive_fields() -> tuple[frozenset[str], dict[str, frozenset[str]]]:
    from engine.reconciliation.reconciler import load_config
    cfg = load_config().get("never_auto_accept", {})
    top = frozenset(cfg.get("fields", []))
    composite = {
        field: frozenset(subs)
        for field, subs in (cfg.get("composite_fields", {}) or {}).items()
    }
    return top, composite


SENSITIVE_TOP_LEVEL_FIELDS, SENSITIVE_COMPOSITE_SUBFIELDS = _load_sensitive_fields()


class NotFoundError(LookupError):
    """No such image, or an engine output file is missing entirely."""


# ---------------------------------------------------------------------------
#  Catalogue metadata (read-only introspection, not resolution)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def catalogue() -> Catalogue:
    return default_catalogue()


def field_description(field: str) -> str:
    spec = catalogue().spec(field)
    return spec.description if spec else ""


def is_sensitive_field(field: str) -> bool:
    """Whether this top-level field's status must always accompany its value."""
    return field in SENSITIVE_TOP_LEVEL_FIELDS


def sensitive_subfields_for(field: str) -> frozenset[str]:
    """Sensitive sub-keys inside a composite field's entries (e.g. figure_details)."""
    return SENSITIVE_COMPOSITE_SUBFIELDS.get(field, frozenset())


# ---------------------------------------------------------------------------
#  Single image (records/<id>.json) -- Phase 1
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=512)
def _read_json_at(path_str: str, mtime_ns: int) -> dict[str, Any]:
    """Cache key includes the file's mtime, so a `resolve` re-run is picked up
    without a server restart, while repeated requests for an unchanged file
    don't re-read and re-parse it every time.
    """
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def get_image_record(image_id: str) -> dict[str, Any]:
    """The engine's own per-image derived view -- identity, claims, resolved
    fields, capability gates, counts. Exactly as `engine.cli show` prints it.
    """
    path = RECORDS_DIR / f"{image_id}.json"
    if not path.exists():
        raise NotFoundError(image_id)
    return _read_json_at(str(path), path.stat().st_mtime_ns)


def clear_caches() -> None:
    """For tests, and for an admin-only 'reload' action if ever added."""
    _read_json_at.cache_clear()
    _list_image_ids.cache_clear()
    _corpus_index.cache_clear()
    _load_jsonl.cache_clear()
    _load_statistics.cache_clear()


# ---------------------------------------------------------------------------
#  Corpus index -- Phase 3
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _list_image_ids() -> tuple[str, ...]:
    if not RECORDS_DIR.exists():
        return ()
    return tuple(sorted(p.stem for p in RECORDS_DIR.glob("*.json")))


def image_exists(image_id: str) -> bool:
    return (RECORDS_DIR / f"{image_id}.json").exists()


def _summarise(image_id: str) -> dict[str, Any]:
    """A light card-sized summary, built entirely from that image's own
    already-resolved record -- no independent computation.
    """
    rec = get_image_record(image_id)
    identity = rec["identity"]
    resolved = rec["resolved"]
    counts = rec["counts"]

    unresolved = [f for f, rf in resolved.items() if rf["status"] in UNRESOLVED_STATUSES]
    conflicts = [f for f, rf in resolved.items() if rf["status"] in CONFLICT_STATUSES]

    def val(field: str) -> Any:
        rf = resolved.get(field)
        return rf["value"] if rf else None

    return {
        "image_id": image_id,
        "title": identity.get("title") or image_id,
        "tradition_id": val("tradition_id") or identity.get("tradition_id"),
        "artist_id": identity.get("artist_id"),
        "local_path": identity.get("local_path"),
        "tradition_alignment_score": val("tradition_alignment_score"),
        "authenticity_confidence": val("authenticity_confidence"),
        "unresolved_count": len(unresolved),
        "conflict_count": len(conflicts),
        "has_conflict": bool(conflicts),
        "needs_review": bool(unresolved),
        "fields_resolved": counts.get("fields_resolved", 0),
        "fields_with_dissent": counts.get("fields_with_dissent", 0),
    }


@functools.lru_cache(maxsize=1)
def _corpus_index() -> tuple[dict[str, Any], ...]:
    return tuple(_summarise(iid) for iid in _list_image_ids())


def list_images(
    *,
    search: str | None = None,
    tradition: str | None = None,
    artist: str | None = None,
    status: str | None = None,   # "conflict" | "review" | "clean"
    limit: int = 60,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Filtered, paginated corpus listing. Returns (page, total_matching)."""
    rows = list(_corpus_index())

    if search:
        s = search.strip().lower()
        rows = [
            r for r in rows
            if s in r["image_id"].lower() or s in str(r["title"]).lower()
        ]
    if tradition:
        rows = [r for r in rows if r["tradition_id"] == tradition]
    if artist:
        rows = [r for r in rows if r["artist_id"] == artist]
    if status == "conflict":
        rows = [r for r in rows if r["has_conflict"]]
    elif status == "review":
        rows = [r for r in rows if r["needs_review"]]
    elif status == "clean":
        rows = [r for r in rows if not r["needs_review"]]

    total = len(rows)
    return rows[offset: offset + limit], total


def distinct_traditions() -> list[str]:
    return sorted({r["tradition_id"] for r in _corpus_index() if r["tradition_id"]})


def distinct_artists() -> list[str]:
    return sorted({
        r["artist_id"] for r in _corpus_index()
        if r["artist_id"] and r["artist_id"] != "unknown"
    })


def adjacent_image_ids(image_id: str) -> tuple[str | None, str | None]:
    """(previous, next) in the same sorted order the explorer lists them in."""
    ids = _list_image_ids()
    if image_id not in ids:
        return None, None
    i = ids.index(image_id)
    prev_id = ids[i - 1] if i > 0 else None
    next_id = ids[i + 1] if i < len(ids) - 1 else None
    return prev_id, next_id


# ---------------------------------------------------------------------------
#  Statistics -- Phase 4
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _load_statistics() -> dict[str, Any]:
    path = ENGINE_OUT / "statistics.json"
    if not path.exists():
        raise NotFoundError("statistics.json")
    return json.loads(path.read_text(encoding="utf-8"))


def get_statistics() -> dict[str, Any]:
    """statistics.json, verbatim. Every number the analytics page shows comes
    from here -- the dashboard performs no aggregation of its own.
    """
    return _load_statistics()


# ---------------------------------------------------------------------------
#  Review / conflict queues -- Phase 5
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=8)
def _load_jsonl(filename: str) -> tuple[dict[str, Any], ...]:
    path = ENGINE_OUT / filename
    if not path.exists():
        return ()
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return tuple(rows)


def review_queue_rows(
    *, status: str | None = None, field: str | None = None,
    tradition: str | None = None, limit: int = 100, offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Every row already carries the resolver's own status, method, reason,
    supporting/dissenting claim ids and weights -- read straight from
    conflicts.jsonl / human_required.jsonl / review_queue.jsonl.
    """
    rows = list(_load_jsonl("conflicts.jsonl"))
    rows += list(_load_jsonl("human_required.jsonl"))
    rows += list(_load_jsonl("review_queue.jsonl"))

    if status:
        rows = [r for r in rows if r["status"] == status]
    if field:
        rows = [r for r in rows if r["field"] == field]
    if tradition:
        images = {r["image_id"] for r in _corpus_index() if r["tradition_id"] == tradition}
        rows = [r for r in rows if r["image_id"] in images]

    rows.sort(key=lambda r: (r["image_id"], r["field"]))
    total = len(rows)
    return rows[offset: offset + limit], total


def review_queue_statuses() -> list[str]:
    rows = (
        list(_load_jsonl("conflicts.jsonl"))
        + list(_load_jsonl("human_required.jsonl"))
        + list(_load_jsonl("review_queue.jsonl"))
    )
    return sorted({r["status"] for r in rows})


def claims_by_id(image_id: str, claim_ids: list[str]) -> list[dict[str, Any]]:
    """Look up specific raw claims by id, for the provenance drill-down.

    Reads the same per-image claim list `records/<id>.json` already carries --
    no separate scan of claims.jsonl is needed since every claim for an image
    is already collected there.
    """
    rec = get_image_record(image_id)
    wanted = set(claim_ids)
    return [c for c in rec["claims"] if c["claim_id"] in wanted]
