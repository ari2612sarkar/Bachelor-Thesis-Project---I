"""Page context builders.

Each function returns a plain dict ready for `templates.TemplateResponse`.
All of them call straight into `data_access` and `render` -- no field is ever
looked up, filtered, or judged anywhere else. This is the layer Phase 2 asked
for: engine output -> data access -> (this) -> template. The FastAPI routes in
`app.py` are thin: parse the request, call one of these, render.
"""
from __future__ import annotations

from typing import Any

from . import data_access as da
from . import render
from .sections import HEADER_FIELDS, SECTIONS


def image_detail_context(image_id: str) -> dict[str, Any]:
    rec = da.get_image_record(image_id)
    identity = rec["identity"]
    resolved = rec["resolved"]
    counts = rec["counts"]
    gates = rec["capability_gates"]

    def val(field: str) -> Any:
        rf = resolved.get(field)
        return rf["value"] if rf else None

    sections = []
    for sec in SECTIONS:
        rows = [render.field_row(f, resolved) for f in sec.fields]
        entries = [render.entry_rows(f, resolved) for f in sec.entry_fields]
        # A section with nothing claimed at all for this image is still
        # listed -- "not available" is a fact worth showing, not a reason to
        # hide the section -- but templates can dim it via `any_available`.
        any_available = any(r["available"] for r in rows) or any(
            e["available"] for e in entries
        )
        sections.append({
            "heading": sec.heading,
            "rows": rows,
            "entries": entries,
            "any_available": any_available,
        })

    prev_id, next_id = da.adjacent_image_ids(image_id)

    unresolved = [f for f, rf in resolved.items() if rf["status"] in da.UNRESOLVED_STATUSES]
    conflicts = [f for f, rf in resolved.items() if rf["status"] in da.CONFLICT_STATUSES]

    return {
        "image_id": image_id,
        "identity": identity,
        "title": identity.get("title") or image_id,
        "tradition_row": render.field_row("tradition_id", resolved),
        "claimed_tradition_row": render.field_row("claimed_tradition", resolved),
        "header_fields": HEADER_FIELDS,
        "sections": sections,
        "counts": counts,
        "capability_gates": gates,
        "unresolved_fields": unresolved,
        "conflict_fields": conflicts,
        "prev_id": prev_id,
        "next_id": next_id,
        "media_url": f"/media/{identity['local_path']}" if identity.get("local_path") else None,
    }


def provenance_context(image_id: str, field: str) -> dict[str, Any]:
    """Full raw-claim detail for one field's supporting/dissenting claim ids --
    the expandable provenance drill-down.
    """
    rec = da.get_image_record(image_id)
    resolved = rec["resolved"]
    rf = resolved.get(field)
    if rf is None:
        raise da.NotFoundError(f"{image_id}:{field}")

    all_ids = rf.get("source_claim_ids") or (rf.get("supporting", []) + rf.get("dissenting", []))
    claims = da.claims_by_id(image_id, all_ids)
    supporting_ids = set(rf.get("supporting", []))
    dissenting_ids = set(rf.get("dissenting", []))

    for c in claims:
        c["_role"] = (
            "supporting" if c["claim_id"] in supporting_ids
            else "dissenting" if c["claim_id"] in dissenting_ids
            else "considered"
        )
        c["_weight"] = rf.get("weights_used", {}).get(c["claim_id"])

    claims.sort(key=lambda c: (c["_role"] != "supporting", c["_role"] != "dissenting"))

    return {
        "image_id": image_id,
        "field": field,
        "label": render.humanize(field),
        "resolved": rf,
        "claims": claims,
    }


def image_explorer_context(
    *, search: str | None, tradition: str | None, artist: str | None,
    status: str | None, page: int,
) -> dict[str, Any]:
    page = max(page, 1)
    per_page = 48
    images, total = da.list_images(
        search=search, tradition=tradition, artist=artist, status=status,
        limit=per_page, offset=(page - 1) * per_page,
    )
    for img in images:
        img["media_url"] = f"/media/{img['local_path']}" if img.get("local_path") else None

    return {
        "images": images,
        "total": total,
        "page": page,
        "per_page": per_page,
        "total_pages": max(1, -(-total // per_page)),
        "search": search or "",
        "tradition": tradition or "",
        "artist": artist or "",
        "status": status or "",
        "traditions": da.distinct_traditions(),
        "artists": da.distinct_artists(),
    }


def stats_context() -> dict[str, Any]:
    stats = da.get_statistics()
    return {"stats": stats}


def review_context(
    *, status: str | None, field: str | None, tradition: str | None, page: int,
) -> dict[str, Any]:
    page = max(page, 1)
    per_page = 50
    rows, total = da.review_queue_rows(
        status=status, field=field, tradition=tradition,
        limit=per_page, offset=(page - 1) * per_page,
    )
    return {
        "rows": rows,
        "total": total,
        "page": page,
        "per_page": per_page,
        "total_pages": max(1, -(-total // per_page)),
        "status": status or "",
        "field": field or "",
        "tradition": tradition or "",
        "statuses": da.review_queue_statuses(),
        "traditions": da.distinct_traditions(),
        "status_label": render.status_label,
        "status_css": render.status_css,
    }
