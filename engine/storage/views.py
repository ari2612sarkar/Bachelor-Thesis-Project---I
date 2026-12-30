"""Derived per-image views.

``records/<image_id>.json`` is a convenience, not a record. It exists so a human
can read one image's full story in one file, and it is regenerated wholesale
every run. The top-level ``_derived`` block says so in the file itself, because
a JSON file sitting on disk looks authoritative whatever the documentation says.

The four sections are kept visibly apart -- identity, raw claims, resolved
fields, capability gates -- so a reader can always tell what a machine asserted
from what a person asserted from what the resolver concluded.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from ..catalogue.gates import GateResult
from ..models.claim import Claim
from ..models.image import ImageRecord
from ..models.resolved import ResolvedRecord


def build_view(
    image: ImageRecord,
    claims: list[Claim],
    resolved: ResolvedRecord | None,
    gates: dict[str, GateResult] | None = None,
) -> dict:
    gates = gates or {}
    return {
        "_derived": {
            "note": (
                "Derived view, regenerated on every run. The source of truth is "
                "claims.jsonl; nothing here should be edited by hand."
            ),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "resolver_version": resolved.resolver_version if resolved else None,
            "schema_version": resolved.schema_version if resolved else None,
        },
        "identity": image.model_dump(mode="json"),
        "claims": [c.model_dump(mode="json") for c in sorted(
            claims, key=lambda c: (c.field, c.annotator_id, c.timestamp)
        )],
        "resolved": (
            {k: v.model_dump(mode="json") for k, v in resolved.fields.items()}
            if resolved else {}
        ),
        "capability_gates": {
            field: {
                "met": r.met,
                "reason_code": r.reason_code,
                "detail": r.detail,
            }
            for field, r in sorted(gates.items())
        },
        "counts": {
            "claims": len(claims),
            "annotators": len({c.annotator_id for c in claims}),
            "fields_with_claims": len({c.field for c in claims}),
            "fields_resolved": len(resolved.fields) if resolved else 0,
            "fields_with_dissent": sum(
                1 for f in (resolved.fields.values() if resolved else []) if f.dissenting
            ),
        },
    }


def write_views(
    out_dir: Path,
    images: Iterable[ImageRecord],
    claims_by_image: dict[str, list[Claim]],
    resolved_by_image: dict[str, ResolvedRecord],
    gates: dict[str, GateResult] | None = None,
) -> int:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for img in images:
        view = build_view(
            img,
            claims_by_image.get(img.image_id, []),
            resolved_by_image.get(img.image_id),
            gates,
        )
        (out_dir / f"{img.image_id}.json").write_text(
            json.dumps(view, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        n += 1
    return n
