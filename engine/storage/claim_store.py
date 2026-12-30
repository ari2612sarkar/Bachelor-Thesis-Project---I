"""Append-only claim storage.

``claims.jsonl`` is the source of truth and the only file in the engine that is
not regenerable. Everything it guarantees follows from one rule: the store
appends, and nothing else. There is no update method and no delete method, and
adding one would break the property the whole design rests on -- that a resolved
view can be thrown away and rebuilt, because the claims behind it never moved.

A repeated write of an identical claim is a no-op rather than an error. Claim
ids are deterministic over (image, field, value, annotator, run, schema), so
re-running an ingest is idempotent: the second run recognises every claim it
already made and writes nothing.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Iterator

from ..models.claim import Claim


class AppendOnlyViolation(RuntimeError):
    """Raised if code attempts to rewrite history through this store."""


class ClaimStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ids: set[str] = set()
        self._loaded = False

    # -- reading ------------------------------------------------------------
    def _ensure_index(self) -> None:
        if self._loaded:
            return
        self._ids = {c.claim_id for c in self.iter_claims()}
        self._loaded = True

    def iter_claims(self) -> Iterator[Claim]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                yield Claim.model_validate_json(line)

    def load(self) -> list[Claim]:
        return list(self.iter_claims())

    def __contains__(self, claim_id: str) -> bool:
        self._ensure_index()
        return claim_id in self._ids

    def __len__(self) -> int:
        self._ensure_index()
        return len(self._ids)

    # -- writing ------------------------------------------------------------
    def append(self, claim: Claim) -> bool:
        """Append one claim. Returns False if it was already present."""
        self._ensure_index()
        if claim.claim_id in self._ids:
            return False
        if claim.claim_id != claim.computed_id():
            raise AppendOnlyViolation(
                f"claim_id {claim.claim_id[:12]} does not match its content hash; "
                f"refusing to store a claim whose identity has been tampered with"
            )
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(claim.to_json() + "\n")
        self._ids.add(claim.claim_id)
        return True

    def extend(self, claims: Iterable[Claim]) -> tuple[int, int]:
        """Append many. Returns (written, skipped_as_duplicate)."""
        written = skipped = 0
        for c in claims:
            if self.append(c):
                written += 1
            else:
                skipped += 1
        return written, skipped


def group_by_image(claims: Iterable[Claim]) -> dict[str, list[Claim]]:
    out: dict[str, list[Claim]] = defaultdict(list)
    for c in claims:
        out[c.image_id].append(c)
    return dict(out)


def group_by_field(claims: Iterable[Claim]) -> dict[str, list[Claim]]:
    out: dict[str, list[Claim]] = defaultdict(list)
    for c in claims:
        out[c.field].append(c)
    return dict(out)


class ImageStore:
    """ImageRecords, rewritten wholesale.

    Unlike claims, an ImageRecord holds no annotation truth -- it is a mirror of
    Phase 1's catalogue rows -- so regenerating it from ``metadata.csv`` loses
    nothing and keeps the two in step.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, images: Iterable) -> int:
        n = 0
        with self.path.open("w", encoding="utf-8") as fh:
            for img in images:
                fh.write(img.model_dump_json() + "\n")
                n += 1
        return n

    def load(self) -> list:
        from ..models.image import ImageRecord
        if not self.path.exists():
            return []
        out = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    out.append(ImageRecord.model_validate_json(line))
        return out


def write_jsonl(path: Path, rows: Iterable) -> int:
    """Write a derived JSONL file, replacing whatever was there.

    Only ever used for derived outputs. The claim store has no equivalent.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            if hasattr(row, "model_dump_json"):
                fh.write(row.model_dump_json() + "\n")
            else:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            n += 1
    return n
