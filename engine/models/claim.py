"""The Claim -- the append-only atomic unit of annotation.

One annotator's assertion about one field of one image. Claims are the only
source of truth in the engine. Nothing in the system may mutate or delete one:
a later opinion is a *new* claim, and a better resolver produces a new resolved
view over the same unchanged claims.

``value`` is deliberately ``Any`` here. Typing it in Pydantic would mean
declaring every field's domain twice -- once in ``catalogue/fields.yaml`` and
once in Python -- and the two copies would drift. The catalogue is the single
authority; ``engine.validation`` enforces it.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "sp1.0"

#: Floats are rounded before hashing so that 0.8500000001 and 0.85 are the same
#: claim. Six places is far finer than any annotator's real precision.
_FLOAT_PRECISION = 6


def canonical_value(value: Any) -> str:
    """A stable string for a claim value, for hashing and equality.

    Sorting keys and normalising floats means two annotators that agree produce
    byte-identical canonical forms regardless of dict ordering or float noise --
    which is what lets the reconciler group claims by value without a
    per-field comparison function.
    """
    return json.dumps(
        _normalise(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _normalise(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, _FLOAT_PRECISION)
    if isinstance(value, BaseModel):
        return _normalise(value.model_dump(mode="json", exclude_none=True))
    if isinstance(value, dict):
        return {str(k): _normalise(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalise(v) for v in value]
    if isinstance(value, set):
        return sorted(_normalise(v) for v in value)
    return value


def make_claim_id(
    *,
    image_id: str,
    field: str,
    value: Any,
    annotator_id: str,
    run_id: str,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    """Deterministic claim identity.

    Including the value means two annotators who disagree get distinct ids and
    coexist. Excluding the timestamp means the *same* annotator re-asserting the
    *same* value in the *same* run gets the same id, so a repeated write is
    idempotent and detectable rather than a silent duplicate.
    """
    payload = "\x1f".join(
        [image_id, field, canonical_value(value), annotator_id, run_id, schema_version]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def content_run_id(*parts: Any, prefix: str = "det") -> str:
    """A run_id derived purely from content, for replaying a fixed source.

    Ingesting ``metadata.csv`` or a Phase 2 JSONL file is not a new
    observation -- it is a deterministic transformation of a file that already
    exists. Stamping such a claim with a wall-clock run_id makes every
    ``ingest`` invocation look like an independent new annotation event, so
    re-running it on unchanged source data silently multiplies claims and
    inflates the reconciler's evidential weight for that value (confirmed on
    this project's own data: three ``ingest`` runs turned 5,366 claims into
    16,098, all differing only in run_id).

    Deriving the run_id from the content itself -- the source label plus
    whatever uniquely identifies this claim's assertion -- fixes that: two
    replays of byte-identical content produce the same run_id, therefore the
    same claim_id, and the append-only store's existing dedup makes a repeated
    ingest a true no-op. If the underlying value genuinely changes (the source
    file was re-annotated), the new value changes both the canonical value and
    this run_id, and the old claim is correctly preserved alongside the new one
    rather than overwritten.

    This is deliberately NOT what a live annotation run should use. A real
    model call, or a person annotating an image, produces a genuinely new
    observation -- it should carry a run_id tied to when/how that observation
    happened (e.g. an API call timestamp or session id), so that a second,
    independent observation which happens to agree still counts as
    corroboration rather than collapsing into the first. Use this function
    only where "run" means "replay of a fixed file", never where it means
    "another look at the image".
    """
    digest = hashlib.sha1(
        "\x1f".join(canonical_value(p) for p in parts).encode("utf-8")
    ).hexdigest()
    return f"{prefix}:{digest[:32]}"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Claim(BaseModel):
    """An assertion. Immutable once written."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str = ""
    image_id: str
    field: str
    value: Any = None
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="None when the annotator supplied none. Never back-filled "
                    "with a default -- a missing confidence is data.",
    )
    evidence: str | None = Field(
        default=None, description="What was observed. Required for some fields."
    )
    method: str
    annotator_id: str
    annotator_type: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    schema_version: str = SCHEMA_VERSION
    run_id: str
    timestamp: datetime = Field(default_factory=_utcnow)
    notes: str | None = None

    def model_post_init(self, _context: Any) -> None:
        if not self.claim_id:
            # frozen=True blocks normal assignment; this is the one legitimate
            # write, during construction.
            object.__setattr__(self, "claim_id", self.computed_id())

    def computed_id(self) -> str:
        return make_claim_id(
            image_id=self.image_id,
            field=self.field,
            value=self.value,
            annotator_id=self.annotator_id,
            run_id=self.run_id,
            schema_version=self.schema_version,
        )

    @property
    def canonical(self) -> str:
        return canonical_value(self.value)

    def to_json(self) -> str:
        return self.model_dump_json(exclude_none=False)
