"""ResolvedField and ResolvedRecord -- derived state, never source of truth.

Every resolved value is reproducible from ``claims + catalogue + registry +
resolver config + resolver version``. Deleting ``resolved.jsonl`` loses nothing;
re-running the resolver rebuilds it byte for byte. That property is what lets
the reconciliation policy improve without rewriting history.

The audit fields are not decoration. ``source_claim_ids`` records everything the
resolver looked at (not just the winners), ``weights_used`` records what each
claim counted for, and ``resolution_reason`` says in words why this value won.
Together they let a reader reconstruct the decision without re-running anything.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .enums import ResolutionMethod, Status


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ResolvedField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: str
    value: Any = None
    status: Status
    confidence: float | None = None

    #: Claim ids agreeing with the resolved value.
    supporting: list[str] = Field(default_factory=list)
    #: Claim ids asserting something else. Kept permanently; a resolved field
    #: that hides its dissent is a lie about the dataset.
    dissenting: list[str] = Field(default_factory=list)
    #: Every claim the resolver considered, in the order it saw them.
    source_claim_ids: list[str] = Field(default_factory=list)

    weights_used: dict[str, float] = Field(default_factory=dict)
    resolution_method: ResolutionMethod = ResolutionMethod.UNKNOWN
    resolution_reason: str = ""
    reason_code: str | None = None

    resolver_version: str
    resolved_at: datetime = Field(default_factory=_utcnow)

    @property
    def has_dissent(self) -> bool:
        return bool(self.dissenting)


class ResolvedRecord(BaseModel):
    """The resolved view of one image: every catalogue field that has claims."""

    model_config = ConfigDict(extra="forbid")

    image_id: str
    fields: dict[str, ResolvedField] = Field(default_factory=dict)
    resolver_version: str
    schema_version: str
    resolved_at: datetime = Field(default_factory=_utcnow)

    def by_status(self, status: Status) -> list[ResolvedField]:
        return [f for f in self.fields.values() if f.status is status]

    def value(self, field: str) -> Any:
        rf = self.fields.get(field)
        return rf.value if rf else None
