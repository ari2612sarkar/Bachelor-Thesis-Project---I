"""Ingestion reporting: what came in, what was refused, and why."""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field

from ..validation.findings import Finding


@dataclass
class SourceStats:
    source: str
    annotator_id: str
    records_read: int = 0
    records_skipped: int = 0
    claims_built: int = 0
    claims_written: int = 0
    claims_duplicate: int = 0
    claims_rejected: int = 0
    fields_seen: set[str] = dc_field(default_factory=set)
    fields_unmapped: dict[str, int] = dc_field(default_factory=dict)

    def note_unmapped(self, field: str) -> None:
        self.fields_unmapped[field] = self.fields_unmapped.get(field, 0) + 1


@dataclass
class IngestionReport:
    images_read: int = 0
    images_written: int = 0
    images_excluded: int = 0
    sources: list[SourceStats] = dc_field(default_factory=list)
    rejections: list[Finding] = dc_field(default_factory=list)
    notes: list[str] = dc_field(default_factory=list)

    @property
    def claims_written(self) -> int:
        return sum(s.claims_written for s in self.sources)

    @property
    def claims_rejected(self) -> int:
        return sum(s.claims_rejected for s in self.sources)

    @property
    def claims_duplicate(self) -> int:
        return sum(s.claims_duplicate for s in self.sources)

    def to_markdown(self) -> str:
        L = ["# Ingestion report", ""]
        L += [
            f"- Images read: **{self.images_read}**",
            f"- Images written: **{self.images_written}**",
            f"- Images marked excluded (audit): **{self.images_excluded}**",
            f"- Claims written: **{self.claims_written}**",
            f"- Claims already present (idempotent re-run): **{self.claims_duplicate}**",
            f"- Claims rejected by validation: **{self.claims_rejected}**",
            "",
        ]

        L += ["## Per source", ""]
        L += [
            "| Source | Annotator | Records | Skipped | Built | Written | Dup | Rejected |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for s in self.sources:
            L.append(
                f"| {s.source} | `{s.annotator_id}` | {s.records_read} | "
                f"{s.records_skipped} | {s.claims_built} | {s.claims_written} | "
                f"{s.claims_duplicate} | {s.claims_rejected} |"
            )
        L.append("")

        unmapped = {}
        for s in self.sources:
            for f, n in s.fields_unmapped.items():
                unmapped[f] = unmapped.get(f, 0) + n
        if unmapped:
            L += [
                "## Fields present in the source but not in the catalogue",
                "",
                "Not discarded silently -- listed here so the catalogue can be "
                "widened or the omission accepted deliberately.",
                "",
                "| Field | Occurrences |",
                "|---|---:|",
            ]
            for f, n in sorted(unmapped.items(), key=lambda kv: -kv[1]):
                L.append(f"| `{f}` | {n} |")
            L.append("")

        if self.rejections:
            by_code: dict[str, int] = {}
            for r in self.rejections:
                by_code[r.code] = by_code.get(r.code, 0) + 1
            L += ["## Rejections by code", "", "| Code | Count |", "|---|---:|"]
            for c, n in sorted(by_code.items(), key=lambda kv: -kv[1]):
                L.append(f"| `{c}` | {n} |")
            L += ["", "### First 30", ""]
            for r in self.rejections[:30]:
                L.append(f"- {r}")
            L.append("")

        if self.notes:
            L += ["## Notes", ""] + [f"- {n}" for n in self.notes] + [""]
        return "\n".join(L)
