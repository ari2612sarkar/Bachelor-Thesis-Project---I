"""Validation findings: stable codes, so a report can be diffed across runs."""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field

from ..models.enums import Severity


@dataclass(frozen=True)
class Finding:
    code: str
    severity: Severity
    message: str
    image_id: str | None = None
    field: str | None = None
    claim_id: str | None = None
    annotator_id: str | None = None

    def __str__(self) -> str:
        where = " ".join(
            p for p in (self.image_id, self.field, self.annotator_id) if p
        )
        return f"[{self.severity.value}] {self.code} {where}: {self.message}"


@dataclass
class ValidationReport:
    findings: list[Finding] = dc_field(default_factory=list)

    def add(self, finding: Finding) -> None:
        self.findings.append(finding)

    def extend(self, findings: list[Finding]) -> None:
        self.findings.extend(findings)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.ERROR]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.WARNING]

    @property
    def ok(self) -> bool:
        return not self.errors

    def counts_by_code(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for f in self.findings:
            out[f.code] = out.get(f.code, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def to_markdown(self, title: str = "Validation report") -> str:
        lines = [f"# {title}", ""]
        lines.append(f"- Findings: **{len(self.findings)}**")
        lines.append(f"- Errors: **{len(self.errors)}**")
        lines.append(f"- Warnings: **{len(self.warnings)}**")
        lines.append("")
        counts = self.counts_by_code()
        if counts:
            lines += ["| Code | Severity | Count |", "|---|---|---:|"]
            seen: dict[str, Severity] = {}
            for f in self.findings:
                seen.setdefault(f.code, f.severity)
            for code, n in counts.items():
                lines.append(f"| `{code}` | {seen[code].value} | {n} |")
            lines.append("")
        if self.errors:
            lines += ["## First 50 errors", ""]
            for f in self.errors[:50]:
                lines.append(f"- {f}")
            lines.append("")
        return "\n".join(lines)


# --- Stable finding codes ---------------------------------------------------
UNKNOWN_FIELD = "UNKNOWN_FIELD"
BAD_METHOD = "BAD_METHOD"
METHOD_NOT_ALLOWED = "METHOD_NOT_ALLOWED"
BAD_VALUE_TYPE = "BAD_VALUE_TYPE"
VALUE_NOT_IN_DOMAIN = "VALUE_NOT_IN_DOMAIN"
VALUE_OUT_OF_RANGE = "VALUE_OUT_OF_RANGE"
UNKNOWN_REGISTRY_REF = "UNKNOWN_REGISTRY_REF"
EVIDENCE_REQUIRED = "EVIDENCE_REQUIRED"
CLAIM_ID_MISMATCH = "CLAIM_ID_MISMATCH"
DUPLICATE_CLAIM = "DUPLICATE_CLAIM"
MISSING_CONFIDENCE = "MISSING_CONFIDENCE"
TEMPORAL_UPLOAD_DATE_CONTAMINATION = "TEMPORAL_UPLOAD_DATE_CONTAMINATION"
TEMPORAL_RANGE_INVERTED = "TEMPORAL_RANGE_INVERTED"
TEMPORAL_ESTIMATE_OUTSIDE_RANGE = "TEMPORAL_ESTIMATE_OUTSIDE_RANGE"
BANNED_AUTHENTICITY_FIELD = "BANNED_AUTHENTICITY_FIELD"
UNKNOWN_IMAGE = "UNKNOWN_IMAGE"
MALFORMED_JSON = "MALFORMED_JSON"
MISSING_MANDATORY_METADATA = "MISSING_MANDATORY_METADATA"
IMPOSSIBLE_COMBINATION = "IMPOSSIBLE_COMBINATION"
CAPABILITY_GATE_UNMET = "CAPABILITY_GATE_UNMET"
UNREGISTERED_ANNOTATOR = "UNREGISTERED_ANNOTATOR"
