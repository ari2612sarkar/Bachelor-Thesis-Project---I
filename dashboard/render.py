"""Presentation helpers: label formatting and the sensitive-field guarantee.

Nothing here computes a value, a status, or a confidence -- every function
takes an already-resolved field (or composite entry) and only reformats it for
display. The one rule enforced mechanically here, not just by convention, is
the critical status rule: a sensitive field's value can never be produced
without its status glued to it, because `sensitive_display()` and
`entry_rows()` are the only path templates have to that value, and both
always return the status alongside it.
"""
from __future__ import annotations

from typing import Any

from . import data_access as da

#: Human labels for keys that don't prettify well from a plain snake_case
#: replace (acronym-ish or field-specific phrasing).
LABEL_OVERRIDES = {
    # Deliberately not "Authenticity probability" / "Verified authenticity" --
    # this is an analytical signal computed from visual consistency, never
    # proof that an object is genuine.
    "authenticity_confidence": "Authenticity signal",
    "authenticity_assessment": "Lineage consistency assessment",
    "visual_lineage_consistency": "Visual lineage consistency",
    "identity_confidence": "Identity confidence",
    "representation_mode": "Representation mode",
    "representation_evidence": "Representation evidence",
    "symbolic_role": "Symbolic role",
    "symbolic_role_evidence": "Symbolic role evidence",
    "apparent_role": "Apparent role",
    "apparent_role_evidence": "Apparent role evidence",
    "gender_presentation": "Gender presentation",
    "gender_presentation_evidence": "Gender presentation evidence",
    "gender_presentation_confidence": "Gender presentation confidence",
    "age_group": "Age group",
    "age_group_evidence": "Age group evidence",
    "pose_action": "Pose / action",
    "group_size": "Group size",
    "iconographic_evidence": "Iconographic evidence",
    "attributes_observed": "Attributes observed",
    "vahana": "Vahana (mount)",
    "coverage_pct": "Coverage",
}

#: Sub-keys never shown as their own row -- either redundant with the entry's
#: main identity or too granular to read as a label/value pair.
ENTRY_KEY_HIDE = frozenset()


def humanize(field: str) -> str:
    if field in LABEL_OVERRIDES:
        return LABEL_OVERRIDES[field]
    return field.replace("_", " ").strip().capitalize()


def format_value(value: Any) -> str:
    if value is None:
        return "—"  # em dash: nothing claimed, not a zero/false
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, list):
        if not value:
            return "—"
        return ", ".join(format_value(v) for v in value)
    if isinstance(value, dict):
        return ", ".join(f"{humanize(k)}: {format_value(v)}" for k, v in value.items())
    return str(value)


STATUS_LABELS = {
    "ACCEPTED": "Accepted",
    "REVIEW": "Review",
    "HUMAN_REQUIRED": "Human required",
    "ADJUDICATION_REQUIRED": "Adjudication required",
    "EXPERT_REVIEW_REQUIRED": "Expert review required",
    "UNKNOWN_INSUFFICIENT_EVIDENCE": "Insufficient evidence",
}

STATUS_CSS = {
    "ACCEPTED": "status-accepted",
    "REVIEW": "status-review",
    "HUMAN_REQUIRED": "status-human",
    "ADJUDICATION_REQUIRED": "status-conflict",
    "EXPERT_REVIEW_REQUIRED": "status-conflict",
    "UNKNOWN_INSUFFICIENT_EVIDENCE": "status-unknown",
}


def status_label(status: str | None) -> str:
    if not status:
        return "Not available"
    return STATUS_LABELS.get(status, status)


def status_css(status: str | None) -> str:
    if not status:
        return "status-unavailable"
    return STATUS_CSS.get(status, "status-unknown")


def field_row(field: str, resolved: dict[str, Any]) -> dict[str, Any]:
    """One header/body row for a plain (non-composite) field.

    Always carries `status` -- for a sensitive field the template renders it
    unconditionally beside the value; for an ordinary field the template may
    choose to show it more quietly, but the data is never withheld.
    """
    rf = resolved.get(field)
    return {
        "field": field,
        "label": humanize(field),
        "description": da.field_description(field),
        "value": format_value(rf["value"]) if rf else None,
        "raw_value": rf["value"] if rf else None,
        "status": rf["status"] if rf else None,
        "status_label": status_label(rf["status"] if rf else None),
        "status_css": status_css(rf["status"] if rf else None),
        "confidence": rf.get("confidence") if rf else None,
        "resolution_method": rf.get("resolution_method") if rf else None,
        "resolution_reason": rf.get("resolution_reason") if rf else None,
        "supporting": rf.get("supporting", []) if rf else [],
        "dissenting": rf.get("dissenting", []) if rf else [],
        "weights_used": rf.get("weights_used", {}) if rf else {},
        "reason_code": rf.get("reason_code") if rf else None,
        "is_sensitive": da.is_sensitive_field(field),
        "available": rf is not None,
    }


def entry_rows(field: str, resolved: dict[str, Any]) -> dict[str, Any]:
    """A composite (list-of-entries) field: semantic_*, figure_details, deities.

    Every entry in the resolved value is walked generically -- whatever keys
    a SemanticEntry/FigureEntry/DeityEntry happens to carry become label/value
    rows, so a schema change needs no template change. A sensitive sub-key
    (gender_presentation, age_group) always carries the WHOLE field's status
    next to it, since sub-entries have no independent resolution of their own.
    """
    rf = resolved.get(field)
    sensitive_subs = da.sensitive_subfields_for(field)
    entries: list[list[dict[str, Any]]] = []

    if rf and isinstance(rf["value"], list):
        for entry in rf["value"]:
            if not isinstance(entry, dict):
                continue
            rows = []
            for k, v in entry.items():
                if k in ENTRY_KEY_HIDE or v is None or v == [] or v == "":
                    continue
                rows.append({
                    "key": k,
                    "label": humanize(k),
                    "value": format_value(v),
                    "is_sensitive": k in sensitive_subs,
                    "status": rf["status"] if k in sensitive_subs else None,
                    "status_label": status_label(rf["status"]) if k in sensitive_subs else None,
                    "status_css": status_css(rf["status"]) if k in sensitive_subs else None,
                })
            entries.append(rows)

    return {
        "field": field,
        "label": humanize(field),
        "description": da.field_description(field),
        "entries": entries,
        "status": rf["status"] if rf else None,
        "status_label": status_label(rf["status"] if rf else None),
        "status_css": status_css(rf["status"] if rf else None),
        "confidence": rf.get("confidence") if rf else None,
        "resolution_method": rf.get("resolution_method") if rf else None,
        "resolution_reason": rf.get("resolution_reason") if rf else None,
        "supporting": rf.get("supporting", []) if rf else [],
        "dissenting": rf.get("dissenting", []) if rf else [],
        "reason_code": rf.get("reason_code") if rf else None,
        "available": rf is not None,
    }
