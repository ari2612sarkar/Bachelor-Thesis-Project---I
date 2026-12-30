"""Dataset statistics.

The distinction this module exists to draw is between three things that all look
like a missing value and are not the same fact:

* **not available** -- nobody has claimed this field. No work has been done.
* **available but unresolved** -- claims exist and the resolver could not settle
  them: they conflict, or confidence is too low. Work has been done and a
  decision is owed.
* **unsupported** -- a capability gate is unmet. The corpus cannot answer this
  field at all, and no amount of annotation of the present images will change
  that; the dataset itself has to grow.

Collapsing those into one "missing" number is how a dataset's real limits get
lost. Keeping them apart is what lets a reader see that artist similarity is not
merely unannotated but currently unanswerable.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable

from ..catalogue.gates import GateResult, unsupported_objectives
from ..catalogue.loader import Catalogue
from ..models.claim import Claim
from ..models.enums import Method, Status
from ..models.image import ImageRecord
from ..models.resolved import ResolvedRecord
from ..provenance.registry import AnnotatorRegistry

UNRESOLVED_STATUSES = {
    Status.REVIEW,
    Status.HUMAN_REQUIRED,
    Status.ADJUDICATION_REQUIRED,
    Status.EXPERT_REVIEW_REQUIRED,
}
CONFLICT_STATUSES = {Status.ADJUDICATION_REQUIRED, Status.EXPERT_REVIEW_REQUIRED}


def _confidence_bucket(c: float | None) -> str:
    if c is None:
        return "unstated"
    if c >= 0.85:
        return "0.85-1.00"
    if c >= 0.60:
        return "0.60-0.85"
    if c >= 0.40:
        return "0.40-0.60"
    return "0.00-0.40"


def build_statistics(
    *,
    images: list[ImageRecord],
    claims: list[Claim],
    resolved: dict[str, ResolvedRecord],
    catalogue: Catalogue,
    registry: AnnotatorRegistry,
    gates: dict[str, GateResult],
    resolver_version: str,
) -> dict[str, Any]:
    gated_unmet = set(unsupported_objectives(gates))

    by_field: dict[str, list[Claim]] = defaultdict(list)
    for c in claims:
        by_field[c.field].append(c)

    tradition_of = {i.image_id: (i.tradition_id or "unknown") for i in images}

    # --- claim-level -------------------------------------------------------
    per_annotator = Counter(c.annotator_id for c in claims)
    per_method = Counter(c.method for c in claims)
    per_model = Counter(c.model for c in claims if c.model)
    conf_dist = Counter(_confidence_bucket(c.confidence) for c in claims)
    missing_evidence = sum(
        1 for c in claims
        if (catalogue.spec(c.field) is not None
            and catalogue.spec(c.field).evidence_required
            and not (c.evidence or "").strip())
    )
    duplicate_claim_ids = len(claims) - len({c.claim_id for c in claims})

    # --- resolution-level ---------------------------------------------------
    status_counts: Counter[str] = Counter()
    method_counts: Counter[str] = Counter()
    field_status: dict[str, Counter] = defaultdict(Counter)
    dissent_fields = 0
    expert_disagreements: list[dict[str, Any]] = []

    for rec in resolved.values():
        for name, rf in rec.fields.items():
            status_counts[rf.status.value] += 1
            method_counts[rf.resolution_method.value] += 1
            field_status[name][rf.status.value] += 1
            if rf.dissenting:
                dissent_fields += 1
            if rf.status is Status.EXPERT_REVIEW_REQUIRED:
                expert_disagreements.append({
                    "image_id": rec.image_id,
                    "field": name,
                    "value": rf.value,
                    "reason": rf.resolution_reason,
                })

    # --- field availability, the three-way split ----------------------------
    availability: dict[str, dict[str, Any]] = {}
    for name, spec in catalogue.fields.items():
        claims_n = len(by_field.get(name, []))
        statuses = field_status.get(name, Counter())
        unresolved = sum(statuses[s.value] for s in UNRESOLVED_STATUSES)
        if name in gated_unmet:
            state = "unsupported_capability_gate"
        elif claims_n == 0:
            state = "not_available"
        elif unresolved:
            state = "available_but_unresolved"
        else:
            state = "resolved"
        availability[name] = {
            "block": spec.block,
            "state": state,
            "claims": claims_n,
            "images_with_claims": len({c.image_id for c in by_field.get(name, [])}),
            "unresolved": unresolved,
            "reason_code": gates[name].reason_code if name in gated_unmet else None,
        }

    state_totals = Counter(v["state"] for v in availability.values())

    # --- coverage -----------------------------------------------------------
    tradition_counts = Counter(tradition_of.values())
    artist_counts = Counter(
        i.artist_id for i in images if i.artist_id and i.artist_id != "unknown"
    )

    temporal: Counter[str] = Counter()
    date_sources: Counter[str] = Counter()
    for rec in resolved.values():
        ds = rec.value("date_source")
        if ds:
            date_sources[str(ds)] += 1
        tb = rec.value("temporal_bucket")
        temporal[str(tb) if tb else "no-claim"] += 1

    images_with_year = sum(
        1 for rec in resolved.values() if rec.value("estimated_year") is not None
    )

    # --- agreement ----------------------------------------------------------
    agreement = _agreement_matrix(claims, catalogue)

    return {
        "_generated_at": datetime.now(timezone.utc).isoformat(),
        "_schema_version": catalogue.schema_version,
        "_resolver_version": resolver_version,
        "_note": (
            "Derived from claims.jsonl. 'not_available', "
            "'available_but_unresolved' and 'unsupported_capability_gate' are "
            "three different facts and are never merged."
        ),

        "totals": {
            "images": len(images),
            "images_excluded": sum(1 for i in images if i.excluded),
            "claims": len(claims),
            "duplicate_claim_ids": duplicate_claim_ids,
            "catalogue_fields": len(catalogue.fields),
            "fields_with_claims": len(by_field),
            "images_with_claims": len({c.image_id for c in claims}),
            "resolved_fields": sum(len(r.fields) for r in resolved.values()),
        },

        "field_availability": {
            "summary": dict(state_totals),
            "by_field": availability,
        },

        "claims": {
            "per_annotator": dict(per_annotator.most_common()),
            "per_method": dict(per_method),
            "per_model": dict(per_model),
            "per_field": {f: len(cs) for f, cs in sorted(
                by_field.items(), key=lambda kv: -len(kv[1])
            )},
            "confidence_distribution": dict(conf_dist),
            "missing_required_evidence": missing_evidence,
        },

        "resolution": {
            "status_counts": dict(status_counts),
            "method_counts": dict(method_counts),
            "fields_with_dissent": dissent_fields,
            "unresolved_fields": sum(
                status_counts[s.value] for s in UNRESOLVED_STATUSES
            ),
            "conflicts": sum(status_counts[s.value] for s in CONFLICT_STATUSES),
            "expert_disagreements": expert_disagreements[:100],
            "expert_disagreement_count": len(expert_disagreements),
        },

        "capability_gates": {
            "unsupported_objectives": unsupported_objectives(gates),
            "met": sorted(f for f, r in gates.items() if r.met),
        },

        "coverage": {
            "traditions": dict(tradition_counts.most_common()),
            "named_artists": len(artist_counts),
            "artists": dict(artist_counts.most_common()),
            "temporal_buckets": dict(temporal.most_common()),
            "date_sources": dict(date_sources.most_common()),
            "images_with_artwork_year": images_with_year,
            "images_without_artwork_year": len(images) - images_with_year,
        },

        "agreement": agreement,

        "annotators": {
            aid: {
                "type": p.annotator_type.value,
                "prior_weight": p.prior_weight,
                "calibrated": p.calibrated,
                "calibration_n": p.calibration_n,
                "claims": per_annotator.get(aid, 0),
            }
            for aid, p in sorted(registry.all().items())
        },
    }


def _agreement_matrix(
    claims: Iterable[Claim], catalogue: Catalogue
) -> dict[str, Any]:
    """Pairwise agreement between annotators on fields they both claimed."""
    from ..provenance.reliability import values_agree

    index: dict[tuple[str, str], dict[str, Claim]] = defaultdict(dict)
    for c in claims:
        index[(c.image_id, c.field)][c.annotator_id] = c

    pair_total: Counter[tuple[str, str]] = Counter()
    pair_agree: dict[tuple[str, str], float] = defaultdict(float)

    for (_, field), per_ann in index.items():
        if len(per_ann) < 2:
            continue
        spec = catalogue.spec(field)
        if spec is None:
            continue
        ids = sorted(per_ann)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                score = values_agree(
                    spec.kind, per_ann[a].value, per_ann[b].value,
                    material_delta=spec.material_delta,
                )
                if score is None:
                    continue
                pair_total[(a, b)] += 1
                pair_agree[(a, b)] += score

    return {
        "_note": (
            "Pairwise agreement over fields two annotators both claimed. "
            "Free-text fields are excluded: two correct descriptions of one "
            "painting share no exact string."
        ),
        "pairs": {
            f"{a} vs {b}": {
                "compared": n,
                "agreement": round(pair_agree[(a, b)] / n, 4),
                "disagreement": round(1 - pair_agree[(a, b)] / n, 4),
            }
            for (a, b), n in pair_total.most_common()
        },
    }


def statistics_markdown(stats: dict[str, Any]) -> str:
    t = stats["totals"]
    L = ["# Dataset statistics", ""]
    L += [
        f"_Generated {stats['_generated_at'][:19]}Z, schema "
        f"`{stats['_schema_version']}`, resolver `{stats['_resolver_version']}`._",
        "",
        "## Totals", "",
        f"- Images: **{t['images']}** ({t['images_excluded']} flagged excluded)",
        f"- Claims: **{t['claims']}**",
        f"- Catalogue fields: **{t['catalogue_fields']}**, "
        f"with at least one claim: **{t['fields_with_claims']}**",
        f"- Resolved field instances: **{t['resolved_fields']}**",
        "",
    ]

    L += ["## Field availability", "",
          "Three different facts, kept apart.", "",
          "| State | Fields |", "|---|---:|"]
    labels = {
        "resolved": "resolved",
        "available_but_unresolved": "available but unresolved",
        "not_available": "not available (nobody has claimed it)",
        "unsupported_capability_gate": "unsupported (capability gate unmet)",
    }
    for k, v in stats["field_availability"]["summary"].items():
        L.append(f"| {labels.get(k, k)} | {v} |")
    L.append("")

    unsup = stats["capability_gates"]["unsupported_objectives"]
    if unsup:
        L += ["### Unsupported objectives", "",
              "These fields cannot be answered by the present corpus. No value "
              "is produced for them and none is guessed.", "",
              "| Field | Reason | Detail |", "|---|---|---|"]
        for f, info in unsup.items():
            L.append(f"| `{f}` | `{info['reason_code']}` | {info['detail']} |")
        L.append("")

    r = stats["resolution"]
    L += ["## Resolution", "", "| Status | Fields |", "|---|---:|"]
    for k, v in sorted(r["status_counts"].items(), key=lambda kv: -kv[1]):
        L.append(f"| `{k}` | {v} |")
    L += ["",
          f"- Fields carrying dissent: **{r['fields_with_dissent']}**",
          f"- Unresolved: **{r['unresolved_fields']}**",
          f"- Conflicts (adjudication or expert review): **{r['conflicts']}**",
          f"- Expert disagreements: **{r['expert_disagreement_count']}**",
          ""]

    L += ["## Claims per annotator", "", "| Annotator | Claims |", "|---|---:|"]
    for k, v in stats["claims"]["per_annotator"].items():
        L.append(f"| `{k}` | {v} |")
    L.append("")

    L += ["## Confidence distribution", "", "| Band | Claims |", "|---|---:|"]
    for k, v in sorted(stats["claims"]["confidence_distribution"].items()):
        L.append(f"| {k} | {v} |")
    L.append("")

    c = stats["coverage"]
    L += ["## Coverage", "",
          f"- Traditions represented: **{len(c['traditions'])}**",
          f"- Named artists: **{c['named_artists']}**",
          f"- Images with a date describing the ARTWORK: "
          f"**{c['images_with_artwork_year']}**",
          f"- Images without one: **{c['images_without_artwork_year']}**",
          "", "| Tradition | Images |", "|---|---:|"]
    for k, v in c["traditions"].items():
        L.append(f"| {k} | {v} |")
    L += ["", "| Date source | Images |", "|---|---:|"]
    for k, v in c["date_sources"].items():
        L.append(f"| `{k}` | {v} |")
    L.append("")

    pairs = stats["agreement"]["pairs"]
    if pairs:
        L += ["## Inter-annotator agreement", "",
              "| Pair | Compared | Agreement |", "|---|---:|---:|"]
        for k, v in pairs.items():
            L.append(f"| {k} | {v['compared']} | {v['agreement']:.2f} |")
        L.append("")
    return "\n".join(L)
