"""Gold-set selection and scaffolding.

The gold set is the only independent check on whether the model's output is
worth anything, so how its members are chosen matters:

* **Stratified.** Every style must appear, or the agreement report says nothing
  about the styles with the least coverage — which are exactly the ones where a
  bad label does the most damage.
* **Deterministic.** Seeded selection, so the same 39 images come back on every
  run and the gold set can be rebuilt or audited later.
* **Spread across the style, not clustered.** Evenly-spaced picks across the
  sorted image list avoid drawing three near-identical images from the same
  museum accession run.

The scaffold pre-fills provenance (section A) and the measured statistics
(section B) because those are not judgement calls — a human labeller should
spend their attention on what actually requires looking at the picture.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from ..logging_setup import get_logger
from . import color_stats, schema
from .config import AnnotateConfig
from .dataset_index import ImageRecord, IndexReport

log = get_logger("annotate.gold")

#: Fields a human must decide. Everything else is copied or measured.
GOLD_FIELDS: list[str] = (
    [f.name for f in schema.FORM_FIELDS]
    + [f.name for f in schema.CONTENT_FIELDS]
    + ["line_conformity", "palette_conformity", "motif_conformity",
       "composition_conformity", "canonical_deviation_notes", "condition_flags"]
)


def select(rep: IndexReport, per_style: int, *, seed: int = 42) -> list[ImageRecord]:
    """Deterministic, evenly-spread, stratified sample."""
    by_style: dict[str, list[ImageRecord]] = {}
    for r in rep.records:
        by_style.setdefault(r.style, []).append(r)

    picked: list[ImageRecord] = []
    for style in sorted(by_style):
        pool = sorted(by_style[style], key=lambda r: r.image_id)
        want = min(per_style, len(pool))
        if want == len(pool):
            chosen = pool
        else:
            # Evenly spaced rather than random-adjacent: consecutive image_ids
            # often come from one accession batch and look alike.
            step = len(pool) / want
            offset = random.Random(f"{seed}:{style}").random()
            idx = sorted({min(len(pool) - 1, int((i + offset) * step)) for i in range(want)})
            chosen = [pool[i] for i in idx]
        picked.extend(chosen)
    return picked


def scaffold_record(rec: ImageRecord) -> dict[str, Any]:
    """One gold record with provenance and measurements filled, judgement blank."""
    row: dict[str, Any] = {}

    for key, value in rec.provenance().items():
        row[key] = value

    for name, value in (color_stats.analyse(rec.abs_path) or {}).items():
        row[name] = schema.make_field(value, "derived")

    for name in GOLD_FIELDS:
        spec = schema.FIELDS_BY_NAME.get(name)
        if spec is None:
            continue
        if spec.mughal_only and rec.tradition != "court":
            continue
        blank: Any = [] if spec.kind in ("enum_list", "object_list") else None
        row[name] = schema.make_field(blank, "human", 1.0)

    if rec.tradition == "court":
        for spec in schema.MUGHAL_FIELDS:
            blank = [] if spec.kind in ("enum_list", "object_list") else None
            row[spec.name] = schema.make_field(blank, "human", 1.0)

    row["deities"] = schema.make_field([], "human", 1.0)
    row["figure_genders"] = schema.make_field(
        {"male": 0, "female": 0, "ambiguous": 0, "child": 0}, "human", 1.0
    )
    row["annotator_id"] = schema.make_field("", "human", 1.0)
    row["reviewed"] = schema.make_field(True, "human", 1.0)
    row["needs_review"] = False
    row["review_reasons"] = []
    return row


def write_scaffold(cfg: AnnotateConfig, reports: dict[str, IndexReport]) -> list[Path]:
    """Write gold scaffolds plus a labelling worksheet listing every pick."""
    out_dir = cfg.gold_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    per_style = int(cfg.gold.get("target_per_folk_style", 3))
    target_mughal = int(cfg.gold.get("target_mughal", 7))
    seed = int(cfg.splits.get("seed", 42))

    written: list[Path] = []
    worksheet: list[str] = [
        "# Gold-set labelling worksheet",
        "",
        "Fill the `*_gold.jsonl` scaffolds. Provenance and measured colour",
        "statistics are already filled; only judgement fields are blank.",
        "",
    ]

    for tradition, rep in reports.items():
        if not rep.records:
            continue
        n = per_style if tradition == "folk" else target_mughal
        picks = (select(rep, n, seed=seed) if tradition == "folk"
                 else select(rep, target_mughal, seed=seed))

        name = "folk_gold.jsonl" if tradition == "folk" else "mughal_gold.jsonl"
        path = out_dir / name
        with path.open("w", encoding="utf-8") as fh:
            for rec in picks:
                fh.write(json.dumps(scaffold_record(rec), ensure_ascii=False) + "\n")
        written.append(path)
        log.info("Wrote %d gold scaffold(s) to %s", len(picks), path)

        worksheet += [f"## {tradition} ({len(picks)} images)", ""]
        for rec in picks:
            worksheet.append(
                f"- `{rec.image_id}` — {rec.style} — {rec.abs_path.name}"
                + (f" — _{rec.title[:70]}_" if rec.title else "")
            )
        worksheet.append("")

    (out_dir / "WORKSHEET.md").write_text("\n".join(worksheet) + "\n", encoding="utf-8")
    return written
