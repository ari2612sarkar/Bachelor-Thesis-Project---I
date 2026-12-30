"""Annotation coverage reporting and version freezing.

``annotation_summary.md`` is the counterpart to Phase 1's ``dataset_summary.md``.
Its job is to make the annotation layer's weaknesses visible rather than let a
completed run imply a good one — chiefly by reporting **per-field human override
rates**. A field the reviewer corrects more than ~40% of the time is one the
model cannot actually judge; keeping it adds label noise while looking like data.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from ..logging_setup import get_logger
from . import schema
from .config import AnnotateConfig

log = get_logger("annotate.report")


def _unwrap(row: dict, name: str, default: Any = None) -> Any:
    v = row.get(name)
    if isinstance(v, dict) and "value" in v:
        return v["value"]
    return default if v is None else v


def _source_of(row: dict, name: str) -> str:
    v = row.get(name)
    return v.get("source", "") if isinstance(v, dict) else ""


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def write_summary(cfg: AnnotateConfig) -> Path:
    rows: list[dict] = []
    for tradition in ("folk", "court"):
        rows += _load(cfg.annotations_dir / f"{cfg.table_for(tradition)}.jsonl")

    out = cfg.reports_dir / "annotation_summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        out.write_text("# Annotation summary\n\nNo annotations yet.\n", encoding="utf-8")
        return out

    by_style = Counter(str(_unwrap(r, "style", "")) for r in rows)
    by_tradition = Counter(str(_unwrap(r, "tradition", "")) for r in rows)
    reviewed = sum(1 for r in rows if _unwrap(r, "reviewed") is True)
    flagged = sum(1 for r in rows if r.get("needs_review"))

    reason_counts = Counter()
    for r in rows:
        for reason in r.get("review_reasons") or []:
            reason_counts[reason] += 1

    # Per-field coverage and human-override rate.
    coverage: dict[str, int] = defaultdict(int)
    human: dict[str, int] = defaultdict(int)
    for r in rows:
        for spec in schema.ALL_FIELDS:
            val = _unwrap(r, spec.name)
            if val in (None, "", []):
                continue
            coverage[spec.name] += 1
            if _source_of(r, spec.name) == "human":
                human[spec.name] += 1

    scores = [_unwrap(r, "style_alignment_score") for r in rows]
    scores = [s for s in scores if isinstance(s, (int, float))]

    deity_counts = Counter()
    for r in rows:
        for d in _unwrap(r, "deities", []) or []:
            if isinstance(d, dict) and d.get("name"):
                deity_counts[d["name"]] += 1

    gender_undeterminable = sum(
        1 for r in rows if _unwrap(r, "gender_determinable") is False
    )

    lines: list[str] = [
        "# Annotation summary",
        "",
        f"_Generated {date.today().isoformat()}_",
        "",
        "## Coverage",
        "",
        f"- Annotated images: **{len(rows)}**",
        f"- Human-reviewed: **{reviewed}** ({100*reviewed/len(rows):.1f}%)",
        f"- Still flagged `needs_review`: **{flagged}** ({100*flagged/len(rows):.1f}%)",
        "",
        "| Tradition | Images |",
        "|---|---:|",
    ]
    lines += [f"| {k or '(none)'} | {v} |" for k, v in sorted(by_tradition.items())]

    lines += ["", "| Style | Images |", "|---|---:|"]
    lines += [f"| {k or '(none)'} | {v} |" for k, v in sorted(by_style.items())]

    if scores:
        lines += [
            "",
            "## Style alignment",
            "",
            f"- Mean score: **{sum(scores)/len(scores):.1f}** / 100",
            f"- Min / max: {min(scores)} / {max(scores)}",
            f"- In the 40-60 hedge band: {sum(1 for s in scores if 40 <= s <= 60)}",
        ]

    lines += ["", "## Review flags", "", "| Reason | Records |", "|---|---:|"]
    lines += [f"| `{k}` | {v} |" for k, v in reason_counts.most_common()]

    lines += [
        "",
        "## Per-field coverage and human override",
        "",
        "**Override rate is the number that matters.** A field the reviewer corrects",
        "on more than ~40% of reviewed records is one the model cannot judge from a",
        "photograph; reword its prompt or drop it rather than shipping the noise.",
        "",
        "| Field | Filled | Human-set | Override rate |",
        "|---|---:|---:|---:|",
    ]
    for spec in schema.ALL_FIELDS:
        filled = coverage.get(spec.name, 0)
        if not filled:
            continue
        h = human.get(spec.name, 0)
        rate = h / reviewed if reviewed else 0.0
        flag = "  **<- review**" if rate > 0.40 else ""
        lines.append(f"| `{spec.name}` | {filled} | {h} | {rate:.2f}{flag} |")

    lines += [
        "",
        "## Iconography",
        "",
        f"- Records where gender was judged undeterminable: **{gender_undeterminable}**",
        "  (expected to be high for warli / saura / bhil — the figures are abstract,",
        "  and declining to guess is the correct answer there)",
        "",
        "| Deity | Records |",
        "|---|---:|",
    ]
    lines += [f"| {k} | {v} |" for k, v in deity_counts.most_common(30)]
    if not deity_counts:
        lines.append("| _none identified yet_ | 0 |")

    missing = [spec.name for spec in schema.ALL_FIELDS if not coverage.get(spec.name)]
    if missing:
        lines += [
            "",
            "## Never populated",
            "",
            "Fields no record carries a value for. Either the prompt never elicits",
            "them or they do not apply to this material — decide which before freezing.",
            "",
        ]
        lines += [f"- `{m}`" for m in missing]

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote %s", out)
    return out


def freeze_version(cfg: AnnotateConfig, version: str) -> Path:
    """Snapshot the tables and emit grouped, stratified train/val/test splits.

    Splits are grouped by perceptual hash. Phase 1 already de-duplicated with a
    pHash distance threshold, but near-duplicates below that threshold survive;
    if one landed in train and its twin in test, test accuracy would be inflated
    by memorisation. Grouping by phash prefix keeps such pairs on the same side.
    """
    freeze_dir = cfg.annotations_dir / "frozen" / version
    freeze_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for tradition in ("folk", "court"):
        table = cfg.table_for(tradition)
        rows = _load(cfg.annotations_dir / f"{table}.jsonl")
        if rows:
            (freeze_dir / f"{table}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
        all_rows += rows

    sp = cfg.splits
    rng = random.Random(int(sp.get("seed", 42)))
    train_frac = float(sp.get("train", 0.70))
    val_frac = float(sp.get("val", 0.15))

    # Group by an 8-char phash prefix; fall back to image_id when absent.
    groups: dict[str, list[str]] = defaultdict(list)
    group_style: dict[str, str] = {}
    for r in all_rows:
        image_id = str(_unwrap(r, "image_id", ""))
        if not image_id:
            continue
        phash = str(_unwrap(r, "phash", "") or "")
        gkey = f"ph:{phash[:8]}" if phash else f"id:{image_id}"
        groups[gkey].append(image_id)
        group_style.setdefault(gkey, str(_unwrap(r, "style", "")))

    by_style: dict[str, list[str]] = defaultdict(list)
    for gkey, style in group_style.items():
        by_style[style].append(gkey)

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for style, gkeys in sorted(by_style.items()):
        gkeys = sorted(gkeys)
        rng.shuffle(gkeys)
        n = len(gkeys)
        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        for bucket, chunk in (
            ("train", gkeys[:n_train]),
            ("val", gkeys[n_train:n_train + n_val]),
            ("test", gkeys[n_train + n_val:]),
        ):
            for gkey in chunk:
                splits[bucket].extend(groups[gkey])

    (freeze_dir / "splits.json").write_text(
        json.dumps({k: sorted(v) for k, v in splits.items()}, indent=2), encoding="utf-8"
    )

    manifest = {
        "version": version,
        "frozen_on": date.today().isoformat(),
        "records": len(all_rows),
        "reviewed": sum(1 for r in all_rows if _unwrap(r, "reviewed") is True),
        "still_flagged": sum(1 for r in all_rows if r.get("needs_review")),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "grouped_by": "phash[:8]",
        "seed": int(sp.get("seed", 42)),
    }
    (freeze_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    log.info("Froze %d record(s) as %s", len(all_rows), version)
    return freeze_dir
