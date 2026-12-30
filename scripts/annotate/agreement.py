"""Score model annotations against the hand-built gold set.

This is the gate that decides whether the prompts are good enough to spend a
full run on, and it is the number that belongs in the BTP report. Two design
choices worth stating:

**Per-field, not aggregate.** A single headline agreement figure hides the thing
you need to know — that, say, `line_style` is reliable while `pigment_type` is
guesswork from a photograph. Fields are reported individually so weak ones can
be reworded or dropped rather than shipped inside a good average.

**Deity precision over recall.** A deity the model missed is cheap: the reviewer
adds it. A deity the model invented is expensive: it enters the labels as a
confident falsehood, and a reviewer skimming a plausible-looking record may not
catch it. So precision is the gate, and recall is reported for information.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..logging_setup import get_logger
from . import schema
from .config import AnnotateConfig

log = get_logger("annotate.agreement")


@dataclass
class FieldScore:
    name: str
    compared: int = 0
    agreed: int = 0
    #: Set-valued fields (enum_list) score by Jaccard rather than exact match.
    jaccard_sum: float = 0.0
    is_set_field: bool = False

    @property
    def agreement(self) -> float:
        if not self.compared:
            return 0.0
        if self.is_set_field:
            return self.jaccard_sum / self.compared
        return self.agreed / self.compared


@dataclass
class DeityScore:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    invented: list[str] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)

    @property
    def precision(self) -> float:
        d = self.true_positive + self.false_positive
        return self.true_positive / d if d else 1.0

    @property
    def recall(self) -> float:
        d = self.true_positive + self.false_negative
        return self.true_positive / d if d else 1.0


def _unwrap(row: dict, name: str, default: Any = None) -> Any:
    v = row.get(name)
    if isinstance(v, dict) and "value" in v:
        return v["value"]
    return default if v is None else v


def _load_jsonl(path: Path) -> dict[str, dict]:
    """Index a JSONL annotation table by image_id."""
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        image_id = str(_unwrap(row, "image_id", ""))
        if image_id:
            out[image_id] = row
    return out


def _jaccard(a: list, b: list) -> float:
    sa, sb = set(map(str, a or [])), set(map(str, b or []))
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 1.0


def compare(gold: dict[str, dict], pred: dict[str, dict]) -> tuple[dict[str, FieldScore], DeityScore, int]:
    """Compare overlapping records field by field."""
    scores: dict[str, FieldScore] = {}
    deity = DeityScore()
    overlap = 0

    for image_id, g_row in gold.items():
        p_row = pred.get(image_id)
        if p_row is None:
            continue
        overlap += 1

        for spec in schema.ALL_FIELDS:
            if spec.section == schema.SECTION_DERIVED:
                continue  # measured identically on both sides; nothing to learn
            if spec.name in ("deities", "figure_genders"):
                continue
            if spec.kind == "str":
                # Free text. Two correct descriptions of the same painting share
                # no exact string, so string equality scores 0.00 forever and
                # would drag the gate down while measuring nothing. These fields
                # are for a human reading the record, not for automated scoring.
                continue

            g_val = _unwrap(g_row, spec.name)
            p_val = _unwrap(p_row, spec.name)
            if g_val is None or g_val == "":
                continue  # not adjudicated in the gold record

            sc = scores.setdefault(
                spec.name,
                FieldScore(name=spec.name, is_set_field=(spec.kind == "enum_list")),
            )
            sc.compared += 1

            if spec.kind == "enum_list":
                sc.jaccard_sum += _jaccard(g_val, p_val or [])
            elif spec.kind in ("int", "float"):
                # Numeric rubric axes: within 20% of range counts as agreement.
                try:
                    span = (spec.maximum or 100) - (spec.minimum or 0)
                    if abs(float(g_val) - float(p_val)) <= 0.2 * span:
                        sc.agreed += 1
                except (TypeError, ValueError):
                    pass
            elif g_val == p_val:
                sc.agreed += 1

        # --- deities -------------------------------------------------
        g_names = {str(d.get("name")) for d in (_unwrap(g_row, "deities", []) or [])
                   if isinstance(d, dict) and d.get("name")}
        p_names = {str(d.get("name")) for d in (_unwrap(p_row, "deities", []) or [])
                   if isinstance(d, dict) and d.get("name")}

        deity.true_positive += len(g_names & p_names)
        for n in p_names - g_names:
            deity.false_positive += 1
            deity.invented.append(f"{image_id}:{n}")
        for n in g_names - p_names:
            deity.false_negative += 1
            deity.missed.append(f"{image_id}:{n}")

    return scores, deity, overlap


def write_agreement_report(cfg: AnnotateConfig) -> Path | None:
    """Build reports/annotation_agreement.md. Returns None if no gold set."""
    gold_dir = cfg.gold_dir
    gold: dict[str, dict] = {}
    for name in ("folk_gold.jsonl", "mughal_gold.jsonl"):
        gold.update(_load_jsonl(gold_dir / name))

    if not gold:
        log.warning("No gold records found in %s", gold_dir)
        return None

    pred: dict[str, dict] = {}
    for tradition in ("folk", "court"):
        pred.update(_load_jsonl(cfg.annotations_dir / f"{cfg.table_for(tradition)}.jsonl"))

    scores, deity, overlap = compare(gold, pred)

    gates = cfg.gold
    min_cat = float(gates.get("min_categorical_agreement", 0.75))
    min_prec = float(gates.get("min_deity_precision", 0.85))

    # The gate judges only closed-vocabulary fields. Open lists (animals, flora,
    # objects, architecture) disagree on wording, not on what is in the picture,
    # and holding them to the same bar would block a run for no real reason.
    open_vocab = {
        f.name for f in schema.ALL_FIELDS
        if f.kind == "enum_list" and schema.allowed_values(f, "warli") is None
    }
    gated = {s.name: s for s in scores.values() if s.name not in open_vocab}
    weak = [s for s in gated.values() if s.agreement < min_cat]

    prompt_version = ""
    for row in pred.values():
        prompt_version = str(_unwrap(row, "prompt_version", "")) or prompt_version
        break

    lines: list[str] = [
        "# Annotation agreement vs. gold set",
        "",
        f"- Gold records: **{len(gold)}**",
        f"- Model records: **{len(pred)}**",
        f"- Compared (overlap): **{overlap}**",
        f"- Prompt version: **{prompt_version or 'unknown'}**",
        "",
        "## Gates",
        "",
        f"| Gate | Threshold | Actual | Pass |",
        f"|---|---|---|---|",
    ]

    worst = min((s.agreement for s in gated.values()), default=0.0)
    lines.append(
        f"| Weakest categorical field | >= {min_cat:.2f} | {worst:.2f} | "
        f"{'yes' if worst >= min_cat else 'NO'} |"
    )
    lines.append(
        f"| Deity precision | >= {min_prec:.2f} | {deity.precision:.2f} | "
        f"{'yes' if deity.precision >= min_prec else 'NO'} |"
    )

    lines += [
        "",
        "## Per-field agreement",
        "",
        "Set-valued fields are scored by Jaccard overlap; numeric axes count as",
        "agreeing when within 20% of the scale. Free-text fields are excluded —",
        "two correct descriptions of one painting share no exact string.",
        "Fields marked `open` have no controlled vocabulary, so low agreement",
        "there reflects wording drift rather than disagreement about the image.",
        "",
        "| Field | Compared | Agreement | |",
        "|---|---:|---:|---|",
    ]
    for sc in sorted(scores.values(), key=lambda s: s.agreement):
        note = "open" if sc.name in open_vocab else ""
        if sc.agreement < min_cat and not note:
            note = "**below gate**"
        lines.append(f"| `{sc.name}` | {sc.compared} | {sc.agreement:.2f} | {note} |")

    lines += [
        "",
        "## Deity identification",
        "",
        f"- True positives: **{deity.true_positive}**",
        f"- False positives (invented): **{deity.false_positive}**",
        f"- False negatives (missed): **{deity.false_negative}**",
        f"- Precision: **{deity.precision:.2f}**  (the gate)",
        f"- Recall: **{deity.recall:.2f}**  (informational — misses are cheap to fix in review)",
    ]
    if deity.invented:
        lines += ["", "### Invented deities — inspect these first", ""]
        lines += [f"- `{x}`" for x in deity.invented[:25]]
    if deity.missed:
        lines += ["", "### Missed deities", ""]
        lines += [f"- `{x}`" for x in deity.missed[:25]]

    if weak:
        lines += [
            "",
            "## Action required",
            "",
            "These fields did not clear the gate. Reword the prompt for them, or drop",
            "them from the schema — shipping a field the model cannot judge adds",
            "label noise while looking like data.",
            "",
        ]
        lines += [f"- `{s.name}` ({s.agreement:.2f})" for s in sorted(weak, key=lambda s: s.agreement)]

    out = cfg.reports_dir / "annotation_agreement.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote %s", out)
    return out


def gold_set_plan(cfg: AnnotateConfig, style_counts: dict[str, int]) -> list[str]:
    """How many gold records each style needs — printed to guide manual labelling."""
    per_style = int(cfg.gold.get("target_per_folk_style", 3))
    lines = []
    for style, n in sorted(style_counts.items()):
        want = min(per_style, n)
        lines.append(f"{style:<14} {want} of {n}")
    return lines
