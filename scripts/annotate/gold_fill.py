"""Apply compact hand-authored labels onto the gold scaffolds.

Writing ~40 records of wrapped `{value, source, confidence}` JSON by hand is
error-prone and unreadable. A labeller instead writes one flat dict per image::

    "warli_0003": {
        "support_medium": "paper",
        "line_conformity": 17,
        "motif_tags": ["triangle-figure", "hut-dwelling"],
        "deities": [],
        ...
    }

and this module wraps, validates against the same vocabularies the model is held
to, and sums the rubric. Labels that violate the vocabulary fail loudly here —
a gold set with an out-of-vocabulary value would silently score every model
answer for that field as wrong.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..logging_setup import get_logger
from . import schema

log = get_logger("annotate.goldfill")

RUBRIC_AXES = ["line_conformity", "palette_conformity",
               "motif_conformity", "composition_conformity"]


def _unwrap(row: dict, name: str, default: Any = None) -> Any:
    v = row.get(name)
    if isinstance(v, dict) and "value" in v:
        return v["value"]
    return default if v is None else v


def apply_labels(
    scaffold_path: Path,
    labels: dict[str, dict[str, Any]],
    *,
    annotator: str,
    strict: bool = True,
) -> tuple[int, list[str]]:
    """Merge `labels` (keyed by image_id) into a gold scaffold in place."""
    rows = [json.loads(l) for l in scaffold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    problems: list[str] = []
    filled = 0

    for row in rows:
        image_id = str(_unwrap(row, "image_id", ""))
        style = str(_unwrap(row, "style", ""))
        tradition = str(_unwrap(row, "tradition", ""))
        given = labels.get(image_id)
        if not given:
            continue

        for name, value in given.items():
            spec = schema.FIELDS_BY_NAME.get(name)
            if spec is None:
                problems.append(f"{image_id}: unknown field {name!r}")
                continue

            allowed = schema.allowed_values(spec, style)
            if spec.kind == "enum" and allowed and value is not None and value not in allowed:
                problems.append(f"{image_id}.{name}: {value!r} not in vocabulary")
                continue
            if spec.kind == "enum_list" and allowed and isinstance(value, list):
                bad = [v for v in value if v not in allowed]
                if bad:
                    problems.append(f"{image_id}.{name}: {bad} not in vocabulary")
                    continue

            row[name] = schema.make_field(value, "human", 1.0)

        # Deity keys must exist in the lexicon, same rule the model is held to.
        for d in (given.get("deities") or []):
            if d.get("name") not in schema.load_deities():
                problems.append(f"{image_id}: unknown deity {d.get('name')!r}")

        axes = [given.get(a) for a in RUBRIC_AXES]
        if all(isinstance(a, int) for a in axes):
            row["style_alignment_score"] = schema.make_field(int(sum(axes)), "derived", 1.0)

        row["annotator_id"] = schema.make_field(annotator, "human", 1.0)
        row["reviewed"] = schema.make_field(True, "human", 1.0)
        row["prompt_version"] = schema.make_field("gold", "human", 1.0)
        filled += 1

        remaining = schema.validate(row, style=style, tradition=tradition)
        problems.extend(f"{image_id}: {p}" for p in remaining)

    if problems and strict:
        for p in problems[:40]:
            log.error(p)
        raise ValueError(f"{len(problems)} problem(s) in gold labels; nothing written")

    scaffold_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    log.info("Filled %d/%d record(s) in %s", filled, len(rows), scaffold_path.name)
    return filled, problems


def coverage(scaffold_path: Path) -> tuple[int, int, list[str]]:
    """How many records still have no rubric score — i.e. remain unlabelled."""
    rows = [json.loads(l) for l in scaffold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    todo = [str(_unwrap(r, "image_id", "")) for r in rows
            if _unwrap(r, "style_alignment_score") is None]
    return len(rows) - len(todo), len(rows), todo
