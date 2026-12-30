"""Label Studio round-trip: export pre-annotations, import reviewed labels.

Model output is exported as Label Studio **predictions**, not annotations. That
distinction is the whole point of the review design: the reviewer sees the
form already filled in and accepts or corrects it, rather than typing ~30 fields
from scratch. It is the difference between a few minutes per image and a few
seconds.

The labelling config is generated from the schema so the two cannot drift — add
a field to ``schema.py`` and the review UI grows a control for it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..logging_setup import get_logger
from . import schema
from .config import AnnotateConfig
from .dataset_index import IndexReport

log = get_logger("annotate.ls")

#: Fields the reviewer actually adjudicates. The derived section is measured,
#: not judged, so it is shown read-only rather than made editable.
REVIEWABLE_SECTIONS = {schema.SECTION_FORM, schema.SECTION_CONTENT, schema.SECTION_SCORING}


def build_labeling_config(style: str, tradition: str) -> str:
    """Generate the Label Studio XML labelling interface for a style."""
    parts: list[str] = ['<View>',
                        '  <Style>.lsf-main-content { max-width: 100%; }</Style>',
                        '  <View style="display:flex">',
                        '    <View style="flex:55%">',
                        '      <Image name="image" value="$image" zoom="true" '
                        'zoomControl="true" rotateControl="false"/>',
                        '      <Header value="$context"/>',
                        '    </View>',
                        '    <View style="flex:45%; padding-left:1em; overflow-y:auto; '
                        'max-height:90vh">']

    for spec in schema.ALL_FIELDS:
        if spec.section not in REVIEWABLE_SECTIONS:
            continue
        if spec.mughal_only and tradition != "court":
            continue
        if spec.name in ("deities", "figure_genders", "dominant_colors"):
            continue  # handled below as structured blocks
        if spec.name == "style_alignment_score":
            continue  # derived from the four axes, not directly editable

        allowed = schema.allowed_values(spec, style)
        name = spec.name

        if spec.kind == "enum" and allowed:
            parts.append(f'      <Header value="{name}"/>')
            parts.append(f'      <Choices name="{name}" toName="image" choice="single" '
                         f'showInLine="false">')
            parts += [f'        <Choice value="{v}"/>' for v in allowed]
            parts.append('      </Choices>')
        elif spec.kind == "enum_list" and allowed:
            parts.append(f'      <Header value="{name}"/>')
            parts.append(f'      <Choices name="{name}" toName="image" choice="multiple" '
                         f'showInLine="false">')
            parts += [f'        <Choice value="{v}"/>' for v in allowed]
            parts.append('      </Choices>')
        elif spec.kind == "bool":
            parts.append(f'      <Header value="{name}"/>')
            parts.append(f'      <Choices name="{name}" toName="image" choice="single">')
            parts.append('        <Choice value="true"/><Choice value="false"/>')
            parts.append('      </Choices>')
        elif spec.kind in ("int", "float"):
            lo = spec.minimum if spec.minimum is not None else 0
            hi = spec.maximum if spec.maximum is not None else 100
            step = "1" if spec.kind == "int" else "0.05"
            parts.append(f'      <Header value="{name} ({lo}-{hi})"/>')
            parts.append(f'      <Number name="{name}" toName="image" min="{lo}" '
                         f'max="{hi}" step="{step}"/>')
        elif spec.kind == "str":
            parts.append(f'      <Header value="{name}"/>')
            parts.append(f'      <TextArea name="{name}" toName="image" rows="2" '
                         f'maxSubmissions="1" editable="true"/>')

    # Iconography is adjudicated as free text against the cited evidence: the
    # reviewer is checking a claim, not re-deriving it from a dropdown.
    parts.append('      <Header value="deities (name | evidence) — verify or clear"/>')
    parts.append('      <TextArea name="deities_reviewed" toName="image" rows="4" '
                 'maxSubmissions="1" editable="true"/>')
    parts.append('      <Header value="figure_genders (male/female/ambiguous/child)"/>')
    parts.append('      <TextArea name="figure_genders_reviewed" toName="image" rows="1" '
                 'maxSubmissions="1" editable="true"/>')

    parts += ['    </View>', '  </View>', '</View>']
    return "\n".join(parts)


def _unwrap(row: dict, name: str, default: Any = None) -> Any:
    v = row.get(name)
    if isinstance(v, dict) and "value" in v:
        return v["value"]
    return default if v is None else v


def _to_prediction(row: dict, style: str, tradition: str) -> dict:
    """Convert one annotation row into a Label Studio prediction block."""
    results: list[dict] = []

    for spec in schema.ALL_FIELDS:
        if spec.section not in REVIEWABLE_SECTIONS:
            continue
        if spec.mughal_only and tradition != "court":
            continue
        if spec.name in ("deities", "figure_genders", "dominant_colors",
                         "style_alignment_score"):
            continue

        value = _unwrap(row, spec.name)
        if value is None or value == "" or value == []:
            continue

        if spec.kind == "enum":
            results.append(_result(spec.name, "choices", {"choices": [str(value)]}))
        elif spec.kind == "enum_list":
            results.append(_result(spec.name, "choices", {"choices": [str(v) for v in value]}))
        elif spec.kind == "bool":
            results.append(_result(spec.name, "choices", {"choices": [str(bool(value)).lower()]}))
        elif spec.kind in ("int", "float"):
            results.append(_result(spec.name, "number", {"number": value}))
        elif spec.kind == "str":
            results.append(_result(spec.name, "textarea", {"text": [str(value)]}))

    deities = _unwrap(row, "deities", []) or []
    if deities:
        text = "\n".join(
            f"{d.get('name')} | conf={d.get('confidence')} | "
            f"verified={d.get('attributes_verified')} | {d.get('iconographic_evidence','')}"
            for d in deities
        )
    else:
        text = "(none)"
    results.append(_result("deities_reviewed", "textarea", {"text": [text]}))

    genders = _unwrap(row, "figure_genders", {}) or {}
    results.append(_result("figure_genders_reviewed", "textarea",
                           {"text": [json.dumps(genders)]}))

    return {"model_version": str(_unwrap(row, "model_id", "unknown")), "result": results}


def _result(name: str, rtype: str, value: dict) -> dict:
    return {"from_name": name, "to_name": "image", "type": rtype, "value": value}


def export_tasks(cfg: AnnotateConfig, tradition: str, rep: IndexReport) -> Path | None:
    """Write Label Studio tasks + labelling configs for one tradition.

    Tasks are ordered so the records that most need a human come first:
    flagged records before clean ones, rare styles before well-covered ones.
    A reviewer who runs out of time has then spent it where it counted.
    """
    table = cfg.table_for(tradition)
    src = cfg.annotations_dir / f"{table}.jsonl"
    if not src.exists():
        log.warning("No annotations to export at %s", src)
        return None

    out_dir = cfg.labelstudio_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    style_counts = rep.counts_by_style()
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]

    tasks: list[dict] = []
    styles_seen: set[str] = set()

    for row in rows:
        style = str(_unwrap(row, "style", ""))
        styles_seen.add(style)
        local = str(_unwrap(row, "local_path", ""))
        image_id = str(_unwrap(row, "image_id", ""))

        reasons = row.get("review_reasons") or []
        context = (
            f"{image_id} | {style} | {_unwrap(row, 'museum', '')} | "
            f"score={_unwrap(row, 'style_alignment_score', '-')} | "
            f"flags: {', '.join(reasons) or 'none'}"
        )

        tasks.append({
            "data": {
                # Label Studio serves local files via its own storage; this is
                # the path you point LOCAL_FILES_DOCUMENT_ROOT at.
                "image": f"/data/local-files/?d={local}",
                "image_id": image_id,
                "style": style,
                "tradition": tradition,
                "context": context,
            },
            "predictions": [_to_prediction(row, style, tradition)],
            "meta": {
                "needs_review": bool(row.get("needs_review")),
                "rare_style": style_counts.get(style, 0) <= 20,
                "review_reasons": reasons,
            },
        })

    tasks.sort(key=lambda t: (
        not t["meta"]["needs_review"],      # flagged first
        not t["meta"]["rare_style"],        # then rare styles
        t["data"]["style"],
        t["data"]["image_id"],
    ))

    tasks_path = out_dir / f"{table}_tasks.json"
    tasks_path.write_text(json.dumps(tasks, indent=2, ensure_ascii=False), encoding="utf-8")

    for style in sorted(s for s in styles_seen if s):
        cfg_path = out_dir / f"labeling_config_{style}.xml"
        cfg_path.write_text(build_labeling_config(style, tradition), encoding="utf-8")

    readme = out_dir / "README.md"
    if not readme.exists():
        readme.write_text(_REVIEW_README, encoding="utf-8")

    log.info("Exported %d task(s) to %s", len(tasks), tasks_path)
    return tasks_path


def import_export(cfg: AnnotateConfig, export_path: Path) -> int:
    """Merge a Label Studio export back into the annotation tables.

    Reviewer values overwrite model values and are stamped ``source: human``
    with confidence 1.0, so the finished table shows exactly which fields a
    person stood behind.
    """
    export_path = Path(export_path)
    if not export_path.exists():
        raise FileNotFoundError(export_path)

    payload = json.loads(export_path.read_text(encoding="utf-8"))
    reviewed: dict[str, dict] = {}

    for task in payload:
        image_id = (task.get("data") or {}).get("image_id")
        if not image_id:
            continue
        annotations = task.get("annotations") or []
        if not annotations:
            continue
        # Last completed annotation wins.
        result = annotations[-1].get("result") or []
        values: dict[str, Any] = {}
        for r in result:
            name = r.get("from_name")
            val = r.get("value") or {}
            if "choices" in val:
                choices = val["choices"]
                spec = schema.FIELDS_BY_NAME.get(name)
                if spec and spec.kind == "bool":
                    values[name] = str(choices[0]).lower() == "true"
                elif spec and spec.kind == "enum":
                    values[name] = choices[0]
                else:
                    values[name] = choices
            elif "number" in val:
                values[name] = val["number"]
            elif "text" in val:
                text = val["text"]
                values[name] = text[0] if isinstance(text, list) and text else ""
        reviewed[image_id] = values

    if not reviewed:
        log.warning("No completed annotations found in %s", export_path)
        return 0

    merged = 0
    for table in {cfg.table_for("folk"), cfg.table_for("court")}:
        path = cfg.annotations_dir / f"{table}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        changed = False
        for row in rows:
            image_id = str(_unwrap(row, "image_id", ""))
            if image_id not in reviewed:
                continue
            for name, value in reviewed[image_id].items():
                if name.endswith("_reviewed"):
                    row[name.replace("_reviewed", "") + "_review_text"] = value
                    continue
                if name in schema.FIELDS_BY_NAME:
                    row[name] = schema.make_field(value, "human", 1.0)
            row["reviewed"] = schema.make_field(True, "human", 1.0)
            # Re-sum the rubric: a reviewer who corrected an axis must not
            # leave a stale total behind it.
            axes = [_unwrap(row, a) for a in ("line_conformity", "palette_conformity",
                                              "motif_conformity", "composition_conformity")]
            if all(isinstance(a, (int, float)) for a in axes):
                row["style_alignment_score"] = schema.make_field(int(sum(axes)), "derived", 1.0)
            row["needs_review"] = False
            merged += 1
            changed = True

        if changed:
            with path.open("w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.info("Updated %s", path)

    return merged


_REVIEW_README = """# Label Studio review

Model output arrives here as **predictions**, so review is accept-or-correct,
not type-from-scratch.

## Setup

```bash
pip install label-studio
# Point Label Studio at the image files (adjust the path to your checkout):
$env:LOCAL_FILES_SERVING_ENABLED = "true"
$env:LOCAL_FILES_DOCUMENT_ROOT = "D:/BTP 1"
label-studio start
```

1. Create a project per style (the labelling configs are per-style because the
   motif vocabulary differs).
2. Settings -> Labeling Interface -> paste `labeling_config_<style>.xml`.
3. Import `folk_tasks.json` or `mughal_tasks.json`.
4. Review. Tasks are pre-sorted: flagged records first, then rare styles.

## What to check first

The `context` line above each image lists the flags that put it in front of you:

| Flag | What to check |
|---|---|
| `deity-weak-evidence` | The model named a deity without citing two visible attributes. Verify or clear it. |
| `palette-contradicts-derived` | The model's `palette_family` disagrees with the measured colours. |
| `alignment-midband` | Score landed in 40-60 — the model hedging. Commit to a judgement. |
| `gender-cue-missing` | It claimed gender was readable but cited no cue. |
| `rare-style-full-review` | Style has <=20 images; every one carries weight. |
| `json-repaired` | The response needed repair; treat the whole record with suspicion. |

## Export

Export as **JSON**, then merge:

```bash
python annotate_dataset.py --import-labelstudio path/to/export.json
```

Reviewer values overwrite model values and are recorded as `source: human`.
"""
