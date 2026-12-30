"""Report generation: dataset_summary.md and reports/duplicates.md.

Reads the accepted rows (in memory or from metadata.csv) plus the run's
duplicate hits, and writes the human-readable coverage report required by the
brief.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config_loader import Config
from .dedup import DedupIndex
from .logging_setup import get_logger
from .models import METADATA_FIELDS

log = get_logger("report")

# Fields that must be present for a record to count as "complete".
_KEY_FIELDS = ["style", "title", "source_url", "image_url", "license",
               "authenticity", "resolution", "sha256"]


def _rows_to_frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=METADATA_FIELDS)
    df = pd.DataFrame(rows)
    for col in METADATA_FIELDS:
        if col not in df.columns:
            df[col] = ""
    return df.fillna("")


def _avg_resolution(df: pd.DataFrame) -> str:
    if df.empty:
        return "n/a"
    w = pd.to_numeric(df["width"], errors="coerce").dropna()
    h = pd.to_numeric(df["height"], errors="coerce").dropna()
    if w.empty or h.empty:
        return "n/a"
    return f"{int(w.mean())} x {int(h.mean())} px (mean)  |  median {int(w.median())} x {int(h.median())} px"


def _md_table(counter: dict, col_a: str, col_b: str = "Images") -> str:
    if not counter:
        return "_none_\n"
    lines = [f"| {col_a} | {col_b} |", "|---|---|"]
    for key, val in sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        label = str(key) if str(key).strip() else "_(unspecified)_"
        lines.append(f"| {label} | {val} |")
    return "\n".join(lines) + "\n"


def generate_summary(cfg: Config, rows: list[dict], dedup: DedupIndex, stats: dict) -> Path:
    df = _rows_to_frame(rows)
    total = len(df)

    per_style = dict(Counter(df["style"])) if total else {}
    per_museum = dict(Counter(df["museum"])) if total else {}
    per_source = dict(Counter(df["source"])) if total else {}
    per_century = dict(Counter(df["century"])) if total else {}
    per_region = dict(Counter(df["region"])) if total else {}
    per_auth = dict(Counter(df["authenticity"])) if total else {}
    per_era = dict(Counter(df[df["era"] != ""]["era"])) if total else {}

    # Artist coverage: named artists only.
    artists = [a for a in df["artist"].tolist() if str(a).strip() and str(a).lower() not in ("unknown", "anonymous")] if total else []
    per_artist = dict(Counter(artists))
    known_artist_pct = (len(artists) / total * 100) if total else 0

    # Missing-metadata audit.
    missing_report = {}
    for field in _KEY_FIELDS:
        if field in df.columns and total:
            miss = int((df[field].astype(str).str.strip() == "").sum())
            if miss:
                missing_report[field] = miss

    targets = cfg.targets
    per_style_min = targets.get("per_style_min", 50)

    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines: list[str] = []
    lines.append(f"# Dataset Summary — {cfg.project.get('name', 'Folk Art Dataset')}")
    lines.append("")
    lines.append(f"_Generated: {generated}_")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append(f"- **Total accepted images:** {total}")
    lines.append(f"- **Target range:** {targets.get('total_min')}–{targets.get('total_max')} "
                 f"({per_style_min}–{targets.get('per_style_max')} per style)")
    lines.append(f"- **Styles covered:** {len([s for s, c in per_style.items() if c > 0])} / {len(cfg.styles)}")
    lines.append(f"- **Average resolution:** {_avg_resolution(df)}")
    if dedup.duplicates:
        lines.append(f"- **Duplicates rejected last run:** {len(dedup.duplicates)}")
    lines.append(f"- **Named-artist coverage:** {known_artist_pct:.0f}% ({len(artists)} of {total}) "
                 f"— folk works are largely anonymous/communal; Commons attributions are intentionally not claimed as artists")
    lines.append("")

    # Run statistics belong to a specific collection run; when the report is
    # regenerated from the master CSV (--report-only) there are none to show.
    if stats and any(stats.values()):
        lines.append("## Last run statistics")
        lines.append("")
        lines.append("| Stage | Count |")
        lines.append("|---|---|")
        for k in ("downloaded", "accepted", "rejected", "duplicates", "download_failed", "skipped_processed"):
            lines.append(f"| {k.replace('_', ' ')} | {stats.get(k, 0)} |")
        lines.append("")
    else:
        lines.append("_(Report regenerated from the master metadata.csv; "
                     "per-run download statistics are shown only right after a collection run.)_")
        lines.append("")

    lines.append("## Images per style")
    lines.append("")
    # Include zero-count styles so gaps are visible.
    style_counter = {s: per_style.get(s, 0) for s in cfg.styles}
    lines.append(_md_table(style_counter, "Style"))
    below = [s for s, c in style_counter.items() if c < per_style_min]
    if below:
        lines.append(f"> ⚠️ Below the per-style minimum ({per_style_min}): "
                     + ", ".join(f"`{s}` ({style_counter[s]})" for s in below))
        lines.append("")

    if per_era:
        lines.append("## Historical vs modern (era-split styles)")
        lines.append("")
        lines.append(_md_table(per_era, "Era"))

    lines.append("## Images per source")
    lines.append("")
    lines.append(_md_table(per_source, "Source"))

    lines.append("## Images per museum / collection")
    lines.append("")
    lines.append(_md_table(per_museum, "Museum"))

    lines.append("## Authenticity distribution")
    lines.append("")
    lines.append(_md_table(per_auth, "Authenticity"))

    lines.append("## Coverage by century")
    lines.append("")
    lines.append(_md_table(per_century, "Century"))

    lines.append("## Coverage by region")
    lines.append("")
    lines.append(_md_table(per_region, "Region"))

    lines.append("## Coverage by artist (named)")
    lines.append("")
    if per_artist:
        top = dict(Counter(artists).most_common(25))
        lines.append(_md_table(top, "Artist"))
        lines.append(f"_Total distinct named artists: {len(per_artist)}_")
    else:
        lines.append("_No named artists — most folk-art museum records are anonymous/attributed to a community._")
    lines.append("")

    lines.append("## Missing metadata audit")
    lines.append("")
    if missing_report:
        lines.append(_md_table(missing_report, "Field", "Missing count"))
    else:
        lines.append("All key metadata fields are populated for every record. ✅")
    lines.append("")

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.summary_report
    out.write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote summary report: %s", out)
    return out


def generate_duplicate_report(cfg: Config, dedup: DedupIndex) -> Path:
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.reports_dir / cfg.dedup.get("report_file", "duplicates.md")

    lines = ["# Duplicate Detection Report", "",
             f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}_", "",
             "Duplicates were detected with SHA256 (exact) and pHash / aHash / dHash "
             "(near-duplicate). Near matches use a pHash Hamming distance threshold of "
             f"`{cfg.dedup.get('phash_max_distance', 6)}`.", "",
             f"**Total duplicates rejected this run:** {len(dedup.duplicates)}", ""]

    if dedup.duplicates:
        lines.append("| Method | Distance | Rejected (source:id) | Kept image | Kept path |")
        lines.append("|---|---|---|---|---|")
        for d in dedup.duplicates:
            lines.append(f"| {d.kind} | {d.distance} | `{d.duplicate_source_key}` | "
                         f"{d.kept_image_id} | {d.kept_path} |")
    else:
        lines.append("_No duplicates found in this run._")
    lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote duplicate report: %s", out)
    return out
