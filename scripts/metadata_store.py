"""Persistence of metadata rows, per-run manifest (resume state) and CSV output.

Three artefacts are maintained:
  * metadata/<style>.csv        one CSV per style (as in the brief's example)
  * metadata.csv (project root) master CSV of every accepted image
  * metadata/_manifest.jsonl    append-only log of processed record keys so an
                                interrupted run resumes without re-downloading.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from .logging_setup import get_logger
from .models import METADATA_FIELDS

log = get_logger("store")


class MetadataStore:
    def __init__(self, metadata_dir: Path, master_csv: Path):
        self.metadata_dir = Path(metadata_dir)
        self.master_csv = Path(master_csv)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.metadata_dir / "_manifest.jsonl"

        self.rows: list[dict] = []
        self.processed: set[str] = set()   # record keys already handled
        self._style_counters: dict[str, int] = {}

        self._load_existing()

    # ------------------------------------------------------------------
    def _load_existing(self) -> None:
        """Rebuild in-memory state from prior runs for resume + dedup seeding."""
        if self.master_csv.exists():
            try:
                df = pd.read_csv(self.master_csv, dtype=str).fillna("")
                self.rows = df.to_dict("records")
                for r in self.rows:
                    self.processed.add(f"{r.get('source','')}:{r.get('_source_id', _extract_source_id(r))}")
                log.info("Loaded %d existing metadata rows", len(self.rows))
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not read existing master CSV: %s", exc)

        # Manifest is the authoritative processed-key set (covers rejects too).
        if self.manifest_path.exists():
            with self.manifest_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        self.processed.add(rec["key"])
                    except (ValueError, KeyError):
                        continue
            log.info("Manifest: %d record keys already processed", len(self.processed))

        # Seed per-style counters from filenames already recorded.
        for r in self.rows:
            style = r.get("style", "")
            fname = r.get("filename", "")
            n = _index_from_filename(fname)
            if style and n:
                self._style_counters[style] = max(self._style_counters.get(style, 0), n)

    # ------------------------------------------------------------------
    def is_processed(self, key: str) -> bool:
        return key in self.processed

    def next_image_id(self, style: str) -> tuple[str, int]:
        n = self._style_counters.get(style, 0) + 1
        self._style_counters[style] = n
        return f"{style}_{n:04d}", n

    def mark_processed(self, key: str, outcome: str, detail: str = "") -> None:
        """Append to the manifest so this key is skipped on resume."""
        self.processed.add(key)
        with self.manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "outcome": outcome, "detail": detail}) + "\n")

    def add_row(self, row: dict) -> None:
        self.rows.append(row)

    # ------------------------------------------------------------------
    def counts_per_style(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self.rows:
            counts[r.get("style", "")] = counts.get(r.get("style", ""), 0) + 1
        return counts

    @property
    def accepted_count(self) -> int:
        return len(self.rows)

    def flush(self) -> None:
        """Write master CSV + per-style CSVs from the in-memory rows."""
        if not self.rows:
            log.info("No rows to write.")
            # Still emit an empty, correctly-headed master CSV.
            pd.DataFrame(columns=METADATA_FIELDS).to_csv(self.master_csv, index=False)
            return

        df = pd.DataFrame(self.rows)
        # Guarantee canonical column order; keep any extras at the end.
        ordered = [c for c in METADATA_FIELDS if c in df.columns]
        extras = [c for c in df.columns if c not in METADATA_FIELDS]
        df = df[ordered + extras]

        df.to_csv(self.master_csv, index=False, encoding="utf-8")
        log.info("Wrote master CSV: %s (%d rows)", self.master_csv, len(df))

        for style, sub in df.groupby("style"):
            out = self.metadata_dir / f"{style}.csv"
            sub.to_csv(out, index=False, encoding="utf-8")
            log.debug("Wrote %s (%d rows)", out, len(sub))


def today_str() -> str:
    return date.today().isoformat()


def _index_from_filename(fname: str) -> int:
    """warli_0007.jpg -> 7."""
    stem = Path(fname).stem
    if "_" in stem:
        tail = stem.rsplit("_", 1)[-1]
        if tail.isdigit():
            return int(tail)
    return 0


def _extract_source_id(row: dict) -> str:
    """Fallback source id from a persisted row (source_url tail)."""
    return Path(str(row.get("source_url", ""))).name
