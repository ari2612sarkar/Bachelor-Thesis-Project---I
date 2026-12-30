#!/usr/bin/env python3
"""
Indian Folk Art Dataset — collection entry point.

Builds a research-quality dataset of Indian folk-art images from trusted
museum / cultural sources, with full provenance metadata, quality filtering,
SHA256 + perceptual-hash de-duplication, parallel resumable downloads, and
coverage reporting.

Usage
-----
    python download_dataset.py                 # full run using config.yaml
    python download_dataset.py --styles warli kalighat
    python download_dataset.py --dry-run       # search + report only, no writes
    python download_dataset.py --report-only   # rebuild reports from metadata.csv
    python download_dataset.py --config other.yaml --verbose

Everything is driven by config.yaml — adding a style or source needs no code
change here. See README.md for the full description.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Make the scripts/ package importable when run from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.config_loader import ConfigError, load_config  # noqa: E402
from scripts.logging_setup import setup_logging  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Collect a trusted-source Indian folk-art image dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    p.add_argument("--styles", nargs="*", default=None,
                   help="Restrict collection to these style keys (default: all)")
    p.add_argument("--dry-run", action="store_true",
                   help="Search and count candidates only; download nothing")
    p.add_argument("--report-only", action="store_true",
                   help="Regenerate reports from the existing metadata.csv and exit")
    p.add_argument("--verbose", action="store_true", help="Debug-level console logging")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"[config error] {exc}", file=sys.stderr)
        return 2

    for key in ("dataset_dir", "metadata_dir", "logs_dir", "reports_dir"):
        cfg.path(key).mkdir(parents=True, exist_ok=True)

    level = logging.DEBUG if args.verbose else logging.INFO
    log = setup_logging(cfg.logs_dir, level=level)
    log.info("=" * 68)
    log.info("Indian Folk Art Dataset collector v%s", cfg.project.get("version", "1.0"))

    # Optionally narrow the styles to process.
    if args.styles:
        wanted = set(args.styles)
        unknown = wanted - set(cfg.styles)
        if unknown:
            log.warning("Unknown style keys ignored: %s", ", ".join(sorted(unknown)))
        cfg.raw["styles"] = {k: v for k, v in cfg.styles.items() if k in wanted}
        if not cfg.styles:
            log.error("No valid styles selected — nothing to do.")
            return 2
    log.info("Styles: %s", ", ".join(cfg.styles))
    log.info("Sources enabled: %s", ", ".join(cfg.enabled_sources()) or "none")

    # Import here so a config error above fails fast without heavy deps.
    from scripts.pipeline import Pipeline
    from scripts import reporting

    if args.report_only:
        import pandas as pd
        from scripts.dedup import DedupIndex
        if not cfg.master_csv.exists():
            log.error("No metadata.csv found to report on: %s", cfg.master_csv)
            return 2
        rows = pd.read_csv(cfg.master_csv, dtype=str).fillna("").to_dict("records")
        reporting.generate_summary(cfg, rows, DedupIndex(), {})
        reporting.generate_duplicate_report(cfg, DedupIndex())
        log.info("Reports regenerated from %d rows.", len(rows))
        return 0

    pipeline = Pipeline(cfg)

    if args.dry_run:
        _dry_run(cfg, pipeline, log)
        return 0

    try:
        pipeline.run()
    except KeyboardInterrupt:
        log.warning("Interrupted — flushing partial results (resume-safe).")
        pipeline._finish()
        return 130

    log.info("Done. Accepted %d images. Master CSV: %s",
             pipeline.store.accepted_count, cfg.master_csv)
    log.info("Summary report: %s", cfg.summary_report)
    return 0


def _dry_run(cfg, pipeline, log) -> None:
    """Search every enabled source per style and report candidate counts only."""
    cap = int(cfg.targets.get("max_candidates_per_style_source", 120))
    log.info("--- DRY RUN (no downloads) ---")
    grand = 0
    for style_key, style_cfg in cfg.styles.items():
        line = [f"{style_key:12s}"]
        for source in pipeline.sources:
            n = sum(1 for _ in source.search(style_key, style_cfg, cap))
            grand += n
            line.append(f"{source.name}={n}")
        log.info("  " + "  ".join(line))
    log.info("Total candidates discovered across all styles/sources: %d", grand)
    pipeline.downloader.close()


if __name__ == "__main__":
    raise SystemExit(main())
