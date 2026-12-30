#!/usr/bin/env python
"""Phase 2 CLI — annotate the folk-art and Mughal datasets.

Mirrors ``download_dataset.py`` in shape and flags so the two phases feel like
one project.

    python annotate_dataset.py --preflight              # check before spending calls
    python annotate_dataset.py --styles warli --limit 5 --dry-run
    python annotate_dataset.py --styles warli --limit 5  # live, 5 images
    python annotate_dataset.py                          # everything, resumable
    python annotate_dataset.py --tradition court        # Mughal only
    python annotate_dataset.py --export-labelstudio     # build review tasks
    python annotate_dataset.py --import-labelstudio <f> # merge reviewed labels
    python annotate_dataset.py --agreement              # score against the gold set
    python annotate_dataset.py --report                 # rebuild the summary

Runs are resumable: an interrupted run continues from
``annotations/_manifest.jsonl`` and never re-spends API calls.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from scripts.annotate import dataset_index as di
from scripts.annotate.config import load_annotate_config
from scripts.logging_setup import setup_logging

ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="annotate_dataset.py",
        description="Annotate the Indian folk-art and Mughal image datasets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", default="config_annotate.yaml")
    p.add_argument("--styles", nargs="*", default=None,
                   help="Only these styles (e.g. --styles warli gond)")
    p.add_argument("--tradition", choices=["folk", "court", "all"], default="all")
    p.add_argument("--limit", type=int, default=0,
                   help="Stop after N images (0 = no limit)")
    p.add_argument("--only", default=None,
                   help="Comma-separated image_ids to annotate (e.g. the gold set)")
    p.add_argument("--only-gold", action="store_true",
                   help="Annotate exactly the labelled gold images, for --agreement")
    p.add_argument("--only-review", action="store_true",
                   help="Re-annotate only records currently flagged needs_review")

    p.add_argument("--preflight", action="store_true",
                   help="Resolve metadata against files on disk and exit")
    p.add_argument("--audit", action="store_true",
                   help="Flag images that may not belong to their class (no deletions)")
    p.add_argument("--audit-verify", action="store_true",
                   help="Ask the vision model to confirm flagged images")
    p.add_argument("--audit-apply", action="store_true",
                   help="Write annotations/audit/exclusions.txt from the audit")
    p.add_argument("--audit-limit", type=int, default=0,
                   help="Cap how many flagged images --audit-verify checks")
    p.add_argument("--ignore-exclusions", action="store_true",
                   help="Annotate even images listed in exclusions.txt")
    p.add_argument("--dry-run", action="store_true",
                   help="Compose and print prompts, make no API call")
    p.add_argument("--dry-run-dir", default=None,
                   help="Also write dry-run prompts to this directory")

    p.add_argument("--export-labelstudio", action="store_true")
    p.add_argument("--import-labelstudio", metavar="EXPORT_JSON", default=None)
    p.add_argument("--gold-scaffold", action="store_true",
                   help="Select a stratified gold set and write blank scaffolds to label")
    p.add_argument("--gold-fill", action="store_true",
                   help="Apply annotations/gold/labels_*.json onto the gold scaffolds")
    p.add_argument("--gold-status", action="store_true",
                   help="Show which gold records are still unlabelled")
    p.add_argument("--agreement", action="store_true",
                   help="Compare annotations against the gold set")
    p.add_argument("--report", action="store_true",
                   help="Rebuild reports/annotation_summary.md and exit")
    p.add_argument("--freeze", metavar="VERSION", default=None,
                   help="Freeze the current tables and emit train/val/test splits")

    p.add_argument("--verbose", action="store_true")
    return p


def _preflight(reports: dict[str, di.IndexReport]) -> int:
    ok = True
    print("\n=== Pre-flight ===")
    for tradition, rep in reports.items():
        print(f"\n[{tradition}]")
        print(f"  annotatable : {len(rep.records)}")
        print(f"  missing file: {len(rep.missing_files)}")
        print(f"  orphan file : {len(rep.orphan_files)}")
        print(f"  duplicate id: {len(rep.duplicate_ids)}")
        if rep.records:
            print("  by style    :")
            for style, n in rep.counts_by_style().items():
                mark = "  <- rare, will be 100% reviewed" if n <= 20 else ""
                print(f"      {style:<14} {n:>4}{mark}")
        for m in rep.missing_files[:10]:
            print(f"    MISSING {m.image_id}: {m.abs_path}")
        for o in rep.orphan_files[:10]:
            print(f"    ORPHAN  {o}")
        if not rep.ok:
            ok = False

    total = sum(len(r.records) for r in reports.values())
    print(f"\nTotal annotatable: {total}")
    print("Pre-flight:", "OK" if ok else "PROBLEMS FOUND")
    return 0 if ok else 1


def _select(rep: di.IndexReport, styles: list[str] | None, limit: int,
            only: set[str] | None = None) -> list[di.ImageRecord]:
    recs = rep.records
    if only:
        recs = [r for r in recs if r.image_id in only]
    if styles:
        wanted = {s.lower() for s in styles}
        recs = [r for r in recs if r.style.lower() in wanted]
    recs = sorted(recs, key=lambda r: (r.style, r.image_id))
    return recs[:limit] if limit > 0 else recs


def _labelled_gold_ids(cfg) -> set[str]:
    """image_ids that carry a human rubric score — i.e. actually labelled."""
    ids: set[str] = set()
    for name in ("folk_gold.jsonl", "mughal_gold.jsonl"):
        path = cfg.gold_dir / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if _unwrap(row, "style_alignment_score") is not None:
                ids.add(str(_unwrap(row, "image_id", "")))
    return {i for i in ids if i}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    cfg = load_annotate_config(ROOT / args.config)
    setup_logging(cfg.logs_dir, logging.DEBUG if args.verbose else logging.INFO)
    log = logging.getLogger("folkart").getChild("annotate.cli")

    reports = di.load_all(ROOT)
    if args.tradition != "all":
        key = di.TRADITION_COURT if args.tradition == "court" else di.TRADITION_FOLK
        reports = {key: reports[key]}

    if args.preflight:
        return _preflight(reports)

    # --- side-channel commands ---------------------------------------
    if args.report:
        from scripts.annotate.reporting import write_summary
        out = write_summary(cfg)
        print(f"Wrote {out}")
        return 0

    if args.audit or args.audit_verify or args.audit_apply:
        from scripts.annotate import audit as audit_mod
        suspects = audit_mod.audit(reports)
        log.info("Flagged %d image(s)", len(suspects))

        if args.audit_verify:
            from scripts.annotate.providers import get_provider
            try:
                provider = get_provider(cfg.annotate)
            except RuntimeError as exc:
                print(f"\n{exc}\n", file=sys.stderr)
                return 2
            n = audit_mod.verify(suspects, provider, limit=args.audit_limit)
            print(f"Visually verified {n} flagged image(s)")

        out = audit_mod.write_report(cfg, suspects, reports)
        sus = audit_mod.write_suspects(cfg, suspects)
        print(f"Wrote {out}")
        print(f"Wrote {sus}")
        if args.audit_apply:
            print(f"Wrote {audit_mod.write_exclusions(cfg, suspects)}")
        return 0

    if args.gold_scaffold:
        from scripts.annotate.gold import write_scaffold
        for out in write_scaffold(cfg, reports):
            print(f"Wrote {out}")
        print(f"Worksheet: {cfg.gold_dir / 'WORKSHEET.md'}")
        return 0

    if args.gold_fill or args.gold_status:
        from scripts.annotate.gold_fill import apply_labels, coverage
        rc = 0
        for table, labels_name in (("folk_gold.jsonl", "labels_folk.json"),
                                   ("mughal_gold.jsonl", "labels_mughal.json")):
            scaffold = cfg.gold_dir / table
            if not scaffold.exists():
                continue
            if args.gold_fill:
                labels_path = cfg.gold_dir / labels_name
                if labels_path.exists():
                    raw = json.loads(labels_path.read_text(encoding="utf-8"))
                    labels = {k: v for k, v in raw.items() if not k.startswith("_")}
                    try:
                        n, _ = apply_labels(scaffold, labels, annotator="claude-opus-5")
                        print(f"{table}: filled {n} record(s)")
                    except ValueError as exc:
                        print(f"{table}: {exc}", file=sys.stderr)
                        rc = 1
            done, total, todo = coverage(scaffold)
            print(f"{table}: {done}/{total} labelled")
            if todo:
                print("  outstanding: " + ", ".join(todo))
        return rc

    if args.agreement:
        from scripts.annotate.agreement import write_agreement_report
        out = write_agreement_report(cfg)
        if out is None:
            print("No gold set found. Build annotations/gold/*.jsonl first —"
                  " see the gold section of config_annotate.yaml.")
            return 1
        print(f"Wrote {out}")
        return 0

    if args.export_labelstudio:
        from scripts.annotate.labelstudio_io import export_tasks
        for tradition, rep in reports.items():
            out = export_tasks(cfg, tradition, rep)
            if out:
                print(f"Wrote {out}")
        return 0

    if args.import_labelstudio:
        from scripts.annotate.labelstudio_io import import_export
        n = import_export(cfg, Path(args.import_labelstudio))
        print(f"Merged {n} reviewed annotation(s)")
        return 0

    if args.freeze:
        from scripts.annotate.reporting import freeze_version
        out = freeze_version(cfg, args.freeze)
        print(f"Froze annotations as {out}")
        return 0

    # --- the annotation run ------------------------------------------
    from scripts.annotate.annotator import Annotator, AnnotationStore

    provider = None
    if not args.dry_run:
        from scripts.annotate.providers import get_provider
        try:
            provider = get_provider(cfg.annotate)
        except RuntimeError as exc:
            print(f"\n{exc}\n", file=sys.stderr)
            return 2
    else:
        provider = _NullProvider()

    # Skip images the audit excluded, unless explicitly overridden.
    excluded: set[str] = set()
    if not args.ignore_exclusions:
        from scripts.annotate.audit import load_exclusions
        excluded = load_exclusions(cfg)
        if excluded:
            log.info("Skipping %d image(s) listed in audit exclusions", len(excluded))

    only: set[str] | None = None
    if args.only_gold:
        only = _labelled_gold_ids(cfg)
        log.info("Restricting to %d labelled gold image(s)", len(only))
    elif args.only:
        only = {s.strip() for s in args.only.split(",") if s.strip()}

    grand = None
    for tradition, rep in reports.items():
        records = _select(rep, args.styles, args.limit, only)
        if excluded:
            records = [r for r in records if r.image_id not in excluded]
        if not records:
            log.info("%s: nothing selected", tradition)
            continue

        style_counts = rep.counts_by_style()
        store = AnnotationStore(cfg.annotations_dir, cfg.table_for(tradition))

        if args.only_review:
            flagged = _flagged_keys(store.table_path)
            records = [r for r in records if r.key in flagged]
            store.done -= flagged
            log.info("%s: %d record(s) flagged for re-annotation", tradition, len(records))

        log.info("%s: annotating %d image(s)", tradition, len(records))
        ann = Annotator(
            provider, store,
            style_counts=style_counts,
            max_tokens=int(cfg.annotate.get("max_tokens", 2048)),
            dry_run=args.dry_run,
            dry_run_dir=Path(args.dry_run_dir) if args.dry_run_dir else None,
        )
        stats = ann.run(records)
        log.info("%s: %s", tradition, stats.summary())
        grand = stats

    if grand and not args.dry_run:
        from scripts.annotate.reporting import write_summary
        out = write_summary(cfg)
        log.info("Wrote %s", out)

    return 0


def _flagged_keys(table_path: Path) -> set[str]:
    import json
    keys: set[str] = set()
    if not table_path.exists():
        return keys
    with table_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("needs_review"):
                tradition = _unwrap(row, "tradition")
                image_id = _unwrap(row, "image_id")
                if tradition and image_id:
                    keys.add(f"{tradition}:{image_id}")
    return keys


def _unwrap(row: dict, name: str, default=None):
    v = row.get(name)
    if isinstance(v, dict) and "value" in v:
        return v["value"]
    return default if v is None else v


class _NullProvider:
    """Stands in during --dry-run so no key is required to inspect prompts."""

    name = "dry-run"
    model = "dry-run"

    def complete(self, *_a, **_kw):  # pragma: no cover - never called
        raise RuntimeError("dry-run provider cannot complete")


if __name__ == "__main__":
    raise SystemExit(main())
