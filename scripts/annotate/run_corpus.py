"""Full-corpus annotation runner.

Processes folk or court (mughal) images through the three-pass SP3 pipeline.
Resume is automatic: already-annotated keys are skipped.

Usage:
    python -m scripts.annotate.run_corpus [--tradition folk|court|all] [--limit N] [--cost-interval N]

Pricing defaults match claude-haiku-4-5-20251001 ($1 / $5 per MTok).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent

# Haiku 4.5 list prices (MTok)
_INPUT_PRICE_MTOK = 1.0
_OUTPUT_PRICE_MTOK = 5.0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Full-corpus SP3 annotation runner")
    parser.add_argument(
        "--tradition", choices=["folk", "court", "all"], default="folk",
        help="Which tradition to annotate (default: folk)"
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Stop after this many NEW annotations (0 = no limit)"
    )
    parser.add_argument(
        "--cost-interval", type=int, default=50,
        help="Print running cost after every N completed annotations (default 50)"
    )
    parser.add_argument("--config", default="config_annotate.yaml")
    args = parser.parse_args(argv)

    from scripts.annotate.config import load_annotate_config
    from scripts.annotate.dataset_index import load_folk, load_mughal
    from scripts.annotate.annotator import Annotator, AnnotationStore
    from scripts.annotate.providers.base import get_provider

    cfg = load_annotate_config(PROJECT_ROOT / args.config)

    # Build record list for the requested tradition(s)
    records = []
    if args.tradition in ("folk", "all"):
        folk_report = load_folk(PROJECT_ROOT)
        if not folk_report.ok:
            print(f"WARNING folk: {len(folk_report.missing_files)} missing, "
                  f"{len(folk_report.duplicate_ids)} duplicates", file=sys.stderr)
        records.extend(folk_report.records)

    if args.tradition in ("court", "all"):
        court_report = load_mughal(PROJECT_ROOT)
        if not court_report.ok:
            print(f"WARNING court: {len(court_report.missing_files)} missing, "
                  f"{len(court_report.duplicate_ids)} duplicates", file=sys.stderr)
        records.extend(court_report.records)

    print(f"Tradition: {args.tradition}  |  Dataset: {len(records)} images total")

    # The store always uses the shared manifest; tables split by tradition.
    # For mixed runs we use the folk table (court rows go to mughal.jsonl via
    # the table_for() helper called inside annotator — but AnnotationStore here
    # only writes one table).  For court-only runs use the mughal table.
    if args.tradition == "court":
        table = cfg.project.get("mughal_table", "mughal")
    else:
        table = cfg.project.get("folk_table", "folk")

    store = AnnotationStore(
        PROJECT_ROOT / cfg.project["annotations_dir"],
        table,
    )
    already_done = len(store.done)
    if already_done:
        print(f"Resume: {already_done} images already annotated — will skip them")

    if args.limit > 0:
        print(f"Limit: {args.limit} new annotations")

    style_counts = {
        r.style: sum(1 for x in records if x.style == r.style)
        for r in records
    }

    provider = get_provider(cfg.annotate)
    base_url = getattr(provider, '_client', None)
    print(f"Provider: {cfg.annotate['provider']}  model: {cfg.annotate.get('model', '?')}")
    print(f"Cost reporting every {args.cost_interval} annotations\n")

    annotator = Annotator(
        provider=provider,
        store=store,
        style_counts=style_counts,
        max_tokens=cfg.annotate.get("max_tokens", 1200),
        cost_interval=args.cost_interval,
        input_price_per_mtok=_INPUT_PRICE_MTOK,
        output_price_per_mtok=_OUTPUT_PRICE_MTOK,
    )

    def _limited_records():
        new_count = 0
        for rec in records:
            if store.is_done(rec.key):
                yield rec
                continue
            if args.limit > 0 and new_count >= args.limit:
                break
            new_count += 1
            yield rec

    stats = annotator.run(_limited_records())

    total_cost = (
        stats.prompt_tokens * _INPUT_PRICE_MTOK / 1_000_000
        + stats.completion_tokens * _OUTPUT_PRICE_MTOK / 1_000_000
    )
    print("\n" + "=" * 60)
    print("FINAL STATS")
    print("=" * 60)
    print(stats.summary())
    print(f"Tokens:  {stats.prompt_tokens:,} input  /  {stats.completion_tokens:,} output")
    print(f"TOTAL COST:  ${total_cost:.4f}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
