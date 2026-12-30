"""SP1 command line.

    python -m engine.cli ingest      # Phase 1 + Phase 2 artefacts -> claims
    python -m engine.cli validate    # check every stored claim
    python -m engine.cli resolve     # claims -> resolved view + queues
    python -m engine.cli calibrate   # measure annotators against the gold set
    python -m engine.cli stats       # statistics.json + a readable summary
    python -m engine.cli run         # ingest, resolve, stats in one pass
    python -m engine.cli show <id>   # one image's full story

`resolve` is safe to run as often as you like: it reads claims and rewrites
derived files. It never touches claims.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .catalogue.gates import build_capabilities
from .catalogue.loader import default_catalogue, load_catalogue
from .ingestion.artists import load_generated_artists
from .ingestion.pipeline import run_ingestion
from .models.enums import Status
from .provenance.registry import load_registry, write_calibration
from .provenance.reliability import apply_calibration, calibrate_annotator
from .reconciliation.reconciler import Reconciler
from .storage.claim_store import ClaimStore, ImageStore, group_by_image, write_jsonl
from .storage.views import write_views
from .statistics.stats import build_statistics, statistics_markdown
from .validation.validators import check_jsonl_wellformed, validate_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "annotations" / "engine"

QUEUE_STATUS = {
    "review_queue.jsonl": {Status.REVIEW},
    "human_required.jsonl": {Status.HUMAN_REQUIRED},
    "conflicts.jsonl": {Status.ADJUDICATION_REQUIRED, Status.EXPERT_REVIEW_REQUIRED},
}


def _ctx(args) -> tuple:
    catalogue = (
        load_catalogue(Path(args.fields)) if getattr(args, "fields", None)
        else default_catalogue()
    )
    # The generated artist registry is part of the catalogue for every command,
    # not just ingest: an artist_id claim written by one run must still validate
    # and resolve in the next.
    catalogue = catalogue.with_artists(load_generated_artists())
    registry = load_registry()
    return catalogue, registry


def _load_state(out_dir: Path):
    images = ImageStore(out_dir / "images.jsonl").load()
    claims = ClaimStore(out_dir / "claims.jsonl").load()
    return images, claims


def _capabilities(images, claims):
    categories = [c.value for c in claims if c.field == "membership_category"]
    return build_capabilities(
        artist_ids=[i.artist_id for i in images],
        category_values=categories,
        tradition_ids=[i.tradition_id for i in images],
        total_images=len(images),
    )


# ---------------------------------------------------------------------------
def cmd_ingest(args) -> int:
    catalogue, registry = _ctx(args)
    out_dir = Path(args.out)
    # `run_id` here is a session label only, carried through for logging and
    # for call-site compatibility with ingest_metadata_csv / ingest_flat_jsonl.
    # It no longer determines claim identity: `ingest` replays fixed source
    # files, and every claim's actual run_id is now derived from that file's
    # own content (see content_run_id in models/claim.py), so re-running this
    # command on unchanged sources is a true no-op regardless of what session
    # label this line produces.
    run_id = args.run_id or f"ingest-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"

    report = run_ingestion(
        project_root=PROJECT_ROOT, out_dir=out_dir,
        catalogue=catalogue, registry=registry, run_id=run_id,
    )
    path = out_dir / "ingestion_report.md"
    path.write_text(report.to_markdown(), encoding="utf-8")

    print(f"Images: {report.images_written}   Claims written: {report.claims_written}   "
          f"duplicates: {report.claims_duplicate}   rejected: {report.claims_rejected}")
    print(f"Report: {path}")
    return 0


def cmd_validate(args) -> int:
    catalogue, registry = _ctx(args)
    out_dir = Path(args.out)
    images, claims = _load_state(out_dir)

    report = validate_dataset(
        claims, catalogue,
        images=images,
        capabilities=_capabilities(images, claims),
        known_annotators=registry.ids(),
    )
    for p in (out_dir / "claims.jsonl", out_dir / "resolved.jsonl"):
        report.extend(check_jsonl_wellformed(p))

    path = out_dir / "validation_report.md"
    path.write_text(report.to_markdown(), encoding="utf-8")
    print(f"{len(claims)} claims checked -- {len(report.errors)} errors, "
          f"{len(report.warnings)} warnings")
    for f in report.errors[:10]:
        print(f"  {f}")
    print(f"Report: {path}")
    return 0 if report.ok else 1


def cmd_resolve(args) -> int:
    catalogue, registry = _ctx(args)
    out_dir = Path(args.out)
    images, claims = _load_state(out_dir)
    if not claims:
        print("No claims found. Run `ingest` first.", file=sys.stderr)
        return 1

    caps = _capabilities(images, claims)
    reconciler = Reconciler(catalogue, registry, capabilities=caps)
    tradition_of = {i.image_id: (i.tradition_id or "unknown") for i in images}

    by_image = group_by_image(claims)
    resolved = reconciler.resolve_all(by_image, tradition_of=tradition_of)

    write_jsonl(out_dir / "resolved.jsonl", resolved.values())

    for filename, statuses in QUEUE_STATUS.items():
        rows = [
            {
                "image_id": rec.image_id,
                "field": name,
                "status": rf.status.value,
                "value": rf.value,
                "resolution_method": rf.resolution_method.value,
                "resolution_reason": rf.resolution_reason,
                "reason_code": rf.reason_code,
                "supporting": rf.supporting,
                "dissenting": rf.dissenting,
                "source_claim_ids": rf.source_claim_ids,
                "weights_used": rf.weights_used,
                "resolver_version": rf.resolver_version,
            }
            for rec in resolved.values()
            for name, rf in rec.fields.items()
            if rf.status in statuses
        ]
        n = write_jsonl(out_dir / filename, rows)
        print(f"{filename}: {n}")

    if not args.no_views:
        n = write_views(
            out_dir / "records", images, by_image, resolved, reconciler.gate_results()
        )
        print(f"records/: {n} per-image views")

    print(f"resolved.jsonl: {len(resolved)} images, resolver {reconciler.version}")
    return 0


def cmd_calibrate(args) -> int:
    catalogue, registry = _ctx(args)
    out_dir = Path(args.out)
    images, claims = _load_state(out_dir)
    tradition_of = {i.image_id: (i.tradition_id or "unknown") for i in images}

    updated = {}
    for annotator_id in sorted({c.annotator_id for c in claims}):
        if annotator_id == args.reference:
            continue
        result = calibrate_annotator(
            claims, annotator_id=annotator_id, reference_id=args.reference,
            catalogue=catalogue, tradition_of=tradition_of,
            min_compared=args.min_compared,
        )
        if not result.per_field and not result.per_tradition:
            print(f"  {annotator_id}: no comparable overlap with {args.reference}")
            continue
        profile = apply_calibration(registry.get(annotator_id), result)
        updated[annotator_id] = profile
        print(f"  {annotator_id}: {len(result.per_field)} fields measured over "
              f"{result.images_overlapping} shared images")

    if not updated:
        print("Nothing to calibrate. Priors are unchanged and no file was written.")
        return 0

    path = write_calibration(updated)
    print(f"Wrote {path}")
    print("Priors in annotators.yaml are unchanged; no claim was modified.")
    return 0


def cmd_stats(args) -> int:
    catalogue, registry = _ctx(args)
    out_dir = Path(args.out)
    images, claims = _load_state(out_dir)

    caps = _capabilities(images, claims)
    reconciler = Reconciler(catalogue, registry, capabilities=caps)
    tradition_of = {i.image_id: (i.tradition_id or "unknown") for i in images}
    resolved = reconciler.resolve_all(group_by_image(claims), tradition_of=tradition_of)

    stats = build_statistics(
        images=images, claims=claims, resolved=resolved,
        catalogue=catalogue, registry=registry,
        gates=reconciler.gate_results(), resolver_version=reconciler.version,
    )
    (out_dir / "statistics.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    md = statistics_markdown(stats)
    (PROJECT_ROOT / "reports" / "engine_statistics.md").write_text(md, encoding="utf-8")
    print(md if args.print_report else
          f"statistics.json + reports/engine_statistics.md written")
    return 0


def cmd_run(args) -> int:
    for fn in (cmd_ingest, cmd_resolve, cmd_stats):
        rc = fn(args)
        if rc:
            return rc
    return 0


def cmd_show(args) -> int:
    path = Path(args.out) / "records" / f"{args.image_id}.json"
    if not path.exists():
        print(f"No view for {args.image_id}. Run `resolve` first.", file=sys.stderr)
        return 1
    print(path.read_text(encoding="utf-8"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="engine", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(DEFAULT_OUT), help="output directory")
    p.add_argument("--fields", help="alternative fields.yaml")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("ingest", help="ingest Phase 1 and Phase 2 artefacts")
    s.add_argument("--run-id")
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("validate", help="validate stored claims")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser("resolve", help="rebuild the resolved view and queues")
    s.add_argument("--no-views", action="store_true",
                   help="skip per-image records/ files")
    s.set_defaults(func=cmd_resolve)

    s = sub.add_parser("calibrate", help="measure annotators against a reference")
    s.add_argument("--reference", default="human-gold@v1")
    s.add_argument("--min-compared", type=int, default=3)
    s.set_defaults(func=cmd_calibrate)

    s = sub.add_parser("stats", help="write statistics.json and a summary")
    s.add_argument("--print-report", action="store_true")
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("run", help="ingest + resolve + stats")
    s.add_argument("--run-id")
    s.add_argument("--no-views", action="store_true")
    s.add_argument("--print-report", action="store_true")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("show", help="print one image's derived view")
    s.add_argument("image_id")
    s.set_defaults(func=cmd_show)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
