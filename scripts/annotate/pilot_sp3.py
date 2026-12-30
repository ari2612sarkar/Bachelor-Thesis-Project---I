"""SP3 Pass C pilot runner.

Processes a small, explicitly-listed set of images through the full
three-pass annotation pipeline (Pass A + Pass B + Pass C) and writes
output to ``annotations/pilot_sp3/`` — completely isolated from the
production ``annotations/folk.jsonl``.

Usage:
    python -m scripts.annotate.pilot_sp3 [--dry-run]
    python -m scripts.annotate.pilot_sp3 --list-only

Do NOT run this against the full corpus.  It is gated to PILOT_IDS only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Pilot image selection (18 images — see selection rationale below)
# ---------------------------------------------------------------------------
# Warli (multi-figure, dense narrative)
# Warli (environment / activity focus)
# Gond (different folk tradition, nature-heavy)
# Bhil (high-authenticity, figural + activity)
# Saura (tribal, clearly figural daily-life)
# Kalighat (high-auth, multi-figure mythology)
# Pichwai (architecture/temple-court-adjacent, dense group)
# Madhubani (figural single/group)

PILOT_IDS: list[str] = [
    # --- Warli (4): multi-figure, environment, activity ---------------------
    "warli_0001",   # Anonymous paper painting, 64x86 — dense narrative
    "warli_0002",   # Jivya Soma Mashe — known artist, multi-figure
    "warli_0004",   # Adivasi community lifestyle — activity focus
    "warli_0005",   # Adivasi cooking scene — domestic activity
    # --- Gond (2): different folk tradition, flora/fauna-heavy -------------
    "gond_0001",    # Gond painting — nature/flora-heavy
    "gond_0003",    # Gond Raja BakhtBuland — court figure, activity
    # --- Bhil (2): high-auth, hunting/figural ------------------------------
    "bhil_0001",    # "Bhil Couple Hunting Deer at Night" — explicit activity
    "bhil_0003",    # Pithora painting at Crafts Museum — env/architecture
    # --- Saura (2): tribal, daily life + ritual ----------------------------
    "saura_0002",   # Saura Pattachitra showing tribal life — multi-figure
    "saura_0004",   # Namad Dalbehera painting Idital — ritual context
    # --- Kalighat (3): high-auth mythology, multi-figure -------------------
    "kalighat_0001",  # Rama and Sita enthroned — multi-figure, clear scene
    "kalighat_0002",  # Jatayu / Ravana chariot — action/combat
    "kalighat_0005",  # Ganesh — single deity figure, non-activity
    # --- Pichwai (2): architecture/temple-hanging, group -------------------
    "pichwai_0001",   # Vraj Parikrama — architecture-heavy, procession
    "pichwai_0002",   # Hanging (MET) page 1 — large group / composition
    # --- Madhubani (3): goddess, multi-figure, single figure ---------------
    "madhubani_0001",  # Four-armed goddess — single figure evidence test
    "madhubani_0002",  # Three figures — woman with children, domestic
    "madhubani_0003",  # Shiva and Nandi — deity + animal, ritual
]

# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent.parent
PILOT_OUTPUT = PROJECT_ROOT / "annotations" / "pilot_sp3"


def build_provider(cfg):
    """cfg is an AnnotateConfig object. GroqVisionProvider takes a cfg dict."""
    from scripts.annotate.providers.groq_vision import GroqVisionProvider
    return GroqVisionProvider(cfg.annotate)


def main(argv=None):
    parser = argparse.ArgumentParser(description="SP3 pilot runner")
    parser.add_argument("--dry-run", action="store_true",
                        help="Compose prompts and dump them; do not call the API")
    parser.add_argument("--list-only", action="store_true",
                        help="Print selected pilot images and exit")
    parser.add_argument("--config", default="config_annotate.yaml")
    args = parser.parse_args(argv)

    from scripts.annotate.config import load_annotate_config
    from scripts.annotate.dataset_index import load_folk
    from scripts.annotate.annotator import Annotator, AnnotationStore

    cfg = load_annotate_config(PROJECT_ROOT / args.config)
    report = load_folk(PROJECT_ROOT)

    # Build id -> record map; filter to pilot set only.
    all_records = {r.image_id: r for r in report.records}
    missing_pilot = [iid for iid in PILOT_IDS if iid not in all_records]
    if missing_pilot:
        print(f"WARNING: {len(missing_pilot)} pilot image(s) not found in index: {missing_pilot}",
              file=sys.stderr)

    pilot_records = [all_records[iid] for iid in PILOT_IDS if iid in all_records]

    if args.list_only:
        print(f"Pilot images ({len(pilot_records)} of {len(PILOT_IDS)} available):")
        for r in pilot_records:
            print(f"  {r.image_id:20s} style={r.style:12s} auth={r.authenticity}")
        return 0

    # Isolated output directory — never touches production folk.jsonl.
    store = AnnotationStore(PILOT_OUTPUT, "pilot_sp3")
    style_counts = {r.style: sum(1 for x in report.records if x.style == r.style)
                    for r in pilot_records}

    dry_run_dir = PILOT_OUTPUT / "prompts" if args.dry_run else None

    if args.dry_run:
        print(f"DRY RUN — prompts written to {dry_run_dir}")
    else:
        print(f"Running SP3 pilot on {len(pilot_records)} images → {PILOT_OUTPUT}")
        print("This will make real API calls.  Rate-limit: ~22s between calls.")

    provider = None if args.dry_run else build_provider(cfg)

    if args.dry_run:
        # Dry run: just dump prompts using a stub provider
        from scripts.annotate.annotator import Annotator
        from scripts.annotate import prompt_builder, color_stats, schema, postprocess
        import time
        PILOT_OUTPUT.mkdir(parents=True, exist_ok=True)
        if dry_run_dir:
            dry_run_dir.mkdir(parents=True, exist_ok=True)
        for rec in pilot_records:
            derived = color_stats.analyse(rec.abs_path)
            if not derived:
                print(f"  SKIP {rec.image_id} (unreadable)")
                continue
            form_prompt = prompt_builder.build_form_prompt(rec, derived)
            icon_prompt = prompt_builder.build_iconography_prompt(rec, {})
            scene_prompt = prompt_builder.build_scene_social_prompt(rec, has_figures=True)
            for pass_name, prompt in [("form", form_prompt),
                                       ("iconography", icon_prompt),
                                       ("scene_social", scene_prompt)]:
                out = dry_run_dir / f"{rec.image_id}_{pass_name}.txt"
                out.write_text(prompt, encoding="utf-8")
            print(f"  {rec.image_id}: prompts written")
        print("Dry run complete.")
        return 0

    annotator = Annotator(
        provider=provider,
        store=store,
        style_counts=style_counts,
        max_tokens=cfg.annotate.get("max_tokens", 900),  # cfg.annotate is a dict
        dry_run=False,
    )
    stats = annotator.run(pilot_records)
    print("\n--- PILOT STATS ---")
    print(stats.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
