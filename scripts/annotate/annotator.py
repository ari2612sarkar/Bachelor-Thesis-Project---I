"""The two-pass annotation loop.

Resume semantics mirror Phase 1's collector: every processed key is appended to
``annotations/_manifest.jsonl`` as it completes, so an interrupted run continues
where it stopped and never re-spends API calls on work already done. A 728-image
run against a free-tier rate limit is long enough that this matters.

Pass B is skipped when pass A reports no figural or religious content. That is
not only a saving — asking an iconography question about a picture of a tree is
the single most reliable way to get an invented deity.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ..logging_setup import get_logger
from . import color_stats, postprocess, prompt_builder, schema
from .dataset_index import ImageRecord
from .providers.base import VisionProvider, split_confidence

log = get_logger("annotate.run")


@dataclass
class RunStats:
    attempted: int = 0
    annotated: int = 0
    skipped_existing: int = 0
    failed: int = 0
    iconography_skipped: int = 0
    scene_social_failed: int = 0
    repaired: int = 0
    needs_review: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def summary(self) -> str:
        return (
            f"{self.annotated} annotated, {self.skipped_existing} already done, "
            f"{self.failed} failed, {self.needs_review} flagged for review, "
            f"{self.iconography_skipped} iconography passes skipped, "
            f"{self.scene_social_failed} scene/social passes failed, "
            f"{self.repaired} JSON repairs, "
            f"{self.prompt_tokens + self.completion_tokens} tokens"
        )


class AnnotationStore:
    """Append-only JSONL output with a resume manifest."""

    def __init__(self, annotations_dir: Path, table: str):
        self.dir = Path(annotations_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.table_path = self.dir / f"{table}.jsonl"
        self.manifest_path = self.dir / "_manifest.jsonl"
        self.done: set[str] = self._load_done()

    def _load_done(self) -> set[str]:
        done: set[str] = set()
        if not self.manifest_path.exists():
            return done
        with self.manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("outcome") == "annotated":
                    done.add(rec["key"])
        if done:
            log.info("Resume: %d records already annotated", len(done))
        return done

    def is_done(self, key: str) -> bool:
        return key in self.done

    def write(self, key: str, row: dict, outcome: str, detail: str = "") -> None:
        if outcome == "annotated":
            with self.table_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.done.add(key)
        with self.manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "outcome": outcome, "detail": detail}) + "\n")


class Annotator:
    def __init__(
        self,
        provider: VisionProvider,
        store: AnnotationStore,
        *,
        style_counts: dict[str, int],
        max_tokens: int = 2048,
        dry_run: bool = False,
        dry_run_dir: Path | None = None,
        cost_interval: int = 0,
        input_price_per_mtok: float = 1.0,
        output_price_per_mtok: float = 5.0,
    ):
        self.provider = provider
        self.store = store
        self.style_counts = style_counts
        self.max_tokens = max_tokens
        self.dry_run = dry_run
        self.dry_run_dir = Path(dry_run_dir) if dry_run_dir else None
        self.stats = RunStats()
        self.cost_interval = cost_interval
        self._in_price = input_price_per_mtok / 1_000_000
        self._out_price = output_price_per_mtok / 1_000_000

    # ------------------------------------------------------------------
    def run(self, records: Iterable[ImageRecord]) -> RunStats:
        for rec in records:
            if self.store.is_done(rec.key):
                self.stats.skipped_existing += 1
                continue
            self.stats.attempted += 1
            try:
                self._annotate_one(rec)
            except Exception as exc:  # noqa: BLE001 — one bad image must not end the run
                log.exception("Unhandled error on %s", rec.image_id)
                self.stats.failed += 1
                self.store.write(rec.key, {}, "error", str(exc)[:300])
            if (
                self.cost_interval > 0
                and self.stats.annotated > 0
                and self.stats.annotated % self.cost_interval == 0
            ):
                self._print_cost_checkpoint()
        return self.stats

    def _print_cost_checkpoint(self) -> None:
        cost = (
            self.stats.prompt_tokens * self._in_price
            + self.stats.completion_tokens * self._out_price
        )
        total_tok = self.stats.prompt_tokens + self.stats.completion_tokens
        print(
            f"\n[COST @ {self.stats.annotated} annotated]"
            f"  tokens: {self.stats.prompt_tokens:,} in / {self.stats.completion_tokens:,} out"
            f"  ({total_tok:,} total)"
            f"  |  cost so far: ${cost:.4f}"
        )

    # ------------------------------------------------------------------
    def _annotate_one(self, rec: ImageRecord) -> None:
        started = time.time()

        # Section B — deterministic, no API involved.
        derived = color_stats.analyse(rec.abs_path)
        if not derived:
            self.stats.failed += 1
            self.store.write(rec.key, {}, "unreadable", str(rec.abs_path))
            return

        annotation = schema.AnnotationRecord(
            key=rec.key, tradition=rec.tradition, style=rec.style
        )
        for name, value in derived.items():
            annotation.set(name, value, "derived")

        form_prompt = prompt_builder.build_form_prompt(rec, derived)

        if self.dry_run:
            self._dump(rec, "form", form_prompt)

        repaired = False

        # --- Pass A: visual form -------------------------------------
        if not self.dry_run:
            resp = self.provider.complete(
                form_prompt, rec.abs_path, max_tokens=self.max_tokens
            )
            self._account(resp)
            if not resp.ok:
                self.stats.failed += 1
                self.store.write(rec.key, {}, "pass_a_failed", resp.error[:300])
                return
            repaired = repaired or resp.repaired
            values, confidences = split_confidence(dict(resp.data))
            notes = postprocess.apply_model_output(
                annotation, values, confidences,
                field_names=prompt_builder.expected_keys("form", rec.tradition),
                style=rec.style,
            )
            if notes:
                log.debug("%s pass A notes: %s", rec.image_id, notes)
            form_snapshot = {k: annotation.get(k) for k in ("composition",
                                                            "figure_stylisation",
                                                            "subject_category")}
        else:
            form_snapshot = {}

        # --- Pass B: iconography -------------------------------------
        run_b = prompt_builder.should_run_iconography(form_snapshot)
        pass_b_ok = True
        if run_b:
            icon_prompt = prompt_builder.build_iconography_prompt(rec, form_snapshot)
            if self.dry_run:
                self._dump(rec, "iconography", icon_prompt)
            else:
                resp = self.provider.complete(
                    icon_prompt, rec.abs_path, max_tokens=self.max_tokens
                )
                self._account(resp)
                if resp.ok:
                    repaired = repaired or resp.repaired
                    values, confidences = split_confidence(dict(resp.data))
                    postprocess.apply_model_output(
                        annotation, values, confidences,
                        field_names=prompt_builder.expected_keys("iconography", rec.tradition),
                        style=rec.style,
                    )
                else:
                    log.warning("%s: iconography pass failed (%s)", rec.image_id, resp.error)
                    annotation.flag("low-confidence")
                    pass_b_ok = False
        else:
            self.stats.iconography_skipped += 1

        # --- Pass C: scene, environment, social, cultural ----------------
        # Scene/environment always runs. The people/social block inside the
        # prompt is gated on whether figures were found in Pass A (run_b is
        # the proxy: it is True when Pass A reported figural content).
        scene_prompt = prompt_builder.build_scene_social_prompt(
            rec, has_figures=run_b
        )
        pass_c_ok = True
        if self.dry_run:
            self._dump(rec, "scene_social", scene_prompt)
        else:
            resp = self.provider.complete(
                scene_prompt, rec.abs_path, max_tokens=self.max_tokens
            )
            self._account(resp)
            if resp.ok:
                repaired = repaired or resp.repaired
                values, confidences = split_confidence(dict(resp.data))
                postprocess.apply_model_output(
                    annotation, values, confidences,
                    field_names=prompt_builder.expected_keys(
                        "scene_social", rec.tradition
                    ),
                    style=rec.style,
                )
            else:
                log.warning(
                    "%s: scene/social pass failed (%s)", rec.image_id, resp.error
                )
                annotation.flag("low-confidence")
                self.stats.scene_social_failed += 1
                pass_c_ok = False

        if self.dry_run:
            return

        # A record is only "annotated" (done, non-resumable) when every pass
        # that ran actually succeeded. Pass A success is implicit here — it
        # would have returned above at "pass_a_failed" otherwise. A skipped
        # Pass B (no figural content) is not a failure, so pass_b_ok stays
        # True. Any real B/C failure must leave the record retryable rather
        # than silently landing in the JSONL as if it were complete.
        if not pass_b_ok or not pass_c_ok:
            outcome = "pass_b_failed" if not pass_b_ok else "pass_c_failed"
            self.stats.failed += 1
            self.store.write(
                rec.key, {}, outcome,
                "iconography/scene-social pass did not succeed; record incomplete",
            )
            return

        # --- Finalise -------------------------------------------------
        annotation.set("model_id", getattr(self.provider, "model", self.provider.name), "derived")
        annotation.set("prompt_version", prompt_builder.PROMPT_VERSION_C, "derived")
        annotation.set("annotator_id", f"model:{self.provider.name}", "derived")
        annotation.set("reviewed", False, "derived")
        annotation.set("regions", [], "derived")

        row, _problems = postprocess.finalise(
            annotation, rec, style_counts=self.style_counts, repaired=repaired
        )
        row["annotated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        row["elapsed_seconds"] = round(time.time() - started, 2)

        self.store.write(rec.key, row, "annotated")
        self.stats.annotated += 1
        if repaired:
            self.stats.repaired += 1
        if row.get("needs_review"):
            self.stats.needs_review += 1

        log.info(
            "%-16s score=%-4s review=%-5s %s",
            rec.image_id,
            row.get("style_alignment_score", {}).get("value", "-")
            if isinstance(row.get("style_alignment_score"), dict) else "-",
            row.get("needs_review"),
            ",".join(row.get("review_reasons", [])) or "-",
        )

    # ------------------------------------------------------------------
    def _account(self, resp) -> None:
        self.stats.prompt_tokens += resp.prompt_tokens
        self.stats.completion_tokens += resp.completion_tokens

    def _dump(self, rec: ImageRecord, pass_name: str, prompt: str) -> None:
        if self.dry_run_dir:
            prompt_builder.dump_prompt(
                prompt, self.dry_run_dir / f"{rec.image_id}_{pass_name}.txt"
            )
        print(f"\n{'=' * 70}\n{rec.image_id} — {pass_name} prompt\n{'=' * 70}")
        print(prompt)
