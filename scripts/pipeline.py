"""Collection pipeline: search -> download -> filter -> hash -> dedup -> store.

Network-bound work (download + decode + hash) runs in a thread pool; the
dedup / id-assignment / file-move / metadata steps are serialised so image ids
and duplicate decisions stay deterministic.
"""
from __future__ import annotations

import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from . import authenticity, reporting
from .config_loader import Config
from .dedup import DedupIndex, Hashes, compute_hashes
from .downloader import Downloader
from .image_filters import ImageInfo, inspect
from .logging_setup import get_logger
from .metadata_store import MetadataStore, today_str
from .models import (
    Candidate,
    METADATA_FIELDS,
    century_of,
    classify_era,
    historical_period,
)
from .sources.registry import build_enabled_sources

log = get_logger("pipeline")

_EXT_BY_FORMAT = {"JPEG": ".jpg", "PNG": ".png", "TIFF": ".tif", "WEBP": ".webp"}


def _safe(text: str) -> str:
    """Make a source id safe to embed in a temp filename."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text))[:80]


@dataclass
class Prepared:
    cand: Candidate
    status: str            # "ok" | "download_failed" | "rejected"
    reason: str = ""
    temp_path: Path | None = None
    info: ImageInfo | None = None
    hashes: Hashes | None = None


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.downloader = Downloader(cfg.download)
        self.sources = build_enabled_sources(cfg.sources, self.downloader)
        self.store = MetadataStore(cfg.metadata_dir, cfg.master_csv)
        self.dedup = DedupIndex(int(cfg.dedup.get("phash_max_distance", 6)))
        self._seed_dedup()

        self.tmp_dir = cfg.dataset_dir / "._tmp"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        self.stats = {
            "downloaded": 0, "accepted": 0, "rejected": 0,
            "duplicates": 0, "download_failed": 0, "skipped_processed": 0,
        }

    # ------------------------------------------------------------------
    def _seed_dedup(self) -> None:
        """Register hashes of already-accepted images so re-runs stay unique."""
        for r in self.store.rows:
            self.dedup.seed(r.get("image_id", ""), r.get("local_path", ""),
                            r.get("sha256", ""), r.get("phash", ""))
        if self.store.rows:
            log.info("Seeded dedup index with %d existing images", self.dedup.unique_count)

    # ------------------------------------------------------------------
    def run(self) -> None:
        targets = self.cfg.targets
        per_style_max = int(targets.get("per_style_max", 100))
        total_max = int(targets.get("total_max", 500))
        cap_per_source = int(targets.get("max_candidates_per_style_source", 120))

        style_counts = self.store.counts_per_style()

        for style_key, style_cfg in self.cfg.styles.items():
            have = style_counts.get(style_key, 0)
            if self.store.accepted_count >= total_max:
                log.info("Global target %d reached — stopping.", total_max)
                break
            if have >= per_style_max:
                log.info("[%s] already at %d (>= %d) — skipping.", style_key, have, per_style_max)
                continue

            log.info("=== Style: %s (have %d, want up to %d) ===", style_key, have, per_style_max)
            for source in self.sources:
                if have >= per_style_max or self.store.accepted_count >= total_max:
                    break
                budget = per_style_max - have
                have += self._collect_from_source(
                    source, style_key, style_cfg, cap_per_source, budget, total_max
                )

        self._finish()

    # ------------------------------------------------------------------
    def _collect_from_source(self, source, style_key, style_cfg,
                             cap_per_source, budget, total_max) -> int:
        """Pull candidates from one source for one style; return #accepted."""
        candidates = [
            c for c in source.search(style_key, style_cfg, cap_per_source)
            if not self.store.is_processed(c.key)
        ]
        already = cap_per_source - len(candidates)
        if already > 0:
            self.stats["skipped_processed"] += already
        if not candidates:
            return 0

        log.info("[%s/%s] %d new candidates", style_key, source.name, len(candidates))

        accepted_here = 0
        workers = int(self.cfg.download.get("workers", 6))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self._prepare, c): c for c in candidates}
            for fut in as_completed(futures):
                prepared = fut.result()
                # Serial finalisation (dedup + id + move + metadata).
                if self._finalize(prepared):
                    accepted_here += 1
                    # Periodic flush keeps metadata.csv consistent with disk so a
                    # hard interruption never leaves orphaned image files.
                    if self.store.accepted_count % 20 == 0:
                        self.store.flush()
                if accepted_here >= budget or self.store.accepted_count >= total_max:
                    # Budget met: cancel the rest and clean their temp files.
                    for f, c in futures.items():
                        f.cancel()
                    break
        self._sweep_tmp()
        return accepted_here

    # ------------------------------------------------------------------
    def _prepare(self, cand: Candidate) -> Prepared:
        """Thread-safe: download + decode-check + hash. No shared-state writes."""
        ext = self._guess_ext(cand.image_url)
        temp_path = self.tmp_dir / f"{cand.source}_{_safe(cand.source_id)}{ext}"

        if not self.downloader.download_to(cand.image_url, temp_path):
            return Prepared(cand, "download_failed", "http_error")

        info = inspect(temp_path, self.cfg.filters)
        if not info.ok:
            return Prepared(cand, "rejected", info.reason, temp_path, info)

        try:
            hashes = compute_hashes(temp_path)
        except Exception as exc:  # noqa: BLE001
            return Prepared(cand, "rejected", f"hash_failed:{type(exc).__name__}", temp_path, info)

        return Prepared(cand, "ok", "", temp_path, info, hashes)

    # ------------------------------------------------------------------
    def _finalize(self, prep: Prepared) -> bool:
        """Serial: dedup, id assignment, move into place, metadata row."""
        cand = prep.cand

        if prep.status == "download_failed":
            self.stats["download_failed"] += 1
            # Do NOT mark as processed: download failures are usually transient
            # (rate-limit / timeout). Leaving the key out of the manifest lets a
            # later resume retry it instead of skipping it forever.
            return False

        # Reached here => bytes were downloaded and decoded at least once.
        self.stats["downloaded"] += 1

        if prep.status == "rejected":
            self.stats["rejected"] += 1
            self.store.mark_processed(cand.key, "rejected", prep.reason)
            self._rm(prep.temp_path)
            return False

        # dedup
        hit = self.dedup.check(prep.hashes, cand.key, cand.image_url)
        if hit:
            self.stats["duplicates"] += 1
            self.store.mark_processed(cand.key, "duplicate", f"{hit.kind}<= {hit.distance} of {hit.kept_image_id}")
            self._rm(prep.temp_path)
            return False

        # accept: assign id + destination
        image_id, _ = self.store.next_image_id(cand.style)
        ext = _EXT_BY_FORMAT.get(prep.info.fmt, prep.temp_path.suffix or ".jpg")
        style_cfg = self.cfg.styles[cand.style]
        dest_dir = self._dest_dir(cand, style_cfg)
        dest_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{image_id}{ext}"
        dest = dest_dir / filename

        try:
            shutil.move(str(prep.temp_path), str(dest))
        except OSError as exc:
            log.error("Move failed for %s: %s", image_id, exc)
            self.store.mark_processed(cand.key, "error", f"move_failed:{exc}")
            self._rm(prep.temp_path)
            return False

        row = self._build_row(cand, image_id, filename, dest, prep)
        self.store.add_row(row)
        self.dedup.add(image_id, str(dest), prep.hashes)
        self.store.mark_processed(cand.key, "accepted", image_id)
        self.stats["accepted"] += 1
        log.info("  + %-13s %-9s %s", image_id, f"{prep.info.width}x{prep.info.height}",
                 (cand.title or "")[:52])
        return True

    # ------------------------------------------------------------------
    def _build_row(self, cand: Candidate, image_id: str, filename: str,
                   dest: Path, prep: Prepared) -> dict:
        style_cfg = self.cfg.styles[cand.style]
        era = ""
        if style_cfg.get("era_split"):
            era = classify_era(
                cand.year,
                before=int(self.cfg.era.get("historical_before_year", 1970)),
                unknown_bucket=self.cfg.era.get("unknown_year_bucket", "historical"),
            )
        grade = authenticity.score(cand, self.cfg.sources.get(cand.source, {}))
        try:
            rel_path = dest.relative_to(self.cfg.root)
        except ValueError:
            rel_path = dest

        return {
            "image_id": image_id,
            "filename": filename,
            "style": cand.style,
            "substyle": cand.substyle,
            "era": era,
            "artist": cand.artist,
            "artist_known": bool(cand.artist and cand.artist.lower() not in ("unknown", "anonymous", "")),
            "title": cand.title,
            "year": cand.year if cand.year else "",
            "estimated_year": cand.year if cand.year else "",
            "century": century_of(cand.year),
            "historical_period": historical_period(cand.year),
            "region": cand.region or style_cfg.get("region", ""),
            "state": cand.state or style_cfg.get("state", ""),
            "country": cand.country or style_cfg.get("country", ""),
            "museum": cand.museum,
            "collection": cand.collection,
            "source": cand.source,
            "source_type": cand.source_type,
            "source_url": cand.source_url,
            "image_url": cand.image_url,
            "license": cand.license,
            "authenticity": grade,
            "resolution": f"{prep.info.width}x{prep.info.height}",
            "width": prep.info.width,
            "height": prep.info.height,
            "file_size": dest.stat().st_size,
            "format": prep.info.fmt,
            "sha256": prep.hashes.sha256,
            "phash": prep.hashes.phash,
            "ahash": prep.hashes.ahash,
            "dhash": prep.hashes.dhash,
            "download_date": today_str(),
            "local_path": str(rel_path).replace("\\", "/"),
            "notes": cand.notes,
        }

    # ------------------------------------------------------------------
    def _dest_dir(self, cand: Candidate, style_cfg: dict) -> Path:
        base = self.cfg.dataset_dir / cand.style
        if style_cfg.get("era_split"):
            era = classify_era(
                cand.year,
                before=int(self.cfg.era.get("historical_before_year", 1970)),
                unknown_bucket=self.cfg.era.get("unknown_year_bucket", "historical"),
            )
            return base / era
        return base

    def _finish(self) -> None:
        self.store.flush()
        reporting.generate_summary(self.cfg, self.store.rows, self.dedup, self.stats)
        reporting.generate_duplicate_report(self.cfg, self.dedup)
        self.downloader.close()
        self._sweep_tmp(force=True)
        log.info("Run stats: %s", self.stats)

    # -- small utilities ---------------------------------------------------
    @staticmethod
    def _guess_ext(url: str) -> str:
        suffix = Path(urlparse(url).path).suffix.lower()
        return suffix if suffix in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp") else ".jpg"

    @staticmethod
    def _rm(path: Path | None) -> None:
        if path and path.exists():
            path.unlink(missing_ok=True)

    def _sweep_tmp(self, force: bool = False) -> None:
        """Remove leftover temp files (e.g. from cancelled futures)."""
        for p in self.tmp_dir.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        if force:
            try:
                self.tmp_dir.rmdir()
            except OSError:
                pass
