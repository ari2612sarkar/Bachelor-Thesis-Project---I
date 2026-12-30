"""HTTP layer: a shared session with retries, backoff, polite per-host delays,
and atomic streamed downloads to a temp file.

Resume behaviour lives at the pipeline level (a manifest of processed record
keys). This module guarantees that a partially written file is never left in
place: downloads go to `<target>.part` and are renamed only on success.
"""
from __future__ import annotations

import time
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse

import requests

from .logging_setup import get_logger

log = get_logger("http")


class Downloader:
    def __init__(self, cfg: dict):
        self.timeout = int(cfg.get("timeout", 30))
        self.retries = int(cfg.get("retries", 4))
        self.backoff_base = float(cfg.get("backoff_base", 1.5))
        self.per_source_delay = float(cfg.get("per_source_delay", 0.4))
        self.chunk_size = int(cfg.get("chunk_size", 65536))
        self.max_host_delay = float(cfg.get("max_host_delay", 8.0))

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": cfg.get("user_agent", "FolkArtDatasetBot/1.0")})

        # Adaptive per-host rate limiting. Each host paces independently (its own
        # lock) so slow hosts never stall others, and a host that answers 429
        # gets its inter-request delay ratcheted up automatically until it stops
        # complaining. Optional per-host seed delays come from config.
        self._seed_delay: dict[str, float] = dict(cfg.get("per_host_delay", {}) or {})
        self._host_delay: dict[str, float] = dict(self._seed_delay)
        self._last_hit: dict[str, float] = {}
        self._host_locks: dict[str, Lock] = {}
        self._registry_lock = Lock()

    def _floor(self, host: str) -> float:
        return self._seed_delay.get(host, self.per_source_delay)

    # -- polite pacing -----------------------------------------------------
    def _host_lock(self, host: str) -> Lock:
        with self._registry_lock:
            lk = self._host_locks.get(host)
            if lk is None:
                lk = self._host_locks[host] = Lock()
            return lk

    def _pace(self, url: str) -> None:
        host = urlparse(url).netloc
        # Hold only this host's lock while spacing, so other hosts run in
        # parallel (museums stay fast even when Commons is being throttled).
        with self._host_lock(host):
            delay = self._host_delay.get(host, self.per_source_delay)
            wait = delay - (time.monotonic() - self._last_hit.get(host, 0.0))
            if wait > 0:
                time.sleep(wait)
            self._last_hit[host] = time.monotonic()

    def _throttle(self, host: str) -> None:
        """Ratchet up a host's delay after it returns 429 (Too Many Requests)."""
        with self._registry_lock:
            current = self._host_delay.get(host, self.per_source_delay)
            new = min(current * 1.5 + 0.3, self.max_host_delay)
            if new > current:
                self._host_delay[host] = new
                log.info("Throttling %s: request spacing now %.1fs", host, new)

    def _relax(self, host: str) -> None:
        """Ease a host's delay back toward its floor after a success, so a brief
        429 burst doesn't leave the host crawling for the rest of the run."""
        floor = self._floor(host)
        current = self._host_delay.get(host, floor)
        if current <= floor:
            return
        with self._registry_lock:
            current = self._host_delay.get(host, floor)
            if current > floor:
                self._host_delay[host] = max(current * 0.9, floor)

    # -- JSON GET with retry ----------------------------------------------
    def get_json(self, url: str, params: dict | None = None) -> dict | list | None:
        resp = self._request("GET", url, params=params)
        if resp is None:
            return None
        try:
            return resp.json()
        except ValueError:
            log.warning("Non-JSON response from %s", url)
            return None

    def _request(self, method: str, url: str, **kwargs) -> requests.Response | None:
        host = urlparse(url).netloc
        for attempt in range(self.retries):
            self._pace(url)
            try:
                resp = self.session.request(method, url, timeout=self.timeout, **kwargs)
                if resp.status_code == 200:
                    self._relax(host)
                    return resp
                if resp.status_code in (429, 500, 502, 503, 504):
                    if resp.status_code == 429:
                        self._throttle(host)
                    self._sleep(attempt, f"HTTP {resp.status_code}")
                    continue
                log.debug("HTTP %s for %s", resp.status_code, url)
                return None
            except requests.RequestException as exc:
                self._sleep(attempt, str(exc))
        log.warning("Giving up after %d attempts: %s", self.retries, url)
        return None

    def _sleep(self, attempt: int, why: str) -> None:
        delay = self.backoff_base * (2 ** attempt)
        log.debug("Retry in %.1fs (%s)", delay, why)
        time.sleep(delay)

    # -- streamed file download -------------------------------------------
    def download_to(self, url: str, target: str | Path) -> bool:
        """Stream `url` into `target` atomically. Returns True on success."""
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(target.suffix + ".part")
        host = urlparse(url).netloc

        for attempt in range(self.retries):
            self._pace(url)
            try:
                with self.session.get(url, timeout=self.timeout, stream=True) as resp:
                    if resp.status_code != 200:
                        if resp.status_code in (429, 500, 502, 503, 504):
                            if resp.status_code == 429:
                                self._throttle(host)
                            self._sleep(attempt, f"HTTP {resp.status_code}")
                            continue
                        log.debug("HTTP %s downloading %s", resp.status_code, url)
                        return False
                    with open(part, "wb") as fh:
                        for block in resp.iter_content(chunk_size=self.chunk_size):
                            if block:
                                fh.write(block)
                part.replace(target)  # atomic on the same filesystem
                self._relax(host)
                return True
            except requests.RequestException as exc:
                self._sleep(attempt, str(exc))
            except OSError as exc:  # pragma: no cover
                log.error("Filesystem error writing %s: %s", target, exc)
                break

        if part.exists():
            part.unlink(missing_ok=True)
        log.debug("Giving up download after %d attempts: %s", self.retries, url)
        return False

    def close(self) -> None:
        self.session.close()
