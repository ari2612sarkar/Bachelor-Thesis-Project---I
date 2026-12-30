"""Groq vision provider.

Model choice is constrained by what the account can actually reach. Probing the
project's key during planning returned no Llama 4 vision model — both
``meta-llama/llama-4-scout-17b-16e-instruct`` and the Maverick variant answered
*"does not exist or you do not have access to it"* — while
``qwen/qwen3.6-27b`` accepted an image content block. That is the default here.

Three behaviours this model forced into the design:

1. It is reasoning-tuned and emits ``<think>`` before answering, so the output
   budget must clear the scratchpad and the block must be stripped before
   parsing (handled in ``base.py``).
2. It will happily answer outside the requested schema, so a single repair
   round-trip is attempted before the record is quarantined.
3. Free-tier rate limits, not cost, are the binding constraint on a 728-image
   run — hence the ``Retry-After`` / ``x-ratelimit-*`` handling below.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import requests

from ...logging_setup import get_logger
from .base import VisionProvider, VisionResponse, extract_json

log = get_logger("annotate.groq")

DEFAULT_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "qwen/qwen3.6-27b"


class GroqVisionProvider(VisionProvider):
    name = "groq"

    def __init__(self, cfg: dict[str, Any]):
        self.model: str = cfg.get("model") or DEFAULT_MODEL
        self.endpoint: str = cfg.get("endpoint") or DEFAULT_ENDPOINT
        self.temperature: float = float(cfg.get("temperature", 0.0))
        self.timeout: int = int(cfg.get("timeout", 120))
        self.retries: int = int(cfg.get("retries", 5))
        self.backoff_base: float = float(cfg.get("backoff_base", 2.0))
        self.max_edge: int = int(cfg.get("image_max_edge", 768))
        self.min_interval: float = float(cfg.get("min_request_interval", 0.0))
        self.repair_enabled: bool = bool(cfg.get("repair_malformed_json", True))
        # "hidden" makes Groq strip the model's <think> block server-side.
        # Without it, JSON mode fails outright: the reasoning text precedes the
        # object, so Groq's own validation rejects the generation with
        # HTTP 400 json_validate_failed and no output is returned at all.
        self.reasoning_format: str = str(cfg.get("reasoning_format", "hidden") or "")
        self.use_json_mode: bool = bool(cfg.get("use_json_mode", True))
        # "none" disables the reasoning pass outright. Hiding the <think> block
        # is not enough on its own: the tokens are still generated and still
        # count, and on this schema they exhausted the output budget before the
        # JSON closed, which surfaced as json_validate_failed. Disabling it took
        # a measured completion from ~1500 tokens to 74 — decisive under an
        # 8000 TPM ceiling.
        self.reasoning_effort: str = str(cfg.get("reasoning_effort", "none") or "")

        key_env = cfg.get("api_key_env", "GROQ_API_KEY")
        self.api_key: str = os.environ.get(key_env, "").strip()
        if not self.api_key:
            raise RuntimeError(
                f"{key_env} is not set. Export your Groq key before annotating:\n"
                f'  $env:{key_env} = "gsk_..."'
            )

        self._session = requests.Session()
        self._last_request_at = 0.0

    # ------------------------------------------------------------------
    def complete(self, prompt: str, image_path: Path, *, max_tokens: int = 2048) -> VisionResponse:
        try:
            data_uri = self.encode_image(Path(image_path), max_edge=self.max_edge)
        except Exception as exc:  # noqa: BLE001
            return VisionResponse(error=f"image encode failed: {exc}")

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        }]

        resp = self._call(messages, max_tokens)
        if not resp.ok and resp.raw_text and self.repair_enabled:
            repaired = self._repair(messages, resp, max_tokens)
            if repaired is not None:
                return repaired
        return resp

    # ------------------------------------------------------------------
    def _call(self, messages: list[dict], max_tokens: int) -> VisionResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        elif self.reasoning_format:
            # Only meaningful when reasoning is actually running.
            payload["reasoning_format"] = self.reasoning_format
        if self.use_json_mode:
            # Server-side JSON enforcement. Only safe alongside a reasoning
            # format that suppresses the <think> block; the parser in base.py
            # remains the fallback guarantee either way.
            payload["response_format"] = {"type": "json_object"}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error = ""
        for attempt in range(self.retries):
            self._throttle()
            try:
                r = self._session.post(
                    self.endpoint, headers=headers, json=payload, timeout=self.timeout
                )
            except requests.RequestException as exc:
                last_error = f"request failed: {exc}"
                self._sleep_backoff(attempt)
                continue

            if r.status_code == 429 or r.status_code >= 500:
                wait = self._retry_after(r, attempt)
                log.warning(
                    "Groq %s on attempt %d/%d; sleeping %.1fs",
                    r.status_code, attempt + 1, self.retries, wait,
                )
                time.sleep(wait)
                last_error = f"HTTP {r.status_code}"
                continue

            if r.status_code == 400 and _is_json_mode_failure(r.text) and "response_format" in payload:
                # Server-side JSON validation rejected the generation. Observed
                # on qwen/qwen3.6-27b when the reasoning block is not hidden:
                # code `json_validate_failed` with an empty failed_generation,
                # i.e. nothing usable comes back at all. Drop JSON mode and let
                # the tolerant parser in base.py handle the response instead.
                log.info("Model %s rejected JSON mode; retrying without it", self.model)
                payload.pop("response_format", None)
                continue

            if not r.ok:
                return VisionResponse(error=f"HTTP {r.status_code}: {r.text[:400]}")

            return self._parse(r)

        return VisionResponse(error=last_error or "exhausted retries")

    def _parse(self, r: requests.Response) -> VisionResponse:
        try:
            body = r.json()
            choice = body["choices"][0]
            text = choice["message"]["content"] or ""
        except (ValueError, KeyError, IndexError) as exc:
            return VisionResponse(error=f"unexpected response shape: {exc}")

        usage = body.get("usage") or {}
        truncated = choice.get("finish_reason") == "length"
        parsed = extract_json(text)

        return VisionResponse(
            data=parsed or {},
            raw_text=text,
            ok=parsed is not None,
            error="" if parsed is not None else "no JSON object in response",
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            truncated=truncated,
        )

    def _repair(self, messages: list[dict], bad: VisionResponse,
                max_tokens: int) -> VisionResponse | None:
        """One round-trip asking the model to re-emit its answer as bare JSON."""
        log.info("Attempting JSON repair (truncated=%s)", bad.truncated)
        repair_messages = messages + [
            {"role": "assistant", "content": bad.raw_text[-4000:]},
            {"role": "user", "content":
                "That was not valid JSON. Re-emit the SAME answer as a single "
                "JSON object and nothing else. No <think> block, no markdown "
                "fence, no explanation. Start with { and end with }."},
        ]
        # Truncation means it ran out of room, so give the retry more headroom.
        resp = self._call(repair_messages, max_tokens * 2 if bad.truncated else max_tokens)
        if resp.ok:
            resp.repaired = True
            return resp
        return None

    # ------------------------------------------------------------------
    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_request_at = time.monotonic()

    def _retry_after(self, r: requests.Response, attempt: int) -> float:
        """Honour the server's own pacing hint before falling back to backoff."""
        for header in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
            raw = r.headers.get(header)
            if not raw:
                continue
            secs = _parse_duration(raw)
            if secs is not None:
                return min(secs + 0.5, 120.0)
        return self._backoff(attempt)

    def _backoff(self, attempt: int) -> float:
        # Jittered exponential backoff; jitter matters because a parallel run
        # would otherwise retry in lockstep.
        return min(self.backoff_base * (2 ** attempt), 60.0) + random.uniform(0, 0.75)

    def _sleep_backoff(self, attempt: int) -> None:
        time.sleep(self._backoff(attempt))


def _is_json_mode_failure(body: str) -> bool:
    """Does this 400 indicate the server could not enforce JSON mode?"""
    lowered = body.lower()
    return any(marker in lowered for marker in (
        "json_validate_failed",
        "failed to validate json",
        "response_format",
        "json_object",
    ))


def _parse_duration(raw: str) -> float | None:
    """Groq reports resets as '2.5s', '1m30s' or plain seconds."""
    raw = raw.strip().lower()
    try:
        return float(raw)
    except ValueError:
        pass

    total, num = 0.0, ""
    matched = False
    for ch in raw:
        if ch.isdigit() or ch == ".":
            num += ch
        elif ch in "hms" and num:
            total += float(num) * {"h": 3600, "m": 60, "s": 1}[ch]
            num = ""
            matched = True
        else:
            num = ""
    return total if matched else None
