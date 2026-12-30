"""OpenRouter vision provider.

OpenRouter exposes an OpenAI-compatible API. The key differences from the
Groq provider are:
  - Different base URL.
  - No Groq-specific `reasoning_effort` / `reasoning_format` fields.
  - No server-side JSON mode enforcement (OpenRouter does not reliably
    forward `response_format` to every backend model).
  - Requires `HTTP-Referer` and `X-Title` headers (recommended by OpenRouter
    to identify the calling application).
  - Rate limiting signals differ: honour `Retry-After` header when present.

Model IDs must be exact OpenRouter slugs, e.g.:
    meta-llama/llama-3.2-11b-vision-instruct:free
    meta-llama/llama-3.2-90b-vision-instruct:free
    qwen/qwen2-vl-7b-instruct:free
    microsoft/phi-3.5-vision-128k-instruct:free
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any

import requests

from ...logging_setup import get_logger
from .base import VisionProvider, VisionResponse, extract_json

log = get_logger("annotate.openrouter")

DEFAULT_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "meta-llama/llama-3.2-11b-vision-instruct:free"
SITE_URL = "https://github.com/sp3-annotation"
SITE_TITLE = "SP3-Annotation"


class OpenRouterVisionProvider(VisionProvider):
    name = "openrouter"

    def __init__(self, cfg: dict[str, Any]):
        self.model: str = cfg.get("model") or DEFAULT_MODEL
        self.endpoint: str = cfg.get("endpoint") or DEFAULT_ENDPOINT
        self.temperature: float = float(cfg.get("temperature", 0.0))
        self.timeout: int = int(cfg.get("timeout", 120))
        self.retries: int = int(cfg.get("retries", 5))
        self.backoff_base: float = float(cfg.get("backoff_base", 2.0))
        self.max_edge: int = int(cfg.get("image_max_edge", 512))
        self.min_interval: float = float(cfg.get("min_request_interval", 2.0))
        self.repair_enabled: bool = bool(cfg.get("repair_malformed_json", True))
        self.use_json_mode: bool = bool(cfg.get("use_json_mode", True))
        self.system_message: str = str(cfg.get("system_message", "") or "")

        self._key_env = cfg.get("api_key_env", "OPENROUTER_API_KEY")
        self.api_key: str = os.environ.get(self._key_env, "").strip()
        if not self.api_key:
            raise RuntimeError(
                f"{self._key_env} is not set. Export your OpenRouter key before annotating:\n"
                f'  $env:{self._key_env} = "sk-or-..."'
            )

        self._session = requests.Session()
        self._last_request_at = 0.0

    # ------------------------------------------------------------------
    def complete(self, prompt: str, image_path: Path, *, max_tokens: int = 2048) -> VisionResponse:
        try:
            data_uri = self.encode_image(Path(image_path), max_edge=self.max_edge)
        except Exception as exc:  # noqa: BLE001
            return VisionResponse(error=f"image encode failed: {exc}")

        messages = []
        if self.system_message:
            messages.append({"role": "system", "content": self.system_message})
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        })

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
        if self.use_json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": SITE_URL,
            "X-Title": SITE_TITLE,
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
                if r.status_code == 429:
                    try:
                        err_body = r.json().get("error", {})
                        if isinstance(err_body, dict):
                            err_body = err_body.get("message", "")
                        if "free-models-per-day" in str(err_body):
                            log.error("OpenRouter daily free-model quota exhausted — add credits to continue.")
                            return VisionResponse(
                                error=f"HTTP 429: daily free-model quota exhausted — {str(err_body)[:200]}"
                            )
                    except Exception:  # noqa: BLE001
                        pass
                wait = self._retry_after(r, attempt)
                log.warning(
                    "OpenRouter %s on attempt %d/%d; sleeping %.1fs",
                    r.status_code, attempt + 1, self.retries, wait,
                )
                time.sleep(wait)
                last_error = f"HTTP {r.status_code}"
                continue

            if r.status_code == 401:
                return VisionResponse(error=f"HTTP 401: authentication failed — check {self._key_env}")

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
                "JSON object and nothing else. No markdown fence, no explanation. "
                "Start with { and end with }."},
        ]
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
        """Honour the server's pacing hint before falling back to backoff."""
        raw = r.headers.get("retry-after")
        if raw:
            try:
                secs = float(raw)
                return min(secs + 0.5, 120.0)
            except ValueError:
                pass
        return self._backoff(attempt)

    def _backoff(self, attempt: int) -> float:
        return min(self.backoff_base * (2 ** attempt), 60.0) + random.uniform(0, 0.75)

    def _sleep_backoff(self, attempt: int) -> None:
        time.sleep(self._backoff(attempt))
