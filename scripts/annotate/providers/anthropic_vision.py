"""Anthropic vision provider (claude-3-5-haiku, claude-3-haiku, etc.).

Uses the Anthropic Messages API directly. Key differences from the
OpenRouter provider:
  - Image payload uses source.type="base64" with raw base64 data (no data URI).
  - System message is a top-level `system` parameter, not a message.
  - No response_format JSON mode — JSON enforcement via system prompt only.
  - Auth via x-api-key header (handled by the SDK).
  - Error types: anthropic.RateLimitError, anthropic.InternalServerError, etc.
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any

import anthropic

from ...logging_setup import get_logger
from .base import VisionProvider, VisionResponse, extract_json

log = get_logger("annotate.anthropic")

DEFAULT_MODEL = "claude-3-5-haiku-20241022"
_JSON_SYSTEM = (
    "You are a structured data extraction API. "
    "Respond ONLY with a single valid JSON object. "
    "Never write prose, explanations, or markdown. "
    "Your entire response must begin with { and end with }. "
    "If you cannot determine a value, use null."
)


class AnthropicVisionProvider(VisionProvider):
    name = "anthropic"

    def __init__(self, cfg: dict[str, Any]):
        self.model: str = cfg.get("model") or DEFAULT_MODEL
        self.temperature: float = float(cfg.get("temperature", 0.0))
        self.timeout: int = int(cfg.get("timeout", 120))
        self.retries: int = int(cfg.get("retries", 5))
        self.backoff_base: float = float(cfg.get("backoff_base", 2.0))
        self.max_edge: int = int(cfg.get("image_max_edge", 512))
        self.min_interval: float = float(cfg.get("min_request_interval", 1.0))
        self.repair_enabled: bool = bool(cfg.get("repair_malformed_json", True))
        self.system_message: str = str(cfg.get("system_message", "") or "") or _JSON_SYSTEM

        self._key_env = cfg.get("api_key_env", "ANTHROPIC_API_KEY")
        api_key = os.environ.get(self._key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"{self._key_env} is not set. Export your Anthropic key before annotating:\n"
                f'  $env:{self._key_env} = "sk-ant-..."'
            )

        # Optional relay/proxy base URL (e.g. https://api.llmsrelay.com).
        # Falls back to ANTHROPIC_BASE_URL env var, then the SDK default.
        base_url = cfg.get("base_url") or os.environ.get("ANTHROPIC_BASE_URL") or None

        self._client = anthropic.Anthropic(
            api_key=api_key,
            timeout=self.timeout,
            **({"base_url": base_url} if base_url else {}),
        )
        self._last_request_at = 0.0

    # ------------------------------------------------------------------
    def complete(self, prompt: str, image_path: Path, *, max_tokens: int = 2048) -> VisionResponse:
        try:
            data_uri = self.encode_image(Path(image_path), max_edge=self.max_edge)
        except Exception as exc:  # noqa: BLE001
            return VisionResponse(error=f"image encode failed: {exc}")

        # Anthropic uses raw base64, not a data URI.
        b64_data = data_uri.split(",", 1)[1]

        messages = [{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": b64_data,
                    },
                },
                {"type": "text", "text": prompt},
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
        last_error = ""
        for attempt in range(self.retries):
            self._throttle()
            try:
                msg = self._client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=self.temperature,
                    system=self.system_message,
                    messages=messages,
                )
            except anthropic.AuthenticationError as exc:
                return VisionResponse(error=f"authentication failed — check {self._key_env}: {exc}")
            except anthropic.RateLimitError as exc:
                wait = self._backoff(attempt)
                log.warning("Anthropic rate-limited on attempt %d/%d; sleeping %.1fs", attempt + 1, self.retries, wait)
                time.sleep(wait)
                last_error = f"rate limited: {exc}"
                continue
            except (anthropic.InternalServerError, anthropic.APIConnectionError) as exc:
                wait = self._backoff(attempt)
                log.warning("Anthropic error on attempt %d/%d; sleeping %.1fs: %s", attempt + 1, self.retries, wait, exc)
                time.sleep(wait)
                last_error = str(exc)
                continue
            except anthropic.APIStatusError as exc:
                if exc.status_code >= 500:
                    wait = self._backoff(attempt)
                    time.sleep(wait)
                    last_error = f"HTTP {exc.status_code}: {exc.message}"
                    continue
                return VisionResponse(error=f"HTTP {exc.status_code}: {exc.message[:400]}")

            return self._parse(msg)

        return VisionResponse(error=last_error or "exhausted retries")

    def _parse(self, msg: anthropic.types.Message) -> VisionResponse:
        try:
            text = msg.content[0].text or ""
        except (IndexError, AttributeError) as exc:
            return VisionResponse(error=f"unexpected response shape: {exc}")

        truncated = msg.stop_reason == "max_tokens"
        parsed = extract_json(text)
        usage = msg.usage

        return VisionResponse(
            data=parsed or {},
            raw_text=text,
            ok=parsed is not None,
            error="" if parsed is not None else "no JSON object in response",
            prompt_tokens=int(usage.input_tokens),
            completion_tokens=int(usage.output_tokens),
            truncated=truncated,
        )

    def _repair(self, messages: list[dict], bad: VisionResponse,
                max_tokens: int) -> VisionResponse | None:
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

    def _backoff(self, attempt: int) -> float:
        return min(self.backoff_base * (2 ** attempt), 60.0) + random.uniform(0, 0.75)
