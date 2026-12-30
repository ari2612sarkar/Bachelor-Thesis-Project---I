"""Provider interface plus the response-parsing that every provider shares.

The parsing helpers live here rather than in the Groq module because they are
not Groq-specific: any reasoning-tuned model may wrap its answer in a thinking
block, and any model may fence its JSON in markdown.
"""
from __future__ import annotations

import base64
import io
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from ...logging_setup import get_logger

log = get_logger("annotate.provider")

# See the note in color_stats.py: Pillow moved this constant into an enum.
_RESAMPLE_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

#: Reasoning models emit their scratchpad before the answer. Observed on
#: qwen/qwen3.6-27b during planning: a <think> block consumed the entire
#: 300-token budget before any JSON was produced. Stripping it is mandatory,
#: and the output budget must be generous enough to survive it.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


@dataclass
class VisionResponse:
    """One model call's result."""

    data: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    ok: bool = False
    repaired: bool = False
    error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    truncated: bool = False


class VisionProvider(ABC):
    """A vision model that answers a text prompt about one image with JSON."""

    name: str = "base"

    @abstractmethod
    def complete(self, prompt: str, image_path: Path, *, max_tokens: int = 2048) -> VisionResponse:
        """Send prompt + image, return parsed JSON."""

    # -- shared helpers ----------------------------------------------------
    @staticmethod
    def encode_image(path: Path, *, max_edge: int = 768, quality: int = 85) -> str:
        """Downscale and base64-encode as a data URI.

        768 px is well above what these fields need and keeps the prompt around
        2 k tokens per image; the full-resolution file stays untouched on disk.
        """
        im = Image.open(path)
        im.load()
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
        im.thumbnail((max_edge, max_edge), _RESAMPLE_LANCZOS)

        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"


def strip_reasoning(text: str) -> str:
    """Remove <think>...</think>, including an unterminated trailing block."""
    out = _THINK_RE.sub("", text)
    out = _UNCLOSED_THINK_RE.sub("", out)
    return out.strip()


def extract_json(text: str) -> dict[str, Any] | None:
    """Best-effort JSON object extraction from a model response.

    Tries, in order: the whole string, a markdown-fenced block, then the widest
    balanced brace span. Returns None if nothing parses — the caller then
    decides whether to repair or quarantine.
    """
    if not text:
        return None

    cleaned = strip_reasoning(text)

    for candidate in _json_candidates(cleaned):
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _json_candidates(text: str):
    text = text.strip()
    if text:
        yield text

    for m in _FENCE_RE.finditer(text):
        yield m.group(1)

    # Widest balanced {...} span.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        yield text[start:end + 1]


#: Assigned to a field the model did not flag as uncertain. Deliberately below
#: 1.0 — the model is not a reviewer — but above the review threshold, so the
#: `low-confidence` flag stays meaningful instead of firing on every record.
CONFIDENT_DEFAULT = 0.85

#: Assigned to a field the model explicitly named in `_uncertain`.
UNCERTAIN_VALUE = 0.35


def split_confidence(data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float]]:
    """Separate the uncertainty sidecar from the field values.

    Accepts either shape: `_uncertain` (a list of field names the model is
    unsure about — the form actually asked for, because small models reliably
    produce it) or `_confidence` (a field -> 0-1 map, honoured when present).
    Fields covered by neither get `CONFIDENT_DEFAULT`.
    """
    conf_raw = data.pop("_confidence", {}) or {}
    uncertain_raw = data.pop("_uncertain", []) or []

    conf: dict[str, float] = {}

    if isinstance(uncertain_raw, str):
        uncertain_raw = [uncertain_raw]
    if isinstance(uncertain_raw, list):
        for name in uncertain_raw:
            key = str(name).strip()
            if key:
                conf[key] = UNCERTAIN_VALUE

    # An explicit numeric confidence is better evidence than the list, so it wins.
    if isinstance(conf_raw, dict):
        for k, v in conf_raw.items():
            try:
                conf[str(k)] = max(0.0, min(1.0, float(v)))
            except (TypeError, ValueError):
                continue

    for key in data:
        conf.setdefault(str(key), CONFIDENT_DEFAULT)

    return data, conf


def get_provider(cfg: dict[str, Any]) -> VisionProvider:
    """Build the provider named in ``config_annotate.yaml``."""
    name = str(cfg.get("provider", "groq")).lower()
    if name == "groq":
        from .groq_vision import GroqVisionProvider
        return GroqVisionProvider(cfg)
    if name == "openrouter":
        from .openrouter_vision import OpenRouterVisionProvider
        return OpenRouterVisionProvider(cfg)
    if name == "anthropic":
        from .anthropic_vision import AnthropicVisionProvider
        return AnthropicVisionProvider(cfg)
    raise ValueError(
        f"Unknown annotation provider {name!r}. "
        "Add it under scripts/annotate/providers/ and register it here."
    )
