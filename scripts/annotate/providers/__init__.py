"""Vision-model providers.

Kept behind a thin interface (`base.VisionProvider`) because model availability
on a given account is not stable. During planning, the two Llama 4 vision models
named in the original design turned out to be inaccessible on this project's
Groq key, and `qwen/qwen3.6-27b` was the only vision-capable model actually
reachable. Swapping providers must be one class, not a rewrite.
"""
from __future__ import annotations

from .base import VisionProvider, VisionResponse, get_provider

__all__ = ["VisionProvider", "VisionResponse", "get_provider"]
