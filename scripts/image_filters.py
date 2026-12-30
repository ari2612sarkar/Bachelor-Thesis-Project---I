"""Quality filters applied to every downloaded image before it is kept.

Algorithmic rejects implemented here:
    * corrupt / undecodable files
    * disallowed formats
    * resolution under the configured minimum (min side)
    * tiny file size (placeholders / thumbnails)
    * extreme aspect ratios (banner strips, screenshots, poster crops)

Watermark / AI-generated / cartoon / meme / poster rejection is handled mainly
by SOURCE TRUST (trusted museums do not publish such material). See README for
the honest statement of this limitation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageFile

# Allow slightly truncated files to still decode for inspection.
ImageFile.LOAD_TRUNCATED_IMAGES = True


@dataclass
class ImageInfo:
    ok: bool
    reason: str = ""
    width: int = 0
    height: int = 0
    fmt: str = ""


def inspect(path: str | Path, filters: dict) -> ImageInfo:
    """Decode `path` and test it against the configured filters."""
    path = Path(path)

    try:
        size = path.stat().st_size
    except OSError as exc:  # pragma: no cover - filesystem edge
        return ImageInfo(ok=False, reason=f"stat_failed:{exc}")

    if size < int(filters.get("min_file_size", 0)):
        return ImageInfo(ok=False, reason=f"file_too_small:{size}b")

    try:
        with Image.open(path) as im:
            im.verify()  # cheap integrity check
        with Image.open(path) as im:  # re-open: verify() leaves file unusable
            fmt = (im.format or "").upper()
            width, height = im.size
            im.load()  # force full decode to catch truncated pixel data
    except Exception as exc:  # noqa: BLE001 - any decode failure => reject
        return ImageInfo(ok=False, reason=f"undecodable:{type(exc).__name__}")

    allowed = {f.upper() for f in filters.get("allowed_formats", [])}
    if allowed and fmt not in allowed:
        return ImageInfo(ok=False, reason=f"format_not_allowed:{fmt}", width=width, height=height, fmt=fmt)

    min_res = int(filters.get("min_resolution", 0))
    if min(width, height) < min_res:
        return ImageInfo(ok=False, reason=f"resolution_too_low:{width}x{height}", width=width, height=height, fmt=fmt)

    max_ar = float(filters.get("max_aspect_ratio", 0) or 0)
    if max_ar and height and width:
        ar = max(width / height, height / width)
        if ar > max_ar:
            return ImageInfo(ok=False, reason=f"aspect_ratio_extreme:{ar:.2f}", width=width, height=height, fmt=fmt)

    return ImageInfo(ok=True, width=width, height=height, fmt=fmt)
