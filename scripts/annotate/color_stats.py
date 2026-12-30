"""Deterministic image statistics — section B of the schema (design rule R2).

Anything computable is computed here rather than guessed by the vision model.
These values carry ``source: derived`` and ``confidence: 1.0``, and they also
serve as an independent check on the model: `postprocess.py` compares the
model's `palette_family` against the palette measured here and flags the record
when the two contradict each other.

**On determinism.** The plan called for k-means. k-means needs a random
initialisation, and a seeded RNG is only reproducible for as long as the library
keeps its RNG stream stable across versions. Median-cut quantisation has no
random component at all, is exact for this purpose, and needs only Pillow —
which the project already depends on — instead of adding scikit-learn. Running
this module twice on the same file therefore yields byte-identical output by
construction, not by convention.
"""
from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter

from ..logging_setup import get_logger

log = get_logger("annotate.color")

# Pillow 9 moved these constants into enums and Pillow 10 dropped some of the
# module-level aliases. Resolve them once, tolerating either layout, so this
# module works across the versions a student machine is likely to have.
_RESAMPLE_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
_QUANTIZE_MEDIANCUT = getattr(getattr(Image, "Quantize", Image), "MEDIANCUT")
_DITHER_NONE = getattr(getattr(Image, "Dither", Image), "NONE")


def _pixels(im: Image.Image) -> list:
    """Flat pixel list. Pillow 12 deprecates getdata() for get_flattened_data()."""
    getter = getattr(im, "get_flattened_data", None)
    return list(getter() if getter else im.getdata())

#: Longest edge used for analysis. Downsampling with a fixed resampling filter
#: keeps the statistics stable and the pass fast; colour proportions are not
#: meaningfully changed by it.
ANALYSIS_SIZE = 400

#: Number of dominant colour clusters reported.
N_COLORS = 5

#: Named reference colours, chosen for the palettes these traditions actually
#: use — earth grounds, vegetable dyes, mineral brights — rather than a generic
#: web-colour list, which would label half this dataset "sienna".
NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "white": (245, 245, 240),
    "off-white-cream": (232, 222, 198),
    "black": (24, 22, 20),
    "charcoal": (58, 54, 50),
    "grey": (140, 138, 134),
    "terracotta": (176, 88, 56),
    "red-ochre": (150, 52, 38),
    "madder-red": (178, 34, 52),
    "vermilion": (222, 60, 40),
    "brown-earth": (110, 74, 48),
    "dark-brown": (72, 48, 32),
    "ochre-yellow": (198, 148, 62),
    "mustard": (214, 174, 58),
    "bright-yellow": (240, 214, 74),
    "orange": (232, 138, 44),
    "pink": (226, 138, 152),
    "green": (86, 132, 68),
    "dark-green": (44, 82, 52),
    "teal": (56, 128, 128),
    "indigo": (46, 58, 110),
    "blue": (58, 96, 176),
    "light-blue": (140, 176, 214),
    "purple": (110, 62, 130),
    "gold": (196, 158, 74),
    "skin-tan": (206, 166, 124),
}


def _nearest_name(rgb: tuple[int, int, int]) -> str:
    """Nearest named colour by squared distance in RGB."""
    r, g, b = rgb
    best, best_d = "", float("inf")
    for name, (nr, ng, nb) in NAMED_COLORS.items():
        d = (r - nr) ** 2 + (g - ng) ** 2 + (b - nb) ** 2
        if d < best_d:
            best, best_d = name, d
    return best


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _load(path: Path) -> Image.Image | None:
    try:
        im = Image.open(path)
        im.load()
    except Exception as exc:  # noqa: BLE001 - any decode failure is the same to us
        log.warning("Cannot open %s: %s", path, exc)
        return None
    # Flatten transparency onto white so alpha does not become a phantom colour.
    if im.mode in ("RGBA", "LA", "P"):
        rgba = im.convert("RGBA")
        im.close()
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(bg, rgba)
        rgba.close()
        rgb = composited.convert("RGB")
        composited.close()
        return rgb
    rgb = im.convert("RGB")
    im.close()
    return rgb


def dominant_colors(im: Image.Image, n: int = N_COLORS) -> list[dict[str, Any]]:
    """Top `n` colours by pixel share, via deterministic median-cut."""
    small = im.copy()
    small.thumbnail((ANALYSIS_SIZE, ANALYSIS_SIZE), _RESAMPLE_LANCZOS)

    quant = small.quantize(colors=n, method=_QUANTIZE_MEDIANCUT, dither=_DITHER_NONE)
    palette = quant.getpalette() or []
    counts = quant.getcolors() or []          # [(count, palette_index), ...]
    total = sum(c for c, _ in counts) or 1

    out: list[dict[str, Any]] = []
    for count, idx in sorted(counts, key=lambda t: -t[0]):
        rgb = (palette[idx * 3], palette[idx * 3 + 1], palette[idx * 3 + 2])
        out.append({
            "hex": _hex(rgb),
            "name": _nearest_name(rgb),
            "coverage_pct": round(100.0 * count / total, 2),
        })
    return out


def _hsv_stats(im: Image.Image) -> tuple[float, float, float]:
    """Mean saturation, mean value, and the share of near-grey pixels."""
    small = im.copy()
    small.thumbnail((160, 160), _RESAMPLE_LANCZOS)
    pixels = _pixels(small)
    if not pixels:
        return 0.0, 0.0, 1.0

    s_sum = v_sum = 0.0
    low_chroma = 0
    for r, g, b in pixels:
        _, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        s_sum += s
        v_sum += v
        if s < 0.15:
            low_chroma += 1
    n = len(pixels)
    return s_sum / n, v_sum / n, low_chroma / n


def _edge_density(im: Image.Image) -> float:
    """Share of pixels sitting on a strong edge — a proxy for detail density.

    Useful as a sanity check on the model's `detail_density`: a Warli field and
    a Madhubani field differ enormously here.
    """
    small = im.convert("L")
    small.thumbnail((256, 256), _RESAMPLE_LANCZOS)
    edges = small.filter(ImageFilter.FIND_EDGES)
    data = _pixels(edges)
    if not data:
        return 0.0
    strong = sum(1 for p in data if p > 48)
    return strong / len(data)


def _color_count_bucket(colors: list[dict[str, Any]]) -> str:
    """How many colours carry real weight (>= 5% coverage)."""
    significant = sum(1 for c in colors if c["coverage_pct"] >= 5.0)
    if significant <= 1:
        return "monochrome"
    if significant == 2:
        return "two-tone"
    if significant <= 4:
        return "limited"
    return "polychrome"


def analyse(path: str | Path) -> dict[str, Any]:
    """All of section B for one image. Empty dict if the file cannot be read."""
    p = Path(path)
    im = _load(p)
    if im is None:
        return {}

    try:
        colors = dominant_colors(im)
        mean_s, mean_v, low_chroma_share = _hsv_stats(im)
        edge = _edge_density(im)
        w, h = im.size
    finally:
        im.close()

    return {
        "dominant_colors": colors,
        "color_count_bucket": _color_count_bucket(colors),
        "mean_saturation": round(mean_s, 4),
        "mean_value": round(mean_v, 4),
        "is_low_chroma": low_chroma_share > 0.60,
        "edge_density": round(edge, 4),
        "aspect_ratio": round(w / h, 4) if h else 0.0,
        "width": w,
        "height": h,
    }


def palette_summary(stats: dict[str, Any]) -> str:
    """One-line description of the measured palette, injected into the prompt.

    The model sees what was actually measured, which keeps its `palette_family`
    answer anchored to the pixels rather than to its expectations about the style.
    """
    colors = stats.get("dominant_colors") or []
    if not colors:
        return "unknown"

    # Distinct clusters often share a nearest name (two shades of red-ochre).
    # Listing "red-ochre (44%), red-ochre (18%)" reads as an error and invites
    # the model to treat the measurement as unreliable, so merge by name.
    merged: dict[str, float] = {}
    for c in colors:
        merged[c["name"]] = merged.get(c["name"], 0.0) + float(c["coverage_pct"])

    ranked = sorted(merged.items(), key=lambda kv: -kv[1])[:4]
    return ", ".join(f"{name} ({pct:.0f}%)" for name, pct in ranked)
