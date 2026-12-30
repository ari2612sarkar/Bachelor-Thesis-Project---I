"""Benchmark OpenRouter free multimodal models on 8 images.

Usage:
    python -m scripts.annotate.benchmark_openrouter

Records per-model: images attempted, successes, failures, 429s, latency,
JSON validity, and representative field output for manual inspection.

This script is a one-shot benchmarking tool. Delete it after model selection.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# Set API key before imports that need it
os.environ.setdefault("OPENROUTER_API_KEY", os.environ.get("OPENROUTER_API_KEY", ""))

CANDIDATES = [
    "inclusionai/ling-3.0-flash-vl:free",
    "qwen/qwen3.8-27b:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
]

FOLK_IDS = ["warli_0001", "warli_0002", "kalighat_0001", "gond_0001"]
COURT_IDS = ["mughal_2a1de40b", "mughal_8e34f200", "mughal_cf63e0e2", "mughal_b79bbaff"]

BENCHMARK_PROMPT = """\
Examine this image carefully. Return a JSON object with ONLY these fields:
{
  "scene_description": "one sentence describing the scene",
  "depicted_activities": ["list", "of", "activities"],
  "subject_category": "one of: daily-life, mythology, nature, portrait, architecture, other",
  "deity_name": "name if deity visible, otherwise null",
  "_uncertain": ["list of field names you are uncertain about"]
}
Return valid JSON only. No prose, no markdown fences."""

VALID_CATEGORIES = {"daily-life", "mythology", "nature", "portrait", "architecture", "other"}


def _load_image_paths() -> dict[str, Path]:
    """Use dataset_index as authoritative source for image paths."""
    from scripts.annotate import dataset_index as di

    reports = di.load_all(ROOT)
    all_records = {r.image_id: r for trad in reports.values() for r in trad.records}
    return {img_id: rec.abs_path for img_id, rec in all_records.items()}


def _assess_quality(data: dict) -> dict:
    """Quick qualitative checks on response data fields."""
    checks = {}
    checks["scene_description_ok"] = bool(
        data.get("scene_description") and isinstance(data["scene_description"], str)
        and len(data["scene_description"]) > 10
    )
    checks["depicted_activities_ok"] = bool(
        data.get("depicted_activities") and isinstance(data["depicted_activities"], list)
        and len(data["depicted_activities"]) > 0
    )
    cat = data.get("subject_category", "")
    checks["subject_category_valid"] = cat in VALID_CATEGORIES
    checks["deity_name_present"] = "deity_name" in data
    return checks


def benchmark_model(model_id: str, image_paths: dict[str, Path]) -> dict:
    from scripts.annotate.providers.openrouter_vision import OpenRouterVisionProvider

    cfg = {
        "provider": "openrouter",
        "model": model_id,
        "api_key_env": "OPENROUTER_API_KEY",
        "retries": 2,
        "backoff_base": 1.0,
        "min_request_interval": 1.0,
        "image_max_edge": 512,
        "timeout": 90,
        "repair_malformed_json": False,
    }
    provider = OpenRouterVisionProvider(cfg)

    image_ids = FOLK_IDS + COURT_IDS
    results = []
    for image_id in image_ids:
        tradition = "folk" if image_id in FOLK_IDS else "court"
        img_path = image_paths.get(image_id)
        if img_path is None:
            results.append({
                "image_id": image_id,
                "tradition": tradition,
                "ok": False,
                "error": f"image_id not found in dataset_index",
                "latency": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "truncated": False,
                "raw_text": "",
                "data": {},
                "quality": {},
            })
            print(f"  {image_id}: MISSING (not in index)")
            continue

        t0 = time.time()
        resp = provider.complete(BENCHMARK_PROMPT, img_path, max_tokens=800)
        latency = round(time.time() - t0, 2)

        quality = _assess_quality(resp.data) if resp.ok else {}

        results.append({
            "image_id": image_id,
            "tradition": tradition,
            "ok": resp.ok,
            "error": resp.error or "",
            "latency": latency,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "truncated": resp.truncated,
            "raw_text": resp.raw_text[:400] if resp.raw_text else "",
            "data": resp.data,
            "quality": quality,
        })
        status = "OK" if resp.ok else "FAIL"
        print(f"  {image_id} [{tradition}]: {status} ({latency}s) {resp.error or ''}")
        if resp.ok and resp.data:
            preview = json.dumps(resp.data, ensure_ascii=False)[:120]
            print(f"    -> {preview}")

    return {"model": model_id, "results": results}


def summarise(all_results: list[dict]) -> None:
    print("\n\n=== BENCHMARK SUMMARY ===")
    print(f"{'Model':<50} {'Att':>3} {'OK':>3} {'Fail':>4} {'429s':>4} {'AvgLat':>7} {'JSON%':>6}")
    print("-" * 80)
    for r in all_results:
        successes = sum(1 for x in r["results"] if x["ok"])
        failures = sum(1 for x in r["results"] if not x["ok"])
        rate_429 = sum(1 for x in r["results"] if "429" in x.get("error", ""))
        latencies = [x["latency"] for x in r["results"] if x["ok"]]
        avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else None
        attempted = len(r["results"])
        json_pct = round(100 * successes / attempted) if attempted else 0
        name = r["model"].split("/")[-1][:48]
        print(
            f"  {name:<48} {attempted:>3} {successes:>3} {failures:>4} "
            f"{rate_429:>4} {str(avg_lat) + 's':>7} {json_pct:>5}%"
        )

    print("\n\n=== FIELD QUALITY (successful responses) ===")
    for r in all_results:
        print(f"\n--- {r['model']} ---")
        for x in r["results"]:
            if not x["ok"]:
                continue
            q = x.get("quality", {})
            sc = "Y" if q.get("subject_category_valid") else "N"
            sd = "Y" if q.get("scene_description_ok") else "N"
            da = "Y" if q.get("depicted_activities_ok") else "N"
            dn = x["data"].get("deity_name", "MISSING")
            print(
                f"  {x['image_id']:<25} scene_desc={sd} activities={da} "
                f"subject_cat_valid={sc} deity_name={str(dn)[:30]!r}"
            )
            print(f"    scene_description: {str(x['data'].get('scene_description', ''))[:100]}")


def main() -> None:
    print("Loading dataset index...")
    image_paths = _load_image_paths()
    print(f"  {len(image_paths)} images indexed")

    all_results = []
    for model_id in CANDIDATES:
        print(f"\n=== {model_id} ===")
        result = benchmark_model(model_id, image_paths)
        all_results.append(result)

    summarise(all_results)

    out = ROOT / "reports" / "benchmark_openrouter.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nFull results written to {out}")


if __name__ == "__main__":
    main()
