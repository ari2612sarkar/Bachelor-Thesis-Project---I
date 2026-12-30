# OpenRouter Provider Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Groq vision provider with OpenRouter free multimodal models so the SP3 annotation pipeline can complete without sustained HTTP 429 rate-limiting.

**Architecture:** Add `OpenRouterVisionProvider` in `scripts/annotate/providers/openrouter_vision.py` (OpenAI-compatible call structure, no Groq-specific parameters), register it in `get_provider()`, update `config_annotate.yaml`, add 10 mocked unit tests, benchmark 2–4 free multimodal models on 8 images, select the viable model(s), then run a 20-image (10 folk + 10 court) pilot through the real pipeline.

**Tech Stack:** Python 3.x, `requests`, `PIL`, `pytest`, OpenRouter API (OpenAI-compatible), existing `VisionProvider` / `VisionResponse` abstractions.

**Spec:** `docs/superpowers/plans/2026-09-18-openrouter-provider-migration.md` (this document) + the user's prompt dated 2026-09-18.

## Global Constraints

- Do NOT run all 728 images — pilot is capped at 20 (10 folk + 10 court).
- Do NOT use `openrouter/free` as the final model; use exact pinned model IDs.
- Do NOT modify `engine/catalogue/fields.yaml`, resolver, `AnnotationStore`, schema semantics, or review thresholds.
- Do NOT touch `engine/` unless absolutely required; if anything under `engine/` is modified, STOP and report explicitly.
- Do NOT modify legacy backups or overwrite successful pilot data.
- Do NOT hard-code API keys; load from environment variable via `api_key_env` config key.
- All provider tests must be network-free (mocked HTTP responses).
- Every generated claim must retain `provider`, `model`, `prompt_version`, `schema_version`, `run_id` provenance.
- Groq historical records must remain interpretable after the migration.
- Baseline test suite: **373 passed, 0 failed, 2 warnings** — do not alter tests to hide failures.

---

## File Map

| Action | Path | Responsibility |
|--------|------|----------------|
| Create | `scripts/annotate/providers/openrouter_vision.py` | OpenRouter provider class |
| Modify | `scripts/annotate/providers/base.py` (line 173–178) | Register `"openrouter"` in `get_provider()` |
| Modify | `config_annotate.yaml` | Switch provider/model/endpoint/key, remove Groq-specific params |
| Create | `tests/test_openrouter_provider.py` | 10 mocked unit tests |
| Modify | `scripts/annotate/pilot_sp3.py` (optional) | If a separate 20-image pilot script is needed (prefer `annotate_dataset.py --limit`) |

---

## Task 1: Implement `OpenRouterVisionProvider`

**Files:**
- Create: `scripts/annotate/providers/openrouter_vision.py`
- Modify: `scripts/annotate/providers/base.py` (add branch in `get_provider()`)

**Interfaces:**
- Consumes: `VisionProvider`, `VisionResponse`, `extract_json` from `scripts/annotate/providers/base.py`
- Produces: `OpenRouterVisionProvider` with `.name = "openrouter"`, `.model = <str>`, `.complete(prompt, image_path, *, max_tokens) -> VisionResponse`

- [ ] **Step 1.1: Write the failing import test**

Create `tests/test_openrouter_provider.py` with a single import smoke test:

```python
"""Mocked unit tests for the OpenRouter vision provider.

All tests are network-free. HTTP responses are intercepted with
unittest.mock.patch so no real API call is ever made.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from scripts.annotate.providers.base import VisionResponse


def test_import():
    from scripts.annotate.providers.openrouter_vision import OpenRouterVisionProvider  # noqa: F401
```

- [ ] **Step 1.2: Run the import test to confirm it fails**

```
python -m pytest tests/test_openrouter_provider.py::test_import -v
```
Expected: **FAIL** — `ModuleNotFoundError` or `ImportError`.

- [ ] **Step 1.3: Create `openrouter_vision.py`**

```python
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

        key_env = cfg.get("api_key_env", "OPENROUTER_API_KEY")
        self.api_key: str = os.environ.get(key_env, "").strip()
        if not self.api_key:
            raise RuntimeError(
                f"{key_env} is not set. Export your OpenRouter key before annotating:\n"
                f'  $env:{key_env} = "sk-or-..."'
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
                wait = self._retry_after(r, attempt)
                log.warning(
                    "OpenRouter %s on attempt %d/%d; sleeping %.1fs",
                    r.status_code, attempt + 1, self.retries, wait,
                )
                time.sleep(wait)
                last_error = f"HTTP {r.status_code}"
                continue

            if r.status_code == 401:
                return VisionResponse(error="HTTP 401: authentication failed — check OPENROUTER_API_KEY")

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
```

- [ ] **Step 1.4: Register `"openrouter"` in `get_provider()` in `base.py`**

In `scripts/annotate/providers/base.py`, replace lines 170–179:

```python
def get_provider(cfg: dict[str, Any]) -> VisionProvider:
    """Build the provider named in ``config_annotate.yaml``."""
    name = str(cfg.get("provider", "groq")).lower()
    if name == "groq":
        from .groq_vision import GroqVisionProvider
        return GroqVisionProvider(cfg)
    if name == "openrouter":
        from .openrouter_vision import OpenRouterVisionProvider
        return OpenRouterVisionProvider(cfg)
    raise ValueError(
        f"Unknown annotation provider {name!r}. "
        "Add it under scripts/annotate/providers/ and register it here."
    )
```

- [ ] **Step 1.5: Run the import test — confirm it passes**

```
python -m pytest tests/test_openrouter_provider.py::test_import -v
```
Expected: **PASS**.

---

## Task 2: Provider Unit Tests (network-free)

**Files:**
- Modify: `tests/test_openrouter_provider.py`

**Interfaces:**
- Consumes: `OpenRouterVisionProvider(cfg)`, `VisionResponse` from `base.py`
- Produces: 10 passing network-free tests covering the scenarios listed in the spec

- [ ] **Step 2.1: Replace `tests/test_openrouter_provider.py` with the full test suite**

```python
"""Mocked unit tests for the OpenRouter vision provider.

All tests are network-free. HTTP responses are intercepted with
unittest.mock.patch so no real API call is ever made.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from scripts.annotate.providers.base import VisionResponse
from scripts.annotate.providers.openrouter_vision import OpenRouterVisionProvider

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CFG = {
    "provider": "openrouter",
    "model": "meta-llama/llama-3.2-11b-vision-instruct:free",
    "endpoint": "https://openrouter.ai/api/v1/chat/completions",
    "api_key_env": "_TEST_OR_KEY",
    "temperature": 0.0,
    "max_tokens": 1200,
    "timeout": 30,
    "retries": 2,
    "backoff_base": 0.01,   # near-zero so retries don't slow tests
    "min_request_interval": 0.0,
    "repair_malformed_json": True,
}

def _make_provider(monkeypatch) -> OpenRouterVisionProvider:
    monkeypatch.setenv("_TEST_OR_KEY", "sk-or-test-key")
    return OpenRouterVisionProvider(_CFG)


def _http_ok(body: dict) -> MagicMock:
    r = MagicMock()
    r.status_code = 200
    r.ok = True
    r.json.return_value = body
    r.headers = {}
    return r


def _http_err(status: int, text: str = "") -> MagicMock:
    r = MagicMock()
    r.status_code = status
    r.ok = False
    r.text = text
    r.headers = {}
    return r


def _openai_body(content: str, finish_reason: str = "stop") -> dict:
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_import():
    """Provider can be imported without errors."""
    from scripts.annotate.providers.openrouter_vision import OpenRouterVisionProvider  # noqa: F401


def test_successful_multimodal_response(monkeypatch, tmp_path):
    """A valid 200 with JSON content returns ok=True and populated data."""
    provider = _make_provider(monkeypatch)
    body = _openai_body('{"subject_category": "daily-life", "composition": "multi-figure"}')

    img = tmp_path / "test.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)  # minimal JPEG header

    with patch.object(provider._session, "post", return_value=_http_ok(body)):
        resp = provider.complete("describe", img, max_tokens=500)

    assert resp.ok
    assert resp.data["subject_category"] == "daily-life"
    assert resp.prompt_tokens == 100
    assert resp.completion_tokens == 50


def test_valid_json_response(monkeypatch, tmp_path):
    """JSON embedded in markdown fences is correctly extracted."""
    provider = _make_provider(monkeypatch)
    content = '```json\n{"scene_description": "village fair"}\n```'
    body = _openai_body(content)

    img = tmp_path / "t.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

    with patch.object(provider._session, "post", return_value=_http_ok(body)):
        resp = provider.complete("describe", img)

    assert resp.ok
    assert resp.data["scene_description"] == "village fair"


def test_malformed_response_triggers_repair(monkeypatch, tmp_path):
    """Malformed JSON on first call triggers a repair round-trip."""
    provider = _make_provider(monkeypatch)

    bad_body = _openai_body("Here is what I see: the painting shows a scene.")
    good_body = _openai_body('{"scene_description": "repaired"}')

    img = tmp_path / "t.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

    responses = [_http_ok(bad_body), _http_ok(good_body)]
    with patch.object(provider._session, "post", side_effect=responses):
        resp = provider.complete("describe", img)

    assert resp.ok
    assert resp.repaired
    assert resp.data["scene_description"] == "repaired"


def test_http_429_retries_with_backoff(monkeypatch, tmp_path):
    """HTTP 429 is retried; after exhausting retries the error is returned."""
    provider = _make_provider(monkeypatch)  # retries=2

    rate_limit = _http_err(429, "rate limited")
    rate_limit.headers = {}

    img = tmp_path / "t.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

    with patch("time.sleep"), \
         patch.object(provider._session, "post", return_value=rate_limit):
        resp = provider.complete("describe", img)

    assert not resp.ok
    assert "429" in resp.error


def test_retry_after_header_honoured(monkeypatch, tmp_path):
    """Retry-After header value is used for the sleep duration."""
    provider = _make_provider(monkeypatch)

    rate_limit = _http_err(429)
    rate_limit.headers = {"retry-after": "7"}

    good_body = _openai_body('{"a": 1}')
    ok_resp = _http_ok(good_body)

    img = tmp_path / "t.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

    sleep_calls: list[float] = []
    with patch("time.sleep", side_effect=lambda s: sleep_calls.append(s)), \
         patch.object(provider._session, "post", side_effect=[rate_limit, ok_resp]):
        resp = provider.complete("describe", img)

    assert resp.ok
    # First sleep must be ~7.5 (7 + 0.5 cap)
    assert sleep_calls[0] == pytest.approx(7.5, abs=0.1)


def test_timeout_returns_error(monkeypatch, tmp_path):
    """A requests.Timeout is caught and reported as an error."""
    import requests as req_lib
    provider = _make_provider(monkeypatch)

    img = tmp_path / "t.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

    with patch("time.sleep"), \
         patch.object(provider._session, "post", side_effect=req_lib.Timeout("timed out")):
        resp = provider.complete("describe", img)

    assert not resp.ok
    assert "request failed" in resp.error


def test_authentication_failure(monkeypatch, tmp_path):
    """HTTP 401 returns immediately with a clear error message."""
    provider = _make_provider(monkeypatch)
    err_resp = _http_err(401, "Unauthorized")

    img = tmp_path / "t.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

    with patch.object(provider._session, "post", return_value=err_resp):
        resp = provider.complete("describe", img)

    assert not resp.ok
    assert "401" in resp.error
    assert "OPENROUTER_API_KEY" in resp.error


def test_provider_metadata(monkeypatch):
    """Provider has the expected .name and .model attributes."""
    provider = _make_provider(monkeypatch)
    assert provider.name == "openrouter"
    assert provider.model == "meta-llama/llama-3.2-11b-vision-instruct:free"


def test_image_payload_construction(monkeypatch, tmp_path):
    """The POST payload includes image_url content block with data URI."""
    from PIL import Image as PILImage
    provider = _make_provider(monkeypatch)

    img_path = tmp_path / "real.jpg"
    PILImage.new("RGB", (32, 32), color=(100, 150, 200)).save(img_path, "JPEG")

    captured: list[dict] = []

    def fake_post(url, headers, json, timeout):
        captured.append(json)
        return _http_ok(_openai_body('{"a":1}'))

    with patch.object(provider._session, "post", side_effect=fake_post):
        provider.complete("describe", img_path)

    payload = captured[0]
    content = payload["messages"][0]["content"]
    image_block = next(b for b in content if b["type"] == "image_url")
    assert image_block["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_no_api_key_leakage(monkeypatch, tmp_path):
    """The API key must not appear in the VisionResponse error string."""
    provider = _make_provider(monkeypatch)
    err_resp = _http_err(500, "internal error")

    img = tmp_path / "t.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100)

    with patch("time.sleep"), \
         patch.object(provider._session, "post", return_value=err_resp):
        resp = provider.complete("describe", img)

    assert "sk-or-test-key" not in resp.error
    assert provider.api_key not in resp.error
```

- [ ] **Step 2.2: Run the full provider test suite**

```
python -m pytest tests/test_openrouter_provider.py -v
```
Expected: **10 passed, 0 failed**.

If `_IMAGE` references a missing file, the tests using `tmp_path` are self-contained and should still pass. The `_IMAGE` constant is only used for reference and is not called in any test that needs a real file.

- [ ] **Step 2.3: Run the full project test suite to confirm no regressions**

```
python -m pytest -v
```
Expected: baseline 373 + new 10 = **383 passed, 0 failed**.

- [ ] **Step 2.4: Commit the provider implementation**

```
git add scripts/annotate/providers/openrouter_vision.py \
        scripts/annotate/providers/base.py \
        tests/test_openrouter_provider.py
git commit -m "feat(providers): add OpenRouter vision provider with mocked tests"
```

---

## Task 3: Update `config_annotate.yaml` for OpenRouter

**Files:**
- Modify: `config_annotate.yaml`

**Interfaces:**
- Consumes: `OpenRouterVisionProvider.__init__(cfg)` — reads `provider`, `model`, `endpoint`, `api_key_env`, `temperature`, `max_tokens`, `timeout`, `retries`, `backoff_base`, `image_max_edge`, `min_request_interval`, `repair_malformed_json`
- Produces: updated YAML that `load_annotate_config()` and `get_provider()` correctly parse

- [ ] **Step 3.1: Ask the user for the OPENROUTER_API_KEY**

Do not write the key into any file. Ask the user: "Please provide your OPENROUTER_API_KEY so I can set it in the environment for the benchmark and pilot steps." The key will be set as `$env:OPENROUTER_API_KEY = "sk-or-..."` in the terminal only.

- [ ] **Step 3.2: Identify current free multimodal models on OpenRouter**

Run the following to check the models endpoint (requires the API key to be set first):

```powershell
$env:OPENROUTER_API_KEY = "<key-from-user>"
Invoke-RestMethod -Uri "https://openrouter.ai/api/v1/models" `
    -Headers @{"Authorization" = "Bearer $env:OPENROUTER_API_KEY"} |
    ConvertTo-Json -Depth 5 |
    Select-String -Pattern "vision|multimodal|image" -Context 0,2
```

From the response, collect model IDs where:
- `architecture.input_modalities` includes `"image"` (or equivalent field)
- `pricing.prompt` == `"0"` (free tier)

Record 2–4 candidate model IDs. Expected candidates (verify actuals at runtime):
```
meta-llama/llama-3.2-11b-vision-instruct:free
meta-llama/llama-3.2-90b-vision-instruct:free
qwen/qwen2-vl-7b-instruct:free
microsoft/phi-3.5-vision-128k-instruct:free
```

- [ ] **Step 3.3: Update `config_annotate.yaml`**

Replace the `annotate:` section with:

```yaml
annotate:
  provider: "openrouter"
  model: "<CHOSEN-MODEL-ID>"          # exact OpenRouter slug, e.g. meta-llama/llama-3.2-11b-vision-instruct:free
  endpoint: "https://openrouter.ai/api/v1/chat/completions"
  api_key_env: "OPENROUTER_API_KEY"

  temperature: 0.0
  max_tokens: 1200
  timeout: 120
  retries: 5
  backoff_base: 2.0

  # OpenRouter free tier is less punishing than Groq 8k TPM. 2 seconds keeps
  # calls polite without the 22-second Groq spacing.
  min_request_interval: 2.0

  image_max_edge: 512
  repair_malformed_json: true
```

Keep the `review:`, `gold:`, and `splits:` sections unchanged.

- [ ] **Step 3.4: Verify config loads without error**

```
python -c "from scripts.annotate.config import load_annotate_config; c = load_annotate_config('config_annotate.yaml'); print(c.annotate)"
```
Expected: prints the annotate dict with `provider: openrouter`.

- [ ] **Step 3.5: Commit config change**

```
git add config_annotate.yaml
git commit -m "config: switch annotation provider to openrouter"
```

---

## Task 4: Model Benchmark (8 images, 2–4 models)

**Files:**
- Create: `scripts/annotate/benchmark_openrouter.py` (throwaway script, deleted after task)

**Interfaces:**
- Consumes: `OpenRouterVisionProvider`, `config_annotate.yaml`, dataset images
- Produces: printed benchmark table with per-model metrics; model selection recorded in this document

The benchmark is **NOT a corpus run**. It uses `annotate_dataset.py --limit 4 --styles warli --dry-run` first to confirm prompts, then runs live with `--limit 4` per tradition per model.

- [ ] **Step 4.1: Select 8 benchmark images**

Use these fixed sets (representative + visually complex):
```
Folk (4): warli_0001, warli_0002, kalighat_0001, gond_0001
Court (4): mughal_5912b63, <3 others from dataset/mughal/ — pick ones with figures>
```

To list court images for selection:
```powershell
Get-ChildItem "D:\BTP 1\dataset\mughal\" -Filter "*.jpg" | Select-Object -First 10 Name
```

- [ ] **Step 4.2: Create `scripts/annotate/benchmark_openrouter.py`**

```python
"""Benchmark OpenRouter free multimodal models on 8 images.

Usage:
    python -m scripts.annotate.benchmark_openrouter

Records per-model: images attempted, successes, failures, 429s, latency,
JSON validity, and representative field output for manual inspection.

This script is a one-shot benchmarking tool. Delete it after model selection.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

CANDIDATES = [
    "meta-llama/llama-3.2-11b-vision-instruct:free",
    "meta-llama/llama-3.2-90b-vision-instruct:free",
    # add others identified in Task 3 Step 2
]

FOLK_IDS = ["warli_0001", "warli_0002", "kalighat_0001", "gond_0001"]
COURT_IDS = []   # fill in 4 mughal image IDs after Task 4.1

SIMPLE_PROMPT = (
    "Examine this image. Return a JSON object with these fields: "
    "scene_description (string), depicted_activities (list of strings), "
    "subject_category (one of: daily-life, mythology, nature, portrait, architecture, other), "
    "deity_name (string or null), _uncertain (list of uncertain field names)."
)


def _image_path(image_id: str, tradition: str) -> Path:
    folder = "mughal" if tradition == "court" else image_id.split("_")[0]
    for ext in (".jpg", ".jpeg", ".png"):
        p = ROOT / "dataset" / folder / f"{image_id}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"No image file for {image_id} under dataset/{folder}/")


def benchmark_model(model_id: str, image_ids: list[tuple[str, str]]) -> dict:
    from scripts.annotate.providers.openrouter_vision import OpenRouterVisionProvider
    cfg = {
        "provider": "openrouter",
        "model": model_id,
        "api_key_env": "OPENROUTER_API_KEY",
        "retries": 2,
        "backoff_base": 1.0,
        "min_request_interval": 1.5,
        "image_max_edge": 512,
        "timeout": 90,
        "repair_malformed_json": False,  # raw response for inspection
    }
    provider = OpenRouterVisionProvider(cfg)

    results = []
    for image_id, tradition in image_ids:
        try:
            img_path = _image_path(image_id, tradition)
        except FileNotFoundError as exc:
            results.append({"image_id": image_id, "ok": False, "error": str(exc), "latency": 0})
            continue

        t0 = time.time()
        resp = provider.complete(SIMPLE_PROMPT, img_path, max_tokens=800)
        latency = round(time.time() - t0, 2)
        results.append({
            "image_id": image_id,
            "tradition": tradition,
            "ok": resp.ok,
            "error": resp.error or "",
            "latency": latency,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "truncated": resp.truncated,
            "raw_text": resp.raw_text[:300],
            "data": resp.data,
        })
        print(f"  {image_id}: {'OK' if resp.ok else 'FAIL'} ({latency}s) {resp.error or ''}")

    return {"model": model_id, "results": results}


def main():
    image_ids = (
        [(iid, "folk") for iid in FOLK_IDS] +
        [(iid, "court") for iid in COURT_IDS]
    )
    if not any(COURT_IDS):
        print("WARNING: COURT_IDS is empty — fill in Task 4.1 first")
        sys.exit(1)

    all_results = []
    for model_id in CANDIDATES:
        print(f"\n=== {model_id} ===")
        result = benchmark_model(model_id, image_ids)
        all_results.append(result)

    print("\n\n=== BENCHMARK SUMMARY ===")
    for r in all_results:
        successes = sum(1 for x in r["results"] if x["ok"])
        failures = sum(1 for x in r["results"] if not x["ok"])
        rate_429 = sum(1 for x in r["results"] if "429" in x.get("error", ""))
        latencies = [x["latency"] for x in r["results"] if x["ok"]]
        avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else None
        print(f"\nModel: {r['model']}")
        print(f"  Images attempted : {len(r['results'])}")
        print(f"  Successes        : {successes}")
        print(f"  Failures         : {failures}")
        print(f"  429s             : {rate_429}")
        print(f"  Avg latency (ok) : {avg_lat}s")
        for x in r["results"]:
            if x["ok"]:
                print(f"  {x['image_id']}: {json.dumps(x['data'], ensure_ascii=False)[:120]}")

    out = ROOT / "reports" / "benchmark_openrouter.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nFull results written to {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4.3: Fill in `COURT_IDS` with 4 actual mughal image IDs**

```powershell
Get-ChildItem "D:\BTP 1\dataset\mughal\" -Filter "*.jpg" | Select-Object -First 5 -ExpandProperty BaseName
```

Update `COURT_IDS` in the benchmark script with 4 of the returned IDs.

- [ ] **Step 4.4: Run the benchmark**

```
python -m scripts.annotate.benchmark_openrouter
```

For each model record:
- images attempted
- successes / failures
- 429 count
- average latency
- JSON validity
- representative field output

- [ ] **Step 4.5: Inspect output fields**

For each successful response, manually inspect:
- `scene_description` — meaningful text or hallucination?
- `depicted_activities` — list populated?
- `subject_category` — canonical enum value?
- `deity_name` — null when none visible, named when clear?

Record observations in the Final Report (Task 9).

---

## Task 5: Model Selection

**Files:** None (decision only).

- [ ] **Step 5.1: Compare benchmark results**

For each candidate model, note:
- X/8 successful responses
- X/8 valid JSON
- 429 count
- avg latency
- field quality observations

Do NOT assign a numerical "best" score. Do NOT choose purely on speed.

- [ ] **Step 5.2: Select model(s) for the pilot**

Choose the model(s) that are:
1. Multimodal (image accepted without error)
2. Valid JSON most of the time
3. Fields populated meaningfully (not all null/empty)
4. Free tier reachable (no 401/403)

If multiple models pass all criteria, choose 1 for the pilot (avoid complexity in a first pilot). Update `config_annotate.yaml` `model:` field with the selected exact slug.

- [ ] **Step 5.3: Update `config_annotate.yaml` with selected model**

```yaml
model: "<SELECTED-MODEL-ID>"
```

Commit:
```
git add config_annotate.yaml
git commit -m "config: pin OpenRouter pilot model to <model-id>"
```

---

## Task 6: 20-Image Pilot (10 folk + 10 court)

**Files:** None new — uses `annotate_dataset.py` with `--limit`.

**Interfaces:**
- Consumes: `config_annotate.yaml` (provider=openrouter, selected model), `annotations/_manifest.jsonl`
- Produces: entries in `annotations/folk.jsonl`, `annotations/mughal.jsonl`, `annotations/_manifest.jsonl`

The pilot goes through the real pipeline:
```
annotate_dataset.py
  → get_provider("openrouter")
  → Annotator.run()
  → Pass A (form)
  → Pass B (iconography, gated on figural content)
  → Pass C (scene/social)
  → AnnotationStore.write()
  → _manifest.jsonl
```

- [ ] **Step 6.1: Verify environment has the key**

```powershell
echo $env:OPENROUTER_API_KEY
```
Expected: non-empty string starting with `sk-or-`.

- [ ] **Step 6.2: Pre-flight check**

```
python annotate_dataset.py --preflight
```
Expected: 363 folk + 365 court = 728 annotatable. No missing file errors.

- [ ] **Step 6.3: Run folk pilot (10 images)**

```
python annotate_dataset.py --tradition folk --limit 10
```

Monitor output for errors, 429s, JSON failures. Do NOT cancel unless the run is stuck in a loop. If 429s appear, the provider's backoff will handle them automatically.

- [ ] **Step 6.4: Run court pilot (10 images)**

```
python annotate_dataset.py --tradition court --limit 10
```

Same monitoring approach.

- [ ] **Step 6.5: Confirm pilot did not exceed 20 images**

```powershell
(Get-Content "D:\BTP 1\annotations\_manifest.jsonl" | Where-Object { $_ -match '"outcome": "annotated"' } | Measure-Object).Count
```
Expected: ≤ 20.

---

## Task 7: Pilot Validation

**Files:** None new — reads `annotations/*.jsonl`.

- [ ] **Step 7.1: Count manifest outcomes**

```powershell
Get-Content "D:\BTP 1\annotations\_manifest.jsonl" |
    ForEach-Object { ($_ | ConvertFrom-Json).outcome } |
    Group-Object | Sort-Object Count -Descending
```

Record:
- annotated count
- pass_a_failed count
- pass_b_failed count
- pass_c_failed count
- error count

- [ ] **Step 7.2: Count and validate claims via engine**

```
python -m engine
```
Or if a validation script exists:
```
python -m pytest tests/engine/ -v
```

Record total claims, valid claims, errors, warnings.

- [ ] **Step 7.3: Check resolver output**

```
python -m engine --report
```
Or read `annotations/folk.jsonl` + `annotations/mughal.jsonl` directly:

```powershell
Get-Content "D:\BTP 1\annotations\folk.jsonl","D:\BTP 1\annotations\mughal.jsonl" |
    ForEach-Object { ($_ | ConvertFrom-Json).needs_review } |
    Group-Object | Format-Table
```

Record ACCEPTED / HUMAN_REQUIRED / ADJUDICATION_REQUIRED / EXPERT_REVIEW_REQUIRED counts.

- [ ] **Step 7.4: Safety audit — gender-role claims**

```powershell
Get-Content "D:\BTP 1\annotations\folk.jsonl","D:\BTP 1\annotations\mughal.jsonl" |
    Select-String "gender_role_interpretation"
```
Expected: **zero matches**.

- [ ] **Step 7.5: Safety audit — deity evidence**

For each annotated record with `deity_name` set, confirm `deity_attributes` (or equivalent evidence field) is populated with ≥ 1 observed attribute. Run:

```powershell
Get-Content "D:\BTP 1\annotations\folk.jsonl","D:\BTP 1\annotations\mughal.jsonl" |
    ForEach-Object {
        $r = $_ | ConvertFrom-Json
        $deity = $r.deity_name
        if ($deity -and ($deity | ConvertFrom-Json -ErrorAction SilentlyContinue)?.value) {
            "$($r.image_id): $deity"
        }
    }
```

- [ ] **Step 7.6: Schema field absence check**

Confirm these fields are absent from all pilot records:

```powershell
$forbidden = @("scene_type","composition_layout","foreground_elements","background_elements",
               "social_role_tags","density_level","interaction_type","occupation_tags","context_scope")
Get-Content "D:\BTP 1\annotations\folk.jsonl","D:\BTP 1\annotations\mughal.jsonl" |
    ForEach-Object {
        foreach ($f in $forbidden) {
            if ($_ -match $f) { "FOUND $f in: $_" }
        }
    }
```
Expected: **no output**.

- [ ] **Step 7.7: Provenance check**

```powershell
Get-Content "D:\BTP 1\annotations\folk.jsonl" | Select-Object -First 1 |
    ConvertFrom-Json | Select-Object annotator_id, model_id, prompt_version
```
Expected:
- `annotator_id`: `"model:openrouter"`
- `model_id`: the exact OpenRouter slug
- `prompt_version`: non-null string

- [ ] **Step 7.8: Idempotency check**

Re-run with the same limit:
```
python annotate_dataset.py --tradition folk --limit 10
```

```powershell
(Get-Content "D:\BTP 1\annotations\_manifest.jsonl" | Where-Object { $_ -match '"outcome": "annotated"' } | Measure-Object).Count
```
Expected: count is unchanged (no duplicates added).

- [ ] **Step 7.9: Dashboard check**

```
python -m dashboard.app --port 8050
```
Or equivalent. Navigate to the annotations view and confirm the pilot records render without errors. Check at least one folk and one court record.

---

## Task 8: Data Safety Verification

**Files:** None modified — read-only verification.

- [ ] **Step 8.1: Verify legacy backups are untouched**

```powershell
Get-ChildItem "D:\BTP 1\annotations\" -Recurse | Where-Object { $_.Name -match "backup|legacy|\.bak" } |
    Select-Object FullName, LastWriteTime
```

Confirm modification timestamps predate this session.

- [ ] **Step 8.2: Verify historical pilot data is preserved**

The previous 18-image SP3 pilot produced records in `annotations/folk.jsonl` (and/or `annotations/pilot_sp3/`). Confirm the line count is the same as before the run:

```powershell
(Get-Content "D:\BTP 1\annotations\folk.jsonl" | Measure-Object -Line).Lines
```

The 20-image pilot adds records but must not remove or overwrite the 18 existing ones (if folk.jsonl was empty at session start, this step confirms the new count is ≤ 10 folk lines).

- [ ] **Step 8.3: Confirm engine/ was not modified**

```
git diff HEAD -- engine/
```
Expected: **no output** (zero changes to engine/).

If any output appears, STOP and report it explicitly before proceeding.

- [ ] **Step 8.4: Confirm no schema changes**

```
git diff HEAD -- engine/catalogue/fields.yaml engine/reconciliation/resolver.yaml
```
Expected: **no output**.

---

## Task 9: Full Test Suite (was Task 8)

- [ ] **Step 8.1: Run the complete test suite**

```
python -m pytest -v 2>&1 | Tee-Object -FilePath "D:\Temp\claude\pytest_openrouter.txt"
```

Expected: ≥ 383 passed (373 baseline + 10 new), 0 failed. Record the exact total.

- [ ] **Step 8.2: Investigate any new failures**

If any tests fail that were passing in the baseline, investigate root cause. Do NOT modify tests to hide failures.

---

## Task 10: Final Report

- [ ] **Step 9.1: Compile the final report**

Write the report to stdout and to `reports/openrouter_pilot_report.md` using this structure:

```
1.  Provider architecture     — files modified, integration approach
2.  Candidate free models     — exact IDs, evidence of image support
3.  Benchmark                 — per-model table of observed metrics
4.  Selected model/pool       — factual basis for the choice
5.  20-image pilot            — folk/court completed, A/B/C failures, 429 count, total claims
6.  Validation                — valid claims, errors, warnings
7.  Resolution                — ACCEPTED / HUMAN_REQUIRED / ADJUDICATION_REQUIRED / EXPERT_REVIEW_REQUIRED
8.  Safety                    — gender, occupation, deity, ritual/festival
9.  Provenance                — provider/model/prompt/schema confirmed
10. Idempotency               — result
11. Dashboard                 — result
12. Tests                     — total passed / failed
13. Files changed             — list
14. Remaining risks           — honest list
15. FINAL GATE                — one of:
    OPENROUTER PILOT PASSED — READY FOR 728-IMAGE CORPUS
    OPENROUTER PILOT BLOCKED — <specific reason>
    OPENROUTER PROVIDER IMPLEMENTATION BLOCKED — <specific reason>
```

- [ ] **Step 9.2: Commit final report**

```
git add reports/openrouter_pilot_report.md
git commit -m "report: OpenRouter provider migration pilot results"
```

- [ ] **Step 9.3: Delete the throwaway benchmark script**

```
git rm scripts/annotate/benchmark_openrouter.py
git commit -m "chore: remove throwaway benchmark script"
```

---

## STOP CONDITION

**Do NOT run the remaining 708 images after the pilot.**

The plan ends here. Authorization for the 728-image corpus requires a separate review of the pilot report.
