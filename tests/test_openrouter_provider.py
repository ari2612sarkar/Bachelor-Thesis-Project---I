"""Mocked unit tests for the OpenRouter vision provider.

All tests are network-free. HTTP responses are intercepted with
unittest.mock.patch so no real API call is ever made.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from PIL import Image as PILImage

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
    "use_json_mode": True,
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
    PILImage.new("RGB", (4, 4), color=(100, 150, 200)).save(img, "JPEG")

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
    PILImage.new("RGB", (4, 4), color=(100, 150, 200)).save(img, "JPEG")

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
    PILImage.new("RGB", (4, 4), color=(100, 150, 200)).save(img, "JPEG")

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
    PILImage.new("RGB", (4, 4), color=(100, 150, 200)).save(img, "JPEG")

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
    PILImage.new("RGB", (4, 4), color=(100, 150, 200)).save(img, "JPEG")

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
    PILImage.new("RGB", (4, 4), color=(100, 150, 200)).save(img, "JPEG")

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
    PILImage.new("RGB", (4, 4), color=(100, 150, 200)).save(img, "JPEG")

    with patch.object(provider._session, "post", return_value=err_resp):
        resp = provider.complete("describe", img)

    assert not resp.ok
    assert "401" in resp.error
    assert "_TEST_OR_KEY" in resp.error


def test_provider_metadata(monkeypatch):
    """Provider has the expected .name and .model attributes."""
    provider = _make_provider(monkeypatch)
    assert provider.name == "openrouter"
    assert provider.model == "meta-llama/llama-3.2-11b-vision-instruct:free"


def test_image_payload_construction(monkeypatch, tmp_path):
    """The POST payload includes image_url content block with data URI."""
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
    assert payload.get("response_format") == {"type": "json_object"}


def test_daily_quota_exhausted_aborts_immediately(monkeypatch, tmp_path):
    """A 429 with free-models-per-day body aborts without retrying (daily cap is not retryable)."""
    provider = _make_provider(monkeypatch)  # retries=2

    daily_cap = MagicMock()
    daily_cap.status_code = 429
    daily_cap.ok = False
    daily_cap.text = '{"error": {"message": "Rate limit exceeded: free-models-per-day."}}'
    daily_cap.headers = {}
    daily_cap.json.return_value = {"error": {"message": "Rate limit exceeded: free-models-per-day."}}

    img = tmp_path / "t.jpg"
    PILImage.new("RGB", (4, 4), color=(100, 150, 200)).save(img, "JPEG")

    call_count = 0

    def _counting_post(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return daily_cap

    with patch("time.sleep"), \
         patch.object(provider._session, "post", side_effect=_counting_post):
        resp = provider.complete("describe", img)

    assert not resp.ok
    assert "daily free-model quota exhausted" in resp.error
    assert call_count == 1  # no retries — aborted on first response


def test_no_api_key_leakage(monkeypatch, tmp_path):
    """The API key must not appear in the VisionResponse error string."""
    provider = _make_provider(monkeypatch)
    err_resp = _http_err(500, "internal error")

    img = tmp_path / "t.jpg"
    PILImage.new("RGB", (4, 4), color=(100, 150, 200)).save(img, "JPEG")

    with patch("time.sleep"), \
         patch.object(provider._session, "post", return_value=err_resp):
        resp = provider.complete("describe", img)

    assert "sk-or-test-key" not in resp.error
    assert provider.api_key not in resp.error
