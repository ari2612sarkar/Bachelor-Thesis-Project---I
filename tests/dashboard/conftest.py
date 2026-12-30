"""Fixtures for the dashboard test suite.

These tests run against the real engine output in annotations/engine/, the
same way `engine.cli show` does -- the dashboard has no fixtures of its own to
fabricate, since its entire job is to render what the engine already produced.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from dashboard import data_access as da
from dashboard.app import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(autouse=True)
def _clear_caches():
    da.clear_caches()
    yield
    da.clear_caches()


@pytest.fixture
def known_image_id() -> str:
    assert da.image_exists("warli_0001"), "warli_0001 must exist in annotations/engine/records/"
    return "warli_0001"
