"""Resume/completion semantics regression tests (SP3 Phase 10A).

The manifest's ``annotated`` outcome must mean "Pass A + Pass B + Pass C all
succeeded". A record where any required pass failed (HTTP 429, etc.) must
remain retryable on the next run rather than being silently treated as done.

No network calls: the vision provider is a deterministic in-memory fake.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from scripts.annotate.annotator import AnnotationStore, Annotator
from scripts.annotate.dataset_index import ImageRecord
from scripts.annotate.providers.base import VisionResponse

ROOT = Path(__file__).resolve().parent.parent


def _first_dataset_image() -> Path | None:
    for p in sorted((ROOT / "dataset").rglob("*.jpg")):
        return p
    return None


def _rec(image_id="warli_0001") -> ImageRecord:
    img = _first_dataset_image()
    return ImageRecord(
        image_id=image_id,
        filename=img.name if img else f"{image_id}.jpg",
        abs_path=img,
        tradition="folk",
        style="warli",
        authenticity="High",
    )


class FakeProvider:
    """Returns queued VisionResponses in call order. No network involved."""

    name = "fake"
    model = "fake-model"

    def __init__(self, responses: list[VisionResponse]):
        self._responses = list(responses)
        self.calls = 0

    def complete(self, prompt, image_path, *, max_tokens=2048):
        self.calls += 1
        if not self._responses:
            raise AssertionError("FakeProvider ran out of queued responses")
        return self._responses.pop(0)


def _ok(data: dict | None = None) -> VisionResponse:
    return VisionResponse(data=dict(data or {"subject_category": "daily-life"}), ok=True)


def _fail(error="HTTP 429") -> VisionResponse:
    return VisionResponse(data={}, ok=False, error=error)


pytestmark = pytest.mark.skipif(
    not (ROOT / "dataset").exists(), reason="dataset/ not present"
)


def _run(store: AnnotationStore, responses: list[VisionResponse], rec: ImageRecord):
    provider = FakeProvider(responses)
    annotator = Annotator(provider=provider, store=store, style_counts={"warli": 100})
    stats = annotator.run([rec])
    return stats


def _manifest_lines(store: AnnotationStore) -> list[dict]:
    import json
    if not store.manifest_path.exists():
        return []
    with store.manifest_path.open(encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


class TestCompletionPredicate:
    def test_all_passes_succeed_marks_complete(self, tmp_path):
        store = AnnotationStore(tmp_path, "t")
        rec = _rec()
        # Pass A (daily-life -> Pass B runs), Pass B, Pass C all ok.
        stats = _run(store, [_ok(), _ok(), _ok()], rec)
        assert stats.annotated == 1
        assert store.is_done(rec.key)
        lines = _manifest_lines(store)
        assert lines[-1] == {"key": rec.key, "outcome": "annotated", "detail": ""}

    def test_pass_b_failure_is_not_complete(self, tmp_path):
        store = AnnotationStore(tmp_path, "t")
        rec = _rec()
        stats = _run(store, [_ok(), _fail(), _ok()], rec)
        assert stats.annotated == 0
        assert not store.is_done(rec.key)
        assert _manifest_lines(store)[-1]["outcome"] == "pass_b_failed"

    def test_pass_c_failure_is_not_complete(self, tmp_path):
        store = AnnotationStore(tmp_path, "t")
        rec = _rec()
        stats = _run(store, [_ok(), _ok(), _fail()], rec)
        assert stats.annotated == 0
        assert not store.is_done(rec.key)
        assert _manifest_lines(store)[-1]["outcome"] == "pass_c_failed"

    def test_pass_a_failure_is_not_complete(self, tmp_path):
        store = AnnotationStore(tmp_path, "t")
        rec = _rec()
        stats = _run(store, [_fail()], rec)
        assert stats.annotated == 0
        assert not store.is_done(rec.key)
        assert _manifest_lines(store)[-1]["outcome"] == "pass_a_failed"

    def test_both_b_and_c_fail_is_not_complete(self, tmp_path):
        store = AnnotationStore(tmp_path, "t")
        rec = _rec()
        stats = _run(store, [_ok(), _fail(), _fail()], rec)
        assert stats.annotated == 0
        assert not store.is_done(rec.key)
        # b is checked first; outcome names the earliest failing required pass.
        assert _manifest_lines(store)[-1]["outcome"] == "pass_b_failed"


class TestResumeBehaviour:
    def test_incomplete_record_is_retried_on_resume(self, tmp_path):
        store = AnnotationStore(tmp_path, "t")
        rec = _rec()
        _run(store, [_ok(), _ok(), _fail()], rec)
        assert not store.is_done(rec.key)

        # Fresh store instance simulates a new process picking up the manifest.
        store2 = AnnotationStore(tmp_path, "t")
        assert not store2.is_done(rec.key)
        stats2 = _run(store2, [_ok(), _ok(), _ok()], rec)
        assert stats2.annotated == 1
        assert store2.is_done(rec.key)

    def test_complete_record_is_skipped_on_resume(self, tmp_path):
        store = AnnotationStore(tmp_path, "t")
        rec = _rec()
        _run(store, [_ok(), _ok(), _ok()], rec)

        store2 = AnnotationStore(tmp_path, "t")
        provider = FakeProvider([])  # no calls expected
        annotator = Annotator(provider=provider, store=store2, style_counts={"warli": 100})
        stats = annotator.run([rec])
        assert stats.skipped_existing == 1
        assert provider.calls == 0

    def test_incomplete_record_never_appears_in_output_table(self, tmp_path):
        store = AnnotationStore(tmp_path, "t")
        rec = _rec()
        _run(store, [_ok(), _fail(), _fail()], rec)
        assert not store.table_path.exists() or store.table_path.read_text().strip() == ""

    def test_retry_after_failure_produces_no_duplicate_manifest_done_entries(self, tmp_path):
        store = AnnotationStore(tmp_path, "t")
        rec = _rec()
        _run(store, [_ok(), _fail(), _fail()], rec)
        store2 = AnnotationStore(tmp_path, "t")
        _run(store2, [_ok(), _ok(), _ok()], rec)

        lines = _manifest_lines(store2)
        done_lines = [l for l in lines if l["key"] == rec.key and l["outcome"] == "annotated"]
        assert len(done_lines) == 1

    def test_pre_existing_pass_a_failed_entry_remains_resumable(self, tmp_path):
        """Mirrors the real repo's court:mughal_5912b63e pass_a_failed entry."""
        manifest = tmp_path / "_manifest.jsonl"
        manifest.write_text(
            '{"key": "court:mughal_5912b63e", "outcome": "pass_a_failed", "detail": "HTTP 429"}\n',
            encoding="utf-8",
        )
        store = AnnotationStore(tmp_path, "t")
        assert not store.is_done("court:mughal_5912b63e")

    def test_existing_incomplete_record_not_promoted_by_mere_presence(self, tmp_path):
        """A manifest line that exists but isn't outcome=='annotated' must not
        be treated as done, even though a row was written for some other key."""
        manifest = tmp_path / "_manifest.jsonl"
        table = tmp_path / "t.jsonl"
        table.write_text('{"image_id": "other_0001"}\n', encoding="utf-8")
        manifest.write_text(
            '{"key": "folk:warli_9999", "outcome": "pass_c_failed", "detail": ""}\n',
            encoding="utf-8",
        )
        store = AnnotationStore(tmp_path, "t")
        assert not store.is_done("folk:warli_9999")


class TestIdempotency:
    def test_repeated_full_success_run_is_stable(self, tmp_path):
        """Re-running after a completed record must not re-call the provider
        or change the manifest (existing idempotency behaviour preserved)."""
        store = AnnotationStore(tmp_path, "t")
        rec = _rec()
        _run(store, [_ok(), _ok(), _ok()], rec)
        before = _manifest_lines(store)

        store2 = AnnotationStore(tmp_path, "t")
        provider = FakeProvider([])
        annotator = Annotator(provider=provider, store=store2, style_counts={"warli": 100})
        annotator.run([rec])
        after = _manifest_lines(store2)
        assert before == after
        assert provider.calls == 0
