"""Shared fixtures for the SP1 test suite."""
from __future__ import annotations

from pathlib import Path

import pytest

from engine.catalogue.loader import default_catalogue
from engine.models.annotator import AnnotatorProfile, ReliabilityScores
from engine.models.claim import Claim
from engine.models.enums import AnnotatorType, Method
from engine.provenance.registry import AnnotatorRegistry
from engine.reconciliation.reconciler import Reconciler, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def catalogue():
    return default_catalogue()


@pytest.fixture
def registry() -> AnnotatorRegistry:
    """A small registry with one of each kind that matters to reconciliation."""
    def prof(aid, atype, prior, **scores):
        return AnnotatorProfile(
            annotator_id=aid,
            annotator_type=atype,
            prior_weight=prior,
            scores=ReliabilityScores(**scores),
        )

    return AnnotatorRegistry({
        "expert-a": prof("expert-a", AnnotatorType.ART_HISTORIAN, 1.0,
                         expertise_score=0.9, tradition_specific_score=0.9,
                         consistency_score=0.9, agreement_score=0.9),
        "expert-b": prof("expert-b", AnnotatorType.TRADITIONAL_ARTIST, 1.0,
                         expertise_score=0.9, tradition_specific_score=0.9,
                         consistency_score=0.9, agreement_score=0.9),
        "novice": prof("novice", AnnotatorType.GENERAL_ANNOTATOR, 0.5,
                       expertise_score=0.4, tradition_specific_score=0.3,
                       consistency_score=0.5, agreement_score=0.4),
        "model-a": prof("model-a", AnnotatorType.AI_ASSISTANT, 0.6,
                        expertise_score=0.5, consistency_score=0.6,
                        agreement_score=0.5),
        "model-b": prof("model-b", AnnotatorType.AI_ASSISTANT, 0.6,
                        expertise_score=0.5, consistency_score=0.6,
                        agreement_score=0.5),
        "measure": prof("measure", AnnotatorType.DETERMINISTIC, 1.0,
                        expertise_score=0.9, consistency_score=1.0,
                        agreement_score=0.9),
        "cat": prof("cat", AnnotatorType.CATALOGUE, 1.0,
                    expertise_score=0.85, consistency_score=0.95,
                    agreement_score=0.7),
    })


@pytest.fixture
def reconciler(catalogue, registry) -> Reconciler:
    return Reconciler(catalogue, registry)


@pytest.fixture
def claim_factory():
    """Build claims without repeating six keyword arguments every time."""
    def make(
        field: str,
        value,
        *,
        annotator: str = "model-a",
        method: Method | str = Method.MODEL,
        confidence: float | None = 0.9,
        evidence: str | None = None,
        image_id: str = "img-1",
        run_id: str = "run-1",
    ) -> Claim:
        return Claim(
            image_id=image_id,
            field=field,
            value=value,
            confidence=confidence,
            evidence=evidence,
            method=method.value if isinstance(method, Method) else method,
            annotator_id=annotator,
            run_id=run_id,
        )
    return make
