"""SP1 -- the annotation record core.

An append-only claim store, a data-driven field catalogue, a configurable
reconciler and honest reporting of what the dataset cannot answer.

`scripts/annotate` (Phase 2) stays runnable and is never imported the other way
round: this package reads its vocabularies and its outputs, and writes nothing
back.
"""
from .models.claim import SCHEMA_VERSION

__all__ = ["SCHEMA_VERSION"]
