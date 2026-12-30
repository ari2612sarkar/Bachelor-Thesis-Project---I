"""Phase 2 — annotation layer for the Indian folk-art and Mughal datasets.

Phase 1 (``scripts/``) collected images and provenance. This package adds the
visual / iconographic annotation layer on top of that, without touching any
Phase 1 artefact: it reads ``metadata.csv`` and
``Mughal/metadata/metadata_mughal.csv`` and writes to ``annotations/``.

Pipeline order (see ``annotate_dataset.py``):

    dataset_index  -> resolve images + provenance from Phase 1 metadata
    color_stats    -> deterministic colour / image statistics  (no API)
    prompt_builder -> style-conditioned prompts from the vocabularies
    providers      -> vision model call
    postprocess    -> schema validation + needs_review rules
    labelstudio_io -> human review round-trip
"""
