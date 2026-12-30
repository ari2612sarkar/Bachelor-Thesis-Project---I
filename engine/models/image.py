"""ImageRecord -- immutable identity, deliberately free of annotation truth.

Anything a person or a model could disagree about belongs in a Claim. What
lives here is the file, where it came from, and the identifiers other tables
join on. ``tradition_id`` is here because it is the *catalogue's* filing of the
image, not a judgement about the artwork -- the judgement is the
``tradition_id`` claim, which may contradict this and is allowed to.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ImageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    image_id: str
    filename: str | None = None
    local_path: str | None = None

    #: How the source catalogue filed the image. Provenance, not a verdict.
    tradition_id: str | None = None
    artist_id: str | None = None

    source: str | None = None
    source_type: str | None = None
    source_url: str | None = None
    museum: str | None = None
    collection: str | None = None
    license: str | None = None
    title: str | None = None

    width: int | None = None
    height: int | None = None
    file_size: int | None = None
    format: str | None = None
    sha256: str | None = None
    phash: str | None = None
    ahash: str | None = None
    dhash: str | None = None

    excluded: bool = Field(
        default=False,
        description="Set from annotations/audit/exclusions.txt. The record is "
                    "kept and reported; nothing is ever deleted.",
    )
    exclusion_reason: str | None = None
