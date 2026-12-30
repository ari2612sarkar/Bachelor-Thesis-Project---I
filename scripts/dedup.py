"""Duplicate detection: exact (SHA256) and near-duplicate (perceptual hashes).

Computes SHA256 + pHash + aHash + dHash for every kept image. Exact matches are
rejected immediately; near matches (pHash Hamming distance <= threshold) are
rejected and recorded so a duplicate report can be generated.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import imagehash
from PIL import Image


@dataclass
class Hashes:
    sha256: str
    phash: str
    ahash: str
    dhash: str


@dataclass
class DuplicateHit:
    kind: str            # "sha256" or "phash"
    distance: int        # 0 for exact
    kept_image_id: str
    kept_path: str
    duplicate_source_key: str
    duplicate_url: str


def sha256_of(path: str | Path, chunk: int = 65536) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def compute_hashes(path: str | Path) -> Hashes:
    sha = sha256_of(path)
    with Image.open(path) as im:
        im = im.convert("RGB")
        ph = str(imagehash.phash(im))
        ah = str(imagehash.average_hash(im))
        dh = str(imagehash.dhash(im))
    return Hashes(sha256=sha, phash=ph, ahash=ah, dhash=dh)


class DedupIndex:
    """In-memory index of accepted-image hashes with duplicate reporting.

    Seeded from existing metadata on startup so re-runs never re-add an image
    already in the dataset.
    """

    def __init__(self, phash_max_distance: int = 6):
        self.phash_max_distance = phash_max_distance
        self._sha: dict[str, tuple[str, str]] = {}          # sha -> (image_id, path)
        self._phash: list[tuple[imagehash.ImageHash, str, str]] = []  # (hash, image_id, path)
        self.duplicates: list[DuplicateHit] = []

    def seed(self, image_id: str, path: str, sha256: str, phash: str) -> None:
        """Register an already-accepted image (used when resuming)."""
        if sha256:
            self._sha[sha256] = (image_id, path)
        if phash:
            try:
                self._phash.append((imagehash.hex_to_hash(phash), image_id, path))
            except (ValueError, TypeError):
                pass

    def check(self, hashes: Hashes, source_key: str, image_url: str) -> DuplicateHit | None:
        """Return a DuplicateHit if `hashes` matches something already kept."""
        if hashes.sha256 in self._sha:
            image_id, path = self._sha[hashes.sha256]
            hit = DuplicateHit("sha256", 0, image_id, path, source_key, image_url)
            self.duplicates.append(hit)
            return hit

        this = imagehash.hex_to_hash(hashes.phash)
        for other, image_id, path in self._phash:
            dist = this - other
            if dist <= self.phash_max_distance:
                hit = DuplicateHit("phash", int(dist), image_id, path, source_key, image_url)
                self.duplicates.append(hit)
                return hit
        return None

    def add(self, image_id: str, path: str, hashes: Hashes) -> None:
        """Record a newly accepted image in the index."""
        self._sha[hashes.sha256] = (image_id, path)
        self._phash.append((imagehash.hex_to_hash(hashes.phash), image_id, path))

    @property
    def unique_count(self) -> int:
        return len(self._sha)
