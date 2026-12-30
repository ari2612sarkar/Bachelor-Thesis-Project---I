"""Loader for ``config_annotate.yaml``.

Separate from ``scripts/config_loader.py`` because Phase 1's loader validates
Phase 1's required sections (sources, styles, filters) and would reject this
file. Same shape and conventions, different contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class AnnotateConfigError(RuntimeError):
    pass


@dataclass
class AnnotateConfig:
    raw: dict[str, Any]
    root: Path

    @property
    def project(self) -> dict[str, Any]:
        return self.raw.get("project", {})

    @property
    def annotate(self) -> dict[str, Any]:
        return self.raw.get("annotate", {})

    @property
    def review(self) -> dict[str, Any]:
        return self.raw.get("review", {})

    @property
    def gold(self) -> dict[str, Any]:
        return self.raw.get("gold", {})

    @property
    def splits(self) -> dict[str, Any]:
        return self.raw.get("splits", {})

    def path(self, key: str, default: str) -> Path:
        return self.root / self.project.get(key, default)

    @property
    def annotations_dir(self) -> Path:
        return self.path("annotations_dir", "annotations")

    @property
    def reports_dir(self) -> Path:
        return self.path("reports_dir", "reports")

    @property
    def logs_dir(self) -> Path:
        return self.path("logs_dir", "logs")

    @property
    def gold_dir(self) -> Path:
        return self.root / self.gold.get("dir", "annotations/gold")

    @property
    def labelstudio_dir(self) -> Path:
        return self.root / self.review.get("labelstudio_dir", "annotations/labelstudio")

    def table_for(self, tradition: str) -> str:
        key = "mughal_table" if tradition == "court" else "folk_table"
        return self.project.get(key, "mughal" if tradition == "court" else "folk")


_REQUIRED = ["project", "annotate"]


def load_annotate_config(path: str | Path) -> AnnotateConfig:
    path = Path(path)
    if not path.exists():
        raise AnnotateConfigError(f"Config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AnnotateConfigError(f"{path.name} did not parse into a mapping")

    missing = [k for k in _REQUIRED if k not in raw]
    if missing:
        raise AnnotateConfigError(f"{path.name} missing sections: {', '.join(missing)}")

    return AnnotateConfig(raw=raw, root=path.resolve().parent)
