"""Load and lightly validate config.yaml into a typed accessor object."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(RuntimeError):
    """Raised when config.yaml is missing required structure."""


@dataclass
class Config:
    raw: dict[str, Any]
    root: Path

    # --- convenience accessors -------------------------------------------
    @property
    def project(self) -> dict[str, Any]:
        return self.raw["project"]

    @property
    def targets(self) -> dict[str, Any]:
        return self.raw["targets"]

    @property
    def download(self) -> dict[str, Any]:
        return self.raw["download"]

    @property
    def filters(self) -> dict[str, Any]:
        return self.raw["filters"]

    @property
    def dedup(self) -> dict[str, Any]:
        return self.raw["dedup"]

    @property
    def era(self) -> dict[str, Any]:
        return self.raw["era"]

    @property
    def sources(self) -> dict[str, dict[str, Any]]:
        return self.raw["sources"]

    @property
    def styles(self) -> dict[str, dict[str, Any]]:
        return self.raw["styles"]

    def enabled_sources(self) -> dict[str, dict[str, Any]]:
        return {k: v for k, v in self.sources.items() if v.get("enabled")}

    # --- resolved absolute paths -----------------------------------------
    def path(self, key: str) -> Path:
        return self.root / self.project[key]

    @property
    def dataset_dir(self) -> Path:
        return self.path("dataset_dir")

    @property
    def metadata_dir(self) -> Path:
        return self.path("metadata_dir")

    @property
    def logs_dir(self) -> Path:
        return self.path("logs_dir")

    @property
    def reports_dir(self) -> Path:
        return self.path("reports_dir")

    @property
    def master_csv(self) -> Path:
        return self.root / self.project["master_csv"]

    @property
    def summary_report(self) -> Path:
        return self.reports_dir / self.project["summary_report"]


_REQUIRED_TOP = ["project", "targets", "download", "filters", "dedup", "era", "sources", "styles"]


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ConfigError("config.yaml did not parse into a mapping")

    missing = [k for k in _REQUIRED_TOP if k not in raw]
    if missing:
        raise ConfigError(f"config.yaml missing sections: {', '.join(missing)}")

    if not raw["styles"]:
        raise ConfigError("No art styles defined in config.yaml")
    if not any(s.get("enabled") for s in raw["sources"].values()):
        raise ConfigError("No sources enabled in config.yaml")

    return Config(raw=raw, root=path.resolve().parent)
