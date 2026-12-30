"""Centralised logging: colourless console + rotating file handler.

Every run appends to logs/collector.log and also writes a per-run timestamped
log so individual sessions can be audited independently.
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

_CONFIGURED = False


def setup_logging(logs_dir: str | Path, level: int = logging.INFO) -> logging.Logger:
    """Configure the root 'folkart' logger once and return it."""
    global _CONFIGURED
    logger = logging.getLogger("folkart")

    if _CONFIGURED:
        return logger

    logs_path = Path(logs_dir)
    logs_path.mkdir(parents=True, exist_ok=True)

    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console: user-facing level (INFO by default).
    # Force UTF-8 on the console so non-ASCII metadata never crashes logging
    # (Windows terminals default to cp1252).
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass
    console = logging.StreamHandler(stream=sys.stdout)
    console.setLevel(level)
    console.setFormatter(fmt)
    logger.addHandler(console)

    # Rolling aggregate log (everything, DEBUG+).
    rolling = RotatingFileHandler(
        logs_path / "collector.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
    )
    rolling.setLevel(logging.DEBUG)
    rolling.setFormatter(fmt)
    logger.addHandler(rolling)

    # Per-run log for clean session auditing.
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_file = logging.FileHandler(logs_path / f"run_{run_stamp}.log", encoding="utf-8")
    run_file.setLevel(logging.DEBUG)
    run_file.setFormatter(fmt)
    logger.addHandler(run_file)

    _CONFIGURED = True
    logger.debug("Logging initialised (run %s)", run_stamp)
    return logger


def get_logger(name: str = "folkart") -> logging.Logger:
    """Return a child logger under the configured 'folkart' root."""
    if name == "folkart":
        return logging.getLogger("folkart")
    return logging.getLogger("folkart").getChild(name)
