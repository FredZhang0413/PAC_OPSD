"""Configuration loading, deterministic seeding, and manifest utilities."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load and validate the YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML root structure in {path}")
    # Enforce Runbook v3 pre-registered constraint on warmup steps.
    warmup = int(cfg["training"]["warmup_steps"])
    first_ckpt = min(int(s) for s in cfg["training"]["checkpoint_steps"])
    if warmup > 20 or warmup >= first_ckpt:
        raise ValueError(
            f"warmup_steps ({warmup}) must be <= 20 and strictly below "
            f"the first checkpoint ({first_ckpt})."
        )
    return cfg


def set_global_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file for pre-registration auditing."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(data: Any, path: str | Path) -> None:
    """Write a JSON artifact with deterministic key ordering."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)


def load_json(path: str | Path) -> Any:
    """Read a JSON artifact from disk."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)
