#!/usr/bin/env python3
"""Step 1: Generate deterministic 2x2 pilot datasets and SHA-256 manifest."""

from __future__ import annotations

import argparse
from pac_opsd.config import load_config
from pac_opsd.data.generator import generate_all_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PAC-OPSD Runbook v3 datasets.")
    parser.add_argument("--config", type=str, default="configs/pilot_v3.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    files = generate_all_datasets(cfg)
    print("Generated PAC-OPSD Runbook v3 datasets:")
    for name, path in files.items():
        print(f"  - {name:14s}: {path}")


if __name__ == "__main__":
    main()
