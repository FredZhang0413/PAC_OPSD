#!/usr/bin/env python3
"""Step 4: Unified CLI runner for any Tier 1 or Tier 2 arm (R1..R8)."""

from __future__ import annotations

import argparse

from pac_opsd.config import load_config
from pac_opsd.train.opsd_trainer import run_opsd_arm
from pac_opsd.train.sft_trainer import run_routed_sft_arm


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a PAC-OPSD pilot training arm.")
    parser.add_argument("--config", type=str, default="configs/pilot_v3.yaml")
    parser.add_argument("--arm", type=str, required=True, help="Arm ID (R1, R2, R2_fallback, R3, R4, R5, R6, R8)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.arm not in cfg["arms"]:
        raise ValueError(f"Unknown arm '{args.arm}'. Available: {list(cfg['arms'].keys())}")

    arm_type = cfg["arms"][args.arm]["type"]
    if arm_type == "opsd":
        out = run_opsd_arm(args.arm, cfg, seed=args.seed)
    elif arm_type == "sft":
        out = run_routed_sft_arm(args.arm, cfg, seed=args.seed)
    else:
        raise ValueError(f"Unsupported arm type: {arm_type}")
    print(f"Finished arm {args.arm} (seed={args.seed}). Results saved to: {out}")


if __name__ == "__main__":
    main()
