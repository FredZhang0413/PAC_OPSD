#!/usr/bin/env python3
"""Step 5: Evaluate official pre-registered Gate 1, Gate 3, TOST, and M2/M3 verdicts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pac_opsd.analysis.gates import (
    evaluate_gate1,
    evaluate_gate3_and_tost,
    evaluate_m2_subgate,
)
from pac_opsd.config import load_config, load_json, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate official PAC-OPSD pilot gates.")
    parser.add_argument("--config", type=str, default="configs/pilot_v3.yaml")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--r3-seed2", type=int, default=None, help="Optional Tier 1 gray-zone R3 seed2.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.outputs_dir)
    manifest = load_json(Path(cfg["project"]["data_dir"]) / "manifest.json")

    backbone_safe = str(cfg["model"]["selected_backbone"]).replace("/", "__")
    base_check0 = load_json(out_dir / "check0" / f"{backbone_safe}.json")

    naive_arms = {}
    for arm_id in ("R1", "R2", "R2_fallback"):
        p = out_dir / f"{arm_id}_seed{args.seed}" / "results.json"
        if p.exists():
            naive_arms[arm_id] = load_json(p)

    if not naive_arms:
        raise FileNotFoundError("No Naive-OPSD (R1/R2) results found.")

    report = {"gate1": evaluate_gate1(naive_arms, base_check0, cfg)}

    r3_p = out_dir / f"R3_seed{args.seed}" / "results.json"
    r4_p = out_dir / f"R4_seed{args.seed}" / "results.json"
    r5_p = out_dir / f"R5_seed{args.seed}" / "results.json"
    if r3_p.exists() and r4_p.exists() and r5_p.exists():
        r3 = load_json(r3_p)
        r4 = load_json(r4_p)
        r5 = load_json(r5_p)
        r3_s2 = None
        if args.r3_seed2 is not None:
            p_s2 = out_dir / f"R3_seed{args.r3_seed2}" / "results.json"
            if p_s2.exists():
                r3_s2 = load_json(p_s2)
        report["gate3_and_tost"] = evaluate_gate3_and_tost(
            naive_arms=list(naive_arms.values()),
            r3_results=r3,
            r4_results=r4,
            r5_results=r5,
            base_check0=base_check0,
            cfg=cfg,
            chance_map=float(manifest["chance_map_stage1"]),
            r3_seed2_results=r3_s2,
        )
        r6_p = out_dir / f"R6_seed{args.seed}" / "results.json"
        if r6_p.exists():
            report["m2_subgate"] = evaluate_m2_subgate(r3, load_json(r6_p), cfg)

    verdict_path = out_dir / "official_gate_verdict.json"
    save_json(report, verdict_path)
    print(json.dumps(report, indent=2))
    print(f"\nSaved official verdict to {verdict_path}")


if __name__ == "__main__":
    main()
