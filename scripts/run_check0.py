#!/usr/bin/env python3
"""Step 3: Run Phase 0 (Check 0) base screening on candidate 3B models."""

from __future__ import annotations

import argparse
from pathlib import Path

from pac_opsd.config import load_config, save_json
from pac_opsd.eval.check0 import run_check0_for_backbone


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PAC-OPSD Check 0 screening.")
    parser.add_argument("--config", type=str, default="configs/pilot_v3.yaml")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional single HF model ID to screen (defaults to all candidate_backbones).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    models = [args.model] if args.model else list(cfg["model"]["candidate_backbones"])

    reports = []
    for m in models:
        print(f"\n=== Running Check 0 on {m} ===")
        rep = run_check0_for_backbone(m, cfg)
        reports.append(rep)
        print(f"Model: {m} | Passed: {rep['passed']}")
        print(f"Metrics: NL={rep['metrics']['acc_map_cf_nl_rule']:.3f}, "
              f"k1={rep['metrics']['acc_map_cf_k1']:.3f}, "
              f"teacher={rep['metrics']['teacher_exact_icl_only']:.3f}, "
              f"est_h/run={rep['metrics']['est_hours_per_800step_run']:.2f}h")

    out_path = Path(cfg["project"]["outputs_dir"]) / "check0" / "summary.json"
    save_json({"reports": reports}, out_path)
    print(f"\nSaved Check 0 summary to {out_path}")


if __name__ == "__main__":
    main()
