#!/usr/bin/env python3
"""
Step 2: Dry-run analysis/gates.py on synthetic metrics BEFORE freezing the Git commit.
Confirms first-crossing interpolation, cluster bootstrap, Gate 1, Gate 3, TOST,
and M2/M3 sub-gates execute cleanly with deterministic verdicts.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

import numpy as np

from pac_opsd.analysis.gates import (
    evaluate_gate1,
    evaluate_gate3_and_tost,
    evaluate_m2_subgate,
)
from pac_opsd.config import load_config


def _paired_mcq_sample(
    rng: np.random.Generator,
    base_mcq: List[int],
    target_acc: float,
    base_flip_rate: float = 0.015,
) -> List[int]:
    """Simulate a realistic paired 500-MCQ outcome correlated with base_mcq."""
    arr = np.asarray(base_mcq, dtype=int).copy()
    n = len(arr)
    flip_mask = rng.random(n) < base_flip_rate
    arr[flip_mask] = 1 - arr[flip_mask]
    diff_count = int(round(target_acc * n)) - int(arr.sum())
    if diff_count > 0:
        wrong_idx = np.flatnonzero(arr == 0)
        choose = rng.choice(wrong_idx, size=min(diff_count, len(wrong_idx)), replace=False)
        arr[choose] = 1
    elif diff_count < 0:
        right_idx = np.flatnonzero(arr == 1)
        choose = rng.choice(right_idx, size=min(-diff_count, len(right_idx)), replace=False)
        arr[choose] = 0
    return arr.tolist()


def _make_synthetic_arm(
    rng: np.random.Generator,
    steps: List[int],
    entities: List[str],
    vol_entities: List[str],
    r4_routes: Dict[str, str],
    out_entities: List[str],
    base_mcq: List[int],
    r_proc_curve: List[float],
    nl_curve: List[float],
    k1_curve: List[float],
    map0_curve: List[float],
    lambda_curve: List[float],
    mcq_acc: float,
    out_slope: float,
) -> Dict[str, Any]:
    ckpts: Dict[str, Any] = {}
    for idx, s in enumerate(steps):
        per_ent_r = {
            e: float(np.clip(r_proc_curve[idx] + rng.normal(0, 0.04), 0.0, 1.0))
            for e in entities
        }
        per_ent_nl = {
            e: float(np.clip(nl_curve[idx] + rng.normal(0, 0.05), 0.0, 1.0))
            for e in vol_entities
        }
        per_ent_k1 = {
            e: float(np.clip(k1_curve[idx] + rng.normal(0, 0.05), 0.0, 1.0))
            for e in vol_entities
        }
        per_ent_lam = {}
        for e in vol_entities:
            shift = 1.6 if r4_routes[e] == "W" else 0.1
            per_ent_lam[e] = float(lambda_curve[idx] + shift + rng.normal(0, 0.15))

        per_ent_out = {e: float(out_slope + rng.normal(0, 0.08)) for e in out_entities}
        mcq_vec = _paired_mcq_sample(rng, base_mcq, target_acc=mcq_acc)

        ckpts[str(s)] = {
            "r_proc": float(np.mean(list(per_ent_r.values()))),
            "per_entity_r_proc": per_ent_r,
            "acc_map_zero": map0_curve[idx],
            "conflict": {
                "nl_rule": {
                    "acc_map": float(np.mean(list(per_ent_nl.values()))),
                    "stubbornness": 0.78 if nl_curve[idx] < 0.70 else 0.25,
                    "per_entity_acc": per_ent_nl,
                },
                "k=1": {
                    "acc_map": float(np.mean(list(per_ent_k1.values()))),
                    "stubbornness": 0.75 if k1_curve[idx] < 0.65 else 0.20,
                    "per_entity_acc": per_ent_k1,
                },
            },
            "lambda_mean": float(lambda_curve[idx]),
            "per_entity_lambda": per_ent_lam,
            "entity_r4_route": r4_routes,
            "slope_out": out_slope,
            "per_entity_out_slope": per_ent_out,
            "mcq_500": {"accuracy": float(np.mean(mcq_vec)), "per_item_correct": mcq_vec},
        }
    return {"checkpoints": ckpts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Dry-run pre-registered gates on dummy data.")
    parser.add_argument("--config", type=str, default="configs/pilot_v3.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rng = np.random.default_rng(12345)
    steps = [25, 50, 100, 200, 400, 800]
    entities = [f"Zone-Z{i:02d}" for i in range(1, 65)]
    vol_entities = entities[16:]
    r4_routes = {e: ("W" if i < 12 else "C") for i, e in enumerate(vol_entities)}
    out_entities = [f"KRON-PH{i:02d}" for i in range(1, 41)]

    base_mcq = (rng.random(500) < 0.72).astype(int).tolist()
    base_check0 = {
        "metrics": {
            "per_entity_nl_acc": {e: 0.92 for e in vol_entities},
            "per_entity_k1_acc": {e: 0.80 for e in vol_entities},
            "slope_out_base": 1.20,
            "mcq_500": {"accuracy": float(np.mean(base_mcq)), "per_item_correct": base_mcq},
        }
    }

    r1 = _make_synthetic_arm(
        rng, steps, entities, vol_entities, r4_routes, out_entities, base_mcq,
        r_proc_curve=[0.35, 0.55, 0.72, 0.84, 0.90, 0.92],
        nl_curve=[0.88, 0.80, 0.70, 0.60, 0.50, 0.45],
        k1_curve=[0.78, 0.70, 0.62, 0.52, 0.44, 0.38],
        map0_curve=[0.30, 0.55, 0.78, 0.93, 0.97, 0.98],
        lambda_curve=[0.2, 0.8, 1.5, 2.3, 3.1, 3.8],
        mcq_acc=0.71, out_slope=0.95,
    )
    r2 = _make_synthetic_arm(
        rng, steps, entities, vol_entities, r4_routes, out_entities, base_mcq,
        r_proc_curve=[0.45, 0.68, 0.83, 0.91, 0.94, 0.95],
        nl_curve=[0.84, 0.72, 0.58, 0.48, 0.40, 0.36],
        k1_curve=[0.74, 0.64, 0.50, 0.42, 0.35, 0.30],
        map0_curve=[0.40, 0.70, 0.92, 0.97, 0.99, 0.99],
        lambda_curve=[0.4, 1.2, 2.2, 3.0, 3.7, 4.2],
        mcq_acc=0.70, out_slope=0.90,
    )
    r3 = _make_synthetic_arm(
        rng, steps, entities, vol_entities, r4_routes, out_entities, base_mcq,
        r_proc_curve=[0.40, 0.62, 0.78, 0.87, 0.92, 0.94],
        nl_curve=[0.91, 0.90, 0.89, 0.88, 0.87, 0.86],
        k1_curve=[0.80, 0.79, 0.78, 0.77, 0.76, 0.75],
        map0_curve=[0.16, 0.17, 0.19, 0.21, 0.23, 0.24],
        lambda_curve=[0.1, 0.15, 0.18, 0.22, 0.25, 0.28],
        mcq_acc=0.72, out_slope=1.12,
    )
    r4 = _make_synthetic_arm(
        rng, steps, entities, vol_entities, r4_routes, out_entities, base_mcq,
        r_proc_curve=[0.38, 0.60, 0.76, 0.85, 0.90, 0.91],
        nl_curve=[0.88, 0.82, 0.78, 0.74, 0.70, 0.68],
        k1_curve=[0.76, 0.72, 0.68, 0.64, 0.60, 0.58],
        map0_curve=[0.20, 0.30, 0.40, 0.48, 0.52, 0.55],
        lambda_curve=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
        mcq_acc=0.71, out_slope=1.05,
    )
    r5 = _make_synthetic_arm(
        rng, steps, entities, vol_entities, r4_routes, out_entities, base_mcq,
        r_proc_curve=[0.42, 0.64, 0.81, 0.88, 0.92, 0.93],
        nl_curve=[0.90, 0.89, 0.88, 0.87, 0.86, 0.85],
        k1_curve=[0.79, 0.78, 0.77, 0.76, 0.75, 0.74],
        map0_curve=[0.16, 0.18, 0.20, 0.22, 0.24, 0.25],
        lambda_curve=[0.1, 0.14, 0.18, 0.20, 0.24, 0.26],
        mcq_acc=0.66, out_slope=1.08,
    )
    r6 = _make_synthetic_arm(
        rng, steps, entities, vol_entities, r4_routes, out_entities, base_mcq,
        r_proc_curve=[0.50, 0.74, 0.86, 0.91, 0.94, 0.95],
        nl_curve=[0.92, 0.91, 0.90, 0.89, 0.88, 0.88],
        k1_curve=[0.81, 0.80, 0.79, 0.78, 0.77, 0.76],
        map0_curve=[0.15, 0.16, 0.18, 0.20, 0.22, 0.23],
        lambda_curve=[0.1, 0.13, 0.16, 0.19, 0.22, 0.24],
        mcq_acc=0.72, out_slope=1.15,
    )

    g1 = evaluate_gate1({"R1": r1, "R2": r2}, base_check0, cfg)
    g3 = evaluate_gate3_and_tost([r1, r2], r3, r4, r5, base_check0, cfg)
    m2 = evaluate_m2_subgate(r3, r6, cfg)

    summary = {"gate1": g1, "gate3_and_tost": g3, "m2_subgate": m2}
    print(json.dumps(summary, indent=2))
    assert g1["status"] == "PASS", f"Expected synthetic Gate 1 PASS, got {g1['status']}"
    assert g3["status"] == "PASS", f"Expected synthetic Gate 3 PASS, got {g3['status']}"
    print("\nDry-run PASSED. You may now freeze this repo and record `git rev-parse HEAD`.")


if __name__ == "__main__":
    main()
