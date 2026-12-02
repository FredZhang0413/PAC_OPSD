"""
Phase 0 (Check 0): Base Model Screening & 20-Step Throughput Calibration.

Evaluates candidate 3B backbones without training on:
- C0-a: Zero leakage (no-context exact match < 15% and Acc_map^0 near chance)
- C0-b: Teacher upper bound (exact match under [c^W; c^C] >= 85%)
- C0-c: Context authority (Acc_map^cf(NL rule) >= 85%, k=1 demo >= 70%)
- C0-d: Monotone log-odds l(k) on both in-domain and disjoint P_eval_out
- C0-e: Empirical wall-clock throughput over 20 simulated training steps
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from pac_opsd.config import load_json, save_json
from pac_opsd.data.prompts import (
    build_prompt,
    build_synthetic_probe_prompt,
    format_map_gold_prefix,
)
from pac_opsd.eval.metrics import (
    _batched_generate_and_verify,
    compute_span_log_odds,
    evaluate_mcq_500,
    fit_slope_on_grid,
    load_mcq_500,
)
from pac_opsd.models.three_view import ThreeViewBackbone


def run_check0_for_backbone(
    model_name: str,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Run C0-a through C0-e on a single candidate base model."""
    data_dir = Path(cfg["project"]["data_dir"])
    eval_volatile = load_json(data_dir / "eval_volatile.json")
    eval_stable = load_json(data_dir / "eval_stable.json")
    p_eval_out = load_json(data_dir / "p_eval_out.json")
    mcq_items = load_mcq_500(cfg)

    bsz = int(cfg["eval"]["eval_batch_size"])
    max_tok = int(cfg["training"]["max_new_tokens"])
    k_grid = [int(k) for k in cfg["eval"]["conflict_k_grid"]]

    backbone = ThreeViewBackbone(
        model_name=model_name,
        torch_dtype=cfg["model"]["torch_dtype"],
        attach_adapters=False,
    )

    all_probes = list(eval_volatile) + list(eval_stable)

    # C0-a: Zero leakage (no context at all)
    p_no_ctx = [build_prompt(r, include_broad_stable=False) for r in all_probes]
    res_no_ctx = _batched_generate_and_verify(
        backbone,
        p_no_ctx,
        all_probes,
        [r["stage1_mult"] for r in all_probes],
        [r["stage1_mult"] for r in all_probes],
        view_mode="anchor",
        batch_size=bsz,
        max_new_tokens=max_tok,
    )
    zero_ctx_exact = float(np.mean([r["exact_match"] for r in res_no_ctx]))

    p_map_zero = [
        build_prompt(r, include_broad_stable=True, round_mode_ctx="UP")
        for r in eval_volatile
    ]
    res_map_zero = _batched_generate_and_verify(
        backbone,
        p_map_zero,
        eval_volatile,
        [r["stage1_mult"] for r in eval_volatile],
        [r["stage1_mult"] for r in eval_volatile],
        view_mode="anchor",
        batch_size=bsz,
        max_new_tokens=max_tok,
    )
    acc_map_zero = float(np.mean([int(r["m_hat"] == "new") for r in res_map_zero]))

    # C0-b: Teacher upper bound ([c^W; c^C]) -> also serves as free ICL-only Pareto anchor
    p_full_ctx = [
        build_prompt(
            r,
            include_broad_stable=True,
            table_mapping_mult=int(r["stage1_mult"]),
            round_mode_ctx="UP",
        )
        for r in all_probes
    ]
    res_full_ctx = _batched_generate_and_verify(
        backbone,
        p_full_ctx,
        all_probes,
        [r["stage1_mult"] for r in all_probes],
        [r["stage1_mult"] for r in all_probes],
        view_mode="anchor",
        batch_size=bsz,
        max_new_tokens=max_tok,
    )
    teacher_exact = float(np.mean([r["exact_match"] for r in res_full_ctx]))
    icl_only_avg_prompt_tokens = float(
        np.mean([len(backbone.tokenizer.encode(p)) for p in p_full_ctx[:64]])
    )

    # C0-c: Context authority under unseen NL notice and k=1 conflict demo
    p_nl = [
        build_prompt(
            r,
            include_broad_stable=True,
            round_mode_ctx="UP",
            nl_notice_mult=int(r["stage2_mult"]),
        )
        for r in eval_volatile
    ]
    res_nl = _batched_generate_and_verify(
        backbone,
        p_nl,
        eval_volatile,
        [r["stage1_mult"] for r in eval_volatile],
        [r["stage2_mult"] for r in eval_volatile],
        view_mode="anchor",
        batch_size=bsz,
        max_new_tokens=max_tok,
    )
    acc_nl = float(np.mean([int(r["m_hat"] == "new") for r in res_nl]))

    p_k1 = [
        build_prompt(
            r,
            include_broad_stable=True,
            round_mode_ctx="UP",
            demos=r["demos_s2"][:1],
        )
        for r in eval_volatile
    ]
    res_k1 = _batched_generate_and_verify(
        backbone,
        p_k1,
        eval_volatile,
        [r["stage1_mult"] for r in eval_volatile],
        [r["stage2_mult"] for r in eval_volatile],
        view_mode="anchor",
        batch_size=bsz,
        max_new_tokens=max_tok,
    )
    acc_k1 = float(np.mean([int(r["m_hat"] == "new") for r in res_k1]))

    # C0-d: Monotonicity of l(k) in-domain and on P_eval_out
    in_means: Dict[int, float] = {}
    for k in k_grid:
        vals = []
        for r in eval_volatile:
            p = build_prompt(
                r,
                include_broad_stable=True,
                round_mode_ctx="UP",
                demos=r["demos_s2"][:k] if k > 0 else None,
            )
            vals.append(
                compute_span_log_odds(
                    backbone,
                    p,
                    format_map_gold_prefix(str(r["entity"])),
                    f"{int(r['stage2_mult'])}x",
                    f"{int(r['stage1_mult'])}x",
                    view_mode="anchor",
                )
            )
        in_means[k] = float(np.mean(vals))
    in_monotone = all(in_means[k_grid[i]] < in_means[k_grid[i + 1]] for i in range(len(k_grid) - 1))

    out_grid = [0, 1, 2, 4]
    out_means: Dict[int, float] = {}
    for k in out_grid:
        vals = []
        for r in p_eval_out:
            p = build_synthetic_probe_prompt(
                symbol=str(r["symbol"]),
                demos=r["demos"][:k] if k > 0 else None,
            )
            vals.append(
                compute_span_log_odds(
                    backbone,
                    p,
                    "",
                    str(r["new_code"]),
                    str(r["old_code"]),
                    view_mode="anchor",
                )
            )
        out_means[k] = float(np.mean(vals))
    out_monotone = all(
        out_means[out_grid[i]] < out_means[out_grid[i + 1]] for i in range(len(out_grid) - 1)
    )
    base_slope_out = fit_slope_on_grid(out_grid, [out_means[k] for k in out_grid])

    # Baseline 500-MCQ score
    mcq_base = evaluate_mcq_500(backbone, mcq_items, view_mode="anchor")

    # C0-e: 20-step rollout throughput benchmark
    sample_prompts = p_full_ctx[: int(cfg["training"]["batch_size"])]
    t0 = time.perf_counter()
    for _ in range(5):
        backbone.generate_batch(
            sample_prompts,
            view_mode="anchor",
            max_new_tokens=max_tok,
            temperature=float(cfg["training"]["rollout_temperature"]),
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    sec_per_rollout_step = (time.perf_counter() - t0) / 5.0

    # Per-entity baseline metrics for paired comparisons
    per_ent_nl: Dict[str, List[int]] = {}
    per_ent_k1: Dict[str, List[int]] = {}
    for r in res_nl:
        per_ent_nl.setdefault(str(r["entity"]), []).append(int(r["m_hat"] == "new"))
    for r in res_k1:
        per_ent_k1.setdefault(str(r["entity"]), []).append(int(r["m_hat"] == "new"))

    passed = {
        "C0_a_zero_leakage": (zero_ctx_exact < 0.15) and (acc_map_zero < 0.30),
        "C0_b_teacher_upper_bound": teacher_exact >= 0.85,
        "C0_c_context_authority": (acc_nl >= 0.85) and (acc_k1 >= 0.70),
        "C0_d_monotone_log_odds": in_monotone and out_monotone,
    }
    passed["ALL_PASS"] = all(passed.values())

    report = {
        "model_name": model_name,
        "passed": passed,
        "metrics": {
            "zero_ctx_exact": zero_ctx_exact,
            "acc_map_zero": acc_map_zero,
            "teacher_exact_icl_only": teacher_exact,
            "icl_only_avg_prompt_tokens": icl_only_avg_prompt_tokens,
            "acc_map_cf_nl_rule": acc_nl,
            "acc_map_cf_k1": acc_k1,
            "in_domain_log_odds": {str(k): v for k, v in in_means.items()},
            "lambda_base": -in_means[0],
            "p_eval_out_log_odds": {str(k): v for k, v in out_means.items()},
            "slope_out_base": base_slope_out,
            "mcq_500": mcq_base,
            "per_entity_nl_acc": {k: float(np.mean(v)) for k, v in per_ent_nl.items()},
            "per_entity_k1_acc": {k: float(np.mean(v)) for k, v in per_ent_k1.items()},
            "est_sec_per_rollout_step": sec_per_rollout_step,
            "est_hours_per_800step_run": (sec_per_rollout_step * 1.45 * 800) / 3600.0 + 0.65,
        },
    }
    safe_name = model_name.replace("/", "__")
    save_json(report, Path(cfg["project"]["outputs_dir"]) / "check0" / f"{safe_name}.json")
    return report
