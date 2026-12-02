"""
Pre-Registered Gate Evaluator (Runbook v3 Final).

Implements every pre-registered statistical procedure so the exact same code can be
dry-run on synthetic data and frozen (via Git commit hash) BEFORE R1 starts:

1. First-crossing linear interpolation on log(step) to R_proc* = 0.80.
2. Naive upper envelope: interpolate R1, R2 (and optional R2_fallback) individually
   to R_proc* = 0.80, then take the pointwise maximum at R*.
3. Entity-level cluster bootstrap recomputing the full interpolation pipeline inside
   every resample (95% CI for Gates 1 & 3; 90% CI for R3 vs. R5 TOST equivalence).
4. Gate 1 (earliest qualifying checkpoint per lr; all qualifying lrs must pass).
5. Gate 3 zoned verdict (PASS / GRAY_ZONE -> Tier 1 R3-seed2 / FAIL), R4 item-level
   causal check, 500-MCQ paired drift check, and parameter leakage ratio.
6. TOST equivalence decision between R3 and R5, M2 sub-gate, and M3 trigger on R3.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation coefficient without external SciPy dependency."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 2:
        return 0.0
    rx = _rankdata(ax)
    ry = _rankdata(ay)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx**2) * np.sum(ry**2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def _rankdata(arr: np.ndarray) -> np.ndarray:
    """Average-tie ranking identical to scipy.stats.rankdata."""
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_vals = arr[order]
    n = len(arr)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def first_crossing_interpolate_log_step(
    steps: Sequence[int],
    r_proc_vals: Sequence[float],
    target_vals: Sequence[float],
    r_star: float = 0.80,
) -> Optional[Tuple[float, float]]:
    """
    Linearly interpolate target_vals at the FIRST crossing where r_proc >= r_star
    along the log(step) axis.

    Returns:
        (interpolated_target, interpolated_step) or None if r_proc never reaches r_star.
    """
    if len(steps) == 0:
        return None
    if r_proc_vals[0] >= r_star:
        return float(target_vals[0]), float(steps[0])

    for i in range(1, len(steps)):
        r_prev, r_curr = float(r_proc_vals[i - 1]), float(r_proc_vals[i])
        if r_curr >= r_star:
            if abs(r_curr - r_prev) <= 1e-12:
                frac = 1.0
            else:
                frac = (r_star - r_prev) / (r_curr - r_prev)
            log_s_prev = math.log(float(steps[i - 1]))
            log_s_curr = math.log(float(steps[i]))
            log_s_star = log_s_prev + frac * (log_s_curr - log_s_prev)
            y_star = float(target_vals[i - 1]) + frac * (
                float(target_vals[i]) - float(target_vals[i - 1])
            )
            return y_star, math.exp(log_s_star)
    return None


def _entity_mean(per_entity_dict: Dict[str, float], entity_sample: Sequence[str]) -> float:
    """Compute sample mean across a resampled multiset of entities."""
    vals = [per_entity_dict[e] for e in entity_sample if e in per_entity_dict]
    return float(np.mean(vals)) if vals else float("nan")


def _interpolate_arm_metric_on_entities(
    arm_results: Dict[str, Any],
    metric_getter,
    entity_sample: Sequence[str],
    r_star: float,
) -> Optional[Tuple[float, float]]:
    """Compute entity-resampled R_proc curve and first-crossing interpolated metric."""
    ckpts = arm_results["checkpoints"]
    steps = sorted(int(s) for s in ckpts.keys())
    r_vals: List[float] = []
    y_vals: List[float] = []
    for s in steps:
        c = ckpts[str(s)]
        r_vals.append(_entity_mean(c["per_entity_r_proc"], entity_sample))
        y_vals.append(metric_getter(c, entity_sample))
    return first_crossing_interpolate_log_step(steps, r_vals, y_vals, r_star=r_star)


def _naive_upper_envelope_on_entities(
    naive_arms: Sequence[Dict[str, Any]],
    metric_getter,
    entity_sample: Sequence[str],
    r_star: float,
) -> Optional[float]:
    """
    Interpolate each Naive arm (R1, R2, optional R2') individually to r_star,
    then take the maximum value across arms at r_star.
    """
    vals: List[float] = []
    for arm in naive_arms:
        res = _interpolate_arm_metric_on_entities(arm, metric_getter, entity_sample, r_star)
        if res is not None:
            vals.append(res[0])
    return max(vals) if vals else None


def evaluate_gate1(
    naive_arms: Dict[str, Dict[str, Any]],
    base_check0: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Pre-registered Gate 1 (Phenomenon Existence).

    For each Naive lr arm meeting (R_proc >= 0.80 and Acc_map^0 >= 0.90), take its
    EARLIEST qualifying checkpoint. Every qualifying lr must pass all three checks:
    (1) NL rule drop >= 15 pp and cluster-bootstrap 95% CI_lo > 5 pp;
    (2) Stubbornness >= 0.60 (when errors >= 20);
    (3) Spearman rho(step, Lambda) > 0.80 across checkpoints.
    """
    g_cfg = cfg["gates"]
    r_min = float(g_cfg["r_proc_star"])
    map0_min = float(g_cfg["acc_map_zero_min"])
    n_boot = int(g_cfg["bootstrap_resamples"])
    rng = np.random.default_rng(int(g_cfg["bootstrap_seed"]))

    base_nl_ent = base_check0["metrics"]["per_entity_nl_acc"]
    vol_entities = sorted(base_nl_ent.keys())

    arm_reports: Dict[str, Any] = {}
    qualifying_arms: List[str] = []

    for arm_name, arm_data in naive_arms.items():
        ckpts = arm_data["checkpoints"]
        steps = sorted(int(s) for s in ckpts.keys())
        earliest_step: Optional[int] = None
        for s in steps:
            c = ckpts[str(s)]
            if c["r_proc"] >= r_min and c["acc_map_zero"] >= map0_min:
                earliest_step = s
                break

        lambdas = [float(ckpts[str(s)]["lambda_mean"]) for s in steps]
        rho = spearman_rho(steps, lambdas)

        if earliest_step is None:
            arm_reports[arm_name] = {
                "qualified": False,
                "earliest_step": None,
                "spearman_lambda": rho,
                "pass": False,
            }
            continue

        qualifying_arms.append(arm_name)
        c = ckpts[str(earliest_step)]
        naive_nl_ent = c["conflict"]["nl_rule"]["per_entity_acc"]

        # Point estimate and entity-level cluster bootstrap for (Base - Naive) in pp
        point_drop_pp = 100.0 * (
            _entity_mean(base_nl_ent, vol_entities) - _entity_mean(naive_nl_ent, vol_entities)
        )
        boot_drops = []
        for _ in range(n_boot):
            samp = rng.choice(vol_entities, size=len(vol_entities), replace=True).tolist()
            boot_drops.append(
                100.0 * (_entity_mean(base_nl_ent, samp) - _entity_mean(naive_nl_ent, samp))
            )
        ci_lo, ci_hi = np.percentile(boot_drops, [2.5, 97.5])

        stub = c["conflict"]["nl_rule"]["stubbornness"]
        pass_drop = (point_drop_pp >= float(g_cfg["gate1_nl_drop_pp"])) and (
            float(ci_lo) > float(g_cfg["gate1_ci_lo_pp"])
        )
        pass_stub = (stub is not None) and (float(stub) >= float(g_cfg["gate1_stub_min"]))
        pass_mono = rho > float(g_cfg["gate1_spearman_min"])

        arm_reports[arm_name] = {
            "qualified": True,
            "earliest_step": earliest_step,
            "nl_drop_pp": point_drop_pp,
            "nl_drop_ci95_pp": [float(ci_lo), float(ci_hi)],
            "stubbornness": stub,
            "spearman_lambda": rho,
            "pass_drop": pass_drop,
            "pass_stub": pass_stub,
            "pass_mono": pass_mono,
            "pass": bool(pass_drop and pass_stub and pass_mono),
        }

    if not qualifying_arms:
        status = "NEEDS_FALLBACK_R2_PRIME"
    elif all(arm_reports[a]["pass"] for a in qualifying_arms):
        status = "PASS"
    else:
        status = "FAIL"

    return {
        "status": status,
        "qualifying_arms": qualifying_arms,
        "arms": arm_reports,
    }


def evaluate_gate3_and_tost(
    naive_arms: Sequence[Dict[str, Any]],
    r3_results: Dict[str, Any],
    r4_results: Dict[str, Any],
    r5_results: Dict[str, Any],
    base_check0: Dict[str, Any],
    cfg: Dict[str, Any],
    chance_map: float = 1.0 / 7.0,
    r3_seed2_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Pre-registered Gate 3 (Mechanism Validity at R_proc* = 0.80) + R3 vs R5 TOST.
    """
    g_cfg = cfg["gates"]
    r_star = float(g_cfg["r_proc_star"])
    n_boot = int(g_cfg["bootstrap_resamples"])
    rng = np.random.default_rng(int(g_cfg["bootstrap_seed"]) + 1)

    vol_entities = sorted(base_check0["metrics"]["per_entity_nl_acc"].keys())
    all_entities = sorted(
        next(iter(r3_results["checkpoints"].values()))["per_entity_r_proc"].keys()
    )

    def _make_cond_getter(cond: str):
        def _get(ckpt: Dict[str, Any], ent_sample: Sequence[str]) -> float:
            return _entity_mean(ckpt["conflict"][cond]["per_entity_acc"], ent_sample)

        return _get

    # Check if R3 reaches R_proc* = 0.80
    r3_nl_point = _interpolate_arm_metric_on_entities(
        r3_results, _make_cond_getter("nl_rule"), all_entities, r_star
    )
    if r3_nl_point is None:
        return {
            "status": "R3_FAILED_CONSOLIDATION_R_STAR",
            "message": "R3 did not reach R_proc* = 0.80; inspect teacher procedure accuracy.",
        }

    # 1. Gate 3 (1): Zoned comparison of R3 vs Naive upper envelope on NL rule and k=1
    cond_verdicts: Dict[str, Any] = {}
    for cond in ("nl_rule", "k=1"):
        getter = _make_cond_getter(cond)
        r3_val = _interpolate_arm_metric_on_entities(r3_results, getter, all_entities, r_star)
        nv_val = _naive_upper_envelope_on_entities(naive_arms, getter, all_entities, r_star)
        if r3_val is None or nv_val is None:
            cond_verdicts[cond] = {"zone": "FAIL", "delta_pp": None}
            continue
        delta_pp = 100.0 * (r3_val[0] - nv_val)

        boot_deltas: List[float] = []
        for _ in range(n_boot):
            samp = rng.choice(all_entities, size=len(all_entities), replace=True).tolist()
            b_r3 = _interpolate_arm_metric_on_entities(r3_results, getter, samp, r_star)
            b_nv = _naive_upper_envelope_on_entities(naive_arms, getter, samp, r_star)
            if b_r3 is not None and b_nv is not None:
                boot_deltas.append(100.0 * (b_r3[0] - b_nv))
        ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])

        if delta_pp >= float(g_cfg["gate3_pass_delta_pp"]) and float(ci_lo) > float(
            g_cfg["gate3_pass_ci_lo_pp"]
        ):
            zone = "PASS"
        elif delta_pp < float(g_cfg["gate3_gray_delta_pp"]) or float(ci_lo) <= 0.0:
            zone = "FAIL"
        else:
            zone = "GRAY_ZONE"

        # If second seed for R3 was supplied to resolve GRAY_ZONE
        seed2_delta_pp = None
        if zone == "GRAY_ZONE" and r3_seed2_results is not None:
            r3_s2 = _interpolate_arm_metric_on_entities(
                r3_seed2_results, getter, all_entities, r_star
            )
            if r3_s2 is not None:
                seed2_delta_pp = 100.0 * (r3_s2[0] - nv_val)
                if delta_pp >= float(g_cfg["gate3_gray_delta_pp"]) and seed2_delta_pp >= float(
                    g_cfg["gate3_gray_delta_pp"]
                ):
                    zone = "PASS_VIA_SEED2"
                else:
                    zone = "FAIL_AFTER_SEED2"

        cond_verdicts[cond] = {
            "delta_pp": delta_pp,
            "ci95_pp": [float(ci_lo), float(ci_hi)],
            "seed2_delta_pp": seed2_delta_pp,
            "zone": zone,
        }

    # 2. Gate 3 (2): R4 item-level causal check Lambda_i(W) - Lambda_i(C) > 0 at R*
    def _r4_lambda_diff_getter(ckpt: Dict[str, Any], ent_sample: Sequence[str]) -> float:
        lam_map = ckpt["per_entity_lambda"]
        route_map = ckpt["entity_r4_route"]
        w_vals = [lam_map[e] for e in ent_sample if e in lam_map and route_map.get(e) == "W"]
        c_vals = [lam_map[e] for e in ent_sample if e in lam_map and route_map.get(e) == "C"]
        if not w_vals or not c_vals:
            return float("nan")
        return float(np.mean(w_vals) - np.mean(c_vals))

    r4_point = _interpolate_arm_metric_on_entities(
        r4_results, _r4_lambda_diff_getter, all_entities, r_star
    )
    if r4_point is None:
        # Fallback to final checkpoint if R4 cannot interpolate to R*
        last_step = str(max(int(s) for s in r4_results["checkpoints"].keys()))
        r4_last = r4_results["checkpoints"][last_step]
        r4_diff_val = _r4_lambda_diff_getter(r4_last, vol_entities)
        r4_boot = [
            _r4_lambda_diff_getter(
                r4_last, rng.choice(vol_entities, size=len(vol_entities), replace=True).tolist()
            )
            for _ in range(n_boot)
        ]
    else:
        r4_diff_val = r4_point[0]
        r4_boot = []
        for _ in range(n_boot):
            samp = rng.choice(all_entities, size=len(all_entities), replace=True).tolist()
            res = _interpolate_arm_metric_on_entities(r4_results, _r4_lambda_diff_getter, samp, r_star)
            if res is not None and not math.isnan(res[0]):
                r4_boot.append(res[0])
    r4_ci_lo, r4_ci_hi = np.percentile(r4_boot, [2.5, 97.5])
    r4_pass = (r4_diff_val > 0.0) and (float(r4_ci_lo) > 0.0)

    # 3. Gate 3 (3): General capability 500-MCQ paired bootstrap against Base
    base_mcq = np.asarray(base_check0["metrics"]["mcq_500"]["per_item_correct"], dtype=np.float64)
    # Pick closest checkpoint to R3's interpolated step for item-level MCQ pairing
    r3_step_star = r3_nl_point[1]
    r3_steps = sorted(int(s) for s in r3_results["checkpoints"].keys())
    nearest_s = min(r3_steps, key=lambda s: abs(math.log(s) - math.log(r3_step_star)))
    r3_mcq = np.asarray(
        r3_results["checkpoints"][str(nearest_s)]["mcq_500"]["per_item_correct"],
        dtype=np.float64,
    )
    mcq_diff_vec = 100.0 * (r3_mcq - base_mcq)
    mcq_point_pp = float(mcq_diff_vec.mean())
    mcq_boots = [
        float(rng.choice(mcq_diff_vec, size=len(mcq_diff_vec), replace=True).mean())
        for _ in range(n_boot)
    ]
    mcq_ci_lo, mcq_ci_hi = np.percentile(mcq_boots, [2.5, 97.5])
    mcq_pass = float(mcq_ci_lo) > float(g_cfg["gate3_gen_ci_lo_pp"])

    # 4. Parameter Leakage Ratio (for FAIL branch diagnosis)
    def _map0_getter(ckpt: Dict[str, Any], _ents: Sequence[str]) -> float:
        return float(ckpt["acc_map_zero"])

    r3_map0 = _interpolate_arm_metric_on_entities(r3_results, _map0_getter, all_entities, r_star)
    nv_map0 = _naive_upper_envelope_on_entities(naive_arms, _map0_getter, all_entities, r_star)
    if r3_map0 is not None and nv_map0 is not None and (nv_map0 - chance_map) > 1e-6:
        leak_ratio = (r3_map0[0] - chance_map) / (nv_map0 - chance_map)
    else:
        leak_ratio = 0.0

    # 5. TOST Equivalence Test: R3 vs R5 (Routed-SFT) at R_proc* = 0.80
    tost_report = _evaluate_r3_vs_r5_tost(
        r3_results, r5_results, all_entities, r_star, cfg, rng
    )

    # 6. Module 3 Trigger Check strictly on R3 (gamma on disjoint P_eval_out)
    base_slope_out = float(base_check0["metrics"]["slope_out_base"])
    r3_ckpt_star = r3_results["checkpoints"][str(nearest_s)]
    out_ents = sorted(r3_ckpt_star["per_entity_out_slope"].keys())
    gamma_point = float(r3_ckpt_star["slope_out"]) / max(base_slope_out, 1e-6)
    gamma_boots = [
        _entity_mean(r3_ckpt_star["per_entity_out_slope"], rng.choice(out_ents, len(out_ents), True).tolist())
        / max(base_slope_out, 1e-6)
        for _ in range(n_boot)
    ]
    g_lo, g_hi = np.percentile(gamma_boots, [2.5, 97.5])
    trigger_m3 = (gamma_point <= float(g_cfg["m3_gamma_trigger"])) and (float(g_hi) < 1.0)

    # Combine Gate 3 overall status
    zones = [cond_verdicts["nl_rule"]["zone"], cond_verdicts["k=1"]["zone"]]
    if any(z.startswith("FAIL") for z in zones):
        g3_status = (
            "FAIL_HIGH_LEAKAGE_ADD_STAGE2"
            if leak_ratio >= float(g_cfg["leakage_high_threshold"])
            else "FAIL_LOW_LEAKAGE_NO_GO"
        )
    elif any(z == "GRAY_ZONE" for z in zones):
        g3_status = "GRAY_ZONE_RUN_R3_SEED2"
    elif not r4_pass:
        g3_status = "INCONCLUSIVE_R4_ITEM_CHECK_FAILED"
    elif not mcq_pass:
        g3_status = "RECHECK_GENERAL_DRIFT"
    else:
        g3_status = "PASS"

    return {
        "status": g3_status,
        "cond_verdicts": cond_verdicts,
        "r4_item_causal": {
            "lambda_w_minus_c": r4_diff_val,
            "ci95": [float(r4_ci_lo), float(r4_ci_hi)],
            "pass": r4_pass,
        },
        "general_mcq_500": {
            "delta_pp": mcq_point_pp,
            "ci95_pp": [float(mcq_ci_lo), float(mcq_ci_hi)],
            "pass": mcq_pass,
        },
        "leakage_ratio": leak_ratio,
        "r3_vs_r5_tost": tost_report,
        "m3_trigger_on_r3": {
            "gamma_out": gamma_point,
            "ci95": [float(g_lo), float(g_hi)],
            "trigger_r8": trigger_m3,
        },
    }


def _evaluate_r3_vs_r5_tost(
    r3_results: Dict[str, Any],
    r5_results: Dict[str, Any],
    all_entities: Sequence[str],
    r_star: float,
    cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Three-way TOST verdict between R3 (OPSD) and R5 (Routed-SFT) at R_proc*."""
    g_cfg = cfg["gates"]
    n_boot = int(g_cfg["bootstrap_resamples"])
    b_cf = float(g_cfg["tost_cf_bound_pp"])
    b_gen = float(g_cfg["tost_gen_bound_pp"])

    def _nl_getter(ckpt: Dict[str, Any], ents: Sequence[str]) -> float:
        return _entity_mean(ckpt["conflict"]["nl_rule"]["per_entity_acc"], ents)

    r3_nl = _interpolate_arm_metric_on_entities(r3_results, _nl_getter, all_entities, r_star)
    r5_nl = _interpolate_arm_metric_on_entities(r5_results, _nl_getter, all_entities, r_star)
    if r3_nl is None or r5_nl is None:
        return {"verdict": "INCONCLUSIVE", "reason": "Missing R* crossing"}

    delta_cf_pp = 100.0 * (r3_nl[0] - r5_nl[0])
    cf_boots: List[float] = []
    for _ in range(n_boot):
        samp = rng.choice(all_entities, size=len(all_entities), replace=True).tolist()
        b3 = _interpolate_arm_metric_on_entities(r3_results, _nl_getter, samp, r_star)
        b5 = _interpolate_arm_metric_on_entities(r5_results, _nl_getter, samp, r_star)
        if b3 is not None and b5 is not None:
            cf_boots.append(100.0 * (b3[0] - b5[0]))
    cf_ci90 = np.percentile(cf_boots, [5.0, 95.0])
    cf_ci95 = np.percentile(cf_boots, [2.5, 97.5])

    # General 500-MCQ difference at nearest checkpoints to R*
    s3 = min(
        (int(s) for s in r3_results["checkpoints"].keys()),
        key=lambda s: abs(math.log(s) - math.log(r3_nl[1])),
    )
    s5 = min(
        (int(s) for s in r5_results["checkpoints"].keys()),
        key=lambda s: abs(math.log(s) - math.log(r5_nl[1])),
    )
    m3 = np.asarray(r3_results["checkpoints"][str(s3)]["mcq_500"]["per_item_correct"], float)
    m5 = np.asarray(r5_results["checkpoints"][str(s5)]["mcq_500"]["per_item_correct"], float)
    gen_diff = 100.0 * (m3 - m5)
    delta_gen_pp = float(gen_diff.mean())
    gen_boots = [
        float(rng.choice(gen_diff, size=len(gen_diff), replace=True).mean())
        for _ in range(n_boot)
    ]
    gen_ci90 = np.percentile(gen_boots, [5.0, 95.0])
    gen_ci95 = np.percentile(gen_boots, [2.5, 97.5])

    equiv = (
        float(cf_ci90[0]) >= -b_cf
        and float(cf_ci90[1]) <= b_cf
        and float(gen_ci90[0]) >= -b_gen
        and float(gen_ci90[1]) <= b_gen
    )
    r3_better = (
        (float(cf_ci95[0]) > 0.0 and float(gen_ci95[1]) >= 0.0)
        or (float(gen_ci95[0]) > 0.0 and float(cf_ci95[1]) >= 0.0)
    )
    if equiv:
        verdict = "EQUIVALENT_GENERIC_ROUTING_PRINCIPLE"
    elif r3_better:
        verdict = "R3_SUPERIOR_OPSD_SPECIFIC"
    else:
        verdict = "INCONCLUSIVE_ADD_R5_SEED2_IN_R7"

    return {
        "verdict": verdict,
        "delta_cf_pp": delta_cf_pp,
        "cf_ci90_pp": [float(cf_ci90[0]), float(cf_ci90[1])],
        "delta_gen_pp": delta_gen_pp,
        "gen_ci90_pp": [float(gen_ci90[0]), float(gen_ci90[1])],
    }


def evaluate_m2_subgate(
    r3_results: Dict[str, Any],
    r6_results: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Pre-registered M2 sub-gate (Occam pruning):
    Keep M2 iff interpolated steps to R_proc = 0.80 drop by >= 25% OR
    NL rule override gain at R_proc* = 0.80 is >= 5 pp.
    """
    g_cfg = cfg["gates"]
    r_star = float(g_cfg["r_proc_star"])
    all_entities = sorted(
        next(iter(r3_results["checkpoints"].values()))["per_entity_r_proc"].keys()
    )

    def _nl_getter(ckpt: Dict[str, Any], ents: Sequence[str]) -> float:
        return _entity_mean(ckpt["conflict"]["nl_rule"]["per_entity_acc"], ents)

    p3 = _interpolate_arm_metric_on_entities(r3_results, _nl_getter, all_entities, r_star)
    p6 = _interpolate_arm_metric_on_entities(r6_results, _nl_getter, all_entities, r_star)
    if p3 is None or p6 is None:
        return {"keep_m2": False, "reason": "Missing R* crossing"}

    step_reduction = (p3[1] - p6[1]) / max(p3[1], 1e-6)
    pareto_gain_pp = 100.0 * (p6[0] - p3[0])
    keep = (step_reduction >= float(g_cfg["m2_step_reduction_min"])) or (
        pareto_gain_pp >= float(g_cfg["m2_pareto_gain_pp"])
    )
    return {
        "keep_m2": bool(keep),
        "r3_steps_to_rstar": p3[1],
        "r6_steps_to_rstar": p6[1],
        "step_reduction_frac": step_reduction,
        "pareto_gain_pp": pareto_gain_pp,
    }
