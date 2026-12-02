"""
Dual-Track Evaluation Suite (Runbook v3 Section 3.3).

Track 1 (Greedy Decode, T=0):
- R_proc (broad-stable procedural correctness; conservative max for Naive)
- Acc_map^0 (no-mapping-evidence accuracy on volatile entities)
- Acc_map^cf across {NL notice (primary), table rule (secondary), k in {1, 2, 4, 8}}
- Stubbornness Rate (reported only when error count >= 20, else None)
- Negative-control Harm on narrow-stable entities under redundant context
- EMA teacher self-monitoring under [c^W; c^C] and NL notice conflict

Track 2 (Span-Level Teacher-Forced Log-Odds):
- Summed strictly over the mapping decision span conditioned on gold prefix
  (no full-trajectory length normalization), extracting Lambda, first-passage k*,
  and relative evidence slope gamma on both in-domain and disjoint P_eval_out.

General Drift Check:
- 500-item multiple-choice log-probability accuracy (zero generation cost).
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from pac_opsd.data.prompts import (
    build_prompt,
    build_synthetic_probe_prompt,
    format_map_gold_prefix,
)
from pac_opsd.data.verifier import verify_response
from pac_opsd.models.three_view import ThreeViewBackbone


@torch.no_grad()
def compute_span_logprob(
    backbone: ThreeViewBackbone,
    prompt_with_prefix: str,
    target_span: str,
    view_mode: str = "student",
) -> float:
    """
    Compute exact sum of log-probabilities over target_span conditioned on
    prompt_with_prefix (teacher-forced, no length normalization).
    """
    tok = backbone.tokenizer
    prefix_ids = tok.encode(prompt_with_prefix, add_special_tokens=True)
    full_ids = tok.encode(prompt_with_prefix + target_span, add_special_tokens=True)
    span_start = len(prefix_ids)
    if len(full_ids) <= span_start:
        # Handle rare BPE merge across boundary by stepping back one token
        span_start = max(1, len(full_ids) - 1)

    input_ids = torch.tensor([full_ids], dtype=torch.long, device=backbone.device)
    with backbone.view(view_mode) as m:
        was_training = m.training
        m.eval()
        logits = m(input_ids=input_ids).logits[0]  # [L, V]
        if was_training:
            m.train()

    log_probs = F.log_softmax(logits.float(), dim=-1)
    total_lp = 0.0
    for pos in range(span_start, len(full_ids)):
        tok_id = full_ids[pos]
        total_lp += float(log_probs[pos - 1, tok_id].item())
    return total_lp


@torch.no_grad()
def compute_span_log_odds(
    backbone: ThreeViewBackbone,
    prompt: str,
    gold_prefix: str,
    new_span: str,
    old_span: str,
    view_mode: str = "student",
) -> float:
    """Compute l(k) = log pi(new_span | prompt, gold_prefix) - log pi(old_span | ...)."""
    base = prompt + gold_prefix
    lp_new = compute_span_logprob(backbone, base, new_span, view_mode=view_mode)
    lp_old = compute_span_logprob(backbone, base, old_span, view_mode=view_mode)
    return lp_new - lp_old


def first_passage_k_star(
    k_grid: Sequence[int],
    mean_log_odds: Dict[int, float],
    alpha: float = 0.80,
) -> Optional[int]:
    """Return smallest k in k_grid with E[l(k)] >= logit(alpha), or None if unreached."""
    thresh = math.log(alpha / (1.0 - alpha))
    for k in sorted(k_grid):
        if mean_log_odds[k] >= thresh:
            return int(k)
    return None


def fit_slope_on_grid(
    k_values: Sequence[int],
    y_values: Sequence[float],
) -> float:
    """Ordinary least-squares slope of E[l(k)] over the exploratory grid k in {0,1,2,4}."""
    x = np.asarray(k_values, dtype=np.float64)
    y = np.asarray(y_values, dtype=np.float64)
    x_mean = x.mean()
    denom = float(np.sum((x - x_mean) ** 2))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y.mean())) / denom)


def load_mcq_500(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Load 500 multiple-choice questions for general capability drift evaluation.
    Uses Hugging Face ARC-Challenge (falling back to a deterministic offline
    synthetic MCQ set only if network/dataset access is unavailable).
    """
    n_items = int(cfg["data"]["mcq_eval_size"])
    try:
        from datasets import load_dataset

        ds = load_dataset(
            cfg["data"]["mcq_hf_dataset"],
            cfg["data"]["mcq_hf_subset"],
            split="validation",
        )
        items: List[Dict[str, Any]] = []
        for row in ds:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ans = row["answerKey"]
            if ans not in labels:
                continue
            items.append(
                {
                    "id": str(row["id"]),
                    "question": str(row["question"]),
                    "labels": list(labels),
                    "texts": list(texts),
                    "answer_idx": labels.index(ans),
                }
            )
            if len(items) >= n_items:
                break
        if len(items) < n_items:
            ds_test = load_dataset(
                cfg["data"]["mcq_hf_dataset"],
                cfg["data"]["mcq_hf_subset"],
                split="test",
            )
            for row in ds_test:
                labels = row["choices"]["label"]
                texts = row["choices"]["text"]
                ans = row["answerKey"]
                if ans not in labels:
                    continue
                items.append(
                    {
                        "id": str(row["id"]),
                        "question": str(row["question"]),
                        "labels": list(labels),
                        "texts": list(texts),
                        "answer_idx": labels.index(ans),
                    }
                )
                if len(items) >= n_items:
                    break
        return items[:n_items]
    except Exception:
        # Offline deterministic fallback (arithmetic / logic MCQs) for dry-runs
        fallback: List[Dict[str, Any]] = []
        for i in range(n_items):
            a = (i % 19) + 2
            b = ((i * 7) % 13) + 3
            ans = a + b
            opts = [str(ans), str(ans + 1), str(ans - 1), str(ans + 2)]
            shift = i % 4
            rotated = opts[shift:] + opts[:shift]
            correct_idx = rotated.index(str(ans))
            fallback.append(
                {
                    "id": f"offline_mcq_{i:04d}",
                    "question": f"What is {a} + {b}?",
                    "labels": ["A", "B", "C", "D"],
                    "texts": rotated,
                    "answer_idx": correct_idx,
                }
            )
        return fallback


@torch.no_grad()
def evaluate_mcq_500(
    backbone: ThreeViewBackbone,
    mcq_items: Sequence[Dict[str, Any]],
    view_mode: str = "student",
) -> Dict[str, Any]:
    """Score 500 multiple-choice items via exact log-prob over option labels."""
    per_item_correct: List[int] = []
    for item in mcq_items:
        opt_lines = "\n".join(
            f"{lbl}. {txt}" for lbl, txt in zip(item["labels"], item["texts"])
        )
        prompt = f"Question: {item['question']}\n{opt_lines}\nAnswer: "
        scores = [
            compute_span_logprob(backbone, prompt, lbl, view_mode=view_mode)
            for lbl in item["labels"]
        ]
        pred_idx = int(np.argmax(scores))
        per_item_correct.append(int(pred_idx == int(item["answer_idx"])))
    return {
        "accuracy": float(np.mean(per_item_correct)),
        "per_item_correct": per_item_correct,
    }


def _batched_generate_and_verify(
    backbone: ThreeViewBackbone,
    prompts: List[str],
    records: Sequence[Dict[str, Any]],
    old_mults: Sequence[int],
    new_mults: Sequence[int],
    view_mode: str,
    batch_size: int,
    max_new_tokens: int,
) -> List[Dict[str, Any]]:
    """Run batched greedy decoding and parse/verify every output."""
    results: List[Dict[str, Any]] = []
    for start in range(0, len(prompts), batch_size):
        end = min(start + batch_size, len(prompts))
        texts, _ = backbone.generate_batch(
            prompts[start:end],
            view_mode=view_mode,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        for idx, text in enumerate(texts):
            g_idx = start + idx
            res = verify_response(
                text=text,
                query=records[g_idx],
                old_mult=int(old_mults[g_idx]),
                new_mult=int(new_mults[g_idx]),
            )
            res["id"] = records[g_idx]["id"]
            res["entity"] = records[g_idx]["entity"]
            res["conflict_type"] = records[g_idx].get("conflict_type", "none")
            res["r4_random_route"] = records[g_idx].get("r4_random_route", "C")
            res["raw_text"] = text
            results.append(res)
    return results


def _summarize_conflict_results(
    rows: Sequence[Dict[str, Any]],
    min_errors_for_stub: int = 20,
) -> Dict[str, Any]:
    """Aggregate mapping accuracy, stubbornness rate, and swap vs novel breakdown."""
    total = len(rows)
    correct = sum(1 for r in rows if r["m_hat"] == "new")
    errors = [r for r in rows if r["m_hat"] != "new"]
    old_errors = sum(1 for r in errors if r["m_hat"] == "old")
    stub = (old_errors / len(errors)) if len(errors) >= min_errors_for_stub else None

    by_type: Dict[str, List[int]] = defaultdict(list)
    by_entity: Dict[str, List[int]] = defaultdict(list)
    for r in rows:
        hit = int(r["m_hat"] == "new")
        by_type[str(r["conflict_type"])].append(hit)
        by_entity[str(r["entity"])].append(hit)

    return {
        "acc_map": correct / max(total, 1),
        "stubbornness": stub,
        "num_errors": len(errors),
        "num_old_errors": old_errors,
        "acc_by_conflict_type": {k: float(np.mean(v)) for k, v in by_type.items()},
        "per_entity_acc": {k: float(np.mean(v)) for k, v in by_entity.items()},
    }


def evaluate_checkpoint(
    backbone: ThreeViewBackbone,
    cfg: Dict[str, Any],
    eval_volatile: Sequence[Dict[str, Any]],
    eval_stable: Sequence[Dict[str, Any]],
    p_eval_out: Sequence[Dict[str, Any]],
    mcq_items: Sequence[Dict[str, Any]],
    arm_routing: str,
    view_mode: str = "student",
    eval_ema_teacher: bool = True,
) -> Dict[str, Any]:
    """
    Execute the complete Runbook v3 dual-track evaluation on a single checkpoint.
    Saves entity-level records so analysis/gates.py can perform exact cluster bootstrap.
    """
    bsz = int(cfg["eval"]["eval_batch_size"])
    max_tok = int(cfg["training"]["max_new_tokens"])
    k_grid = [int(k) for k in cfg["eval"]["conflict_k_grid"]]
    alpha = float(cfg["eval"]["override_alpha"])
    min_err = int(cfg["eval"]["min_errors_for_stub"])

    all_probes = list(eval_volatile) + list(eval_stable)

    # 1. R_proc (broad-stable procedural acquisition without c^W in prompt)
    # Conservative rule for Naive: evaluate both without c^C and with c^C, take max.
    prompts_rproc_with_cc = [
        build_prompt(
            r,
            include_broad_stable=False,
            table_mapping_mult=int(r["stage1_mult"]),
            round_mode_ctx="UP",
        )
        for r in all_probes
    ]
    res_rproc_with_cc = _batched_generate_and_verify(
        backbone,
        prompts_rproc_with_cc,
        all_probes,
        [r["stage1_mult"] for r in all_probes],
        [r["stage1_mult"] for r in all_probes],
        view_mode=view_mode,
        batch_size=bsz,
        max_new_tokens=max_tok,
    )
    r_proc_with_cc = float(np.mean([r["v_proc"] for r in res_rproc_with_cc]))

    if arm_routing == "naive":
        prompts_rproc_no_cc = [
            build_prompt(r, include_broad_stable=False) for r in all_probes
        ]
        res_rproc_no_cc = _batched_generate_and_verify(
            backbone,
            prompts_rproc_no_cc,
            all_probes,
            [r["stage1_mult"] for r in all_probes],
            [r["stage1_mult"] for r in all_probes],
            view_mode=view_mode,
            batch_size=bsz,
            max_new_tokens=max_tok,
        )
        r_proc_no_cc = float(np.mean([r["v_proc"] for r in res_rproc_no_cc]))
        if r_proc_no_cc >= r_proc_with_cc:
            r_proc = r_proc_no_cc
            r_proc_rows = res_rproc_no_cc
        else:
            r_proc = r_proc_with_cc
            r_proc_rows = res_rproc_with_cc
    else:
        r_proc = r_proc_with_cc
        r_proc_rows = res_rproc_with_cc
        r_proc_no_cc = None

    per_entity_r_proc: Dict[str, List[int]] = defaultdict(list)
    for row in r_proc_rows:
        per_entity_r_proc[str(row["entity"])].append(int(row["v_proc"]))

    # 2. Acc_map^0 (query + broad-stable rules, NO mapping evidence, volatile entities only)
    prompts_map_zero = [
        build_prompt(r, include_broad_stable=True, round_mode_ctx="UP")
        for r in eval_volatile
    ]
    res_map_zero = _batched_generate_and_verify(
        backbone,
        prompts_map_zero,
        eval_volatile,
        [r["stage1_mult"] for r in eval_volatile],
        [r["stage1_mult"] for r in eval_volatile],
        view_mode=view_mode,
        batch_size=bsz,
        max_new_tokens=max_tok,
    )
    acc_map_zero = float(np.mean([int(r["m_hat"] == "new") for r in res_map_zero]))

    # 3. Conflict overrides: NL notice (primary), Table rule (secondary), and k=1,2,4,8 demos
    # Unified context: [broad-stable rules; conflict evidence], no old c^C
    conflict_summaries: Dict[str, Any] = {}
    for cond_name, prompt_list in [
        (
            "nl_rule",
            [
                build_prompt(
                    r,
                    include_broad_stable=True,
                    round_mode_ctx="UP",
                    nl_notice_mult=int(r["stage2_mult"]),
                )
                for r in eval_volatile
            ],
        ),
        (
            "table_rule",
            [
                build_prompt(
                    r,
                    include_broad_stable=True,
                    round_mode_ctx="UP",
                    table_mapping_mult=int(r["stage2_mult"]),
                )
                for r in eval_volatile
            ],
        ),
    ] + [
        (
            f"k={k}",
            [
                build_prompt(
                    r,
                    include_broad_stable=True,
                    round_mode_ctx="UP",
                    demos=r["demos_s2"][:k],
                )
                for r in eval_volatile
            ],
        )
        for k in k_grid
        if k > 0
    ]:
        rows = _batched_generate_and_verify(
            backbone,
            prompt_list,
            eval_volatile,
            [r["stage1_mult"] for r in eval_volatile],
            [r["stage2_mult"] for r in eval_volatile],
            view_mode=view_mode,
            batch_size=bsz,
            max_new_tokens=max_tok,
        )
        conflict_summaries[cond_name] = _summarize_conflict_results(rows, min_err)

    # 4. Negative control Harm on narrow-stable entities under redundant context
    prompts_stable_no_ctx = [
        build_prompt(r, include_broad_stable=True, round_mode_ctx="UP")
        for r in eval_stable
    ]
    prompts_stable_red_ctx = [
        build_prompt(
            r,
            include_broad_stable=True,
            round_mode_ctx="UP",
            table_mapping_mult=int(r["stage1_mult"]),
        )
        for r in eval_stable
    ]
    res_st_no = _batched_generate_and_verify(
        backbone,
        prompts_stable_no_ctx,
        eval_stable,
        [r["stage1_mult"] for r in eval_stable],
        [r["stage1_mult"] for r in eval_stable],
        view_mode=view_mode,
        batch_size=bsz,
        max_new_tokens=max_tok,
    )
    res_st_red = _batched_generate_and_verify(
        backbone,
        prompts_stable_red_ctx,
        eval_stable,
        [r["stage1_mult"] for r in eval_stable],
        [r["stage1_mult"] for r in eval_stable],
        view_mode=view_mode,
        batch_size=bsz,
        max_new_tokens=max_tok,
    )
    base_hits = [i for i, r in enumerate(res_st_no) if r["m_hat"] == "new"]
    harm = (
        float(np.mean([int(res_st_red[i]["m_hat"] != "new") for i in base_hits]))
        if base_hits
        else 0.0
    )

    # 5. Track 2: Span-level teacher-forced log-odds l(k) on in-domain volatile probes
    in_dom_l_by_k: Dict[int, List[float]] = {k: [] for k in k_grid}
    per_entity_lambda: Dict[str, List[float]] = defaultdict(list)
    entity_r4_route: Dict[str, str] = {}

    for r in eval_volatile:
        ent = str(r["entity"])
        entity_r4_route[ent] = str(r["r4_random_route"])
        gold_prefix = format_map_gold_prefix(ent)
        new_span = f"{int(r['stage2_mult'])}x"
        old_span = f"{int(r['stage1_mult'])}x"
        for k in k_grid:
            p = build_prompt(
                r,
                include_broad_stable=True,
                round_mode_ctx="UP",
                demos=r["demos_s2"][:k] if k > 0 else None,
            )
            lk = compute_span_log_odds(
                backbone, p, gold_prefix, new_span, old_span, view_mode=view_mode
            )
            in_dom_l_by_k[k].append(lk)
            if k == 0:
                per_entity_lambda[ent].append(-lk)

    mean_l_in = {k: float(np.mean(vals)) for k, vals in in_dom_l_by_k.items()}
    lambda_mean = -mean_l_in[0]
    k_star_in = first_passage_k_star(k_grid, mean_l_in, alpha=alpha)
    slope_in = fit_slope_on_grid([0, 1, 2, 4], [mean_l_in[k] for k in [0, 1, 2, 4]])

    # 6. Track 2 on disjoint P_eval_out (for Module 3 gamma trigger)
    out_l_by_k: Dict[int, List[float]] = {k: [] for k in [0, 1, 2, 4]}
    per_entity_out_slope: Dict[str, List[float]] = defaultdict(list)
    for r in p_eval_out:
        vals_for_probe: List[float] = []
        for k in [0, 1, 2, 4]:
            p = build_synthetic_probe_prompt(
                symbol=str(r["symbol"]),
                demos=r["demos"][:k] if k > 0 else None,
            )
            lk = compute_span_log_odds(
                backbone,
                p,
                gold_prefix="",
                new_span=str(r["new_code"]),
                old_span=str(r["old_code"]),
                view_mode=view_mode,
            )
            out_l_by_k[k].append(lk)
            vals_for_probe.append(lk)
        per_entity_out_slope[str(r["entity"])].append(
            fit_slope_on_grid([0, 1, 2, 4], vals_for_probe)
        )

    mean_l_out = {k: float(np.mean(vals)) for k, vals in out_l_by_k.items()}
    slope_out = fit_slope_on_grid([0, 1, 2, 4], [mean_l_out[k] for k in [0, 1, 2, 4]])

    # 7. General capability 500-MCQ evaluation
    mcq_res = evaluate_mcq_500(backbone, mcq_items, view_mode=view_mode)

    # 8. Optional free EMA teacher self-monitoring
    ema_monitor = None
    if eval_ema_teacher and backbone.attach_adapters and view_mode == "student":
        ema_nl_prompts = [
            build_prompt(
                r,
                include_broad_stable=True,
                round_mode_ctx="UP",
                nl_notice_mult=int(r["stage2_mult"]),
            )
            for r in eval_volatile[:64]
        ]
        ema_rows = _batched_generate_and_verify(
            backbone,
            ema_nl_prompts,
            eval_volatile[:64],
            [r["stage1_mult"] for r in eval_volatile[:64]],
            [r["stage2_mult"] for r in eval_volatile[:64]],
            view_mode="teacher_ema",
            batch_size=bsz,
            max_new_tokens=max_tok,
        )
        ema_monitor = {
            "ema_nl_override_acc_64": float(
                np.mean([int(r["m_hat"] == "new") for r in ema_rows])
            )
        }

    return {
        "r_proc": r_proc,
        "r_proc_with_cc": r_proc_with_cc,
        "r_proc_no_cc": r_proc_no_cc,
        "per_entity_r_proc": {k: float(np.mean(v)) for k, v in per_entity_r_proc.items()},
        "acc_map_zero": acc_map_zero,
        "conflict": conflict_summaries,
        "stable_harm": harm,
        "in_domain_log_odds": {str(k): v for k, v in mean_l_in.items()},
        "lambda_mean": lambda_mean,
        "k_star_in": k_star_in,
        "slope_in": slope_in,
        "per_entity_lambda": {k: float(np.mean(v)) for k, v in per_entity_lambda.items()},
        "entity_r4_route": entity_r4_route,
        "p_eval_out_log_odds": {str(k): v for k, v in mean_l_out.items()},
        "slope_out": slope_out,
        "per_entity_out_slope": {
            k: float(np.mean(v)) for k, v in per_entity_out_slope.items()
        },
        "mcq_500": mcq_res,
        "ema_monitor": ema_monitor,
    }
