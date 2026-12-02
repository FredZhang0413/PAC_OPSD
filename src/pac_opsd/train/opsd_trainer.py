"""
Sequential Single-GPU On-Policy Self-Distillation Trainer (Runbook v3).

Supports all OPSD arms:
- R1, R2, R2_fallback: Naive-OPSD (c^S = empty, c^T = [c^W; c^C])
- R3: Oracle-Route M1-only (c^S = c^C_oracle, c^T = c^W_oracle, uniform weights)
- R4: Stratified Random-Route (narrow entities randomized at matched W fraction)
- R6: Oracle-Route + Module 2 (routed-gain token weights w_j)
- R8: Oracle-Route + Module 3 (one-sided counterfactual equivariance hinge)
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from pac_opsd.config import load_json, save_json, set_global_seed
from pac_opsd.data.prompts import build_prompt, build_synthetic_probe_prompt
from pac_opsd.eval.metrics import evaluate_checkpoint, load_mcq_500
from pac_opsd.models.losses import (
    compute_one_sided_cf_hinge,
    compute_routed_gain_weights,
    compute_token_reverse_kl,
)
from pac_opsd.models.three_view import ThreeViewBackbone


def _build_arm_prompts(record: Dict[str, Any], routing: str) -> Tuple[str, str]:
    """
    Construct (student_prompt, teacher_prompt) according to the arm routing policy.

    Note: In Runbook v3, broad-stable rules belong to c^W and broad-volatile ROUND
    stays in c^C for oracle/stratified_random arms, while narrow entities follow
    either oracle_route or r4_random_route.
    """
    mult = int(record["stage1_mult"])
    rmode = str(record["round_mode"])

    if routing == "naive":
        stu_p = build_prompt(record, include_broad_stable=False)
        tea_p = build_prompt(
            record,
            include_broad_stable=True,
            table_mapping_mult=mult,
            round_mode_ctx=rmode,
        )
        return stu_p, tea_p

    if routing == "oracle":
        route = str(record["oracle_route"])
    elif routing == "stratified_random":
        route = str(record["r4_random_route"])
    else:
        raise ValueError(f"Unknown routing mode: {routing}")

    # Broad rules remain at oracle allocation: broad-stable -> W, ROUND -> C.
    if route == "C":
        stu_p = build_prompt(
            record,
            include_broad_stable=False,
            table_mapping_mult=mult,
            round_mode_ctx=rmode,
        )
        tea_p = build_prompt(
            record,
            include_broad_stable=True,
            table_mapping_mult=mult,
            round_mode_ctx=rmode,
        )
    else:
        # Entity routed to W: hidden from student, visible only to teacher.
        stu_p = build_prompt(
            record,
            include_broad_stable=False,
            round_mode_ctx=rmode,
        )
        tea_p = build_prompt(
            record,
            include_broad_stable=True,
            table_mapping_mult=mult,
            round_mode_ctx=rmode,
        )
    return stu_p, tea_p


def _forward_completion_logits(
    backbone: ThreeViewBackbone,
    prompts: List[str],
    comp_token_lists: List[List[int]],
    view_mode: str,
) -> Tuple[torch.Tensor, List[int]]:
    """
    Concatenate each prompt with its on-policy completion tokens, run a forward pass
    under view_mode, and extract aligned [N_total_comp_tokens, V] logits predicting
    every completion token.
    """
    tok = backbone.tokenizer
    device = backbone.device
    all_logits: List[torch.Tensor] = []
    lengths: List[int] = []

    with backbone.view(view_mode) as model:
        for prompt, comp_ids in zip(prompts, comp_token_lists):
            if not comp_ids:
                lengths.append(0)
                continue
            p_ids = tok.encode(prompt, add_special_tokens=True)
            full_ids = p_ids + comp_ids
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0]  # [L, V]
            # Logit at position (len(p_ids) - 1 + j) predicts comp_ids[j].
            start = len(p_ids) - 1
            end = start + len(comp_ids)
            all_logits.append(logits[start:end])
            lengths.append(len(comp_ids))

    if not all_logits:
        raise RuntimeError("Empty completion batch encountered during OPSD rollout.")
    return torch.cat(all_logits, dim=0), lengths


@torch.no_grad()
def _compute_nll_on_targets(
    backbone: ThreeViewBackbone,
    prompts: List[str],
    targets: List[str],
    view_mode: str,
    requires_grad: bool = False,
) -> torch.Tensor:
    """Compute length-normalized NLL on target strings for Module 3 probes."""
    tok = backbone.tokenizer
    device = backbone.device
    nlls: List[torch.Tensor] = []

    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    with ctx, backbone.view(view_mode) as model:
        for prompt, target in zip(prompts, targets):
            p_ids = tok.encode(prompt, add_special_tokens=True)
            full_ids = tok.encode(prompt + target, add_special_tokens=True)
            span_start = len(p_ids) if len(full_ids) > len(p_ids) else max(1, len(full_ids) - 1)
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0]
            logp = F.log_softmax(logits[span_start - 1 : len(full_ids) - 1].float(), dim=-1)
            tgt = torch.tensor(full_ids[span_start:], dtype=torch.long, device=device)
            nll = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean()
            nlls.append(nll)
    return torch.stack(nlls, dim=0)


@torch.no_grad()
def _log_monitor_64_diagnostics(
    backbone: ThreeViewBackbone,
    monitor_64: List[Dict[str, Any]],
    routing: str,
    kl_mode: str,
    chunk_tokens: int,
    topk: int,
) -> Dict[str, float]:
    """
    Free diagnostic logger (replaces former Gate 2): computes mean per-token
    D_RKL(pi_phi || q_T) across each of the 4 cells in the 2x2 grid on 64 fixed prompts.
    """
    cell_rkl: Dict[str, List[float]] = {
        "narrow_stable": [],
        "narrow_volatile": [],
        "broad_stable": [],
        "broad_volatile": [],
    }
    tok = backbone.tokenizer
    for rec in monitor_64:
        stu_p, tea_p = _build_arm_prompts(rec, routing)
        comp_ids = tok.encode(str(rec["gold_response"]), add_special_tokens=False)
        stu_logits, _ = _forward_completion_logits(backbone, [stu_p], [comp_ids], "student")
        tea_logits, _ = _forward_completion_logits(backbone, [tea_p], [comp_ids], "teacher_ema")
        rkl = compute_token_reverse_kl(stu_logits, tea_logits, kl_mode, chunk_tokens, topk)
        cell_rkl[str(rec["monitor_cell"])].append(float(rkl.mean().item()))
    return {k: float(np.mean(v)) for k, v in cell_rkl.items()}


def run_opsd_arm(
    arm_id: str,
    cfg: Dict[str, Any],
    seed: int = 42,
) -> Path:
    """Train and evaluate an OPSD arm across all 6 pre-registered checkpoints."""
    set_global_seed(seed)
    arm_cfg = cfg["arms"][arm_id]
    routing = str(arm_cfg["routing"])
    lr = float(arm_cfg["lr"])
    use_m2 = bool(arm_cfg.get("use_m2", False))
    use_m3 = bool(arm_cfg.get("use_m3", False))
    lora_r = int(arm_cfg.get("lora_r", cfg["model"]["lora_r"]))

    data_dir = Path(cfg["project"]["data_dir"])
    train_data = load_json(data_dir / "stage1_train.json")
    eval_volatile = load_json(data_dir / "eval_volatile.json")
    eval_stable = load_json(data_dir / "eval_stable.json")
    monitor_64 = load_json(data_dir / "monitor_64.json")
    p_reg = load_json(data_dir / "p_reg.json")
    p_eval_out = load_json(data_dir / "p_eval_out.json")
    mcq_items = load_mcq_500(cfg)

    t_cfg = cfg["training"]
    total_steps = int(t_cfg["total_steps"])
    batch_size = int(t_cfg["batch_size"])
    warmup_steps = int(t_cfg["warmup_steps"])
    ckpt_steps = sorted(int(s) for s in t_cfg["checkpoint_steps"])
    kl_mode = str(t_cfg["kl_mode"])
    chunk_tokens = int(t_cfg["kl_chunk_tokens"])
    topk = int(t_cfg["kl_topk"])

    run_dir = Path(cfg["project"]["outputs_dir"]) / f"{arm_id}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    backbone = ThreeViewBackbone(
        model_name=str(cfg["model"]["selected_backbone"]),
        lora_r=lora_r,
        lora_alpha=int(cfg["model"]["lora_alpha"]),
        lora_dropout=float(cfg["model"]["lora_dropout"]),
        target_modules=list(cfg["model"]["lora_target_modules"]),
        ema_mu=float(cfg["model"]["ema_mu"]),
        torch_dtype=str(cfg["model"]["torch_dtype"]),
        attach_adapters=True,
    )

    # Pre-cache anchor NLLs for Module 3 probes once (zero runtime anchor overhead)
    p_reg_cf_prompts: List[str] = []
    p_reg_cf_targets: List[str] = []
    p_reg_anchor_nlls: torch.Tensor | None = None
    if use_m3:
        for r in p_reg:
            p_reg_cf_prompts.append(
                build_synthetic_probe_prompt(
                    symbol=str(r["symbol"]),
                    rule_statement=str(r["rule_statement"]),
                )
            )
            p_reg_cf_targets.append(str(r["new_code"]))
        p_reg_anchor_nlls = _compute_nll_on_targets(
            backbone, p_reg_cf_prompts, p_reg_cf_targets, view_mode="anchor", requires_grad=False
        )

    optimizer = AdamW(
        backbone.trainable_parameters(),
        lr=lr,
        weight_decay=float(t_cfg["weight_decay"]),
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    rng = random.Random(seed)
    t_start = time.perf_counter()
    total_rollout_tokens = 0
    history: List[Dict[str, Any]] = []
    checkpoint_metrics: Dict[str, Any] = {}

    backbone.model.train()
    pbar = tqdm(range(1, total_steps + 1), desc=f"{arm_id} (seed={seed})")
    for step in pbar:
        batch = rng.choices(train_data, k=batch_size)
        stu_prompts: List[str] = []
        tea_prompts: List[str] = []
        for rec in batch:
            sp, tp = _build_arm_prompts(rec, routing)
            stu_prompts.append(sp)
            tea_prompts.append(tp)

        # 1. On-policy rollout from current student policy
        _, comp_token_lists = backbone.generate_batch(
            stu_prompts,
            view_mode="student",
            max_new_tokens=int(t_cfg["max_new_tokens"]),
            temperature=float(t_cfg["rollout_temperature"]),
            top_p=float(t_cfg["rollout_top_p"]),
        )
        total_rollout_tokens += sum(len(x) for x in comp_token_lists)

        # 2. Teacher forward pass (no grad)
        tea_logits, _ = _forward_completion_logits(
            backbone, tea_prompts, comp_token_lists, view_mode="teacher_ema"
        )

        # Optional Module 2 routed-gain weights w_j = clip(JS(q^W || q^empty), w0, wmax)
        if use_m2:
            ref_logits, _ = _forward_completion_logits(
                backbone, stu_prompts, comp_token_lists, view_mode="teacher_ema"
            )
            weights = compute_routed_gain_weights(
                tea_logits,
                ref_logits,
                w0=float(t_cfg["m2_w0"]),
                wmax=float(t_cfg["m2_wmax"]),
                kl_mode=kl_mode,
                chunk_tokens=chunk_tokens,
                topk=topk,
            )
        else:
            weights = None

        # 3. Student forward + reverse KL loss
        optimizer.zero_grad(set_to_none=True)
        stu_logits, _ = _forward_completion_logits(
            backbone, stu_prompts, comp_token_lists, view_mode="student"
        )
        token_rkl = compute_token_reverse_kl(
            stu_logits, tea_logits, kl_mode=kl_mode, chunk_tokens=chunk_tokens, topk=topk
        )
        if weights is not None:
            loss_dist = (weights * token_rkl).mean()
        else:
            loss_dist = token_rkl.mean()

        loss_total = loss_dist
        hinge_active_rate = 0.0

        # Optional Module 3: one-sided counterfactual equivariance hinge + distractor invariance
        if use_m3 and p_reg_anchor_nlls is not None:
            pb_sz = int(t_cfg["m3_probe_batch_size"])
            idxs = rng.sample(range(len(p_reg)), k=min(pb_sz, len(p_reg)))
            sub_prompts = [p_reg_cf_prompts[i] for i in idxs]
            sub_targets = [p_reg_cf_targets[i] for i in idxs]
            sub_anchor = p_reg_anchor_nlls[idxs]
            sub_stu_nll = _compute_nll_on_targets(
                backbone, sub_prompts, sub_targets, view_mode="student", requires_grad=True
            )
            loss_cf, hinge_active_rate = compute_one_sided_cf_hinge(
                sub_stu_nll, sub_anchor, margin=float(t_cfg["m3_margin"])
            )
            loss_total = loss_total + float(t_cfg["m3_lambda_cf"]) * loss_cf

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(
            backbone.trainable_parameters(), float(t_cfg["max_grad_norm"])
        )
        optimizer.step()
        scheduler.step()
        backbone.step_ema()

        if step % 25 == 0 or step == 1:
            history.append(
                {
                    "step": step,
                    "loss_dist": float(loss_dist.item()),
                    "loss_total": float(loss_total.item()),
                    "hinge_active_rate": hinge_active_rate,
                    "lr": float(scheduler.get_last_lr()[0]),
                }
            )
            pbar.set_postfix(loss=f"{loss_total.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")

        # 4. Pre-registered checkpoint evaluation
        if step in ckpt_steps:
            backbone.save_adapters(run_dir / f"ckpt_{step}")
            diag_64 = _log_monitor_64_diagnostics(
                backbone, monitor_64, routing, kl_mode, chunk_tokens, topk
            )
            metrics = evaluate_checkpoint(
                backbone=backbone,
                cfg=cfg,
                eval_volatile=eval_volatile,
                eval_stable=eval_stable,
                p_eval_out=p_eval_out,
                mcq_items=mcq_items,
                arm_routing=routing,
                view_mode="student",
                eval_ema_teacher=True,
            )
            metrics["monitor_64_rkl"] = diag_64
            metrics["wall_clock_sec"] = time.perf_counter() - t_start
            metrics["cumulative_rollout_tokens"] = total_rollout_tokens
            checkpoint_metrics[str(step)] = metrics
            save_json(
                {
                    "arm_id": arm_id,
                    "seed": seed,
                    "arm_cfg": arm_cfg,
                    "checkpoints": checkpoint_metrics,
                    "train_history": history,
                },
                run_dir / "results.json",
            )

    return run_dir / "results.json"
