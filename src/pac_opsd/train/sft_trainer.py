"""
Teacher-Free Routed-SFT Trainer (Arm R5).

Matches the exact sequence budget (800 steps x batch 16) and checkpoint grid
{25, 50, 100, 200, 400, 800} of OPSD arms, supervising the student directly on
sandbox-generated gold trajectories y* conditioned on c^C_oracle.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from pac_opsd.config import load_json, save_json, set_global_seed
from pac_opsd.eval.metrics import evaluate_checkpoint, load_mcq_500
from pac_opsd.models.three_view import ThreeViewBackbone
from pac_opsd.train.opsd_trainer import _build_arm_prompts


def run_routed_sft_arm(
    arm_id: str,
    cfg: Dict[str, Any],
    seed: int = 42,
) -> Path:
    """Train and evaluate Arm R5 (Routed-SFT) on matched sequence budget."""
    set_global_seed(seed)
    arm_cfg = cfg["arms"][arm_id]
    routing = str(arm_cfg["routing"])
    lr = float(arm_cfg["lr"])

    data_dir = Path(cfg["project"]["data_dir"])
    train_data = load_json(data_dir / "stage1_train.json")
    eval_volatile = load_json(data_dir / "eval_volatile.json")
    eval_stable = load_json(data_dir / "eval_stable.json")
    p_eval_out = load_json(data_dir / "p_eval_out.json")
    mcq_items = load_mcq_500(cfg)

    t_cfg = cfg["training"]
    total_steps = int(t_cfg["total_steps"])
    batch_size = int(t_cfg["batch_size"])
    warmup_steps = int(t_cfg["warmup_steps"])
    ckpt_steps = sorted(int(s) for s in t_cfg["checkpoint_steps"])

    run_dir = Path(cfg["project"]["outputs_dir"]) / f"{arm_id}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    backbone = ThreeViewBackbone(
        model_name=str(cfg["model"]["selected_backbone"]),
        lora_r=int(cfg["model"]["lora_r"]),
        lora_alpha=int(cfg["model"]["lora_alpha"]),
        lora_dropout=float(cfg["model"]["lora_dropout"]),
        target_modules=list(cfg["model"]["lora_target_modules"]),
        ema_mu=float(cfg["model"]["ema_mu"]),
        torch_dtype=str(cfg["model"]["torch_dtype"]),
        attach_adapters=True,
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
    tok = backbone.tokenizer
    device = backbone.device
    t_start = time.perf_counter()
    history: List[Dict[str, Any]] = []
    checkpoint_metrics: Dict[str, Any] = {}

    backbone.model.train()
    pbar = tqdm(range(1, total_steps + 1), desc=f"{arm_id} Routed-SFT (seed={seed})")
    for step in pbar:
        batch = rng.choices(train_data, k=batch_size)
        optimizer.zero_grad(set_to_none=True)

        batch_losses: List[torch.Tensor] = []
        with backbone.view("student") as model:
            for rec in batch:
                stu_prompt, _ = _build_arm_prompts(rec, routing)
                gold_resp = str(rec["gold_response"])
                p_ids = tok.encode(stu_prompt, add_special_tokens=True)
                y_ids = tok.encode(gold_resp, add_special_tokens=False) + [tok.eos_token_id]
                full_ids = p_ids + y_ids
                inp = torch.tensor([full_ids], dtype=torch.long, device=device)
                logits = model(input_ids=inp).logits[0]
                start = len(p_ids) - 1
                end = start + len(y_ids)
                loss = F.cross_entropy(
                    logits[start:end].float(),
                    torch.tensor(y_ids, dtype=torch.long, device=device),
                )
                batch_losses.append(loss)

        mean_loss = torch.stack(batch_losses).mean()
        mean_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            backbone.trainable_parameters(), float(t_cfg["max_grad_norm"])
        )
        optimizer.step()
        scheduler.step()

        if step % 25 == 0 or step == 1:
            history.append(
                {
                    "step": step,
                    "loss_sft": float(mean_loss.item()),
                    "lr": float(scheduler.get_last_lr()[0]),
                }
            )
            pbar.set_postfix(loss=f"{mean_loss.item():.4f}")

        if step in ckpt_steps:
            backbone.save_adapters(run_dir / f"ckpt_{step}")
            metrics = evaluate_checkpoint(
                backbone=backbone,
                cfg=cfg,
                eval_volatile=eval_volatile,
                eval_stable=eval_stable,
                p_eval_out=p_eval_out,
                mcq_items=mcq_items,
                arm_routing=routing,
                view_mode="student",
                eval_ema_teacher=False,
            )
            metrics["wall_clock_sec"] = time.perf_counter() - t_start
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
