"""
Single-Backbone Three-View Model (Runbook v3 Section 2).

Hosts one frozen BF16 backbone with:
1. Trainable student LoRA adapter ("student") attached to MLP + attention V/O (Q/K frozen).
2. Non-trainable EMA self-teacher LoRA adapter ("teacher_ema"), updated via
   phi_bar <- mu * phi_bar + (1 - mu) * phi.
3. Frozen anchor view q_0 accessed at zero extra memory cost via disable_adapter().
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_dtype(dtype_name: str) -> torch.dtype:
    """Map config string to torch.dtype."""
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported torch_dtype: {dtype_name}")
    return mapping[dtype_name]


class ThreeViewBackbone:
    """Wrapper managing student, EMA self-teacher, and anchor views on one backbone."""

    def __init__(
        self,
        model_name: str,
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.05,
        target_modules: List[str] | None = None,
        ema_mu: float = 0.99,
        torch_dtype: str = "bfloat16",
        device: str | None = None,
        attach_adapters: bool = True,
    ) -> None:
        self.model_name = model_name
        self.ema_mu = float(ema_mu)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = resolve_dtype(torch_dtype)
        if self.device == "cpu" and dtype == torch.float16:
            dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        # Left padding is mandatory for batched causal-LM rollout generation.
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=None,
        ).to(self.device)
        base.config.use_cache = True

        self.attach_adapters = attach_adapters
        if attach_adapters:
            targets = target_modules or [
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=targets,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.model: PeftModel = get_peft_model(base, lora_cfg, adapter_name="student")
            self.model.add_adapter("teacher_ema", lora_cfg)
            self._sync_ema_from_student(initial=True)
            # Freeze EMA teacher weights permanently; only student receives gradients.
            for name, param in self.model.named_parameters():
                if "teacher_ema" in name:
                    param.requires_grad_(False)
            self.model.set_adapter("student")
        else:
            self.model = base

    def _sync_ema_from_student(self, initial: bool = False) -> None:
        """Update teacher_ema adapter weights as an EMA of student adapter weights."""
        if not self.attach_adapters:
            return
        named_params = dict(self.model.named_parameters())
        mu = 0.0 if initial else self.ema_mu
        with torch.no_grad():
            for name, stu_p in named_params.items():
                if ".student." not in name:
                    continue
                ema_name = name.replace(".student.", ".teacher_ema.")
                if ema_name in named_params:
                    ema_p = named_params[ema_name]
                    ema_p.data.mul_(mu).add_(stu_p.data, alpha=(1.0 - mu))

    def step_ema(self) -> None:
        """Advance EMA teacher after one student optimizer step."""
        self._sync_ema_from_student(initial=False)

    def trainable_parameters(self) -> List[torch.nn.Parameter]:
        """Return only student adapter trainable parameters."""
        return [p for p in self.model.parameters() if p.requires_grad]

    @contextmanager
    def view(self, mode: str) -> Iterator[torch.nn.Module]:
        """
        Context manager selecting one of {"student", "teacher_ema", "anchor"}.
        Automatically restores the student view upon exit.
        """
        if not self.attach_adapters:
            yield self.model
            return

        if mode == "student":
            self.model.set_adapter("student")
            yield self.model
        elif mode == "teacher_ema":
            self.model.set_adapter("teacher_ema")
            with torch.no_grad():
                yield self.model
            self.model.set_adapter("student")
        elif mode == "anchor":
            with self.model.disable_adapter(), torch.no_grad():
                yield self.model
            self.model.set_adapter("student")
        else:
            raise ValueError(f"Unknown model view: {mode}")

    @torch.no_grad()
    def generate_batch(
        self,
        prompts: List[str],
        view_mode: str = "student",
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> Tuple[List[str], List[List[int]]]:
        """Generate continuations for a batch of prompts under a chosen view."""
        self.tokenizer.padding_side = "left"
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)
        prompt_len = enc["input_ids"].shape[1]
        do_sample = temperature > 0.0

        with self.view(view_mode) as m:
            was_training = m.training
            m.eval()
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
            out = m.generate(**enc, **gen_kwargs)
            if was_training:
                m.train()

        comp_ids_tensor = out[:, prompt_len:]
        texts: List[str] = []
        token_lists: List[List[int]] = []
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id

        for row in comp_ids_tensor.tolist():
            trimmed: List[int] = []
            for tid in row:
                if tid == pad_id:
                    break
                trimmed.append(tid)
                if tid == eos_id:
                    break
            token_lists.append(trimmed)
            texts.append(self.tokenizer.decode(trimmed, skip_special_tokens=True))
        return texts, token_lists

    def save_adapters(self, save_dir: str | Path) -> None:
        """Save both student and teacher_ema LoRA adapters cleanly."""
        if not self.attach_adapters:
            return
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out))
