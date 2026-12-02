"""
Memory-safe Reverse KL, Routed-Gain Weighting (Module 2), and One-Sided
Counterfactual Equivariance Regularization (Module 3).

Implements both KL computation modes specified in pre-coding review:
- "chunked_full": exact full-vocabulary reverse KL chunked over completion tokens
  to keep peak memory low on 80 GB GPUs (~152k Qwen vocab).
- "topk": approximate reverse KL over the union of student/teacher top-K supports
  (default K=32) for 24 GB GPUs.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def _reverse_kl_chunked_full(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    chunk_tokens: int = 16,
) -> torch.Tensor:
    """
    Compute exact token-level reverse KL D_KL(pi_s || q_t) in float32 chunks.

    Args:
        student_logits: [N, V] logits on completion positions.
        teacher_logits: [N, V] detached teacher logits on matching positions.
        chunk_tokens: Number of token positions processed per chunk.

    Returns:
        [N] per-token reverse KL tensor.
    """
    n_tok = student_logits.shape[0]
    out_chunks = []
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        s_logp = F.log_softmax(student_logits[start:end].float(), dim=-1)
        with torch.no_grad():
            t_logp = F.log_softmax(teacher_logits[start:end].float(), dim=-1)
        s_prob = s_logp.exp()
        rkl = (s_prob * (s_logp - t_logp)).sum(dim=-1)
        out_chunks.append(rkl)
    return torch.cat(out_chunks, dim=0)


def _reverse_kl_topk(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    k: int = 32,
) -> torch.Tensor:
    """
    Compute top-K union support reverse KL for 24 GB VRAM budgets.

    Restricts log-softmax renormalization to the union of student top-K and
    teacher top-K token indices per position.
    """
    with torch.no_grad():
        _, s_idx = torch.topk(student_logits, k=min(k, student_logits.shape[-1]), dim=-1)
        _, t_idx = torch.topk(teacher_logits, k=min(k, teacher_logits.shape[-1]), dim=-1)
        union_idx = torch.cat([s_idx, t_idx], dim=-1)  # [N, 2K]

    # Deduplicate mask so tokens appearing in both top-K lists are not double-counted.
    sorted_idx, _ = torch.sort(union_idx, dim=-1)
    dup_mask = torch.zeros_like(sorted_idx, dtype=torch.bool)
    dup_mask[:, 1:] = sorted_idx[:, 1:] == sorted_idx[:, :-1]

    s_sel = torch.gather(student_logits.float(), dim=-1, index=sorted_idx)
    t_sel = torch.gather(teacher_logits.detach().float(), dim=-1, index=sorted_idx)
    neg_inf = torch.tensor(-1e9, device=s_sel.device, dtype=s_sel.dtype)
    s_sel = s_sel.masked_fill(dup_mask, neg_inf)
    t_sel = t_sel.masked_fill(dup_mask, neg_inf)

    s_logp = F.log_softmax(s_sel, dim=-1)
    t_logp = F.log_softmax(t_sel, dim=-1)
    s_prob = s_logp.exp().masked_fill(dup_mask, 0.0)
    rkl = (s_prob * (s_logp - t_logp)).sum(dim=-1)
    return rkl


def compute_token_reverse_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    kl_mode: str = "chunked_full",
    chunk_tokens: int = 16,
    topk: int = 32,
) -> torch.Tensor:
    """Dispatch token-level reverse KL according to hardware config."""
    if kl_mode == "chunked_full":
        return _reverse_kl_chunked_full(student_logits, teacher_logits, chunk_tokens)
    if kl_mode == "topk":
        return _reverse_kl_topk(student_logits, teacher_logits, k=topk)
    raise ValueError(f"Unsupported kl_mode: {kl_mode}")


@torch.no_grad()
def compute_routed_gain_weights(
    teacher_w_logits: torch.Tensor,
    teacher_ref_logits: torch.Tensor,
    w0: float = 0.2,
    wmax: float = 3.0,
    kl_mode: str = "chunked_full",
    chunk_tokens: int = 16,
    topk: int = 32,
) -> torch.Tensor:
    """
    Module 2 routed-gain token weight w_j = clip(D_JS(q^W || q^empty), w0, wmax).
    Strictly attributes information gain to the teacher-only weight route c^W.
    """
    n_tok = teacher_w_logits.shape[0]
    js_chunks = []
    if kl_mode == "chunked_full":
        for start in range(0, n_tok, chunk_tokens):
            end = min(start + chunk_tokens, n_tok)
            p_log = F.log_softmax(teacher_w_logits[start:end].float(), dim=-1)
            q_log = F.log_softmax(teacher_ref_logits[start:end].float(), dim=-1)
            p = p_log.exp()
            q = q_log.exp()
            m_log = torch.log(0.5 * (p + q) + 1e-12)
            js = 0.5 * ((p * (p_log - m_log)).sum(dim=-1) + (q * (q_log - m_log)).sum(dim=-1))
            js_chunks.append(js)
        js_all = torch.cat(js_chunks, dim=0)
    else:
        _, p_idx = torch.topk(teacher_w_logits, k=min(topk, teacher_w_logits.shape[-1]), dim=-1)
        _, q_idx = torch.topk(teacher_ref_logits, k=min(topk, teacher_ref_logits.shape[-1]), dim=-1)
        idx, _ = torch.sort(torch.cat([p_idx, q_idx], dim=-1), dim=-1)
        dup = torch.zeros_like(idx, dtype=torch.bool)
        dup[:, 1:] = idx[:, 1:] == idx[:, :-1]
        p_sel = torch.gather(teacher_w_logits.float(), -1, idx).masked_fill(dup, -1e9)
        q_sel = torch.gather(teacher_ref_logits.float(), -1, idx).masked_fill(dup, -1e9)
        p_log = F.log_softmax(p_sel, dim=-1)
        q_log = F.log_softmax(q_sel, dim=-1)
        p = p_log.exp().masked_fill(dup, 0.0)
        q = q_log.exp().masked_fill(dup, 0.0)
        m_log = torch.log(0.5 * (p + q) + 1e-12)
        js_all = 0.5 * ((p * (p_log - m_log)).sum(dim=-1) + (q * (q_log - m_log)).sum(dim=-1))

    return torch.clamp(js_all, min=w0, max=wmax)


def compute_one_sided_cf_hinge(
    student_nll: torch.Tensor,
    anchor_nll: torch.Tensor,
    margin: float = 0.05,
) -> Tuple[torch.Tensor, float]:
    """
    Module 3 one-sided counterfactual hinge loss:
        L_CF = mean(relu(nll_student - nll_anchor - margin)).
    Returns (loss_tensor, hinge_activation_rate).
    """
    excess = student_nll - anchor_nll.detach() - margin
    hinge = F.relu(excess)
    active_rate = float((excess > 0.0).float().mean().item())
    return hinge.mean(), active_rate
