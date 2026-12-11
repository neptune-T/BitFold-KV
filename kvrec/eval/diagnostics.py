"""Mechanistic Diagnostics for ICML Section 3 Motivation & Synergy Analysis.

Measures:
1. Long-Tail vs Head Value Representation Collapse (relative L2 error & pairwise cosine drift).
2. Attention Shannon Entropy across layers (proving GR sequences have high multi-interest entropy).
3. Temporal Attention Weight Drift (signed bias of Near/Mid/Far history under Softmax & HSTU SiLU).
4. Opposite-Sign Curvature Cancellation ratio in Joint Track 1 + Track 2A Synergy!
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from kvrec.compression.base import CompressedLayerKV


@torch.no_grad()
def diagnose_tail_value_collapse(
    v_orig: torch.Tensor,       # [B, H, T, D]
    v_hat: torch.Tensor,        # [B, H, T, D] (for same-length Track 1 quantizers)
    item_ids: torch.Tensor,     # [B, T]
    item_tiers: torch.Tensor,   # [V] 1=Head, 2=Mid, 3=Tail
) -> Dict[str, float]:
    """Compare relative reconstruction error & pairwise cosine separability on Head vs Tail items."""
    if v_orig.shape != v_hat.shape:
        return {}
    B, H, T, D = v_orig.shape
    tiers = item_tiers.to(v_orig.device)[item_ids.clamp(0, item_tiers.numel() - 1)]  # [B, T]
    v0 = v_orig.float().permute(0, 2, 1, 3).reshape(B * T, H * D)
    vh = v_hat.float().permute(0, 2, 1, 3).reshape(B * T, H * D)
    t_flat = tiers.reshape(-1)

    res: Dict[str, float] = {}
    for tid, name in [(1, "Head"), (3, "Tail")]:
        m = t_flat == tid
        if m.sum() < 8:
            continue
        x0 = v0[m]
        xh = vh[m]
        # Relative L2 error
        rel_err = (xh - x0).norm(dim=-1) / x0.norm(dim=-1).clamp_min(1e-6)
        res[f"{name}_ValRelL2"] = float(rel_err.mean().item())
        # Mean norm (exposes popularity norm gap!)
        res[f"{name}_ValNorm"] = float(x0.norm(dim=-1).mean().item())
        # Pairwise cosine separability preservation on up to 256 random samples
        sub = min(256, x0.shape[0])
        u0 = F.normalize(x0[:sub], dim=-1)
        uh = F.normalize(xh[:sub], dim=-1)
        sim0 = torch.matmul(u0, u0.T)
        simh = torch.matmul(uh, uh.T)
        eye = torch.eye(sub, device=x0.device, dtype=torch.bool)
        # Positive collapse means off-diagonal similarities increased (vectors collapsed closer!)
        collapse = (simh[~eye].abs().mean() - sim0[~eye].abs().mean()).item()
        res[f"{name}_CosCollapse"] = float(collapse)
        res[f"{name}_SimMAE"] = float((simh[~eye] - sim0[~eye]).abs().mean().item())
    return res


@torch.no_grad()
def diagnose_attention_entropy(
    weights_list: List[torch.Tensor],  # List of [B, H, 1, T] weights per layer
    attn_type: str,
) -> Dict[str, float]:
    """Compute normalized Shannon entropy H(w) / log(T) across layers."""
    ent_per_layer = []
    for w in weights_list:
        wf = w.float().abs()
        T = wf.shape[-1]
        p = wf / wf.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        h = -(p * torch.log(p.clamp_min(1e-9))).sum(dim=-1)
        norm_h = h / max(torch.log(torch.tensor(float(T))).item(), 1e-6)
        ent_per_layer.append(float(norm_h.mean().item()))
    return {
        "mean_norm_entropy": float(sum(ent_per_layer) / max(len(ent_per_layer), 1)),
        "shallow_norm_entropy": ent_per_layer[0] if ent_per_layer else 0.0,
        "deep_norm_entropy": ent_per_layer[-1] if ent_per_layer else 0.0,
    }


@torch.no_grad()
def diagnose_temporal_drift(
    w_base_list: List[torch.Tensor],   # FP16 weights per layer: [B, H, 1, T]
    w_comp_list: List[torch.Tensor],   # Compressed weights per layer: [B, H, 1, T]
) -> Dict[str, float]:
    """Measure signed weight drift in Far (oldest 50%) vs Near (newest 20%) history segments."""
    far_drifts, near_drifts, total_mass_drifts = [], [], []
    for w0, wc in zip(w_base_list, w_comp_list):
        if w0.shape != wc.shape:
            # For folded caches, compare total attention mass only
            total_mass_drifts.append(float((wc.float().sum(dim=-1) - w0.float().sum(dim=-1)).mean().item()))
            continue
        T = w0.shape[-1]
        diff = wc.float() - w0.float()
        far_cut = max(1, T // 2)
        near_cut = max(far_cut, int(0.8 * T))
        far_drifts.append(float(diff[..., :far_cut].sum(dim=-1).mean().item()))
        near_drifts.append(float(diff[..., near_cut:].sum(dim=-1).mean().item()))
        total_mass_drifts.append(float(diff.sum(dim=-1).mean().item()))

    res = {"total_mass_drift": float(sum(total_mass_drifts) / max(len(total_mass_drifts), 1))}
    if far_drifts:
        res["far_50pct_weight_drift"] = float(sum(far_drifts) / len(far_drifts))
        res["near_20pct_weight_drift"] = float(sum(near_drifts) / len(near_drifts))
    return res


@torch.no_grad()
def diagnose_curvature_cancellation(layer_caches: List[CompressedLayerKV]) -> Dict[str, float]:
    """Quantify Track 1 + Track 2A Opposite-Sign Curvature Cancellation!

    Shows mean(sigma_fold^2), mean(sigma_quant^2), and how much |fold - quant| shrinks vs |fold| + |quant|.
    """
    f_vals, q_vals, net_vals = [], [], []
    for c in layer_caches:
        if c.key_fold_var is not None and c.key_quant_var is not None:
            fv = c.key_fold_var.float()
            qv = c.key_quant_var.float()
            f_vals.append(float(fv.mean().item()))
            q_vals.append(float(qv.mean().item()))
            net_vals.append(float((fv - qv).abs().mean().item()))
    if not f_vals:
        return {}
    mf = sum(f_vals) / len(f_vals)
    mq = sum(q_vals) / len(q_vals)
    mn = sum(net_vals) / len(net_vals)
    cancel_pct = (1.0 - mn / max(mf + mq, 1e-9)) * 100.0
    return {
        "mean_fold_var": mf,
        "mean_quant_var": mq,
        "mean_abs_net_var": mn,
        "curvature_cancellation_pct": cancel_pct,
    }
