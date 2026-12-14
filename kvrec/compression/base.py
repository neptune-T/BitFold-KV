"""Unified KV Cache Compression Interface, Accounting, and Debiased Attention Math."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class CompressionStats:
    """Exact byte-level accounting for fair comparison across Track 1, Track 2A, and Joint."""

    orig_tokens: int
    comp_tokens: int
    head_dim: int
    num_kv_heads: int
    batch_size: int
    orig_bytes: float
    comp_bytes: float
    extra_meta_bytes: float = 0.0

    @property
    def total_comp_bytes(self) -> float:
        return self.comp_bytes + self.extra_meta_bytes

    @property
    def compression_ratio(self) -> float:
        """e.g., 4.0 means 4x smaller than FP16 baseline."""
        return self.orig_bytes / max(self.total_comp_bytes, 1e-9)

    @property
    def memory_saving_pct(self) -> float:
        """Huawei KPI definition: (1 - comp/orig) * 100%. Target > 50%."""
        return (1.0 - self.total_comp_bytes / max(self.orig_bytes, 1e-9)) * 100.0

    @property
    def effective_bits_per_val(self) -> float:
        """Effective bits per original FP16 scalar (16.0 = uncompressed)."""
        return 16.0 / max(self.compression_ratio, 1e-9)

    @property
    def retained_token_ratio(self) -> float:
        return self.comp_tokens / max(self.orig_tokens, 1)


@dataclass
class CompressedLayerKV:
    """Compressed KV cache representation for one layer, supporting both Track 1 & Track 2A."""

    k_hat: torch.Tensor                         # [B, H_kv, T_comp, D]
    v_hat: torch.Tensor                         # [B, H_kv, T_comp, D]
    timestamps: torch.Tensor                    # [B, H_kv, T_comp] or [B, T_comp]
    positions: torch.Tensor                     # [B, H_kv, T_comp] or [B, T_comp]
    multiplicity: torch.Tensor                  # [B, H_kv, T_comp], >= 1.0 (sum = orig_tokens)
    net_var_coeff: torch.Tensor                 # [B, H_kv, T_comp], (fold_var - quant_var) per dim
    orig_len: int                               # Original uncompressed sequence length T_orig
    stats: CompressionStats
    # Optional diagnostics
    key_quant_var: Optional[torch.Tensor] = None
    key_fold_var: Optional[torch.Tensor] = None
    slot_bitwidths: Optional[torch.Tensor] = None  # [B, H_kv, T_comp] average bits for analysis


@dataclass
class PrefillMeta:
    """Metadata available during GR prefill (all native to RecSys, zero extra forward cost)."""

    item_ids: torch.Tensor                      # [B, T]
    timestamps: torch.Tensor                    # [B, T]
    actions: torch.Tensor                       # [B, T]
    positions: torch.Tensor                     # [B, T]
    attn_type: str                              # "silu" (HSTU) or "softmax" (Softmax-GR / OpenOneRec)
    num_layers: int
    item_probs: Optional[torch.Tensor] = None   # [num_items + 1] empirical p(i)
    item_tiers: Optional[torch.Tensor] = None   # [num_items + 1] 1=head, 2=mid, 3=tail
    item_clusters: Optional[torch.Tensor] = None  # [num_items + 1] category / SID coarse cluster
    # Optional attention stats collected during prefill (used by H2O / SnapKV / KVzip baselines)
    last_window_attn: Optional[torch.Tensor] = None  # [B, H_kv, T]
    cumulative_attn: Optional[torch.Tensor] = None   # [B, H_kv, T]
    kvzip_max_attn: Optional[torch.Tensor] = None    # [B, H_kv, T] (NeurIPS'25 KVzip max cross-query attn)
    # Optional padding mask (1 = valid, 0 = pad)
    valid_mask: Optional[torch.Tensor] = None        # [B, T]
    # Optional per-token long-tail/structural rarity [B, T] in [0, 1] and item/event span IDs [B, T]
    token_rarity: Optional[torch.Tensor] = None      # [B, T]
    token_span_ids: Optional[torch.Tensor] = None    # [B, T]


class BaseKVCompressor:
    """Base class for all Track 1, Track 2A, DynamicKV, and Joint KV Cache compressors."""

    name: str = "base"

    def calibrate(
        self,
        layer_kv_samples: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, PrefillMeta]]],
    ) -> None:
        """Optional lightweight offline calibration (e.g., IPW whitening / Lloyd-Max codebooks)."""
        return

    def begin_prefill(self, num_layers: int, meta: PrefillMeta) -> None:
        """Called once before layer 0 prefill to reset any progressive cross-layer state."""
        return

    def compress_layer(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: PrefillMeta,
    ) -> CompressedLayerKV:
        raise NotImplementedError

    def progressive_update(
        self,
        layer_idx: int,
        layer_caches: List[CompressedLayerKV],
        meta: PrefillMeta,
    ) -> List[CompressedLayerKV]:
        """DynamicKV-style periodic progressive update across preceding layers [0..layer_idx]."""
        return layer_caches


class IdentityCompressor(BaseKVCompressor):
    """Uncompressed FP16 baseline (16 bits/val, 0% memory saving)."""

    name = "FP16_Full"

    def compress_layer(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: PrefillMeta,
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        orig_bytes = float(B * H * T * D * 2 * 2)  # K + V, 2 bytes each (FP16)
        stats = CompressionStats(
            orig_tokens=T,
            comp_tokens=T,
            head_dim=D,
            num_kv_heads=H,
            batch_size=B,
            orig_bytes=orig_bytes,
            comp_bytes=orig_bytes,
            extra_meta_bytes=0.0,
        )
        ones = torch.ones((B, H, T), device=k.device, dtype=torch.float32)
        if meta.valid_mask is not None:
            ones = ones * meta.valid_mask.unsqueeze(1).float()
        zeros = torch.zeros((B, H, T), device=k.device, dtype=torch.float32)
        return CompressedLayerKV(
            k_hat=k,
            v_hat=v,
            timestamps=meta.timestamps,
            positions=meta.positions,
            multiplicity=ones,
            net_var_coeff=zeros,
            orig_len=T,
            stats=stats,
            key_quant_var=zeros,
            key_fold_var=zeros,
            slot_bitwidths=torch.full((B, H, T), 16.0, device=k.device),
        )


def silu_second_derivative(z: torch.Tensor) -> torch.Tensor:
    """Exact 2nd derivative of SiLU(z) = z * sigmoid(z).

    SiLU''(z) = s * (1 - s) * (2 + z * (1 - 2 * s)), where s = sigmoid(z).
    Note: At z = 0, SiLU''(0) = +0.5 > 0, driving O(T * sigma^2) positive drift
    in unnormalized HSTU pointwise attention under KV quantization noise!
    """
    s = torch.sigmoid(z)
    return s * (1.0 - s) * (2.0 + z * (1.0 - 2.0 * s))


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads [B, H_kv, ...] -> [B, H_kv * n_rep, ...] for GQA."""
    if n_rep == 1:
        return x
    if x.dim() == 4:
        B, H, T, D = x.shape
        return x[:, :, None, :, :].expand(B, H, n_rep, T, D).reshape(B, H * n_rep, T, D)
    elif x.dim() == 3:
        B, H, T = x.shape
        return x[:, :, None, :].expand(B, H, n_rep, T).reshape(B, H * n_rep, T)
    raise ValueError(f"Unsupported tensor dim for repeat_kv: {x.dim()}")


def compressed_attention(
    q: torch.Tensor,
    cache: CompressedLayerKV,
    attn_type: str,
    rel_bias: Optional[torch.Tensor] = None,
    valid_key_mask: Optional[torch.Tensor] = None,
    curv_damp: float = 1.0,
    return_weights: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Unified attention over a CompressedLayerKV supporting BOTH Softmax & HSTU Pointwise SiLU.

    Implements the Unified Net Curvature Compensation Law:
      - Softmax: logit_tilde = s + log(n_c) + 0.5 * (||q||^2 / d) * (fold_var - quant_var)
      - HSTU SiLU: w_tilde = n_c * [SiLU(s) + 0.5 * SiLU''(s) * (||q||^2 / d) * (fold_var - quant_var)]
                   out = (1 / T_orig) * sum_c w_tilde * v_hat_c

    Args:
        q: [B, H_q, T_q, D]
        cache: CompressedLayerKV with H_kv heads (H_q % H_kv == 0)
        attn_type: "softmax" or "silu"
        rel_bias: Optional [B, H_q, T_q, T_comp] or [B, 1, T_q, T_comp] relative temporal/pos bias
        valid_key_mask: Optional [B, 1, 1, T_comp] bool mask (True = valid)
        curv_damp: Damping multiplier on 2nd-order curvature term (1.0 = exact theory)
    """
    B, H_q, T_q, D = q.shape
    H_kv = cache.k_hat.shape[1]
    n_rep = H_q // H_kv

    k_hat = repeat_kv(cache.k_hat, n_rep)
    v_hat = repeat_kv(cache.v_hat, n_rep)
    mult = repeat_kv(cache.multiplicity, n_rep)             # [B, H_q, T_comp]
    net_var = repeat_kv(cache.net_var_coeff, n_rep)         # [B, H_q, T_comp]

    # Compute in fp32 for numerical accuracy of 2nd-order curvature terms
    qf = q.float()
    kf = k_hat.float()
    vf = v_hat.float()

    scale = 1.0 / (D ** 0.5)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale  # [B, H_q, T_q, T_comp]
    if rel_bias is not None:
        scores = scores + rel_bias.float()

    # ||q||^2 / d : [B, H_q, T_q, 1]
    q_norm_sq_over_d = (qf * qf).sum(dim=-1, keepdim=True) / float(D)
    # Per-pair effective variance delta: [B, H_q, T_q, T_comp]
    var_delta = q_norm_sq_over_d * net_var.unsqueeze(-2) * curv_damp

    if attn_type == "softmax":
        log_mult = torch.log(mult.clamp_min(1e-6)).unsqueeze(-2)
        # Clamp second-order shift moderately for stability at extreme 2-bit regimes
        curv_shift = (0.5 * var_delta).clamp(-4.0, 4.0)
        adj_scores = scores + log_mult + curv_shift
        if valid_key_mask is not None:
            adj_scores = adj_scores.masked_fill(~valid_key_mask, -1e9)
        weights = F.softmax(adj_scores, dim=-1)
        out = torch.matmul(weights, vf)
        return out.to(q.dtype), (weights if return_weights else None)

    elif attn_type == "silu":
        base_w = F.silu(scores)
        if curv_damp != 0.0 and torch.any(net_var != 0):
            s2 = silu_second_derivative(scores)
            curv_adj = (0.5 * s2 * var_delta).clamp(-0.5, 0.5)
            eff_w = base_w + curv_adj
        else:
            eff_w = base_w
        eff_w = eff_w * mult.unsqueeze(-2)
        if valid_key_mask is not None:
            eff_w = eff_w.masked_fill(~valid_key_mask, 0.0)
        # HSTU normalization by original sequence length (exact mass conservation!)
        norm_denom = float(max(cache.orig_len, 1))
        weights = eff_w / norm_denom
        out = torch.matmul(weights, vf)
        return out.to(q.dtype), (weights if return_weights else None)

    else:
        raise ValueError(f"Unknown attn_type: {attn_type}")


def aggregate_layer_stats(layer_caches: List[CompressedLayerKV]) -> Dict[str, float]:
    """Aggregate exact compression statistics across all layers."""
    orig_b = sum(c.stats.orig_bytes for c in layer_caches)
    comp_b = sum(c.stats.total_comp_bytes for c in layer_caches)
    orig_t = sum(c.stats.orig_tokens for c in layer_caches)
    comp_t = sum(c.stats.comp_tokens for c in layer_caches)
    ratio = orig_b / max(comp_b, 1e-9)
    return {
        "compression_ratio": ratio,
        "memory_saving_pct": (1.0 - comp_b / max(orig_b, 1e-9)) * 100.0,
        "effective_bits": 16.0 / max(ratio, 1e-9),
        "retained_token_ratio": comp_t / max(orig_t, 1),
        "orig_mb": orig_b / (1024.0 ** 2),
        "comp_mb": comp_b / (1024.0 ** 2),
    }
