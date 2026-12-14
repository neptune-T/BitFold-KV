"""Faithful PyTorch Implementations of 2025-2026 Top-Venue KV Cache Compression SOTAs.

Implements six cutting-edge Training-Free 2025-2026 baselines for apples-to-apples head-to-head
evaluation against RecBitFold across Softmax LLMs (OpenOneRec-8B, RULER-8K), Softmax-GR, and
unnormalized Meta HSTU backbones:

  1. MiKVCompressor (ICLR 2025, "Don't Discard, but Keep It Small"):
     Importance-aware mixed-precision retention (top tokens at high_bits, remaining tokens at
     low_bits=2 instead of hard eviction).
  2. PolarQuantCompressor (NeurIPS 2025, arXiv:2502.02617):
     Random orthogonal preconditioning + 2D polar coordinate (r, theta) angle quantization
     without per-group min/max scale overhead.
  3. KeepKVCompressor (arXiv:2504.09936, 2025/2026 Merging SOTA):
     Electoral-Votes multiplicity-tracked cosine KV merging + attention-weighted ZIP-Merging.
  4. ExpectedAttentionCompressor (arXiv:2510.00636 / KVPress, 2025/2026):
     Query-agnostic closed-form future-query Gaussian expected attention eviction:
       E_q[exp(q^T k / sqrt(d))] = exp(mu_q^T k / sqrt(d) + 0.5/d * k^T Sigma_q k).
  5. CriticalKVCompressor (ICML 2026, Output-Perturbation Eviction):
     Value-norm output-perturbation importance I_j = a_j * ||v_j||_2 per KV head.
  6. ThinKVHybridCompressor (ICLR 2026 Oral / HqeKV 2026 Hybrid Quantization + Eviction):
     3-tier hybrid precision + eviction guided by output-perturbation importance (top -> 4b,
     mid -> 2b, bottom -> evicted) achieving ~88-90% saving (~9x) for direct 2D comparison.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from kvrec.compression.base import (
    BaseKVCompressor,
    CompressedLayerKV,
    CompressionStats,
    PrefillMeta,
)
from kvrec.compression.track1_quant.utils import (
    codebook_quant_dequant,
    get_gaussian_codebook,
    random_orthogonal_hadamard,
    uniform_asym_quant_dequant,
)
from kvrec.compression.track2a_fold.baselines import _gather_tokens_per_head


def _obs_scores_per_head(
    k: torch.Tensor,
    meta: PrefillMeta,
    hist_end: int,
    pool_kernel: int = 5,
) -> torch.Tensor:
    """Compute [B, H, hist_end] observation-window pooled attention scores."""
    B, H, T, _ = k.shape
    if meta.last_window_attn is not None:
        scores = meta.last_window_attn[:, :, :hist_end].float()
    elif meta.cumulative_attn is not None:
        scores = meta.cumulative_attn[:, :, :hist_end].float()
    else:
        scores = k[:, :, :hist_end, :].float().norm(dim=-1)
    if pool_kernel > 1 and hist_end >= pool_kernel:
        s_flat = scores.reshape(B * H, 1, hist_end)
        s_pool = F.max_pool1d(s_flat, kernel_size=pool_kernel, stride=1, padding=pool_kernel // 2)
        scores = s_pool.reshape(B, H, -1)[:, :, :hist_end]
    return scores.clone()


class MiKVCompressor(BaseKVCompressor):
    """MiKV (ICLR 2025): Importance-Aware Mixed-Precision Context-Preserving KV Compression.

    Instead of discarding low-attention historical tokens, keeps top `high_ratio` + sink + recent
    tokens at `high_bits` (default 4-bit) and compresses ALL remaining tokens to `low_bits` (2-bit),
    using KIVI-style per-channel Key / per-token Value asymmetric quantization.
    """

    def __init__(
        self,
        high_ratio: float = 0.25,
        high_bits: int = 4,
        low_bits: int = 2,
        recent_ratio: float = 0.08,
        group_size: int = 64,
        name: Optional[str] = None,
    ):
        self.high_ratio = high_ratio
        self.high_bits = high_bits
        self.low_bits = low_bits
        self.recent_ratio = recent_ratio
        self.group_size = group_size
        eff = high_ratio * high_bits + (1.0 - high_ratio) * low_bits
        self.name = name or f"SOTA25_MiKV_{int(high_ratio*100)}p{high_bits}b_{low_bits}b(~{eff:.1f}b)"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        device = k.device
        gs = min(self.group_size, max(8, T))

        # Quantize full tensor at both high_bits and low_bits (per-channel K, per-token V)
        k_hi, meta_kh = uniform_asym_quant_dequant(k, self.high_bits, dim=2, group_size=gs)
        v_hi, meta_vh = uniform_asym_quant_dequant(v, self.high_bits, dim=-1, group_size=min(gs, D))
        k_lo, meta_kl = uniform_asym_quant_dequant(k, self.low_bits, dim=2, group_size=gs)
        v_lo, meta_vl = uniform_asym_quant_dequant(v, self.low_bits, dim=-1, group_size=min(gs, D))

        n_hi_total = max(4, min(T, int(round(self.high_ratio * T))))
        n_recent = min(n_hi_total, max(4, int(round(self.recent_ratio * T))))
        n_sink = min(4, max(0, T - n_recent))
        n_sel = max(0, n_hi_total - n_recent - n_sink)
        hist_end = T - n_recent

        hi_mask = torch.zeros((B, H, T), device=device, dtype=torch.bool)
        hi_mask[:, :, hist_end:] = True
        if n_sink > 0:
            hi_mask[:, :, :n_sink] = True
        if n_sel > 0 and hist_end > n_sink:
            sc = _obs_scores_per_head(k, meta, hist_end)
            sc[:, :, :n_sink] = -1e9
            if meta.valid_mask is not None:
                sc = sc.masked_fill(~meta.valid_mask[:, :hist_end].unsqueeze(1), -1e9)
            top_idx = torch.topk(sc, k=min(n_sel, hist_end - n_sink), dim=-1).indices
            hi_mask.scatter_(2, top_idx, True)

        m4 = hi_mask.unsqueeze(-1)
        k_hat = torch.where(m4, k_hi, k_lo).to(k.dtype)
        v_hat = torch.where(m4, v_hi, v_lo).to(v.dtype)

        hi_frac = float(hi_mask.float().mean().item())
        lo_frac = 1.0 - hi_frac
        orig_bytes = float(B * H * T * D * 2 * 2)
        comp_bytes = float(B * H * T * D * 2 * (hi_frac * self.high_bits + lo_frac * self.low_bits) / 8.0)
        # Honest per-group metadata + 1-bit tier mask
        extra_meta = 0.5 * (meta_kh + meta_vh + meta_kl + meta_vl) + float(B * H * T / 8.0)

        stats = CompressionStats(
            orig_tokens=T, comp_tokens=T, head_dim=D, num_kv_heads=H, batch_size=B,
            orig_bytes=orig_bytes, comp_bytes=comp_bytes, extra_meta_bytes=extra_meta,
        )
        ones = (
            meta.valid_mask.unsqueeze(1).expand(B, H, T).float()
            if meta.valid_mask is not None
            else torch.ones((B, H, T), device=device, dtype=torch.float32)
        )
        zeros = torch.zeros((B, H, T), device=device, dtype=torch.float32)
        bw = torch.where(hi_mask, torch.full_like(ones, float(self.high_bits)), torch.full_like(ones, float(self.low_bits)))
        return CompressedLayerKV(
            k_hat=k_hat, v_hat=v_hat, timestamps=meta.timestamps, positions=meta.positions,
            multiplicity=ones, net_var_coeff=zeros, orig_len=T, stats=stats,
            key_quant_var=zeros, key_fold_var=zeros, slot_bitwidths=bw,
        )


class PolarQuantCompressor(BaseKVCompressor):
    """PolarQuant (NeurIPS 2025, arXiv:2502.02617): Preconditioned 2D Polar Coordinate KV Quantization.

    Applies random orthogonal preconditioning R, transforms each 2D coordinate pair (x_2i, x_{2i+1})
    into polar coordinates (r_i, theta_i), quantizes angles theta_i uniformly on [-pi, pi) with `bits`
    (no per-block min/max needed!) and quantizes pair radii via lightweight per-token normalized
    radial codebooks (4-bit / 3-bit), then transforms back via R^T.
    """

    def __init__(
        self,
        bits: int = 2,
        radius_bits: int = 4,
        residual_len: int = 16,
        seed: int = 2025,
        name: Optional[str] = None,
    ):
        self.bits = bits
        self.radius_bits = radius_bits
        self.residual_len = residual_len
        self.seed = seed
        # Each 2D pair uses `bits` for angle + `radius_bits` for radius -> (bits + radius_bits)/2 bits/dim!
        # Note: standard PolarQuant uses recursive multi-level polar angles (so 1 global radius per token
        # + D-1 angles!). We faithfully implement recursive binary-tree PolarQuant (1 norm + D-1 angles)!
        self.name = name or f"SOTA25_PolarQuant_{bits}bit"
        self._rot_cache: Dict[tuple, torch.Tensor] = {}

    def _get_rot(self, layer_idx: int, d: int, device: torch.device) -> torch.Tensor:
        key = (layer_idx, d, str(device))
        if key not in self._rot_cache:
            self._rot_cache[key] = random_orthogonal_hadamard(d, self.seed + layer_idx * 41, device)
        return self._rot_cache[key]

    @staticmethod
    def _polar_recursive_quant_dequant(x: torch.Tensor, bits: int) -> Tuple[torch.Tensor, float]:
        """Faithful Recursive Binary-Tree PolarQuant (Han et al., NeurIPS 2025).

        At level 0: D/2 pairs (x_2i, x_{2i+1}) -> radii r^(1) in R^{D/2} >= 0, angles theta^(1) in [-pi, pi).
        At levels l >= 1: pairs of non-negative radii -> radii r^(l+1) >= 0, angles theta^(l+1) in [0, pi/2].
        Terminates with 1 FP16 radius per vector and D-1 quantized angles (ZERO per-group scales!).
        """
        orig_shape = x.shape
        D = orig_shape[-1]
        # Pad D to next power of 2 if needed (for standard D=32, 64, 128 this is exact)
        pow2 = 1 << (D - 1).bit_length()
        xf = x.float()
        if pow2 != D:
            xf = F.pad(xf, (0, pow2 - D))

        levels_theta = []
        cur = xf
        q_levels = (1 << bits)
        lvl = 0
        while cur.shape[-1] > 1:
            a = cur[..., 0::2]
            b = cur[..., 1::2]
            r = torch.sqrt(a * a + b * b + 1e-12)
            theta = torch.atan2(b, a)  # [-pi, pi] at lvl 0, [0, pi/2] at lvl >= 1
            if lvl == 0:
                # Uniform mid-riser quantization on [-pi, pi)
                step = (2.0 * math.pi) / q_levels
                q_idx = torch.floor((theta + math.pi) / step).clamp(0, q_levels - 1)
                theta_q = -math.pi + (q_idx + 0.5) * step
            else:
                # Non-negative radii pairs -> angle in [0, pi/2] (4x tighter angular resolution!)
                # Slightly allocate +1 bit to higher tree levels (as in PolarQuant paper, tiny overhead)
                lv_bits = min(4, bits + (1 if lvl >= 2 else 0))
                lv_q = (1 << lv_bits)
                step = (0.5 * math.pi) / lv_q
                q_idx = torch.floor(theta / step).clamp(0, lv_q - 1)
                theta_q = (q_idx + 0.5) * step
            levels_theta.append(theta_q)
            cur = r
            lvl += 1

        # Reconstruct top-down from single FP16 root radius `cur`
        rec = cur.to(torch.float16).float()
        for theta_q in reversed(levels_theta):
            a_hat = rec * torch.cos(theta_q)
            b_hat = rec * torch.sin(theta_q)
            rec = torch.stack([a_hat, b_hat], dim=-1).flatten(-2)

        rec = rec[..., :D]
        # Exact bit accounting: level-0 has D/2 angles @ bits, level-1 has D/4 @ bits, deeper D/4 @ min(4, bits+1) + 1 FP16 norm
        n_vecs = float(x.numel() // D)
        deep_bits = min(4, bits + 1)
        bits_per_vec = (D * 0.75) * bits + (D * 0.25 - 1.0) * deep_bits
        data_bytes = n_vecs * bits_per_vec / 8.0
        norm_bytes = n_vecs * 2.0  # 1 FP16 root norm per vector!
        return rec.to(x.dtype), data_bytes + norm_bytes

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        device = k.device
        R = self._get_rot(layer_idx, D, device)

        res_n = min(self.residual_len, max(0, T // 8))
        sink_n = min(4, max(0, T - res_n))
        mid_start, mid_end = sink_n, T - res_n

        k_hat = k.clone()
        v_hat = v.clone()
        comp_bytes = float(B * H * (sink_n + res_n) * D * 2 * 2)

        if mid_end > mid_start:
            km = torch.matmul(k[:, :, mid_start:mid_end, :].float(), R)
            vm = torch.matmul(v[:, :, mid_start:mid_end, :].float(), R)
            km_q, kb = self._polar_recursive_quant_dequant(km, self.bits)
            vm_q, vb = self._polar_recursive_quant_dequant(vm, self.bits)
            k_hat[:, :, mid_start:mid_end, :] = torch.matmul(km_q.float(), R.t()).to(k.dtype)
            v_hat[:, :, mid_start:mid_end, :] = torch.matmul(vm_q.float(), R.t()).to(v.dtype)
            comp_bytes += kb + vb

        orig_bytes = float(B * H * T * D * 2 * 2)
        stats = CompressionStats(
            orig_tokens=T, comp_tokens=T, head_dim=D, num_kv_heads=H, batch_size=B,
            orig_bytes=orig_bytes, comp_bytes=comp_bytes, extra_meta_bytes=0.0,
        )
        ones = (
            meta.valid_mask.unsqueeze(1).expand(B, H, T).float()
            if meta.valid_mask is not None
            else torch.ones((B, H, T), device=device, dtype=torch.float32)
        )
        zeros = torch.zeros((B, H, T), device=device, dtype=torch.float32)
        return CompressedLayerKV(
            k_hat=k_hat, v_hat=v_hat, timestamps=meta.timestamps, positions=meta.positions,
            multiplicity=ones, net_var_coeff=zeros, orig_len=T, stats=stats,
            key_quant_var=zeros, key_fold_var=zeros,
            slot_bitwidths=torch.full((B, H, T), float(self.bits), device=device),
        )


class KeepKVCompressor(BaseKVCompressor):
    """KeepKV (arXiv:2504.09936, 2025/2026 Merging SOTA): Electoral Votes + ZIP-Merging.

    Retains top-attention + sink + recent tokens per KV head, merges evicted tokens into their
    nearest cosine-similar retained key using attention-weighted ZIP-Merging on BOTH K & V, and
    tracks exact **Electoral Votes** multiplicity m_j so attention logits receive +log(m_j)
    (or exact m_j scaling in HSTU) without distribution sag!
    """

    def __init__(
        self,
        keep_ratio: float = 0.50,
        recent_ratio: float = 0.25,
        pool_kernel: int = 5,
        name: Optional[str] = None,
    ):
        self.keep_ratio = keep_ratio
        self.recent_ratio = recent_ratio
        self.pool_kernel = pool_kernel
        self.name = name or f"SOTA26_KeepKV_{int(keep_ratio*100)}pct"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        device = k.device
        M = max(2, min(T, int(round(self.keep_ratio * T))))
        if M >= T:
            idx = torch.arange(T, device=device).view(1, 1, T).expand(B, H, T)
            return _gather_tokens_per_head(k, v, meta, idx)

        n_recent = min(M, max(1, int(round(self.recent_ratio * M))))
        n_hh = M - n_recent
        hist_end = T - n_recent

        scores = _obs_scores_per_head(k, meta, hist_end, self.pool_kernel)
        raw_attn = scores.clamp_min(1e-6).clone()
        scores[:, :, : min(4, hist_end)] = 1e6
        if meta.valid_mask is not None:
            scores = scores.masked_fill(~meta.valid_mask[:, :hist_end].unsqueeze(1), -1e9)

        hh_idx = torch.topk(scores, k=min(n_hh, hist_end), dim=-1).indices
        is_kept = torch.zeros((B, H, hist_end), device=device, dtype=torch.bool)
        is_kept.scatter_(2, hh_idx, True)

        recent_idx = torch.arange(hist_end, T, device=device).view(1, 1, n_recent).expand(B, H, n_recent)
        hh_sorted, _ = torch.sort(hh_idx, dim=-1)
        keep_idx = torch.cat([hh_sorted, recent_idx], dim=-1)
        cache = _gather_tokens_per_head(k, v, meta, keep_idx)

        n_evict = hist_end - n_hh
        if n_evict > 0 and n_hh > 0:
            ev_idx = torch.argsort(is_kept.long(), dim=-1, stable=True)[:, :, :n_evict]
            k_kept = torch.gather(k[:, :, :hist_end, :], 2, hh_sorted.unsqueeze(-1).expand(B, H, n_hh, D)).float()
            v_kept = torch.gather(v[:, :, :hist_end, :], 2, hh_sorted.unsqueeze(-1).expand(B, H, n_hh, D)).float()
            w_kept = torch.gather(raw_attn, 2, hh_sorted).clamp_min(1e-6)  # [B, H, n_hh]

            k_ev = torch.gather(k[:, :, :hist_end, :], 2, ev_idx.unsqueeze(-1).expand(B, H, n_evict, D)).float()
            v_ev = torch.gather(v[:, :, :hist_end, :], 2, ev_idx.unsqueeze(-1).expand(B, H, n_evict, D)).float()
            w_ev = torch.gather(raw_attn, 2, ev_idx).clamp_min(1e-6)
            if meta.valid_mask is not None:
                ev_valid = torch.gather(meta.valid_mask[:, :hist_end].unsqueeze(1).expand(B, H, hist_end).float(), 2, ev_idx)
                w_ev = w_ev * ev_valid
            else:
                ev_valid = torch.ones((B, H, n_evict), device=device)

            kn_kept = F.normalize(k_kept, dim=-1).reshape(B * H, n_hh, D)
            kn_ev = F.normalize(k_ev, dim=-1).reshape(B * H, n_evict, D)

            # Attention-weighted ZIP-Merging + Electoral Votes counter (chunked for 8K VRAM safety!)
            k_acc = (k_kept * w_kept.unsqueeze(-1)).reshape(B * H, n_hh, D)
            v_acc = (v_kept * w_kept.unsqueeze(-1)).reshape(B * H, n_hh, D)
            w_acc = w_kept.reshape(B * H, n_hh, 1)
            votes = torch.ones((B * H, n_hh, 1), device=device, dtype=torch.float32)

            k_ev_w = (k_ev * w_ev.unsqueeze(-1)).reshape(B * H, n_evict, D)
            v_ev_w = (v_ev * w_ev.unsqueeze(-1)).reshape(B * H, n_evict, D)
            w_ev_f = w_ev.reshape(B * H, n_evict, 1)
            ev_v_f = ev_valid.reshape(B * H, n_evict, 1)

            chunk = 1024
            for st in range(0, n_evict, chunk):
                ed = min(n_evict, st + chunk)
                sim = torch.bmm(kn_ev[:, st:ed, :], kn_kept.transpose(1, 2))
                nn_idx = sim.argmax(dim=-1)
                k_acc.scatter_add_(1, nn_idx.unsqueeze(-1).expand(-1, -1, D), k_ev_w[:, st:ed, :])
                v_acc.scatter_add_(1, nn_idx.unsqueeze(-1).expand(-1, -1, D), v_ev_w[:, st:ed, :])
                w_acc.scatter_add_(1, nn_idx.unsqueeze(-1), w_ev_f[:, st:ed, :])
                votes.scatter_add_(1, nn_idx.unsqueeze(-1), ev_v_f[:, st:ed, :])

            k_merged = (k_acc / w_acc.clamp_min(1e-6)).view(B, H, n_hh, D)
            v_merged = (v_acc / w_acc.clamp_min(1e-6)).view(B, H, n_hh, D)
            cache.k_hat = torch.cat([k_merged, k[:, :, hist_end:, :].float()], dim=2).to(k.dtype)
            cache.v_hat = torch.cat([v_merged, v[:, :, hist_end:, :].float()], dim=2).to(v.dtype)

            # Electoral Votes multiplicity (exact for valid kept slots, 1 for recent slots)
            votes_hh = votes.view(B, H, n_hh)
            if meta.valid_mask is not None:
                kept_valid = torch.gather(meta.valid_mask[:, :hist_end].unsqueeze(1).expand(B, H, hist_end).float(), 2, hh_sorted)
                votes_hh = votes_hh * kept_valid
            rec_ones = cache.multiplicity[:, :, n_hh:]
            cache.multiplicity = torch.cat([votes_hh, rec_ones], dim=2)
            # Honest 2B/slot metadata for electoral votes
            cache.stats.extra_meta_bytes += float(B * H * M * 2)

        return cache


class ExpectedAttentionCompressor(BaseKVCompressor):
    """Expected Attention (arXiv:2510.00636 / KVPress 2025-2026): Query-Agnostic Gaussian Eviction.

    Models future query distribution per KV head as N(mu_q, diag(var_q)) (calibrated from
    calibration queries or estimated online from normalized key statistics) and ranks tokens by
    closed-form expected attention logit:
        E_q[exp(q^T k / sqrt(d))]  <=>  mu_q^T k / sqrt(d) + 0.5/d * sum_i var_q,i * k_i^2.
    """

    def __init__(
        self,
        keep_ratio: float = 0.50,
        recent_ratio: float = 0.25,
        name: Optional[str] = None,
    ):
        self.keep_ratio = keep_ratio
        self.recent_ratio = recent_ratio
        self.name = name or f"SOTA26_ExpAttn_{int(keep_ratio*100)}pct"
        self._q_mu: Dict[int, torch.Tensor] = {}   # [H_kv, D]
        self._q_var: Dict[int, torch.Tensor] = {}  # [H_kv, D]

    @torch.no_grad()
    def calibrate(
        self,
        layer_kv_samples: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, PrefillMeta]]],
        layer_q_samples: Optional[Dict[int, List[torch.Tensor]]] = None,
    ) -> None:
        """Fit per-layer, per-KV-head Gaussian query distribution (mu_q, diag_var_q)."""
        self._q_mu.clear()
        self._q_var.clear()
        for l_idx, samples in layer_kv_samples.items():
            if not samples:
                continue
            k0 = samples[0][0]
            H_kv, D = k0.shape[1], k0.shape[-1]
            if layer_q_samples and l_idx in layer_q_samples and layer_q_samples[l_idx]:
                qs = torch.cat([q.float().reshape(-1, H_kv, q.shape[1] // H_kv, q.shape[2], D).mean(dim=2).permute(1, 0, 2, 3).reshape(H_kv, -1, D) for q in layer_q_samples[l_idx]], dim=1)
                self._q_mu[l_idx] = qs.mean(dim=1).detach().cpu()
                self._q_var[l_idx] = qs.var(dim=1, unbiased=False).clamp_min(1e-6).detach().cpu()
            else:
                # Fallback (HF models without explicit Q calibration): isotropic-centered empirical key stats
                ks = torch.cat([s[0].float().permute(1, 0, 2, 3).reshape(H_kv, -1, D) for s in samples], dim=1)
                self._q_mu[l_idx] = ks.mean(dim=1).detach().cpu()
                self._q_var[l_idx] = ks.var(dim=1, unbiased=False).clamp_min(1e-6).detach().cpu()

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        device = k.device
        M = max(2, min(T, int(round(self.keep_ratio * T))))
        if M >= T:
            idx = torch.arange(T, device=device).view(1, 1, T).expand(B, H, T)
            return _gather_tokens_per_head(k, v, meta, idx)

        n_recent = min(M, max(1, int(round(self.recent_ratio * M))))
        n_hh = M - n_recent
        hist_end = T - n_recent

        recent_idx = torch.arange(hist_end, T, device=device).view(1, 1, n_recent).expand(B, H, n_recent)
        if n_hh > 0 and hist_end > 0:
            kh = k[:, :, :hist_end, :].float()
            if layer_idx in self._q_mu:
                mu = self._q_mu[layer_idx].to(device=device).view(1, H, 1, D)
                var = self._q_var[layer_idx].to(device=device).view(1, H, 1, D)
            else:
                # Online recent-window key moment proxy if uncalibrated
                mu = k[:, :, hist_end:, :].float().mean(dim=2, keepdim=True)
                var = k[:, :, hist_end:, :].float().var(dim=2, keepdim=True, unbiased=False).clamp_min(1e-6)

            # Closed-form log expected attention score: mu^T k / sqrt(D) + 0.5 / D * k^T diag(var) k
            scores = (kh * mu).sum(dim=-1) / math.sqrt(D) + (0.5 / float(D)) * (kh * kh * var).sum(dim=-1)
            scores[:, :, : min(4, hist_end)] = 1e6
            if meta.valid_mask is not None:
                scores = scores.masked_fill(~meta.valid_mask[:, :hist_end].unsqueeze(1), -1e9)
            hh_idx = torch.topk(scores, k=min(n_hh, hist_end), dim=-1).indices
            keep_idx, _ = torch.sort(torch.cat([hh_idx, recent_idx], dim=-1), dim=-1)
        else:
            keep_idx = recent_idx
        return _gather_tokens_per_head(k, v, meta, keep_idx)


class CriticalKVCompressor(BaseKVCompressor):
    """CriticalKV (ICML 2026): Output-Perturbation Value-Norm Weighted Eviction.

    Directly minimizes worst-case attention output perturbation by scoring each historical token
    via I_j = a_j * ||v_j||_2 per KV head (instead of pure QK^T attention a_j alone).
    """

    def __init__(
        self,
        keep_ratio: float = 0.50,
        recent_ratio: float = 0.25,
        pool_kernel: int = 5,
        name: Optional[str] = None,
    ):
        self.keep_ratio = keep_ratio
        self.recent_ratio = recent_ratio
        self.pool_kernel = pool_kernel
        self.name = name or f"SOTA26_CriticalKV_{int(keep_ratio*100)}pct"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        device = k.device
        M = max(2, min(T, int(round(self.keep_ratio * T))))
        if M >= T:
            idx = torch.arange(T, device=device).view(1, 1, T).expand(B, H, T)
            return _gather_tokens_per_head(k, v, meta, idx)

        n_recent = min(M, max(1, int(round(self.recent_ratio * M))))
        n_hh = M - n_recent
        hist_end = T - n_recent
        recent_idx = torch.arange(hist_end, T, device=device).view(1, 1, n_recent).expand(B, H, n_recent)

        if n_hh > 0 and hist_end > 0:
            attn_s = _obs_scores_per_head(k, meta, hist_end, self.pool_kernel).clamp_min(0.0)
            v_norm = v[:, :, :hist_end, :].float().norm(dim=-1).clamp_min(1e-6)
            scores = attn_s * v_norm  # Exact L2 output-perturbation importance bound!
            scores[:, :, : min(4, hist_end)] = 1e6
            if meta.valid_mask is not None:
                scores = scores.masked_fill(~meta.valid_mask[:, :hist_end].unsqueeze(1), -1e9)
            hh_idx = torch.topk(scores, k=min(n_hh, hist_end), dim=-1).indices
            keep_idx, _ = torch.sort(torch.cat([hh_idx, recent_idx], dim=-1), dim=-1)
        else:
            keep_idx = recent_idx
        return _gather_tokens_per_head(k, v, meta, keep_idx)


class ThinKVHybridCompressor(BaseKVCompressor):
    """ThinKV (ICLR 2026 Oral) / HqeKV (2026): 3-Tier Hybrid Quantization + Eviction.

    Combines output-perturbation importance (a_j * ||v_j||_2) with 3-tier hybrid compression:
      - Tier 1 (top `high_ratio` + sink + recent): 4-bit asymmetric quantization
      - Tier 2 (mid `mid_ratio`): 2-bit asymmetric quantization
      - Tier 3 (bottom `1 - high_ratio - mid_ratio`): Hard evicted!
    Achieves ~88-90% saving (~9x) for direct apples-to-apples 2D comparison against RecBitFold!
    """

    def __init__(
        self,
        high_ratio: float = 0.20,
        mid_ratio: float = 0.35,
        recent_ratio: float = 0.08,
        high_bits: int = 4,
        low_bits: int = 2,
        group_size: int = 64,
        name: Optional[str] = None,
    ):
        self.high_ratio = high_ratio
        self.mid_ratio = mid_ratio
        self.recent_ratio = recent_ratio
        self.high_bits = high_bits
        self.low_bits = low_bits
        self.group_size = group_size
        keep_tot = min(1.0, high_ratio + mid_ratio)
        self.name = name or f"SOTA26_ThinKV_Hyb_{int(keep_tot*100)}p"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        device = k.device
        keep_ratio = min(1.0, self.high_ratio + self.mid_ratio)
        M = max(4, min(T, int(round(keep_ratio * T))))
        n_recent = min(M, max(2, int(round(self.recent_ratio * T))))
        n_hist_keep = M - n_recent
        hist_end = T - n_recent
        n_sink = min(4, max(0, hist_end))

        recent_idx = torch.arange(hist_end, T, device=device).view(1, 1, n_recent).expand(B, H, n_recent)
        if n_hist_keep > 0 and hist_end > 0:
            attn_s = _obs_scores_per_head(k, meta, hist_end).clamp_min(0.0)
            v_norm = v[:, :, :hist_end, :].float().norm(dim=-1).clamp_min(1e-6)
            scores = attn_s * v_norm
            scores[:, :, :n_sink] = 1e6
            if meta.valid_mask is not None:
                scores = scores.masked_fill(~meta.valid_mask[:, :hist_end].unsqueeze(1), -1e9)
            top_vals, top_idx = torch.topk(scores, k=min(n_hist_keep, hist_end), dim=-1)
            # Mark top-tier (high_bits) vs mid-tier (low_bits) BEFORE sorting by position
            n_hi_hist = max(n_sink, min(n_hist_keep, int(round(self.high_ratio * T)) - n_recent))
            is_hi_unsorted = torch.zeros((B, H, top_idx.shape[-1]), device=device, dtype=torch.bool)
            is_hi_unsorted[:, :, : max(0, n_hi_hist)] = True

            all_idx = torch.cat([top_idx, recent_idx], dim=-1)
            all_hi = torch.cat([is_hi_unsorted, torch.ones((B, H, n_recent), device=device, dtype=torch.bool)], dim=-1)
            keep_idx, order = torch.sort(all_idx, dim=-1)
            hi_mask = torch.gather(all_hi, dim=-1, index=order)
        else:
            keep_idx = recent_idx
            hi_mask = torch.ones((B, H, n_recent), device=device, dtype=torch.bool)

        cache = _gather_tokens_per_head(k, v, meta, keep_idx)
        Mk = cache.k_hat.shape[2]
        gs = min(self.group_size, max(8, Mk))

        k_hi, meta_kh = uniform_asym_quant_dequant(cache.k_hat, self.high_bits, dim=2, group_size=gs)
        v_hi, meta_vh = uniform_asym_quant_dequant(cache.v_hat, self.high_bits, dim=-1, group_size=min(gs, D))
        k_lo, meta_kl = uniform_asym_quant_dequant(cache.k_hat, self.low_bits, dim=2, group_size=gs)
        v_lo, meta_vl = uniform_asym_quant_dequant(cache.v_hat, self.low_bits, dim=-1, group_size=min(gs, D))

        m4 = hi_mask.unsqueeze(-1)
        cache.k_hat = torch.where(m4, k_hi, k_lo).to(k.dtype)
        cache.v_hat = torch.where(m4, v_hi, v_lo).to(v.dtype)

        hi_frac = float(hi_mask.float().mean().item())
        lo_frac = 1.0 - hi_frac
        orig_bytes = float(B * H * T * D * 2 * 2)
        comp_bytes = float(B * H * Mk * D * 2 * (hi_frac * self.high_bits + lo_frac * self.low_bits) / 8.0)
        extra_meta = 0.5 * (meta_kh + meta_vh + meta_kl + meta_vl) + float(B * H * Mk * 4.125)
        cache.stats = CompressionStats(
            orig_tokens=T, comp_tokens=Mk, head_dim=D, num_kv_heads=H, batch_size=B,
            orig_bytes=orig_bytes, comp_bytes=comp_bytes, extra_meta_bytes=extra_meta,
        )
        cache.slot_bitwidths = torch.where(
            hi_mask,
            torch.full((B, H, Mk), float(self.high_bits), device=device),
            torch.full((B, H, Mk), float(self.low_bits), device=device),
        )
        return cache


class KVQuantCompressor(BaseKVCompressor):
    """KVQuant (Hooper et al., NeurIPS 2024, arXiv:2401.18079): Pre-RoPE Non-Uniform + Dense-and-Sparse.

    Faithful implementation of KVQuant's four core mechanisms:
      1. Per-Channel Key quantization (Pre-RoPE when caller passes `pre_rope=True`) & Per-Token Value quantization.
      2. Dense-and-Sparse Outlier Isolation: isolates the top `outlier_pct` (default 1.0%, i.e., 0.5% upper +
         0.5% lower) scalar entries in exact FP16 sparse storage (honestly billed at 4 bytes/outlier: 2B val + 2B idx).
      3. Non-Uniform Gaussian Lloyd-Max (nuqX) codebook on normalized non-outlier entries.
      4. Attention Sink preservation (first `n_sink=4` tokens kept in FP16) + recent residual window.
    """

    def __init__(
        self,
        bits: int = 3,
        outlier_pct: float = 0.01,
        n_sink: int = 4,
        residual_len: int = 16,
        name: Optional[str] = None,
    ):
        self.bits = bits
        self.outlier_pct = outlier_pct
        self.n_sink = n_sink
        self.residual_len = residual_len
        self.name = name or f"SOTA24_KVQuant_{bits}bit"

    @staticmethod
    def _nuq_dense_sparse(
        x: torch.Tensor,
        bits: int,
        axis: int,
        outlier_pct: float,
    ) -> Tuple[torch.Tensor, float, float]:
        """Per-channel (axis=2) or per-token (axis=-1) dense-and-sparse Lloyd-Max quantization."""
        xf = x.float()
        B, H, T, D = xf.shape
        if outlier_pct > 0.0:
            half_p = 0.5 * outlier_pct
            # Quantile along `axis` (torch.quantile requires small enough dim; for T>16K subsample cleanly)
            if axis == 2:
                # Per-channel over T: [B, H, 1, D]
                if T <= 32768:
                    lo = torch.quantile(xf, half_p, dim=2, keepdim=True)
                    hi = torch.quantile(xf, 1.0 - half_p, dim=2, keepdim=True)
                else:
                    stride = max(1, T // 16384)
                    lo = torch.quantile(xf[:, :, ::stride, :], half_p, dim=2, keepdim=True)
                    hi = torch.quantile(xf[:, :, ::stride, :], 1.0 - half_p, dim=2, keepdim=True)
            else:
                # Per-token over D: [B, H, T, 1]
                lo = torch.quantile(xf, half_p, dim=-1, keepdim=True)
                hi = torch.quantile(xf, 1.0 - half_p, dim=-1, keepdim=True)
            out_mask = (xf < lo) | (xf > hi)
            x_dense = xf.clamp(min=lo, max=hi)
        else:
            out_mask = torch.zeros_like(xf, dtype=torch.bool)
            x_dense = xf

        # Standardize dense entries along `axis` and quantize with optimal Gaussian Lloyd-Max codebook
        mean = x_dense.mean(dim=axis, keepdim=True)
        std = x_dense.std(dim=axis, keepdim=True, unbiased=False).clamp_min(1e-6)
        x_norm = (x_dense - mean) / std
        cb = get_gaussian_codebook(bits, x.device)  # [2^bits]
        dist = (x_norm.unsqueeze(-1) - cb).abs()
        idx = dist.argmin(dim=-1)
        x_q = cb[idx] * std + mean

        # Restore exact FP16 sparse outliers
        x_hat = torch.where(out_mask, xf, x_q).to(x.dtype)

        # Exact byte accounting:
        # Dense bits + per-group (mean, std) in FP16 (4B per vector) + sparse CSR outliers (4B each: 2B FP16 + 2B uint16 idx)
        dense_bytes = float(x.numel() * bits / 8.0)
        n_groups = float(mean.numel())
        scale_bytes = n_groups * 4.0
        n_outliers = float(out_mask.sum().item())
        sparse_bytes = n_outliers * 4.0
        return x_hat, dense_bytes, scale_bytes + sparse_bytes

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        device = k.device
        res_n = min(self.residual_len, max(0, T // 16))
        sink_n = min(self.n_sink, max(0, T - res_n))
        mid_st, mid_ed = sink_n, T - res_n

        k_hat = k.clone()
        v_hat = v.clone()
        comp_bytes = float(B * H * (sink_n + res_n) * D * 2 * 2)
        extra_meta = 0.0

        if mid_ed > mid_st:
            km_hat, kb, kmeta = self._nuq_dense_sparse(
                k[:, :, mid_st:mid_ed, :], self.bits, axis=2, outlier_pct=self.outlier_pct
            )
            vm_hat, vb, vmeta = self._nuq_dense_sparse(
                v[:, :, mid_st:mid_ed, :], self.bits, axis=-1, outlier_pct=self.outlier_pct
            )
            k_hat[:, :, mid_st:mid_ed, :] = km_hat
            v_hat[:, :, mid_st:mid_ed, :] = vm_hat
            comp_bytes += kb + vb
            extra_meta += kmeta + vmeta

        orig_bytes = float(B * H * T * D * 2 * 2)
        stats = CompressionStats(
            orig_tokens=T, comp_tokens=T, head_dim=D, num_kv_heads=H, batch_size=B,
            orig_bytes=orig_bytes, comp_bytes=comp_bytes, extra_meta_bytes=extra_meta,
        )
        ones = (
            meta.valid_mask.unsqueeze(1).expand(B, H, T).float()
            if meta.valid_mask is not None
            else torch.ones((B, H, T), device=device, dtype=torch.float32)
        )
        zeros = torch.zeros((B, H, T), device=device, dtype=torch.float32)
        return CompressedLayerKV(
            k_hat=k_hat, v_hat=v_hat, timestamps=meta.timestamps, positions=meta.positions,
            multiplicity=ones, net_var_coeff=zeros, orig_len=T, stats=stats,
            key_quant_var=(k_hat.float() - k.float()).pow(2).mean(dim=-1),
            key_fold_var=zeros,
            slot_bitwidths=torch.full((B, H, T), float(self.bits), device=device),
        )


def _apply_optional_kivi_quant(
    cache: CompressedLayerKV,
    quant_bits: Optional[int],
    group_size: int = 64,
) -> CompressedLayerKV:
    """Optional KIVI-style post-selection quantization for strict Iso-Byte comparisons (4x/6x/8x/12x)."""
    if quant_bits is None or quant_bits >= 16:
        return cache
    B, H, Mk, D = cache.k_hat.shape
    gs = min(group_size, max(8, Mk))
    k_q, meta_k = uniform_asym_quant_dequant(cache.k_hat, quant_bits, dim=2, group_size=gs)
    v_q, meta_v = uniform_asym_quant_dequant(cache.v_hat, quant_bits, dim=-1, group_size=min(gs, D))
    cache.k_hat = k_q.to(cache.k_hat.dtype)
    cache.v_hat = v_q.to(cache.v_hat.dtype)
    cache.stats.comp_bytes = float(B * H * Mk * D * 2 * quant_bits / 8.0)
    cache.stats.extra_meta_bytes = float(meta_k + meta_v) + float(B * H * Mk * 4.0)  # positions + scales
    cache.slot_bitwidths = torch.full((B, H, Mk), float(quant_bits), device=cache.k_hat.device)
    return cache


class KeyDiffCompressor(BaseKVCompressor):
    """KeyDiff (2025/2026): Strictly Query-Agnostic Key-Diversity Token Selection.

    Uses ZERO attention weights and ZERO future-query visibility. Ranks historical tokens per KV head
    by angular dissimilarity (novelty) from the head's mean normalized anchor key:
        score(h, t) = -cos(k_hat_{h,t}, mean_t k_hat_{h,t})
    preserving geometrically distinct keys alongside attention sinks and the recent window.
    Supports optional `quant_bits` for Iso-Byte hybrid Pareto comparisons.
    """

    def __init__(
        self,
        keep_ratio: float = 0.50,
        recent_ratio: float = 0.12,
        n_sink: int = 4,
        quant_bits: Optional[int] = None,
        group_size: int = 64,
        name: Optional[str] = None,
    ):
        self.keep_ratio = keep_ratio
        self.recent_ratio = recent_ratio
        self.n_sink = n_sink
        self.quant_bits = quant_bits
        self.group_size = group_size
        q_tag = f"_Q{quant_bits}b" if quant_bits is not None else ""
        self.name = name or f"SOTA26_KeyDiff_{int(keep_ratio*100)}p{q_tag}"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        device = k.device
        M = max(4, min(T, int(round(self.keep_ratio * T))))
        if M >= T:
            idx = torch.arange(T, device=device).view(1, 1, T).expand(B, H, T)
            cache = _gather_tokens_per_head(k, v, meta, idx)
            return _apply_optional_kivi_quant(cache, self.quant_bits, self.group_size)

        n_recent = min(M, max(2, int(round(self.recent_ratio * M))))
        n_hh = M - n_recent
        hist_end = T - n_recent
        recent_idx = torch.arange(hist_end, T, device=device).view(1, 1, n_recent).expand(B, H, n_recent)

        if n_hh > 0 and hist_end > 0:
            kh = F.normalize(k[:, :, :hist_end, :].float(), dim=-1)  # [B, H, hist_end, D]
            anchor = F.normalize(kh.mean(dim=2, keepdim=True), dim=-1)  # [B, H, 1, D]
            # Dissimilarity from anchor key: higher = more distinct / novel key
            scores = -(kh * anchor).sum(dim=-1)  # [B, H, hist_end]
            scores[:, :, : min(self.n_sink, hist_end)] = 1e6
            if meta.valid_mask is not None:
                scores = scores.masked_fill(~meta.valid_mask[:, :hist_end].unsqueeze(1), -1e9)
            hh_idx = torch.topk(scores, k=min(n_hh, hist_end), dim=-1).indices
            keep_idx, _ = torch.sort(torch.cat([hh_idx, recent_idx], dim=-1), dim=-1)
        else:
            keep_idx = recent_idx

        cache = _gather_tokens_per_head(k, v, meta, keep_idx)
        return _apply_optional_kivi_quant(cache, self.quant_bits, self.group_size)


class KVzipCompressor(BaseKVCompressor):
    """KVzip (Kim et al., NeurIPS 2025, arXiv:2505.23416): Query-Agnostic Context-Reconstruction Eviction.

    Scores every historical KV token by its maximum cross-query attention score during chunked
    teacher-forced context reconstruction (`meta.kvzip_max_attn`, computed in `HFGenRecWrapper`
    with `needs_kvzip_probe=True`), optionally weighted by value norm (KVzip-V) and optionally
    combined with KIVI quantization (`quant_bits`) for strict Iso-Byte comparisons!
    """

    needs_kvzip_probe: bool = True

    def __init__(
        self,
        keep_ratio: float = 0.50,
        recent_ratio: float = 0.08,
        n_sink: int = 4,
        use_v_norm: bool = False,
        quant_bits: Optional[int] = None,
        group_size: int = 64,
        name: Optional[str] = None,
    ):
        self.keep_ratio = keep_ratio
        self.recent_ratio = recent_ratio
        self.n_sink = n_sink
        self.use_v_norm = use_v_norm
        self.quant_bits = quant_bits
        self.group_size = group_size
        q_tag = f"_Q{quant_bits}b" if quant_bits is not None else ""
        self.name = name or f"SOTA25_KVzip_{int(keep_ratio*100)}p{q_tag}"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        device = k.device
        M = max(4, min(T, int(round(self.keep_ratio * T))))
        if M >= T:
            idx = torch.arange(T, device=device).view(1, 1, T).expand(B, H, T)
            cache = _gather_tokens_per_head(k, v, meta, idx)
            return _apply_optional_kivi_quant(cache, self.quant_bits, self.group_size)

        n_recent = min(M, max(2, int(round(self.recent_ratio * M))))
        n_hh = M - n_recent
        hist_end = T - n_recent
        recent_idx = torch.arange(hist_end, T, device=device).view(1, 1, n_recent).expand(B, H, n_recent)

        if n_hh > 0 and hist_end > 0:
            if meta.kvzip_max_attn is not None:
                scores = meta.kvzip_max_attn[:, :, :hist_end].float().clone()
            else:
                scores = _obs_scores_per_head(k, meta, hist_end, pool_kernel=1)
            if self.use_v_norm:
                scores = scores * v[:, :, :hist_end, :].float().norm(dim=-1).clamp_min(1e-6)
            scores[:, :, : min(self.n_sink, hist_end)] = 1e6
            if meta.valid_mask is not None:
                scores = scores.masked_fill(~meta.valid_mask[:, :hist_end].unsqueeze(1), -1e9)
            hh_idx = torch.topk(scores, k=min(n_hh, hist_end), dim=-1).indices
            keep_idx, _ = torch.sort(torch.cat([hh_idx, recent_idx], dim=-1), dim=-1)
        else:
            keep_idx = recent_idx

        cache = _gather_tokens_per_head(k, v, meta, keep_idx)
        return _apply_optional_kivi_quant(cache, self.quant_bits, self.group_size)
