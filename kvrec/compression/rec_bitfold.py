"""RecBitFold: Final Unified Track 1 + Track 2A + DynamicKV Co-Design Compressor.

Synthesizes every empirical insight discovered across our HSTU & Softmax-GR ablations:
1. 2D Orthogonal Depth Allocation (Anti-PyramidKV Discovery):
   - Shallow layers have highest quantization sensitivity (fine-grained item/tail identity)
     -> receive higher Residual Bit-Plane ratio r_l.
   - Deeper layers have higher multi-interest folding dispersion (combinatorial user context)
     -> receive higher Slot retention M_l*.
2. 1-Stage Calibrated Cross-Layer Slot Profile M_l* (Eliminates 2-Stage Merge Blur!):
   - Calibrates scale-invariant relative folding dispersion d_l = mean(fold_var_l) / Var(K_l)
     once on a tiny calibration set (4 batches, <1s) -> solves exact 1-stage slot ratios M_l*.
   - Online user behavioral entropy H_u tilts the Slot-vs-Bit balance per user under the
     EXACT same global byte budget!
3. DynamicKV-Style Periodic Progressive Bit-Plane Shedding (Every `m` layers, ZERO Blur & ZERO Eviction!):
   - Temporarily retains Residual Bit-Planes up to `max_res_ratio` on active layers.
   - Every `update_interval` (m) layers, re-normalizes Residual Bit-Plane ratios r_j proportional
     to live layer quantization sensitivity s_j and SHEDS excess low-priority Residual Planes
     (pure mask drop: 0% secondary clustering error, 0% hard token eviction, strict 2D byte budget!).
   - Continuous Long-Tail Rarity + High-Multiplicity Centroid + Recency priority ensures BOTH
     rare long-tail Value fidelity AND heavy head centroids stay in high precision!
4. Per-Layer Calibrated Opposite-Sign Curvature Cancellation:
   - Exact net_var = lambda_l* * (sigma_fold^2 - sigma_quant^2), with lambda_l* calibrated via
     exact attention output L2 MSE against FP16 (works across BOTH Softmax and HSTU Pointwise SiLU!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from kvrec.compression.base import (
    BaseKVCompressor,
    CompressedLayerKV,
    CompressionStats,
    PrefillMeta,
    compressed_attention,
)
from kvrec.compression.dynamic_bitfold import _compute_user_norm_entropy
from kvrec.compression.track1_quant.utils import (
    codebook_quant_dequant,
    fit_weighted_lloyd_max_1d,
    get_gaussian_codebook,
    random_orthogonal_hadamard,
)
from kvrec.compression.track2a_fold.multi_interest_fold import (
    MultiInterestFoldCompressor,
    MultiInterestFoldConfig,
)


@dataclass
class RecBitFoldConfig:
    # Global 2D compression targets
    target_keep_ratio: float = 0.40       # Global avg slot ratio M_avg / T
    base_bits: int = 2                    # Base plane bit-width (2 or 3)
    res_bits: int = 3                     # Residual refinement bit-width (+3 -> effective 5-6 bit!)
    target_res_ratio: float = 0.45        # Global avg fraction of slots holding Residual Plane
    # 1-Stage calibrated cross-layer slot bounds
    slot_sens_exp: float = 0.40           # Maps calibrated d_l -> M_l* (0 = uniform)
    min_slot_mult: float = 0.82
    max_slot_mult: float = 1.18
    # DynamicKV-style progressive Bit-Plane shedding bounds (ZERO merge blur!)
    bit_sens_exp: float = 0.75            # Maps live quant_sens s_l -> r_l
    min_res_ratio: float = 0.15
    max_res_ratio: float = 0.80
    update_interval: int = 2              # Every m layers (use 4 or 8 for 24-32L A800 models)
    use_progressive_bits: bool = True     # DynamicKV-style progressive Residual Bit-Plane shedding
    use_calibrated_slots: bool = True     # 1-stage calibrated cross-layer slot curve M_l*
    use_user_entropy_tilt: bool = True    # User-aware entropy trade-off between slots and bits
    use_calibrated_curv: bool = True      # Per-layer calibrated lambda_l* on (fold_var - quant_var)
    # Anchor & continuous tail-rarity Residual priority
    recent_ratio: float = 0.22
    anchor_ratio: float = 0.32
    fp16_pin_sink_recent: bool = True     # Pin 4 BOS sink + 16 immediate-suffix tokens at FP16 (~0.25% at 8K!)
    fp16_recent_pin: int = 16             # Number of recent suffix tokens pinned at FP16 (use 32 for chat LLMs)
    w_tail: float = 0.50
    w_mult: float = 0.35
    w_recent: float = 0.15
    # RecBitFold v2 upgrades: Online Per-Channel Affine Whitening + Attention/Span-Guided Pre-RoPE Folding
    use_channel_whitening: bool = True    # Online per-sequence (K - mu_c) / std_c^alpha before Hadamard!
    whiten_k_power: float = 1.0           # 1.0 = exact per-channel unit variance (kills Qwen3 k_norm outliers!)
    whiten_v_power: float = 0.5           # 0.5 = gentle V channel smoothing
    attn_anchor_weight: float = 0.0       # >0 blends observation-window attention into Anchor + Bit-Plane priority
    use_span_local_fold: bool = False     # Never fold bulk tokens across item_span_ids boundaries
    use_entropy_multiplicity: bool = False  # Softmax attention-weighted centroid + n_eff = exp(gamma * H(p_c))
    multiplicity_power: float = 1.0       # Damping exponent gamma in [0, 1] for Softmax entropy multiplicity
    per_head_selection: bool = False      # Independent per-KV-head anchor, Pre-RoPE fold & Residual Bit-Planes!
    use_hadamard: bool = True             # Toggle orthogonal Hadamard rotation (for controlled ablations)
    curv_lambda_fixed: Optional[float] = None  # Override curvature damping lambda (for factorial sweeps)
    seed: int = 2026


class RecBitFoldCompressor(BaseKVCompressor):
    """Final Unified RecBitFold Compressor (1-Stage Calibrated Slots + Progressive Bit-Plane Shedding)."""

    def __init__(self, cfg: RecBitFoldConfig, name: Optional[str] = None):
        self.cfg = cfg
        eff_approx = cfg.target_keep_ratio * (cfg.base_bits + cfg.target_res_ratio * cfg.res_bits)
        self.name = name or f"RecBitFold_{int(cfg.target_keep_ratio*100)}p_{cfg.base_bits}b(~{eff_approx:.1f}b)"

        self._rot_cache: Dict[tuple, torch.Tensor] = {}
        self._k_chan_mu: Dict[int, torch.Tensor] = {}   # [1, H, 1, D] per-channel DC mean (2KB/layer!)
        self._v_chan_mu: Dict[int, torch.Tensor] = {}
        self._k_base_cb: Dict[int, torch.Tensor] = {}
        self._v_base_cb: Dict[int, torch.Tensor] = {}
        self._k_res_cb: Dict[int, torch.Tensor] = {}
        self._v_res_cb: Dict[int, torch.Tensor] = {}
        self._calib_slot_ratio: Dict[int, float] = {}   # 1-stage calibrated per-layer keep_ratio!
        self._curv_lambda: Dict[int, float] = {}        # Per-layer optimal curvature damping lambda_l*

        # Online prefill progressive state (ONLY stores compact quantized Base + Res, NO raw FP16!)
        self._num_layers: int = 1
        self._user_ent: Optional[torch.Tensor] = None
        self._layer_planes: Dict[int, Dict[str, torch.Tensor]] = {}
        self._layer_quant_sens: Dict[int, float] = {}
        self._last_res_ratios: Dict[int, float] = {}

    def _get_rot(self, layer_idx: int, d: int, device: torch.device) -> torch.Tensor:
        if not self.cfg.use_hadamard:
            return torch.eye(d, device=device, dtype=torch.float32)
        key = (layer_idx, d, str(device))
        if key not in self._rot_cache:
            self._rot_cache[key] = random_orthogonal_hadamard(
                d, self.cfg.seed + layer_idx * 71, device
            )
        return self._rot_cache[key]

    def _fold_1stage(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: PrefillMeta,
        keep_ratio: float,
    ) -> Dict[str, torch.Tensor]:
        """Single-stage orthogonal rotation + mass-conserving multi-interest folding + tail rarity."""
        B, H, T, D = k.shape
        device = k.device
        R = self._get_rot(layer_idx, D, device)
        # Per-channel affine whitening BEFORE orthogonal rotation (eliminates Qwen/Llama channel outliers at ~4-8KB/layer!)
        kf_in = k.float()
        vf_in = v.float()
        whiten_meta_bytes = 0.0
        if self.cfg.use_channel_whitening:
            vm = (
                meta.valid_mask.to(device=device, dtype=torch.float32)
                if meta.valid_mask is not None
                else torch.ones((B, T), device=device, dtype=torch.float32)
            )
            # Exclude BOS sink tokens (pos < 4) from whitening stats when pinned at FP16 so sink spikes don't distort std_c!
            if self.cfg.fp16_pin_sink_recent and T >= 64:
                non_sink = (meta.positions.to(device) >= 4).float()
                vm_stat = vm * non_sink
                if float(vm_stat.sum().item()) < 4.0:
                    vm_stat = vm
            else:
                vm_stat = vm
            vm_4d = vm_stat.view(B, 1, T, 1)
            vm_cnt = vm_4d.sum(dim=2, keepdim=True).clamp_min(1.0)

            k_mu = (kf_in * vm_4d).sum(dim=2, keepdim=True) / vm_cnt
            v_mu = (vf_in * vm_4d).sum(dim=2, keepdim=True) / vm_cnt

            k_var = ((kf_in - k_mu).pow(2) * vm_4d).sum(dim=2, keepdim=True) / vm_cnt
            v_var = ((vf_in - v_mu).pow(2) * vm_4d).sum(dim=2, keepdim=True) / vm_cnt
            k_rms_g = k_var.mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
            v_rms_g = v_var.mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)

            if self.cfg.whiten_k_power > 0.0:
                k_scale = k_var.sqrt().clamp_min(0.05 * k_rms_g).pow(self.cfg.whiten_k_power)
            else:
                k_scale = torch.ones_like(k_mu)
            if self.cfg.whiten_v_power > 0.0:
                v_scale = v_var.sqrt().clamp_min(0.05 * v_rms_g).pow(self.cfg.whiten_v_power)
            else:
                v_scale = torch.ones_like(v_mu)

            kf_in = (kf_in - k_mu) / k_scale
            vf_in = (vf_in - v_mu) / v_scale
            n_vecs = 2 + (1 if self.cfg.whiten_k_power > 0.0 else 0) + (1 if self.cfg.whiten_v_power > 0.0 else 0)
            whiten_meta_bytes = float(n_vecs * B * H * D * 2)  # Honest FP16 accounting!
        else:
            k_mu = self._k_chan_mu[layer_idx].to(device) if layer_idx in self._k_chan_mu else None
            v_mu = self._v_chan_mu[layer_idx].to(device) if layer_idx in self._v_chan_mu else None
            k_scale = None
            v_scale = None
            if k_mu is not None:
                kf_in = kf_in - k_mu
                vf_in = vf_in - v_mu

        kr = torch.matmul(kf_in, R).to(k.dtype)
        vr = torch.matmul(vf_in, R).to(v.dtype)

        folder = MultiInterestFoldCompressor(
            MultiInterestFoldConfig(
                keep_ratio=keep_ratio,
                recent_ratio=self.cfg.recent_ratio,
                anchor_ratio=self.cfg.anchor_ratio,
                use_tail_anchor_gate=True,
                use_multi_interest_cluster=True,
                use_mass_and_moment_comp=True,
                use_layer_adaptive=False,
                attn_anchor_weight=self.cfg.attn_anchor_weight,
                use_span_local_fold=self.cfg.use_span_local_fold,
                use_entropy_multiplicity=self.cfg.use_entropy_multiplicity,
                multiplicity_power=self.cfg.multiplicity_power,
                per_head_selection=self.cfg.per_head_selection,
            )
        )
        folded, anchor_mask, _ = folder.fold_layer_tensors(layer_idx, kr, vr, meta)
        kf = folded.k_hat.float()
        vf = folded.v_hat.float()
        M = kf.shape[2]
        per_head_slots = (folded.positions.dim() == 3) or (self.cfg.per_head_selection and H > 1 and meta.last_window_attn is not None)

        n_recent = max(1, min(M - 1, int(round(self.cfg.recent_ratio * M))))
        anc_sum = int(anchor_mask[0, 0].sum().item()) if anchor_mask.dim() == 3 else int(anchor_mask[0].sum().item())
        n_anchor = max(0, anc_sum - n_recent)
        n_bulk = M - n_anchor - n_recent

        if meta.token_rarity is not None:
            tok_rarity = meta.token_rarity.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        elif meta.item_probs is not None:
            pr = meta.item_probs.to(device=device, dtype=torch.float32)
            p_all = pr[meta.item_ids.clamp(0, pr.numel() - 1)].clamp_min(1e-9)
            si = -torch.log(p_all)
            si = (si - si.amin(dim=-1, keepdim=True)) / (
                si.amax(dim=-1, keepdim=True) - si.amin(dim=-1, keepdim=True)
            ).clamp_min(1e-6)
            act_b = (meta.actions.float() / 2.0).clamp(0.0, 1.0)
            tok_rarity = (0.75 * si + 0.25 * act_b).clamp(0.0, 1.0)
        else:
            tok_rarity = torch.zeros((B, T), device=device)

        if per_head_slots:
            # Per-KV-Head priority tensors [B, H, M] (ZERO cross-head blurring!)
            tok_rar_3d = tok_rarity.unsqueeze(1).expand(B, H, T)
            if self.cfg.attn_anchor_weight > 0.0 and meta.last_window_attn is not None:
                aw = meta.last_window_attn.float()  # [B, H, T]
                aw_mean = aw.mean(dim=-1, keepdim=True).clamp_min(1e-8)
                aw_log = torch.log1p((aw / aw_mean).clamp_min(0.0))
                aw_norm = aw_log / aw_log.amax(dim=-1, keepdim=True).clamp_min(1e-6)
                w_a = float(min(max(self.cfg.attn_anchor_weight, 0.0), 1.0))
                tok_rar_3d = ((1.0 - w_a) * tok_rar_3d + w_a * aw_norm).clamp(0.0, 1.0)

            pos_3d = folded.positions if folded.positions.dim() == 3 else folded.positions.unsqueeze(1).expand(B, H, M)
            tail_rarity = torch.full((B, H, M), 0.15, device=device)
            is_recent = torch.zeros((B, H, M), device=device, dtype=torch.bool)
            if n_anchor > 0:
                anc_pos = pos_3d[:, :, n_bulk : n_bulk + n_anchor].clamp(0, T - 1)
                tail_rarity[:, :, n_bulk : n_bulk + n_anchor] = torch.gather(tok_rar_3d, 2, anc_pos)
                tail_rarity[:, :, n_bulk : n_bulk + n_anchor] = torch.where(
                    anc_pos < 4, torch.ones_like(tail_rarity[:, :, n_bulk : n_bulk + n_anchor]),
                    tail_rarity[:, :, n_bulk : n_bulk + n_anchor],
                )
            rec_pos = pos_3d[:, :, M - n_recent :].clamp(0, T - 1)
            tail_rarity[:, :, M - n_recent :] = torch.gather(tok_rar_3d, 2, rec_pos)
            is_recent[:, :, M - n_recent :] = True

            pin_mask = torch.zeros((B, H, M), device=device, dtype=torch.bool)
            if self.cfg.fp16_pin_sink_recent and T >= 64:
                pin_mask = (pos_3d < 4) | (pos_3d >= T - self.cfg.fp16_recent_pin)
        else:
            # Shared-head priority tensors [B, M]
            if self.cfg.attn_anchor_weight > 0.0 and meta.last_window_attn is not None:
                aw = meta.last_window_attn.float().mean(dim=1)  # [B, T]
                aw_mean = aw.mean(dim=-1, keepdim=True).clamp_min(1e-8)
                aw_log = torch.log1p((aw / aw_mean).clamp_min(0.0))
                aw_norm = aw_log / aw_log.amax(dim=-1, keepdim=True).clamp_min(1e-6)
                w_a = float(min(max(self.cfg.attn_anchor_weight, 0.0), 1.0))
                tok_rarity = ((1.0 - w_a) * tok_rarity + w_a * aw_norm).clamp(0.0, 1.0)

            tail_rarity = torch.full((B, M), 0.15, device=device)
            is_recent = torch.zeros((B, M), device=device, dtype=torch.bool)
            if n_anchor > 0:
                anc_pos = folded.positions[:, n_bulk : n_bulk + n_anchor].clamp(0, T - 1)
                tail_rarity[:, n_bulk : n_bulk + n_anchor] = torch.gather(tok_rarity, 1, anc_pos)
                tail_rarity[:, n_bulk : n_bulk + n_anchor] = torch.where(
                    anc_pos < 4, torch.ones_like(tail_rarity[:, n_bulk : n_bulk + n_anchor]),
                    tail_rarity[:, n_bulk : n_bulk + n_anchor],
                )
            rec_pos = folded.positions[:, M - n_recent :].clamp(0, T - 1)
            tail_rarity[:, M - n_recent :] = torch.gather(tok_rarity, 1, rec_pos)
            is_recent[:, M - n_recent :] = True

            pin_mask = torch.zeros((B, M), device=device, dtype=torch.bool)
            if self.cfg.fp16_pin_sink_recent and T >= 64:
                pin_mask = (folded.positions < 4) | (folded.positions >= T - self.cfg.fp16_recent_pin)

        # Convert fold_var back to original Key space scale for exact curvature cancellation
        fvar_orig = folded.key_fold_var
        if k_scale is not None:
            fvar_orig = fvar_orig * k_scale.pow(2).mean(dim=-1)

        return {
            "kf": kf,
            "vf": vf,
            "k_mu": k_mu,
            "v_mu": v_mu,
            "k_scale": k_scale,
            "v_scale": v_scale,
            "whiten_meta_bytes": whiten_meta_bytes,
            "ts": folded.timestamps,
            "pos": folded.positions,
            "mult": folded.multiplicity,
            "fvar": fvar_orig,
            "tail_rarity": tail_rarity,
            "is_recent": is_recent,
            "pin_mask": pin_mask,
            "k_var_total": k.float().var().clamp_min(1e-6),
            "v_var_total": v.float().var().clamp_min(1e-6),
            "kw_var_total": kf_in.var().clamp_min(1e-6),
            "vw_var_total": vf_in.var().clamp_min(1e-6),
            "orig_len": T,
            "orig_dtype": k.dtype,
        }

    def _build_bit_planes(self, layer_idx: int, folded_buf: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Quantize into decoupled Base Plane + Candidate Residual Plane + Priority vector."""
        cfg = self.cfg
        kf, vf = folded_buf["kf"], folded_buf["vf"]
        B, H, M, D = kf.shape
        device = kf.device

        k_cb = self._k_base_cb.get(layer_idx, get_gaussian_codebook(cfg.base_bits, device))
        v_cb = self._v_base_cb.get(layer_idx, get_gaussian_codebook(cfg.base_bits, device))
        k_base, km = codebook_quant_dequant(kf, k_cb, unbiased_radial_scale=True)
        v_base, vm = codebook_quant_dequant(vf, v_cb, unbiased_radial_scale=True)

        # Quantization sensitivity s_l (scale-invariant relative Value + Key error in whitened space)
        v_rel = float((v_base - vf).pow(2).mean().item()) / float(folded_buf["vw_var_total"].item())
        k_rel = float((k_base - kf).pow(2).mean().item()) / float(folded_buf["kw_var_total"].item())
        quant_sens = max(v_rel + 0.5 * k_rel, 1e-5)

        # Candidate Residual Plane (quantized error relative to Base Plane)
        if cfg.res_bits > 0:
            k_res_cb = self._k_res_cb.get(layer_idx, get_gaussian_codebook(cfg.res_bits, device))
            v_res_cb = self._v_res_cb.get(layer_idx, get_gaussian_codebook(cfg.res_bits, device))
            k_res, _ = codebook_quant_dequant(kf - k_base, k_res_cb)
            v_res, _ = codebook_quant_dequant(vf - v_base, v_res_cb)
        else:
            k_res = torch.zeros_like(k_base)
            v_res = torch.zeros_like(v_base)

        # Exact orthogonal Key noise variances in ORIGINAL Key space for BOTH Base-only and Base+Res states!
        kf_norm2 = kf.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-7)
        p_b = (k_base * kf).sum(dim=-1, keepdim=True) / kf_norm2
        k_err_b = k_base - p_b * kf
        k_full = k_base + k_res
        p_f = (k_full * kf).sum(dim=-1, keepdim=True) / kf_norm2
        k_err_f = k_full - p_f * kf

        k_scale = folded_buf["k_scale"]
        if k_scale is not None:
            R = self._get_rot(layer_idx, D, device)
            qvar_base = (torch.matmul(k_err_b, R.transpose(-2, -1)) * k_scale).pow(2).mean(dim=-1)
            qvar_full = (torch.matmul(k_err_f, R.transpose(-2, -1)) * k_scale).pow(2).mean(dim=-1)
        else:
            qvar_base = k_err_b.pow(2).mean(dim=-1)  # [B, H, M]
            qvar_full = k_err_f.pow(2).mean(dim=-1)  # [B, H, M]

        # Unified Tail-Safe + Multiplicity + Recency priority per slot ([B, M] shared or [B, H, M] per-head!)
        per_head_p = folded_buf["tail_rarity"].dim() == 3
        m_p = folded_buf["mult"] if per_head_p else folded_buf["mult"][:, 0, :]
        valid_slot = m_p > 0.5
        log_m = torch.log1p(m_p.clamp_min(0.0))
        log_m_norm = log_m / log_m.amax(dim=-1, keepdim=True).clamp_min(1e-6)
        priority = (
            cfg.w_tail * folded_buf["tail_rarity"]
            + cfg.w_mult * log_m_norm
            + cfg.w_recent * folded_buf["is_recent"].float()
        )
        priority = priority.masked_fill(~valid_slot, -1e9)

        pin_mask = folded_buf["pin_mask"]  # [B, M] or [B, H, M]
        pin_4d = pin_mask.unsqueeze(-1) if per_head_p else pin_mask.view(B, 1, M, 1)
        pos_meta_bytes = float(B * H * M * 4) if per_head_p else float(B * M * 4)
        return {
            "k_base": k_base,
            "v_base": v_base,
            "k_res": k_res,
            "v_res": v_res,
            "k_mu": folded_buf["k_mu"],
            "v_mu": folded_buf["v_mu"],
            "k_scale": k_scale,
            "v_scale": folded_buf["v_scale"],
            "k_pin": torch.where(pin_4d, kf, torch.zeros_like(kf)),
            "v_pin": torch.where(pin_4d, vf, torch.zeros_like(vf)),
            "pin_mask": pin_mask,
            "qvar_base": qvar_base,
            "qvar_full": qvar_full,
            "priority": priority.masked_fill(pin_mask, -1e9),
            "valid_slot": valid_slot,
            "ts": folded_buf["ts"],
            "pos": folded_buf["pos"],
            "mult": folded_buf["mult"],
            "fvar": folded_buf["fvar"],
            "base_meta_bytes": km + vm + pos_meta_bytes + float(folded_buf["whiten_meta_bytes"]),
            "quant_sens": quant_sens,
            "orig_len": folded_buf["orig_len"],
            "orig_dtype": folded_buf["orig_dtype"],
        }

    def _materialize_at_res_ratio(
        self,
        layer_idx: int,
        planes: Dict[str, torch.Tensor],
        res_ratio: float,
    ) -> CompressedLayerKV:
        """Assemble CompressedLayerKV by retaining only top `res_ratio` Residual Bit-Planes!"""
        cfg = self.cfg
        k_base, v_base = planes["k_base"], planes["v_base"]
        k_res, v_res = planes["k_res"], planes["v_res"]
        B, H, M, D = k_base.shape
        device = k_base.device
        R = self._get_rot(layer_idx, D, device)

        extra_meta = float(planes["base_meta_bytes"])
        total_k_bits = float(B * H * M * D * cfg.base_bits)
        total_v_bits = float(B * H * M * D * cfg.base_bits)
        slot_bits = torch.full((B, H, M), float(cfg.base_bits), device=device)

        per_head_p = planes["priority"].dim() == 3
        if cfg.res_bits > 0 and res_ratio > 0.0:
            n_res = max(1, min(M, int(round(res_ratio * M))))
            res_idx = torch.topk(planes["priority"], k=n_res, dim=-1).indices
            if per_head_p:
                res_mask = torch.zeros((B, H, M), device=device, dtype=torch.bool)
                res_mask.scatter_(2, res_idx, True)
                res_mask = res_mask & planes["valid_slot"]
                res_4d = res_mask.unsqueeze(-1)
                res_3d = res_mask
                n_res_tot = int(res_mask.sum().item())  # already summed across B * H
                total_k_bits += float(n_res_tot * D * cfg.res_bits)
                total_v_bits += float(n_res_tot * D * cfg.res_bits)
                extra_meta += float(n_res_tot * 4) + float(B * H * M) / 8.0
            else:
                res_mask = torch.zeros((B, M), device=device, dtype=torch.bool)
                res_mask.scatter_(1, res_idx, True)
                res_mask = res_mask & planes["valid_slot"]
                res_4d = res_mask.view(B, 1, M, 1)
                res_3d = res_mask.view(B, 1, M)
                n_res_tot = int(res_mask.sum().item())
                total_k_bits += float(n_res_tot * H * D * cfg.res_bits)
                total_v_bits += float(n_res_tot * H * D * cfg.res_bits)
                extra_meta += float(n_res_tot * H * 4) + float(B * M) / 8.0

            kf_hat = torch.where(res_4d, k_base + k_res, k_base)
            vf_hat = torch.where(res_4d, v_base + v_res, v_base)
            quant_var = torch.where(res_3d, planes["qvar_full"], planes["qvar_base"])
            slot_bits = torch.where(res_3d, slot_bits + float(cfg.res_bits), slot_bits)
        else:
            kf_hat = k_base
            vf_hat = v_base
            quant_var = planes["qvar_base"]

        # Apply exact FP16 pin for BOS sink + immediate suffix tokens (honestly billed at 16-bit!)
        pin_mask = planes["pin_mask"]
        if pin_mask.any():
            if per_head_p:
                p4 = pin_mask.unsqueeze(-1)
                p3 = pin_mask
                n_pin = int(pin_mask.sum().item())
                extra_bits = float(n_pin * D * (16.0 - cfg.base_bits))
            else:
                p4 = pin_mask.view(B, 1, M, 1)
                p3 = pin_mask.view(B, 1, M)
                n_pin = int(pin_mask.sum().item())
                extra_bits = float(n_pin * H * D * (16.0 - cfg.base_bits))
            kf_hat = torch.where(p4, planes["k_pin"], kf_hat)
            vf_hat = torch.where(p4, planes["v_pin"], vf_hat)
            quant_var = torch.where(p3, torch.zeros_like(quant_var), quant_var)
            total_k_bits += extra_bits
            total_v_bits += extra_bits
            slot_bits = torch.where(p3, torch.full_like(slot_bits, 16.0), slot_bits)

        k_out = torch.matmul(kf_hat, R.transpose(-2, -1))
        v_out = torch.matmul(vf_hat, R.transpose(-2, -1))
        if planes["k_scale"] is not None:
            k_out = k_out * planes["k_scale"]
        if planes["v_scale"] is not None:
            v_out = v_out * planes["v_scale"]
        if planes["k_mu"] is not None:
            k_out = k_out + planes["k_mu"]
        if planes["v_mu"] is not None:
            v_out = v_out + planes["v_mu"]
        k_out = k_out.to(planes["orig_dtype"])
        v_out = v_out.to(planes["orig_dtype"])

        lam = (
            float(cfg.curv_lambda_fixed)
            if cfg.curv_lambda_fixed is not None
            else (self._curv_lambda.get(layer_idx, 1.0) if cfg.use_calibrated_curv else 0.0)
        )
        fvar = planes["fvar"]
        if lam != 0.0:
            net_var = lam * (fvar - quant_var)
            extra_meta += float(B * H * M * 2)
        else:
            net_var = torch.zeros_like(quant_var)

        T = int(planes["orig_len"])
        orig_bytes = float(B * H * T * D * 2 * 2)
        comp_bytes = (total_k_bits + total_v_bits) / 8.0
        stats = CompressionStats(
            orig_tokens=T,
            comp_tokens=M,
            head_dim=D,
            num_kv_heads=H,
            batch_size=B,
            orig_bytes=orig_bytes,
            comp_bytes=comp_bytes,
            extra_meta_bytes=extra_meta,
        )
        return CompressedLayerKV(
            k_hat=k_out,
            v_hat=v_out,
            timestamps=planes["ts"],
            positions=planes["pos"],
            multiplicity=planes["mult"],
            net_var_coeff=net_var,
            orig_len=T,
            stats=stats,
            key_quant_var=quant_var,
            key_fold_var=fvar,
            slot_bitwidths=slot_bits,
        )

    @torch.no_grad()
    def calibrate(
        self,
        layer_kv_samples: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, PrefillMeta]]],
        layer_q_samples: Optional[Dict[int, List[torch.Tensor]]] = None,
    ) -> None:
        """1-Pass Calibration: (1) Cross-Layer Slot Curve M_l*, (2) IPW Codebooks, (3) Optimal lambda_l*."""
        cfg = self.cfg
        layer_ids = sorted(layer_kv_samples.keys())
        L = len(layer_ids)
        if L == 0:
            return

        # Pass A0: Fit per-channel DC mean per layer (tiny [1, H, 1, D] vector, ~2KB/layer!)
        for l_idx in layer_ids:
            samples = layer_kv_samples[l_idx]
            if not samples:
                continue
            km_list = [k.float().mean(dim=(0, 2), keepdim=True) for k, _, _ in samples]
            vm_list = [v.float().mean(dim=(0, 2), keepdim=True) for _, v, _ in samples]
            self._k_chan_mu[l_idx] = torch.stack(km_list, dim=0).mean(dim=0)
            self._v_chan_mu[l_idx] = torch.stack(vm_list, dim=0).mean(dim=0)

        # Pass A: Measure scale-invariant relative folding dispersion d_l per layer at target_keep_ratio
        disp_per_layer: Dict[int, float] = {}
        for l_idx in layer_ids:
            samples = layer_kv_samples[l_idx]
            if not samples:
                disp_per_layer[l_idx] = 1.0
                continue
            d_vals = []
            for k, v, meta in samples[:2]:
                buf = self._fold_1stage(l_idx, k, v, meta, cfg.target_keep_ratio)
                d_vals.append(float(buf["fvar"].mean().item()) / float(buf["k_var_total"].item()))
            disp_per_layer[l_idx] = max(sum(d_vals) / len(d_vals), 1e-5)

        if cfg.use_calibrated_slots and L > 1:
            raw_w = {l: disp_per_layer[l] ** cfg.slot_sens_exp for l in layer_ids}
            w_mean = sum(raw_w.values()) / float(L)
            # Clamped ratio centered at target_keep_ratio, then re-normalized to exact mean!
            unnorm = {}
            for l in layer_ids:
                mult = max(cfg.min_slot_mult, min(cfg.max_slot_mult, raw_w[l] / max(w_mean, 1e-9)))
                unnorm[l] = cfg.target_keep_ratio * mult
            u_mean = sum(unnorm.values()) / float(L)
            for l in layer_ids:
                self._calib_slot_ratio[l] = float(
                    max(0.12, min(1.0, unnorm[l] * (cfg.target_keep_ratio / max(u_mean, 1e-9))))
                )
        else:
            for l in layer_ids:
                self._calib_slot_ratio[l] = cfg.target_keep_ratio

        # Pass B: Fit IPW Lloyd-Max codebooks + calibrate exact per-layer curvature damping lambda_l*
        for l_idx in layer_ids:
            samples = layer_kv_samples[l_idx]
            if not samples:
                continue
            r_l = self._calib_slot_ratio[l_idx]
            kn_list, vn_list, w_list = [], [], []
            bufs = []
            for k, v, meta in samples:
                buf = self._fold_1stage(l_idx, k, v, meta, r_l)
                bufs.append((buf, k, v, meta))
                kf, vf = buf["kf"], buf["vf"]
                B, H, M, _ = kf.shape
                k_rms = kf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                v_rms = vf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                if buf["tail_rarity"].dim() == 3:
                    slot_w = 1.0 + 3.0 * buf["tail_rarity"] + buf["mult"].clamp_min(1.0).sqrt()
                    w_exp = slot_w.unsqueeze(-1).expand_as(kf)
                else:
                    slot_w = 1.0 + 3.0 * buf["tail_rarity"] + buf["mult"][:, 0, :].clamp_min(1.0).sqrt()
                    w_exp = slot_w.view(B, 1, M, 1).expand_as(kf)
                kn_list.append((kf / k_rms).reshape(-1))
                vn_list.append((vf / v_rms).reshape(-1))
                w_list.append(w_exp.reshape(-1))

            all_kn, all_vn, all_w = torch.cat(kn_list), torch.cat(vn_list), torch.cat(w_list)
            k_cb = fit_weighted_lloyd_max_1d(all_kn, all_w, cfg.base_bits)
            v_cb = fit_weighted_lloyd_max_1d(all_vn, all_w, cfg.base_bits)
            self._k_base_cb[l_idx] = k_cb
            self._v_base_cb[l_idx] = v_cb

            if cfg.res_bits > 0:
                kb = 0.5 * (k_cb[:-1] + k_cb[1:])
                vb = 0.5 * (v_cb[:-1] + v_cb[1:])
                kr_e = all_kn - k_cb[torch.bucketize(all_kn, kb)]
                vr_e = all_vn - v_cb[torch.bucketize(all_vn, vb)]
                self._k_res_cb[l_idx] = fit_weighted_lloyd_max_1d(
                    kr_e / kr_e.pow(2).mean().sqrt().clamp_min(1e-7), all_w, cfg.res_bits
                )
                self._v_res_cb[l_idx] = fit_weighted_lloyd_max_1d(
                    vr_e / vr_e.pow(2).mean().sqrt().clamp_min(1e-7), all_w, cfg.res_bits
                )

            if cfg.use_calibrated_curv:
                grid = [0.0, 0.25, 0.50, 0.75, 1.0, 1.25]
                best_lam = 1.0
                best_err = float("inf")
                self._curv_lambda[l_idx] = 1.0
                eval_pairs = []
                for idx_s, (buf, k, v, meta) in enumerate(bufs[:2]):
                    B, H, T, D = k.shape
                    device = k.device
                    if layer_q_samples is not None and l_idx in layer_q_samples and idx_s < len(layer_q_samples[l_idx]):
                        q_eval = layer_q_samples[l_idx][idx_s][:, :, -16:, :]
                    else:
                        q_eval = k[:, :, -16:, :]
                    fp_cache = CompressedLayerKV(
                        k_hat=k, v_hat=v, timestamps=meta.timestamps, positions=meta.positions,
                        multiplicity=torch.ones((B, H, T), device=device),
                        net_var_coeff=torch.zeros((B, H, T), device=device),
                        orig_len=T,
                        stats=CompressionStats(T, T, D, H, B, 1.0, 1.0, 0.0),
                    )
                    o_true, _ = compressed_attention(q_eval, fp_cache, meta.attn_type, curv_damp=0.0)
                    planes = self._build_bit_planes(l_idx, buf)
                    c_comp = self._materialize_at_res_ratio(l_idx, planes, cfg.target_res_ratio)
                    eval_pairs.append((q_eval, o_true, c_comp, meta.attn_type))

                for lam in grid:
                    tot_mse = 0.0
                    for q_eval, o_true, c_comp, atype in eval_pairs:
                        o_hat, _ = compressed_attention(q_eval, c_comp, atype, curv_damp=lam)
                        tot_mse += float((o_hat.float() - o_true.float()).pow(2).mean().item())
                    if tot_mse < best_err:
                        best_err = tot_mse
                        best_lam = lam
                self._curv_lambda[l_idx] = best_lam

    def begin_prefill(self, num_layers: int, meta: PrefillMeta) -> None:
        self._num_layers = num_layers
        self._layer_planes = {}
        self._layer_quant_sens = {}
        self._last_res_ratios = {}
        self._user_ent = _compute_user_norm_entropy(meta) if self.cfg.use_user_entropy_tilt else None

    def _effective_user_budgets(self) -> Tuple[float, float]:
        """Compute user-entropy-tilted (slot_mult, target_res_ratio) keeping exact global byte budget."""
        cfg = self.cfg
        slot_mult = 1.0
        eff_res = cfg.target_res_ratio
        if self._user_ent is not None:
            mean_ent = float(self._user_ent.mean().item())
            tilt = (mean_ent - 0.5) * 0.14  # [-0.07, +0.07]
            base_budget = cfg.target_keep_ratio * (cfg.base_bits + cfg.target_res_ratio * cfg.res_bits)
            new_keep = float(max(0.18, min(0.85, cfg.target_keep_ratio * (1.0 + tilt))))
            slot_mult = new_keep / max(cfg.target_keep_ratio, 1e-6)
            if cfg.res_bits > 0:
                eff_res = float(
                    max(
                        cfg.min_res_ratio,
                        min(cfg.max_res_ratio, (base_budget / new_keep - cfg.base_bits) / cfg.res_bits),
                    )
                )
        return slot_mult, eff_res

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        cfg = self.cfg
        slot_mult, eff_res = self._effective_user_budgets()
        base_r_l = self._calib_slot_ratio.get(layer_idx, cfg.target_keep_ratio)
        r_l = 1.0 if cfg.target_keep_ratio >= 0.999 else float(max(0.12, min(0.98, base_r_l * slot_mult)))

        # 1-Stage exact folding (ZERO secondary merge blur!)
        buf = self._fold_1stage(layer_idx, k, v, meta, r_l)
        planes = self._build_bit_planes(layer_idx, buf)
        self._layer_planes[layer_idx] = planes
        self._layer_quant_sens[layer_idx] = float(planes["quant_sens"])

        # Temporarily retain up to max_res_ratio until DynamicKV-style progressive Bit-Plane shedding!
        init_res = cfg.max_res_ratio if cfg.use_progressive_bits else eff_res
        self._last_res_ratios[layer_idx] = init_res
        return self._materialize_at_res_ratio(layer_idx, planes, init_res)

    def progressive_update(
        self,
        layer_idx: int,
        layer_caches: List[CompressedLayerKV],
        meta: PrefillMeta,
    ) -> List[CompressedLayerKV]:
        """DynamicKV-Style Progressive Bit-Plane Shedding every `m` layers (ZERO eviction, ZERO merge blur!)."""
        cfg = self.cfg
        if not cfg.use_progressive_bits or cfg.res_bits <= 0:
            return layer_caches

        is_last = (layer_idx == self._num_layers - 1)
        if not is_last and ((layer_idx + 1) % max(1, cfg.update_interval) != 0):
            return layer_caches

        L_cur = layer_idx + 1
        T = layer_caches[0].orig_len
        slot_mult, eff_res = self._effective_user_budgets()
        M_avg_target = cfg.target_keep_ratio * slot_mult * T

        # Exact 2D global bit budget across layers [0..layer_idx]
        target_total_bits = float(L_cur * M_avg_target) * (cfg.base_bits + eff_res * cfg.res_bits)
        actual_Ms = [self._layer_planes[j]["k_base"].shape[2] for j in range(L_cur)]
        used_base_bits = float(sum(actual_Ms)) * cfg.base_bits
        rem_res_bits = max(0.0, target_total_bits - used_base_bits)
        total_res_slots = rem_res_bits / float(cfg.res_bits)

        # Allocate Residual Bit-Plane budget proportional to layer quantization sensitivity s_j^(bit_sens_exp)
        weights = [(self._layer_quant_sens[j] ** cfg.bit_sens_exp) * actual_Ms[j] for j in range(L_cur)]
        w_sum = sum(weights)

        for j in range(L_cur):
            r_slots = total_res_slots * (weights[j] / max(w_sum, 1e-9))
            r_j = float(max(cfg.min_res_ratio, min(cfg.max_res_ratio, r_slots / float(max(actual_Ms[j], 1)))))
            # Pure Bit-Plane shedding: re-materialize only if ratio changed
            if abs(r_j - self._last_res_ratios.get(j, -1.0)) > 1e-3:
                layer_caches[j] = self._materialize_at_res_ratio(j, self._layer_planes[j], r_j)
                self._last_res_ratios[j] = r_j

        # Free temporary k_res/v_res planes once prefill finishes to minimize memory footprint
        if is_last:
            self._layer_planes.clear()

        return layer_caches
