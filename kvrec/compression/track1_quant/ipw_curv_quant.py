"""Track 1 Proposed Method: IPW-CurvBitPlane (Popularity-Whitened Geometry +
Unified Softmax/HSTU-SiLU Analytical Curvature Debiasing + RD-Optimal Bit-Planes).

Core Innovations (all cleanly toggleable for ICML ablations!):
1. `use_ipw_geometry`:
   - Item-Cluster Prototype Residual Centering (strips static head-dominated mean before quant).
   - Randomized Orthogonal Hadamard Rotation (offline-fusible into W_Q/W_K for HSTU!).
   - Inverse-Popularity Weighted (IPW) Non-Uniform Lloyd-Max Codebooks calibrated with
     w_i ~ p(item_i)^(-ipw_gamma) to preserve dense resolution inside the long-tail manifold.
2. `use_curv_debias`:
   - Stores 1 FP16 scalar Key quantization noise variance per block (`var_block_size`) and
     sets `net_var_coeff = -sigma_quant^2`, activating Unified 2nd-Order Curvature Debiasing
     for BOTH Softmax AND unnormalized HSTU Pointwise SiLU!
3. `use_bitplane_mixed`:
   - Progressive Base + Residual Bit-Planes driven by zero-cost RecSys-native priority score:
       omega_t = alpha * (-log p(item_t)) + beta * recency(t) + gamma * action_weight(a_t)
   - Base Plane (`base_bits`, e.g., 2-3 bits) covers 100% of tokens.
   - Residual Plane (`+res_bits`, e.g., +2-3 bits quantizing the base residual) upgrades the
     top `res_ratio` high-entropy/long-tail/recent/strong-action tokens without irregular packing!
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
)
from kvrec.compression.track1_quant.utils import (
    codebook_quant_dequant,
    fit_weighted_lloyd_max_1d,
    get_gaussian_codebook,
    random_orthogonal_hadamard,
)


@dataclass
class IPWCurvConfig:
    base_bits: int = 3
    res_bits: int = 3                 # Progressive residual bits added to top `res_ratio` tokens
    res_ratio: float = 0.25           # Fraction of tokens getting Residual Plane (avg ~3.75 bits!)
    ipw_gamma: float = 0.75           # Inverse-popularity calibration exponent w ~ p^(-gamma)
    use_ipw_geometry: bool = True     # Prototype centering + rotation + IPW Lloyd-Max codebook
    use_cluster_center: bool = True   # Subtract per-cluster static prototype before quantizing
    use_curv_debias: bool = True      # Unified Softmax & HSTU-SiLU analytical curvature debiasing
    use_bitplane_mixed: bool = True   # Progressive Base + Residual allocation
    var_block_size: int = 16          # Store 1 FP16 variance scalar per block of tokens
    # RecSys-native priority weights for Residual Bit-Plane allocation
    alpha_tail: float = 0.45          # Weight on self-information -log p(item)
    beta_recency: float = 0.35        # Weight on exponential temporal recency
    gamma_action: float = 0.20        # Weight on action strength (purchase > cart > click)
    recency_decay: float = 4.0        # Exponential decay rate over normalized history [0, 1]
    seed: int = 2026


def compute_recsys_importance(meta: PrefillMeta, cfg: IPWCurvConfig) -> torch.Tensor:
    """Zero-cost RecSys-native token importance score omega_t: [B, T] in [0, 1]."""
    B, T = meta.item_ids.shape
    device = meta.item_ids.device

    # 1) Self-information / Long-tail rarity: -log p(item_t)
    if meta.item_probs is not None:
        probs = meta.item_probs.to(device=device, dtype=torch.float32)
        p_tok = probs[meta.item_ids.clamp(0, probs.numel() - 1)].clamp_min(1e-9)
        self_info = -torch.log(p_tok)
        si_min = self_info.amin(dim=-1, keepdim=True)
        si_max = self_info.amax(dim=-1, keepdim=True)
        tail_score = (self_info - si_min) / (si_max - si_min).clamp_min(1e-6)
    else:
        tail_score = torch.zeros((B, T), device=device, dtype=torch.float32)

    # 2) Temporal recency weight: exp(-lambda * (1 - pos/T))
    pos_norm = torch.linspace(0.0, 1.0, T, device=device, dtype=torch.float32).unsqueeze(0).expand(B, T)
    recency_score = torch.exp(-cfg.recency_decay * (1.0 - pos_norm))

    # 3) Action strength (click=0 -> 0.0, cart=1 -> 0.5, purchase=2 -> 1.0)
    action_score = (meta.actions.float() / 2.0).clamp(0.0, 1.0)

    score = cfg.alpha_tail * tail_score + cfg.beta_recency * recency_score + cfg.gamma_action * action_score
    if meta.valid_mask is not None:
        score = score.masked_fill(~meta.valid_mask, -1e9)
    return score


class IPWCurvBitPlaneCompressor(BaseKVCompressor):
    """Our Track 1 Prototype: Popularity-Whitened + Curvature-Debiased Bit-Plane KV Quantizer."""

    def __init__(self, cfg: IPWCurvConfig, name: Optional[str] = None):
        self.cfg = cfg
        eff_avg = cfg.base_bits + (cfg.res_ratio * cfg.res_bits if cfg.use_bitplane_mixed else 0.0)
        self.name = name or f"T1_Ours_IPWCurv_{eff_avg:.2f}b"
        self._rot_cache: Dict[tuple, torch.Tensor] = {}
        # Calibrated per-layer codebooks & optional cluster prototypes
        self._k_base_cb: Dict[int, torch.Tensor] = {}
        self._v_base_cb: Dict[int, torch.Tensor] = {}
        self._k_res_cb: Dict[int, torch.Tensor] = {}
        self._v_res_cb: Dict[int, torch.Tensor] = {}
        self._k_cluster_mu: Dict[int, torch.Tensor] = {}  # [H, num_clusters, D]
        self._v_cluster_mu: Dict[int, torch.Tensor] = {}

    def _get_rot(self, layer_idx: int, d: int, device: torch.device) -> torch.Tensor:
        key = (layer_idx, d, str(device))
        if key not in self._rot_cache:
            self._rot_cache[key] = random_orthogonal_hadamard(
                d, self.cfg.seed + layer_idx * 41, device
            )
        return self._rot_cache[key]

    @torch.no_grad()
    def calibrate(
        self,
        layer_kv_samples: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, PrefillMeta]]],
    ) -> None:
        """Fast 1-pass Inverse-Popularity Weighted (IPW) calibration of prototypes & codebooks."""
        if not self.cfg.use_ipw_geometry:
            return

        for l_idx, samples in layer_kv_samples.items():
            if not samples:
                continue
            k0, v0, meta0 = samples[0]
            device = k0.device
            H, D = k0.shape[1], k0.shape[3]
            R = self._get_rot(l_idx, D, device)

            # Step 1: Fit optional IPW cluster prototypes in rotated space
            if self.cfg.use_cluster_center and meta0.item_clusters is not None:
                n_cl = int(meta0.item_clusters.max().item()) + 1
                k_sum = torch.zeros((H, n_cl, D), device=device, dtype=torch.float32)
                v_sum = torch.zeros((H, n_cl, D), device=device, dtype=torch.float32)
                w_cnt = torch.zeros((1, n_cl, 1), device=device, dtype=torch.float32)

                for k, v, meta in samples:
                    B, _, T, _ = k.shape
                    kr = torch.matmul(k.float(), R)
                    vr = torch.matmul(v.float(), R)
                    cl_map = meta.item_clusters.to(device)
                    c_ids = cl_map[meta.item_ids.clamp(0, cl_map.numel() - 1)]  # [B, T]
                    if meta.item_probs is not None:
                        pr = meta.item_probs.to(device=device, dtype=torch.float32)
                        tok_w = pr[meta.item_ids.clamp(0, pr.numel() - 1)].clamp_min(1e-7).pow(-self.cfg.ipw_gamma)
                    else:
                        tok_w = torch.ones((B, T), device=device, dtype=torch.float32)
                    if meta.valid_mask is not None:
                        tok_w = tok_w * meta.valid_mask.float()

                    # Accumulate per cluster
                    flat_c = c_ids.reshape(-1)
                    flat_w = tok_w.reshape(-1)
                    kr_f = kr.permute(1, 0, 2, 3).reshape(H, -1, D)
                    vr_f = vr.permute(1, 0, 2, 3).reshape(H, -1, D)

                    idx_exp = flat_c.view(1, -1, 1).expand(H, -1, D)
                    k_sum.scatter_add_(1, idx_exp, kr_f * flat_w.view(1, -1, 1))
                    v_sum.scatter_add_(1, idx_exp, vr_f * flat_w.view(1, -1, 1))
                    w_cnt.scatter_add_(1, flat_c.view(1, -1, 1), flat_w.view(1, -1, 1))

                self._k_cluster_mu[l_idx] = k_sum / w_cnt.clamp_min(1e-6)
                self._v_cluster_mu[l_idx] = v_sum / w_cnt.clamp_min(1e-6)

            # Step 2: Fit IPW-weighted Lloyd-Max 1D codebooks on RMS-normalized rotated residuals
            kn_list, vn_list, w_list = [], [], []
            kr_res_list, vr_res_list, wr_list = [], [], []

            for k, v, meta in samples:
                B, _, T, _ = k.shape
                kr = torch.matmul(k.float(), R)
                vr = torch.matmul(v.float(), R)
                if l_idx in self._k_cluster_mu and meta.item_clusters is not None:
                    cl_map = meta.item_clusters.to(device)
                    c_ids = cl_map[meta.item_ids.clamp(0, cl_map.numel() - 1)]  # [B, T]
                    k_mu = self._k_cluster_mu[l_idx][:, c_ids, :].permute(1, 0, 2, 3)  # [B, H, T, D]
                    v_mu = self._v_cluster_mu[l_idx][:, c_ids, :].permute(1, 0, 2, 3)
                    kr = kr - k_mu
                    vr = vr - v_mu

                k_rms = kr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                v_rms = vr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                kn = kr / k_rms
                vn = vr / v_rms

                if meta.item_probs is not None:
                    pr = meta.item_probs.to(device=device, dtype=torch.float32)
                    tok_w = pr[meta.item_ids.clamp(0, pr.numel() - 1)].clamp_min(1e-7).pow(-self.cfg.ipw_gamma)
                else:
                    tok_w = torch.ones((B, T), device=device, dtype=torch.float32)
                if meta.valid_mask is not None:
                    tok_w = tok_w * meta.valid_mask.float()
                w_exp = tok_w.view(B, 1, T, 1).expand_as(kn)

                kn_list.append(kn.reshape(-1))
                vn_list.append(vn.reshape(-1))
                w_list.append(w_exp.reshape(-1))

            all_kn = torch.cat(kn_list)
            all_vn = torch.cat(vn_list)
            all_w = torch.cat(w_list)

            k_cb = fit_weighted_lloyd_max_1d(all_kn, all_w, self.cfg.base_bits)
            v_cb = fit_weighted_lloyd_max_1d(all_vn, all_w, self.cfg.base_bits)
            self._k_base_cb[l_idx] = k_cb
            self._v_base_cb[l_idx] = v_cb

            # Step 3: Fit residual plane codebooks if bit-plane mixed precision enabled
            if self.cfg.use_bitplane_mixed and self.cfg.res_bits > 0:
                k_bounds = 0.5 * (k_cb[:-1] + k_cb[1:])
                v_bounds = 0.5 * (v_cb[:-1] + v_cb[1:])
                k_res = all_kn - k_cb[torch.bucketize(all_kn, k_bounds)]
                v_res = all_vn - v_cb[torch.bucketize(all_vn, v_bounds)]
                kr_rms = k_res.pow(2).mean().sqrt().clamp_min(1e-7)
                vr_rms = v_res.pow(2).mean().sqrt().clamp_min(1e-7)
                self._k_res_cb[l_idx] = fit_weighted_lloyd_max_1d(k_res / kr_rms, all_w, self.cfg.res_bits)
                self._v_res_cb[l_idx] = fit_weighted_lloyd_max_1d(v_res / vr_rms, all_w, self.cfg.res_bits)

    def compress_layer(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: PrefillMeta,
        override_res_mask: Optional[torch.Tensor] = None,
    ) -> CompressedLayerKV:
        """Compress one layer with optional external `override_res_mask` [B, T] (used by Joint Synergy!)."""
        B, H, T, D = k.shape
        device = k.device
        cfg = self.cfg

        if cfg.use_ipw_geometry:
            R = self._get_rot(layer_idx, D, device)
            kr = torch.matmul(k.float(), R)
            vr = torch.matmul(v.float(), R)
        else:
            R = None
            kr = k.float()
            vr = v.float()

        # Optional static item-cluster prototype subtraction (shared across all users!)
        k_mu = None
        v_mu = None
        if cfg.use_ipw_geometry and cfg.use_cluster_center and layer_idx in self._k_cluster_mu and meta.item_clusters is not None:
            cl_map = meta.item_clusters.to(device)
            c_ids = cl_map[meta.item_ids.clamp(0, cl_map.numel() - 1)]
            k_mu = self._k_cluster_mu[layer_idx][:, c_ids, :].permute(1, 0, 2, 3)
            v_mu = self._v_cluster_mu[layer_idx][:, c_ids, :].permute(1, 0, 2, 3)
            kr = kr - k_mu
            vr = vr - v_mu

        # Base Plane Quantization (exact norm-preserving radial scale eliminates Lloyd-Max shrinkage!)
        k_cb = self._k_base_cb.get(layer_idx, get_gaussian_codebook(cfg.base_bits, device))
        v_cb = self._v_base_cb.get(layer_idx, get_gaussian_codebook(cfg.base_bits, device))
        kr_hat, km = codebook_quant_dequant(kr, k_cb, unbiased_radial_scale=True)
        vr_hat, vm = codebook_quant_dequant(vr, v_cb, unbiased_radial_scale=True)

        extra_meta = km + vm
        total_k_bits = float(B * H * T * D * cfg.base_bits)
        total_v_bits = float(B * H * T * D * cfg.base_bits)
        slot_bits = torch.full((B, H, T), float(cfg.base_bits), device=device)

        # Progressive Residual Refinement Plane (Base + Res)
        if cfg.use_bitplane_mixed and cfg.res_bits > 0 and (cfg.res_ratio > 0 or override_res_mask is not None):
            if override_res_mask is not None:
                res_mask = override_res_mask.bool()  # [B, T]
            else:
                imp = compute_recsys_importance(meta, cfg)  # [B, T]
                k_keep = max(1, int(round(cfg.res_ratio * T)))
                top_idx = torch.topk(imp, k=k_keep, dim=-1).indices  # [B, k_keep]
                res_mask = torch.zeros((B, T), device=device, dtype=torch.bool)
                res_mask.scatter_(1, top_idx, True)

            res_mask_4d = res_mask.view(B, 1, T, 1)
            k_res_true = kr - kr_hat
            v_res_true = vr - vr_hat

            k_res_cb = self._k_res_cb.get(layer_idx, get_gaussian_codebook(cfg.res_bits, device))
            v_res_cb = self._v_res_cb.get(layer_idx, get_gaussian_codebook(cfg.res_bits, device))
            k_res_hat, krm = codebook_quant_dequant(k_res_true, k_res_cb)
            v_res_hat, vrm = codebook_quant_dequant(v_res_true, v_res_cb)

            kr_hat = torch.where(res_mask_4d, kr_hat + k_res_hat, kr_hat)
            vr_hat = torch.where(res_mask_4d, vr_hat + v_res_hat, vr_hat)

            n_res = int(res_mask.sum().item())
            total_k_bits += float(n_res * H * D * cfg.res_bits)
            total_v_bits += float(n_res * H * D * cfg.res_bits)
            # Only pay residual norm metadata (2B * 2 for K+V) on flagged residual slots!
            extra_meta += float(n_res * H * 4)
            # + 1 bit/token residency bitmap
            extra_meta += float(B * T) / 8.0
            slot_bits = torch.where(res_mask.view(B, 1, T), slot_bits + float(cfg.res_bits), slot_bits)

        # Restore prototypes & inverse rotation
        if k_mu is not None:
            kr_hat = kr_hat + k_mu
            vr_hat = vr_hat + v_mu
        if R is not None:
            k_hat = torch.matmul(kr_hat, R.transpose(-2, -1)).to(k.dtype)
            v_hat = torch.matmul(vr_hat, R.transpose(-2, -1)).to(v.dtype)
        else:
            k_hat = kr_hat.to(k.dtype)
            v_hat = vr_hat.to(v.dtype)

        # Compute exact orthogonal key quantization noise variance sigma_perp^2!
        # Note: for norm-preserved k_hat, k_hat = cos(theta)*k + k_perp, where only k_perp
        # generates isotropic additive variance; projecting out parallel shrinkage avoids over-debiasing!
        kf = k.float()
        khf = k_hat.float()
        k_norm2 = kf.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-7)
        proj_coeff = (khf * kf).sum(dim=-1, keepdim=True) / k_norm2
        k_perp_err = khf - proj_coeff * kf
        raw_k_var = k_perp_err.pow(2).mean(dim=-1)  # [B, H, T] pure orthogonal noise variance!
        if cfg.use_curv_debias:
            bs = max(1, cfg.var_block_size)
            if bs > 1 and T >= bs:
                # Block-averaged variance reduces metadata by `bs`x (1 FP16 per block!)
                pad = (bs - (T % bs)) % bs
                v_pad = torch.cat([raw_k_var, raw_k_var[..., -1:].expand(B, H, pad)], dim=-1) if pad > 0 else raw_k_var
                nb = v_pad.shape[-1] // bs
                blk_var = v_pad.view(B, H, nb, bs).mean(dim=-1, keepdim=True).expand(B, H, nb, bs).reshape(B, H, nb * bs)
                k_var_stored = blk_var[..., :T]
                extra_meta += float(B * H * nb * 2)  # 1 FP16 per block
            else:
                k_var_stored = raw_k_var
                extra_meta += float(B * H * T * 2)
            net_var_coeff = -k_var_stored
        else:
            net_var_coeff = torch.zeros_like(raw_k_var)

        orig_bytes = float(B * H * T * D * 2 * 2)
        comp_bytes = (total_k_bits + total_v_bits) / 8.0

        stats = CompressionStats(
            orig_tokens=T,
            comp_tokens=T,
            head_dim=D,
            num_kv_heads=H,
            batch_size=B,
            orig_bytes=orig_bytes,
            comp_bytes=comp_bytes,
            extra_meta_bytes=extra_meta,
        )
        mult = torch.ones((B, H, T), device=device, dtype=torch.float32)
        if meta.valid_mask is not None:
            mult = mult * meta.valid_mask.unsqueeze(1).float()
        return CompressedLayerKV(
            k_hat=k_hat,
            v_hat=v_hat,
            timestamps=meta.timestamps,
            positions=meta.positions,
            multiplicity=mult,
            net_var_coeff=net_var_coeff,
            orig_len=T,
            stats=stats,
            key_quant_var=raw_k_var,
            key_fold_var=torch.zeros_like(raw_k_var),
            slot_bitwidths=slot_bits,
        )
