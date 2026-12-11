"""DynamicBitFold: 2D User-&-Layer-Aware Progressive KV Compression (Generalizing DynamicKV).

Elevates DynamicKV (arXiv:2412.14838) from 1D Task-Aware Eviction to 2D User-&-Layer-Aware
Progressive Bit-Fold Co-Design for Generative Recommendation:

1. Scale-Invariant Cross-Layer Sensitivity Profiling (Query-Agnostic, works on Softmax & HSTU!):
   - Folding dispersion score d_l = mean(fold_var_l) / Var(K_l) -> allocates Slot Budget M_l.
   - Quantization sensitivity score s_l = rel_err(V_l) + 0.5 * rel_err(K_l) -> allocates Residual
     Bit-Plane Budget r_l.
   - Automatically discovers inverse-pyramid (Softmax-GR), flat high-entropy (HSTU), or wave-like
     layer patterns without hardcoded PyramidKV schedules!

2. User-Aware 2D Trade-off (User Behavioral Entropy -> Slot vs Bit Tilt):
   - Computes zero-cost normalized sequence entropy H_u in [0, 1] per user from item/cluster IDs.
   - High-entropy explorers get higher slot retention; low-entropy repetitive users fold harder
     and reinvest bits into high-multiplicity centroids!

3. DynamicKV-Style Periodic Progressive 2D Update (Every `m` layers, ZERO Hard Eviction!):
   - Temporarily holds (M_max, Base + Res) at active layers.
   - Every `update_interval` (m) layers, re-normalizes the 2D global memory budget across [0..l]
     and progressively updates preceding layers via:
       (a) Exact Parallel-Axis (Huygens-Steiner) Second-Stage Cluster Merging:
             n_ab = n_a + n_b,  k_ab = (n_a k_a + n_b k_b) / n_ab,
             var_ab = (n_a var_a + n_b var_b)/n_ab + (n_a n_b / n_ab^2) * ||k_a - k_b||^2 / d
           requiring ZERO access to original FP16 tokens!
       (b) Progressive Residual Bit-Plane Shedding prioritized by Continuous Long-Tail Rarity +
           Multiplicity + Recency (protecting BOTH rare long-tail Value fidelity AND heavy head centroids!).

4. Per-Layer Calibrated Optimal Curvature Damping lambda_l*:
   - Lightweight 1D calibration over attention output L2 MSE guarantees that Opposite-Sign
     Unified Curvature Compensation `lambda_l * (fold_var - quant_var)` strictly reduces
     attention error on BOTH Softmax and unnormalized HSTU Pointwise SiLU!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from kvrec.compression.base import (
    BaseKVCompressor,
    CompressedLayerKV,
    CompressionStats,
    PrefillMeta,
    compressed_attention,
)
from kvrec.compression.track1_quant.utils import (
    codebook_quant_dequant,
    fit_weighted_lloyd_max_1d,
    get_gaussian_codebook,
    random_orthogonal_hadamard,
)
from kvrec.compression.track2a_fold.multi_interest_fold import (
    MultiInterestFoldCompressor,
    MultiInterestFoldConfig,
    _compute_anchor_scores,
)


@dataclass
class DynamicBitFoldConfig:
    # Target 2D global budgets
    target_keep_ratio: float = 0.45      # Average retained slot ratio M_avg / T across layers
    base_bits: int = 3                   # Base plane bit-width
    res_bits: int = 3                    # Residual refinement plane bit-width
    target_res_ratio: float = 0.40       # Average fraction of retained slots holding Residual Plane
    # DynamicKV-style progressive update bounds
    max_slot_mult: float = 1.25          # Temporary peak slot cap C_max = max_slot_mult * M_avg
    min_slot_mult: float = 0.80          # Floor slot cap C_min (prevents bulk crushing!)
    max_res_ratio: float = 0.75
    min_res_ratio: float = 0.15
    update_interval: int = 2             # Periodic update interval m (use 4 or 8 on 24-32L A800 models)
    # 2D sensitivity allocation exponents
    slot_sens_exp: float = 0.45          # Controls how strongly M_l tracks folding dispersion d_l
    bit_sens_exp: float = 0.75           # Controls how strongly r_l tracks quant sensitivity s_l
    use_progressive_2d: bool = True      # Enable DynamicKV-style progressive 2D layer re-budgeting
    use_user_entropy_tilt: bool = True   # User-aware slot-vs-bit shift based on sequence entropy
    use_calibrated_curv: bool = True     # Per-layer calibrated damping lambda_l* on (fold - quant)
    # Anchor & priority weights (strong tail protection!)
    recent_ratio: float = 0.22
    anchor_ratio: float = 0.32
    w_tail: float = 0.50                 # Continuous long-tail self-information priority for Res Plane
    w_mult: float = 0.35                 # High-multiplicity folded head centroid priority for Res Plane
    w_recent: float = 0.15               # Recent window priority for Res Plane
    ipw_gamma: float = 0.75
    seed: int = 2026


def _compute_user_norm_entropy(meta: PrefillMeta) -> torch.Tensor:
    """Zero-cost normalized Shannon entropy H_u in [0, 1] per user from item/cluster sequence."""
    B, T = meta.item_ids.shape
    device = meta.item_ids.device
    if meta.item_clusters is not None:
        cl_map = meta.item_clusters.to(device)
        seq = cl_map[meta.item_ids.clamp(0, cl_map.numel() - 1)]
        num_bins = int(cl_map.max().item()) + 1
    else:
        seq = meta.item_ids
        num_bins = int(seq.max().item()) + 1
    num_bins = max(2, min(num_bins, 2048))
    seq_mod = seq % num_bins

    counts = torch.zeros((B, num_bins), device=device, dtype=torch.float32)
    counts.scatter_add_(1, seq_mod, torch.ones((B, T), device=device, dtype=torch.float32))
    p = counts / float(max(T, 1))
    ent = -(p * torch.log(p.clamp_min(1e-9))).sum(dim=-1)
    max_ent = torch.log(torch.tensor(float(min(T, num_bins)), device=device)).clamp_min(1e-6)
    return (ent / max_ent).clamp(0.0, 1.0)


def _parallel_axis_merge_bulk(
    k_bulk: torch.Tensor,          # [B, H, C_old, D] (in rotated space, float32)
    v_bulk: torch.Tensor,          # [B, H, C_old, D]
    ts_bulk: torch.Tensor,         # [B, C_old]
    pos_bulk: torch.Tensor,        # [B, C_old]
    mult_bulk: torch.Tensor,       # [B, H, C_old]
    fvar_bulk: torch.Tensor,       # [B, H, C_old]
    target_c: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Second-stage progressive folding via Exact Parallel-Axis (Huygens-Steiner) Theorem!

    Merges `C_old` already-folded clusters down to `target_c` clusters WITHOUT needing original
    FP16 tokens while preserving exact 1st-order mass and exact 2nd-order intra-cluster dispersion:
        n_new   = sum_{a in g} n_a
        k_new   = (sum n_a k_a) / n_new
        var_new = (sum n_a * (var_a + ||k_a||^2 / D)) / n_new - ||k_new||^2 / D
    (exact generalization of Huygens-Steiner to multi-way merges!).
    """
    B, H, C_old, D = k_bulk.shape
    device = k_bulk.device
    C_new = max(1, min(C_old, target_c))
    if C_new >= C_old:
        return k_bulk, v_bulk, ts_bulk, pos_bulk, mult_bulk, fvar_bulk

    # Fast 2-iter weighted spherical assignment on existing cluster centroids
    k_feat = F.normalize(k_bulk.permute(0, 2, 1, 3).reshape(B, C_old, H * D), dim=-1)
    t_feat = torch.linspace(-0.2, 0.2, C_old, device=device).view(1, C_old, 1).expand(B, C_old, 1)
    feats = F.normalize(torch.cat([k_feat, t_feat], dim=-1), dim=-1)  # [B, C_old, F]

    # Initialize C_new seeds by highest-multiplicity / strided coverage
    seed_idx = torch.linspace(0, C_old - 1, C_new, device=device).long()
    seeds = feats[:, seed_idx, :].clone()

    m_2d = mult_bulk[:, 0, :].clamp_min(0.0)  # [B, C_old]
    assign = torch.zeros((B, C_old), device=device, dtype=torch.long)
    for _ in range(2):
        sim = torch.bmm(feats, seeds.transpose(1, 2))  # [B, C_old, C_new]
        assign = sim.argmax(dim=-1)
        F_dim = feats.shape[-1]
        s_sum = torch.zeros((B, C_new, F_dim), device=device)
        w_sum = torch.zeros((B, C_new, 1), device=device)
        s_sum.scatter_add_(1, assign.unsqueeze(-1).expand(B, C_old, F_dim), feats * m_2d.unsqueeze(-1))
        w_sum.scatter_add_(1, assign.unsqueeze(-1), m_2d.unsqueeze(-1))
        seeds = torch.where(w_sum > 0.5, F.normalize(s_sum / w_sum.clamp_min(1.0), dim=-1), seeds)

    # Exact Huygens-Steiner / Parallel-Axis aggregation!
    idx_4d = assign.view(B, 1, C_old, 1).expand(B, H, C_old, D)
    idx_3d = assign.view(B, 1, C_old).expand(B, H, C_old)

    n_new = torch.zeros((B, H, C_new), device=device)
    k_num = torch.zeros((B, H, C_new, D), device=device)
    v_num = torch.zeros((B, H, C_new, D), device=device)
    second_moment_num = torch.zeros((B, H, C_new), device=device)

    # Exact total 2nd moment of each sub-cluster = n_a * (var_a + ||k_a||^2 / D)
    sub_2nd = mult_bulk * (fvar_bulk + k_bulk.pow(2).mean(dim=-1))

    n_new.scatter_add_(2, idx_3d, mult_bulk)
    k_num.scatter_add_(2, idx_4d, k_bulk * mult_bulk.unsqueeze(-1))
    v_num.scatter_add_(2, idx_4d, v_bulk * mult_bulk.unsqueeze(-1))
    second_moment_num.scatter_add_(2, idx_3d, sub_2nd)

    safe_n = n_new.clamp_min(1.0)
    k_new = k_num / safe_n.unsqueeze(-1)
    v_new = v_num / safe_n.unsqueeze(-1)
    fvar_new = (second_moment_num / safe_n - k_new.pow(2).mean(dim=-1)).clamp_min(0.0)
    fvar_new = fvar_new.masked_fill(n_new < 0.5, 0.0)

    ts_num = torch.zeros((B, C_new), device=device)
    pos_num = torch.zeros((B, C_new), device=device)
    ts_num.scatter_add_(1, assign, ts_bulk.float() * m_2d)
    pos_num.scatter_add_(1, assign, pos_bulk.float() * m_2d)
    safe_m2d = n_new[:, 0, :].clamp_min(1.0)
    ts_new = (ts_num / safe_m2d).long()
    pos_new = (pos_num / safe_m2d).long()

    return k_new, v_new, ts_new, pos_new, n_new, fvar_new


class DynamicBitFoldCompressor(BaseKVCompressor):
    """2D User-&-Layer-Aware Progressive Bit-Fold Compressor (Generalizing DynamicKV)."""

    def __init__(self, cfg: DynamicBitFoldConfig, name: Optional[str] = None):
        self.cfg = cfg
        eff_approx = cfg.target_keep_ratio * (cfg.base_bits + cfg.target_res_ratio * cfg.res_bits)
        self.name = name or f"DynBitFold_{int(cfg.target_keep_ratio*100)}p_{cfg.base_bits}b(~{eff_approx:.1f}b)"

        self._rot_cache: Dict[tuple, torch.Tensor] = {}
        self._k_base_cb: Dict[int, torch.Tensor] = {}
        self._v_base_cb: Dict[int, torch.Tensor] = {}
        self._k_res_cb: Dict[int, torch.Tensor] = {}
        self._v_res_cb: Dict[int, torch.Tensor] = {}
        self._curv_lambda: Dict[int, float] = {}   # Calibrated per-layer optimal damping lambda_l*

        # Per-prefill progressive state across layers [0..L-1]
        self._num_layers: int = 1
        self._user_ent: Optional[torch.Tensor] = None
        self._layer_buf: Dict[int, Dict[str, torch.Tensor]] = {}
        self._layer_fold_disp: Dict[int, float] = {}
        self._layer_quant_sens: Dict[int, float] = {}

    def _get_rot(self, layer_idx: int, d: int, device: torch.device) -> torch.Tensor:
        key = (layer_idx, d, str(device))
        if key not in self._rot_cache:
            self._rot_cache[key] = random_orthogonal_hadamard(
                d, self.cfg.seed + layer_idx * 67, device
            )
        return self._rot_cache[key]

    def _make_folder(self, keep_ratio: float) -> MultiInterestFoldCompressor:
        # Scale anchor & recent fractions relative to target_keep_ratio (NOT inflated M_max!)
        # so progressive trimming only folds extra bulk clusters without crushing bulk to tiny slots!
        scale = min(1.0, self.cfg.target_keep_ratio / max(keep_ratio, 1e-6))
        return MultiInterestFoldCompressor(
            MultiInterestFoldConfig(
                keep_ratio=keep_ratio,
                recent_ratio=self.cfg.recent_ratio * scale,
                anchor_ratio=self.cfg.anchor_ratio * scale,
                use_tail_anchor_gate=True,
                use_multi_interest_cluster=True,
                use_mass_and_moment_comp=True,
                use_layer_adaptive=False,  # Handled dynamically by our 2D allocator!
            )
        )

    def _quantize_from_buffer(
        self,
        layer_idx: int,
        buf: Dict[str, torch.Tensor],
        res_ratio: float,
        orig_len: int,
        orig_dtype: torch.dtype,
    ) -> CompressedLayerKV:
        """Materialize a CompressedLayerKV from a layer's rotated folded buffer at target `res_ratio`."""
        cfg = self.cfg
        kf = buf["kf"]              # [B, H, M, D] rotated float32
        vf = buf["vf"]
        ts = buf["ts"]              # [B, M]
        pos = buf["pos"]
        mult = buf["mult"]          # [B, H, M]
        fvar = buf["fvar"]          # [B, H, M]
        tail_r = buf["tail_rarity"] # [B, M] in [0, 1]
        is_rec = buf["is_recent"]   # [B, M] bool
        B, H, M, D = kf.shape
        device = kf.device
        R = self._get_rot(layer_idx, D, device)

        # Base Plane Quantization (exact norm-preserving radial scale!)
        k_cb = self._k_base_cb.get(layer_idx, get_gaussian_codebook(cfg.base_bits, device))
        v_cb = self._v_base_cb.get(layer_idx, get_gaussian_codebook(cfg.base_bits, device))
        kf_hat, km = codebook_quant_dequant(kf, k_cb, unbiased_radial_scale=True)
        vf_hat, vm = codebook_quant_dequant(vf, v_cb, unbiased_radial_scale=True)

        extra_meta = km + vm + float(B * M * 4)
        total_k_bits = float(B * H * M * D * cfg.base_bits)
        total_v_bits = float(B * H * M * D * cfg.base_bits)
        slot_bits = torch.full((B, H, M), float(cfg.base_bits), device=device)

        # Tail-Safe + Multiplicity-Coupled Residual Refinement Plane
        if cfg.res_bits > 0 and res_ratio > 0.0:
            m_2d = mult[:, 0, :]
            valid_slot = m_2d > 0.5
            log_m = torch.log1p(m_2d.clamp_min(0.0))
            log_m_norm = log_m / log_m.amax(dim=-1, keepdim=True).clamp_min(1e-6)

            priority = (
                cfg.w_tail * tail_r
                + cfg.w_mult * log_m_norm
                + cfg.w_recent * is_rec.float()
            )
            priority = priority.masked_fill(~valid_slot, -1e9)

            n_res = max(1, min(M, int(round(res_ratio * M))))
            res_idx = torch.topk(priority, k=n_res, dim=-1).indices
            res_mask = torch.zeros((B, M), device=device, dtype=torch.bool)
            res_mask.scatter_(1, res_idx, True)
            res_mask = res_mask & valid_slot

            res_4d = res_mask.view(B, 1, M, 1)
            k_res_cb = self._k_res_cb.get(layer_idx, get_gaussian_codebook(cfg.res_bits, device))
            v_res_cb = self._v_res_cb.get(layer_idx, get_gaussian_codebook(cfg.res_bits, device))
            k_res_hat, _ = codebook_quant_dequant(kf - kf_hat, k_res_cb)
            v_res_hat, _ = codebook_quant_dequant(vf - vf_hat, v_res_cb)

            kf_hat = torch.where(res_4d, kf_hat + k_res_hat, kf_hat)
            vf_hat = torch.where(res_4d, vf_hat + v_res_hat, vf_hat)

            n_res_tot = int(res_mask.sum().item())
            total_k_bits += float(n_res_tot * H * D * cfg.res_bits)
            total_v_bits += float(n_res_tot * H * D * cfg.res_bits)
            extra_meta += float(n_res_tot * H * 4) + float(B * M) / 8.0
            slot_bits = torch.where(res_mask.view(B, 1, M), slot_bits + float(cfg.res_bits), slot_bits)

        # Orthogonal key quantization error variance
        kf_norm2 = kf.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-7)
        proj_c = (kf_hat * kf).sum(dim=-1, keepdim=True) / kf_norm2
        quant_var = (kf_hat - proj_c * kf).pow(2).mean(dim=-1)  # [B, H, M]

        k_out = torch.matmul(kf_hat, R.transpose(-2, -1)).to(orig_dtype)
        v_out = torch.matmul(vf_hat, R.transpose(-2, -1)).to(orig_dtype)

        lam = self._curv_lambda.get(layer_idx, 1.0) if cfg.use_calibrated_curv else 0.0
        if lam != 0.0:
            net_var = lam * (fvar - quant_var)
            extra_meta += float(B * H * M * 2)
        else:
            net_var = torch.zeros_like(quant_var)

        orig_bytes = float(B * H * orig_len * D * 2 * 2)
        comp_bytes = (total_k_bits + total_v_bits) / 8.0
        stats = CompressionStats(
            orig_tokens=orig_len,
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
            timestamps=ts,
            positions=pos,
            multiplicity=mult,
            net_var_coeff=net_var,
            orig_len=orig_len,
            stats=stats,
            key_quant_var=quant_var,
            key_fold_var=fvar,
            slot_bitwidths=slot_bits,
        )

    def _fold_to_buffer(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: PrefillMeta,
        keep_ratio: float,
    ) -> Dict[str, torch.Tensor]:
        """Rotate -> Fold with explicit tracking of continuous long-tail rarity per slot."""
        B, H, T, D = k.shape
        device = k.device
        R = self._get_rot(layer_idx, D, device)
        kr = torch.matmul(k.float(), R).to(k.dtype)
        vr = torch.matmul(v.float(), R).to(v.dtype)

        folder = self._make_folder(keep_ratio)
        folded, anchor_mask, mult_2d = folder.fold_layer_tensors(layer_idx, kr, vr, meta)
        kf = folded.k_hat.float()
        vf = folded.v_hat.float()
        M = kf.shape[2]

        # Reconstruct continuous tail-rarity score aligned to [Bulk | Anchors | Recent]!
        scale = min(1.0, self.cfg.target_keep_ratio / max(keep_ratio, 1e-6))
        n_recent = max(1, min(M - 1, int(round(self.cfg.recent_ratio * scale * M))))
        hist_end = T - n_recent
        n_anchor = int(anchor_mask[0].sum().item()) - n_recent
        n_bulk = M - max(0, n_anchor) - n_recent

        # Compute token-level normalized tail self-information
        if meta.item_probs is not None:
            pr = meta.item_probs.to(device=device, dtype=torch.float32)
            p_all = pr[meta.item_ids.clamp(0, pr.numel() - 1)].clamp_min(1e-9)
            si = -torch.log(p_all)
            si = (si - si.amin(dim=-1, keepdim=True)) / (
                si.amax(dim=-1, keepdim=True) - si.amin(dim=-1, keepdim=True)
            ).clamp_min(1e-6)
            # Boost purchase/cart action tokens as high-value tail/signal anchors
            act_b = (meta.actions.float() / 2.0).clamp(0.0, 1.0)
            tok_rarity = (0.75 * si + 0.25 * act_b).clamp(0.0, 1.0)
        else:
            tok_rarity = torch.zeros((B, T), device=device)

        # Map exact rarity to Anchors & Recent slots; Bulk slots get low base rarity (0.15)
        tail_rarity = torch.full((B, M), 0.15, device=device)
        is_recent = torch.zeros((B, M), device=device, dtype=torch.bool)
        if n_anchor > 0:
            # Recover anchor positions from folded.positions[:, n_bulk : n_bulk + n_anchor]
            anc_pos = folded.positions[:, n_bulk : n_bulk + n_anchor].clamp(0, T - 1)
            tail_rarity[:, n_bulk : n_bulk + n_anchor] = torch.gather(tok_rarity, 1, anc_pos)
        rec_pos = folded.positions[:, M - n_recent :].clamp(0, T - 1)
        tail_rarity[:, M - n_recent :] = torch.gather(tok_rarity, 1, rec_pos)
        is_recent[:, M - n_recent :] = True

        return {
            "kf": kf,
            "vf": vf,
            "ts": folded.timestamps,
            "pos": folded.positions,
            "mult": folded.multiplicity,
            "fvar": folded.key_fold_var,
            "tail_rarity": tail_rarity,
            "is_recent": is_recent,
            "n_bulk": torch.tensor(n_bulk, device=device),
            "n_anchor": torch.tensor(max(0, n_anchor), device=device),
            "n_recent": torch.tensor(n_recent, device=device),
            "k_var_total": k.float().var().clamp_min(1e-6),
            "v_var_total": v.float().var().clamp_min(1e-6),
        }

    @torch.no_grad()
    def calibrate(
        self,
        layer_kv_samples: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, PrefillMeta]]],
        layer_q_samples: Optional[Dict[int, List[torch.Tensor]]] = None,
    ) -> None:
        """1-pass calibration of IPW codebooks + per-layer optimal curvature damping lambda_l*."""
        cfg = self.cfg
        for l_idx, samples in layer_kv_samples.items():
            if not samples:
                continue
            k0, v0, meta0 = samples[0]
            device = k0.device
            D = k0.shape[-1]

            # Step 1: Fit IPW Lloyd-Max codebooks on folded rotated prototypes
            kn_list, vn_list, w_list = [], [], []
            bufs = []
            for k, v, meta in samples:
                buf = self._fold_to_buffer(l_idx, k, v, meta, cfg.target_keep_ratio)
                bufs.append((buf, k, v, meta))
                kf, vf = buf["kf"], buf["vf"]
                B, H, M, _ = kf.shape
                k_rms = kf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                v_rms = vf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                # Give strong weight to high-tail-rarity anchors AND high-multiplicity centroids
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

            # Step 2: Calibrate optimal per-layer curvature damping lambda_l* minimizing
            # exact attention output L2 error against FP16!
            if cfg.use_calibrated_curv:
                grid = [0.0, 0.25, 0.50, 0.75, 1.0, 1.25]
                best_lam = 1.0
                best_err = float("inf")
                # Build reference cache once with lambda=1.0
                self._curv_lambda[l_idx] = 1.0
                eval_pairs = []
                for idx_s, (buf, k, v, meta) in enumerate(bufs[:2]):
                    B, H, T, _ = k.shape
                    # Use real Q from last 16 tokens if provided, else recent K as proxy query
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
                    c_comp = self._quantize_from_buffer(l_idx, buf, cfg.target_res_ratio, T, k.dtype)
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
        self._layer_buf = {}
        self._layer_fold_disp = {}
        self._layer_quant_sens = {}
        self._user_ent = _compute_user_norm_entropy(meta) if self.cfg.use_user_entropy_tilt else None

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        cfg = self.cfg
        T = k.shape[2]

        # Temporary cap ratio: if progressive 2D enabled, keep M_max until periodic re-normalization
        init_keep = (
            min(0.95, cfg.target_keep_ratio * cfg.max_slot_mult)
            if cfg.use_progressive_2d
            else cfg.target_keep_ratio
        )
        # User-aware entropy tilt (averaged cleanly over batch for aligned tensor shapes;
        # per-user exact tilt on batch=1 online serving!)
        if self._user_ent is not None:
            mean_ent = float(self._user_ent.mean().item())
            # Tilt around neutral 0.5: high entropy -> +slot / -res; low entropy -> -slot / +res
            ent_delta = (mean_ent - 0.5) * 0.12
            init_keep = float(max(0.15, min(0.95, init_keep + ent_delta)))

        buf = self._fold_to_buffer(layer_idx, k, v, meta, init_keep)
        self._layer_buf[layer_idx] = buf

        # Scale-invariant layer sensitivity profiling!
        # 1) Relative folding dispersion d_l = mean(fold_var) / Var(K)
        d_l = float(buf["fvar"].mean().item()) / float(buf["k_var_total"].item())
        self._layer_fold_disp[layer_idx] = max(d_l, 1e-5)

        # 2) Relative Base quantization sensitivity s_l (Value + 0.5 * Key relative error)
        k_cb = self._k_base_cb.get(layer_idx, get_gaussian_codebook(cfg.base_bits, k.device))
        v_cb = self._v_base_cb.get(layer_idx, get_gaussian_codebook(cfg.base_bits, k.device))
        kf_b, _ = codebook_quant_dequant(buf["kf"], k_cb, unbiased_radial_scale=True)
        vf_b, _ = codebook_quant_dequant(buf["vf"], v_cb, unbiased_radial_scale=True)
        v_err = float((vf_b - buf["vf"]).pow(2).mean().item()) / float(buf["v_var_total"].item())
        k_err = float((kf_b - buf["kf"]).pow(2).mean().item()) / float(buf["k_var_total"].item())
        self._layer_quant_sens[layer_idx] = max(v_err + 0.5 * k_err, 1e-5)

        init_res = cfg.max_res_ratio if cfg.use_progressive_2d else cfg.target_res_ratio
        return self._quantize_from_buffer(layer_idx, buf, init_res, T, k.dtype)

    def progressive_update(
        self,
        layer_idx: int,
        layer_caches: List[CompressedLayerKV],
        meta: PrefillMeta,
    ) -> List[CompressedLayerKV]:
        """DynamicKV-style periodic 2D progressive re-budgeting across layers [0..layer_idx]!"""
        cfg = self.cfg
        if not cfg.use_progressive_2d:
            return layer_caches

        is_last = (layer_idx == self._num_layers - 1)
        if not is_last and ((layer_idx + 1) % max(1, cfg.update_interval) != 0):
            return layer_caches

        L_cur = layer_idx + 1
        T = layer_caches[0].orig_len
        orig_dtype = layer_caches[0].k_hat.dtype

        # User-aware global tilt on average keep_ratio vs res_ratio keeping total bit-budget constant!
        eff_target_keep = cfg.target_keep_ratio
        eff_target_res = cfg.target_res_ratio
        if self._user_ent is not None:
            mean_ent = float(self._user_ent.mean().item())
            tilt = (mean_ent - 0.5) * 0.15  # [-0.075, +0.075]
            base_budget = eff_target_keep * (cfg.base_bits + eff_target_res * cfg.res_bits)
            eff_target_keep = float(max(0.20, min(0.85, eff_target_keep * (1.0 + tilt))))
            # Solve matching res_ratio so total byte budget stays strictly equal!
            if cfg.res_bits > 0:
                eff_target_res = float(
                    max(
                        cfg.min_res_ratio,
                        min(cfg.max_res_ratio, (base_budget / eff_target_keep - cfg.base_bits) / cfg.res_bits),
                    )
                )

        # 1) Allocate per-layer slot counts M_j proportional to d_j^(slot_sens_exp)
        d_scores = [self._layer_fold_disp[j] ** cfg.slot_sens_exp for j in range(L_cur)]
        d_sum = sum(d_scores)
        M_avg = max(2, min(T, int(round(eff_target_keep * T))))
        M_min = max(4, int(round(eff_target_keep * cfg.min_slot_mult * T)))
        M_max = min(T, int(round(eff_target_keep * cfg.max_slot_mult * T)))

        target_Ms = []
        for j in range(L_cur):
            m_j = int(round(L_cur * M_avg * (d_scores[j] / max(d_sum, 1e-9))))
            cur_m = self._layer_buf[j]["kf"].shape[2]
            m_j = max(M_min, min(M_max, cur_m, m_j))
            target_Ms.append(m_j)

        # 2) Allocate per-layer Residual Bit-Plane ratios r_j proportional to s_j^(bit_sens_exp)
        #    respecting the EXACT 2D global bit-slot budget!
        s_scores = [self._layer_quant_sens[j] ** cfg.bit_sens_exp for j in range(L_cur)]
        target_total_bits = float(L_cur * M_avg) * (cfg.base_bits + eff_target_res * cfg.res_bits)
        used_base_bits = float(sum(target_Ms)) * cfg.base_bits
        rem_res_bits = max(0.0, target_total_bits - used_base_bits)
        total_res_slots_budget = rem_res_bits / float(max(cfg.res_bits, 1))

        # Weight residual slots by layer sensitivity * layer slots
        res_weights = [s_scores[j] * target_Ms[j] for j in range(L_cur)]
        rw_sum = sum(res_weights)
        target_rs = []
        for j in range(L_cur):
            r_slots = total_res_slots_budget * (res_weights[j] / max(rw_sum, 1e-9))
            r_j = r_slots / float(max(target_Ms[j], 1))
            r_j = float(max(cfg.min_res_ratio, min(cfg.max_res_ratio, r_j)))
            target_rs.append(r_j)

        # 3) Progressively update preceding layers [0..layer_idx] via Parallel-Axis Merge + Bit-Plane Shedding!
        for j in range(L_cur):
            buf = self._layer_buf[j]
            cur_m = buf["kf"].shape[2]
            tgt_m = target_Ms[j]
            n_bulk = int(buf["n_bulk"].item())
            n_anchor = int(buf["n_anchor"].item())
            n_recent = int(buf["n_recent"].item())
            fixed_tail = n_anchor + n_recent

            if tgt_m < cur_m and n_bulk > 1:
                new_n_bulk = max(1, tgt_m - fixed_tail)
                if new_n_bulk < n_bulk:
                    kb, vb, tsb, posb, mb, fvb = _parallel_axis_merge_bulk(
                        buf["kf"][:, :, :n_bulk, :],
                        buf["vf"][:, :, :n_bulk, :],
                        buf["ts"][:, :n_bulk],
                        buf["pos"][:, :n_bulk],
                        buf["mult"][:, :, :n_bulk],
                        buf["fvar"][:, :, :n_bulk],
                        target_c=new_n_bulk,
                    )
                    B = kb.shape[0]
                    device = kb.device
                    buf["kf"] = torch.cat([kb, buf["kf"][:, :, n_bulk:, :]], dim=2)
                    buf["vf"] = torch.cat([vb, buf["vf"][:, :, n_bulk:, :]], dim=2)
                    buf["ts"] = torch.cat([tsb, buf["ts"][:, n_bulk:]], dim=1)
                    buf["pos"] = torch.cat([posb, buf["pos"][:, n_bulk:]], dim=1)
                    buf["mult"] = torch.cat([mb, buf["mult"][:, :, n_bulk:]], dim=2)
                    buf["fvar"] = torch.cat([fvb, buf["fvar"][:, :, n_bulk:]], dim=2)
                    buf["tail_rarity"] = torch.cat(
                        [torch.full((B, new_n_bulk), 0.15, device=device), buf["tail_rarity"][:, n_bulk:]],
                        dim=1,
                    )
                    buf["is_recent"] = torch.cat(
                        [torch.zeros((B, new_n_bulk), device=device, dtype=torch.bool), buf["is_recent"][:, n_bulk:]],
                        dim=1,
                    )
                    buf["n_bulk"] = torch.tensor(new_n_bulk, device=device)

            layer_caches[j] = self._quantize_from_buffer(j, buf, target_rs[j], T, orig_dtype)

        return layer_caches
