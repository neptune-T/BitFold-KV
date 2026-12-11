"""Track 1 + Track 2A Joint Co-Design Engine (`JointBitFoldCompressor`).

Implements & compares THREE ways to combine Track 1 (Quantization) and Track 2A (Folding):

1. `mode="naive_cascade"`:
   - Blindly runs Track 2A Folding -> Track 1 Quantization sequentially.
   - Misses shared geometry, ignores multiplicity in bit-allocation, does NOT unify signed
     folding dispersion (+sigma_fold^2) and quantization variance (-sigma_quant^2).

2. `mode="coupled_synergy"` (OUR FLAGSHIP CO-DESIGN!):
   Three true mathematical synergies uniting Track 1 and Track 2A:
   (a) Shared Whitened Rotated Space: Folding runs INSIDE Track 1's orthogonal-rotated space,
       preventing outlier channels from distorting cosine clustering!
   (b) Multiplicity- & Anchor-Coupled Bit-Plane Allocation:
       - Folding compresses ~50-65% of redundant head tokens into a small number of
         high-multiplicity centroids (n_c >> 1).
       - Because errors on a centroid with multiplicity n_c get amplified by n_c in attention,
         we allocate the Residual Refinement Plane (+res_bits) jointly to BOTH:
         (i) high-multiplicity folded head centroids AND (ii) protected long-tail/recent anchors,
         while keeping low-multiplicity slots on ultra-compact Base Plane (2-3 bit)!
   (c) Opposite-Sign Unified Curvature Cancellation Law:
       Folding causes Jensen UNDER-estimation (+sigma_fold^2), while Quantization causes
       Jensen OVER-estimation (-sigma_quant^2). Setting:
           net_var_coeff = sigma_fold^2 - sigma_quant^2
       lets the two biases PARTIALLY CANCEL natively, and analytically debiases the exact
       signed residual for BOTH Softmax and HSTU Pointwise SiLU!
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
from kvrec.compression.track1_quant.ipw_curv_quant import (
    IPWCurvBitPlaneCompressor,
    IPWCurvConfig,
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
)


@dataclass
class JointSynergyConfig:
    mode: str = "coupled_synergy"      # "naive_cascade" or "coupled_synergy"
    # Track 2A folding parameters
    keep_ratio: float = 0.55
    recent_ratio: float = 0.22
    anchor_ratio: float = 0.30
    use_layer_adaptive: bool = True
    # Track 1 quantization parameters
    base_bits: int = 3
    res_bits: int = 3
    # Coupled bit-allocation budget (fraction of *retained* slots getting Residual Plane)
    retained_res_ratio: float = 0.45
    mult_weight: float = 0.55          # Priority weight on log(1 + n_c) for folded centroids
    anchor_weight: float = 0.45        # Priority weight on protected long-tail/recent anchors
    ipw_gamma: float = 0.75
    use_unified_signed_curv: bool = True  # Exact net_var = sigma_fold^2 - sigma_quant^2
    seed: int = 2026


class JointBitFoldCompressor(BaseKVCompressor):
    """Unified Track 1 (Bit Axis) x Track 2A (Sequence Axis) Co-Design Compressor."""

    def __init__(self, cfg: JointSynergyConfig, name: Optional[str] = None):
        self.cfg = cfg
        eff_approx = cfg.keep_ratio * (cfg.base_bits + cfg.retained_res_ratio * cfg.res_bits)
        tag = "JointSynergy" if cfg.mode == "coupled_synergy" else "NaiveCascade"
        self.name = name or f"T1+2A_{tag}_{int(cfg.keep_ratio*100)}p_{cfg.base_bits}b(~{eff_approx:.1f}b)"

        self.fold_cfg = MultiInterestFoldConfig(
            keep_ratio=cfg.keep_ratio,
            recent_ratio=cfg.recent_ratio,
            anchor_ratio=cfg.anchor_ratio,
            use_tail_anchor_gate=True,
            use_multi_interest_cluster=True,
            use_mass_and_moment_comp=True,
            use_layer_adaptive=cfg.use_layer_adaptive,
        )
        self.folder = MultiInterestFoldCompressor(self.fold_cfg)

        self.quant_cfg = IPWCurvConfig(
            base_bits=cfg.base_bits,
            res_bits=cfg.res_bits,
            res_ratio=cfg.retained_res_ratio,
            ipw_gamma=cfg.ipw_gamma,
            use_ipw_geometry=True,
            use_cluster_center=False,  # Prototypes already folded across clusters!
            use_curv_debias=(cfg.mode == "coupled_synergy" and cfg.use_unified_signed_curv),
            use_bitplane_mixed=True,
            seed=cfg.seed,
        )
        self.quantizer = IPWCurvBitPlaneCompressor(self.quant_cfg)

        self._rot_cache: Dict[tuple, torch.Tensor] = {}
        self._k_base_cb: Dict[int, torch.Tensor] = {}
        self._v_base_cb: Dict[int, torch.Tensor] = {}
        self._k_res_cb: Dict[int, torch.Tensor] = {}
        self._v_res_cb: Dict[int, torch.Tensor] = {}

    def _get_rot(self, layer_idx: int, d: int, device: torch.device) -> torch.Tensor:
        key = (layer_idx, d, str(device))
        if key not in self._rot_cache:
            self._rot_cache[key] = random_orthogonal_hadamard(
                d, self.cfg.seed + layer_idx * 53, device
            )
        return self._rot_cache[key]

    @torch.no_grad()
    def calibrate(
        self,
        layer_kv_samples: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, PrefillMeta]]],
    ) -> None:
        """Calibrate IPW codebooks directly on folded-in-rotated-space prototypes!"""
        self.quantizer.calibrate(layer_kv_samples)

        if self.cfg.mode != "coupled_synergy":
            return

        for l_idx, samples in layer_kv_samples.items():
            if not samples:
                continue
            k0, _, _ = samples[0]
            device = k0.device
            D = k0.shape[-1]
            R = self._get_rot(l_idx, D, device)

            kn_list, vn_list, w_list = [], [], []
            for k, v, meta in samples:
                kr = torch.matmul(k.float(), R).to(k.dtype)
                vr = torch.matmul(v.float(), R).to(v.dtype)
                folded, anchor_mask, mult_2d = self.folder.fold_layer_tensors(l_idx, kr, vr, meta)
                kf = folded.k_hat.float()
                vf = folded.v_hat.float()
                B, H, M, _ = kf.shape
                k_rms = kf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                v_rms = vf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
                kn = kf / k_rms
                vn = vf / v_rms

                # Weight calibration equally across protected anchors & folded centroids!
                slot_w = torch.where(anchor_mask, torch.full_like(mult_2d, 2.0), mult_2d.clamp_min(1.0).sqrt())
                w_exp = slot_w.view(B, 1, M, 1).expand_as(kn)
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

            if self.cfg.res_bits > 0:
                kb = 0.5 * (k_cb[:-1] + k_cb[1:])
                vb = 0.5 * (v_cb[:-1] + v_cb[1:])
                k_res = all_kn - k_cb[torch.bucketize(all_kn, kb)]
                v_res = all_vn - v_cb[torch.bucketize(all_vn, vb)]
                kr_rms = k_res.pow(2).mean().sqrt().clamp_min(1e-7)
                vr_rms = v_res.pow(2).mean().sqrt().clamp_min(1e-7)
                self._k_res_cb[l_idx] = fit_weighted_lloyd_max_1d(k_res / kr_rms, all_w, self.cfg.res_bits)
                self._v_res_cb[l_idx] = fit_weighted_lloyd_max_1d(v_res / vr_rms, all_w, self.cfg.res_bits)

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        device = k.device
        cfg = self.cfg

        if cfg.mode == "naive_cascade":
            # 1) Fold in raw space
            folded, _, _ = self.folder.fold_layer_tensors(layer_idx, k, v, meta)
            M = folded.k_hat.shape[2]
            # 2) Blindly quantize folded tokens (no multiplicity awareness, no unified curvature!)
            dummy_meta = PrefillMeta(
                item_ids=torch.zeros((B, M), device=device, dtype=torch.long),
                timestamps=folded.timestamps,
                actions=torch.zeros((B, M), device=device, dtype=torch.long),
                positions=folded.positions,
                attn_type=meta.attn_type,
                num_layers=meta.num_layers,
            )
            q_cache = self.quantizer.compress_layer(layer_idx, folded.k_hat, folded.v_hat, dummy_meta)
            orig_bytes = float(B * H * T * D * 2 * 2)
            # Re-wrap with folded multiplicity & original length T
            stats = CompressionStats(
                orig_tokens=T,
                comp_tokens=M,
                head_dim=D,
                num_kv_heads=H,
                batch_size=B,
                orig_bytes=orig_bytes,
                comp_bytes=q_cache.stats.comp_bytes,
                extra_meta_bytes=q_cache.stats.extra_meta_bytes + float(B * M * 4),
            )
            return CompressedLayerKV(
                k_hat=q_cache.k_hat,
                v_hat=q_cache.v_hat,
                timestamps=folded.timestamps,
                positions=folded.positions,
                multiplicity=folded.multiplicity,
                net_var_coeff=torch.zeros_like(folded.key_fold_var),  # Naive: no unified debias!
                orig_len=T,
                stats=stats,
                key_quant_var=q_cache.key_quant_var,
                key_fold_var=folded.key_fold_var,
                slot_bitwidths=q_cache.slot_bitwidths,
            )

        # === COUPLED SYNERGY MODE ===
        # Step 1: Rotate into Track 1's shared whitened orthogonal space BEFORE folding!
        R = self._get_rot(layer_idx, D, device)
        kr = torch.matmul(k.float(), R).to(k.dtype)
        vr = torch.matmul(v.float(), R).to(v.dtype)

        # Step 2: Mass-Conserving Multi-Interest Folding in isotropic rotated space
        folded, anchor_mask, mult_2d = self.folder.fold_layer_tensors(layer_idx, kr, vr, meta)
        kf = folded.k_hat.float()  # [B, H, M, D] (still in rotated space!)
        vf = folded.v_hat.float()
        M = kf.shape[2]
        fold_var = folded.key_fold_var  # Orthogonal R preserves ||k_j - k_bar||^2 exactly!

        # Step 3: Base Plane quantization using calibrated codebooks (norm-preserving radial scale!)
        k_cb = self._k_base_cb.get(layer_idx, get_gaussian_codebook(cfg.base_bits, device))
        v_cb = self._v_base_cb.get(layer_idx, get_gaussian_codebook(cfg.base_bits, device))
        kf_hat, km = codebook_quant_dequant(kf, k_cb, unbiased_radial_scale=True)
        vf_hat, vm = codebook_quant_dequant(vf, v_cb, unbiased_radial_scale=True)

        extra_meta = km + vm + float(B * M * 4)  # norms + slot pos/mult metadata
        total_k_bits = float(B * H * M * D * cfg.base_bits)
        total_v_bits = float(B * H * M * D * cfg.base_bits)
        slot_bits = torch.full((B, H, M), float(cfg.base_bits), device=device)

        # Step 4: Multiplicity- & Anchor-Coupled Residual Refinement Plane!
        # Prioritize BOTH high-multiplicity folded head centroids (error scales with n_c!)
        # AND protected long-tail / recent anchors (small margin in NDCG@100!).
        if cfg.res_bits > 0 and cfg.retained_res_ratio > 0:
            log_m = torch.log1p(mult_2d.clamp_min(0.0))
            log_m_norm = log_m / log_m.amax(dim=-1, keepdim=True).clamp_min(1e-6)
            anc_f = anchor_mask.float()
            # Give tiny tie-break recency bonus
            rec_tie = torch.linspace(0.0, 0.05, M, device=device).unsqueeze(0)
            # Empty folded slots (mult == 0) never get residual bits!
            valid_slot = mult_2d > 0.5
            priority = cfg.mult_weight * log_m_norm + cfg.anchor_weight * anc_f + rec_tie
            priority = priority.masked_fill(~valid_slot, -1e9)

            n_res_slots = max(1, min(M, int(round(cfg.retained_res_ratio * M))))
            res_idx = torch.topk(priority, k=n_res_slots, dim=-1).indices
            res_mask = torch.zeros((B, M), device=device, dtype=torch.bool)
            res_mask.scatter_(1, res_idx, True)
            res_mask = res_mask & valid_slot

            res_mask_4d = res_mask.view(B, 1, M, 1)
            k_res_cb = self._k_res_cb.get(layer_idx, get_gaussian_codebook(cfg.res_bits, device))
            v_res_cb = self._v_res_cb.get(layer_idx, get_gaussian_codebook(cfg.res_bits, device))
            k_res_hat, _ = codebook_quant_dequant(kf - kf_hat, k_res_cb)
            v_res_hat, _ = codebook_quant_dequant(vf - vf_hat, v_res_cb)

            kf_hat = torch.where(res_mask_4d, kf_hat + k_res_hat, kf_hat)
            vf_hat = torch.where(res_mask_4d, vf_hat + v_res_hat, vf_hat)

            n_res_total = int(res_mask.sum().item())
            total_k_bits += float(n_res_total * H * D * cfg.res_bits)
            total_v_bits += float(n_res_total * H * D * cfg.res_bits)
            extra_meta += float(n_res_total * H * 4) + float(B * M) / 8.0
            slot_bits = torch.where(res_mask.view(B, 1, M), slot_bits + float(cfg.res_bits), slot_bits)

        # Step 5: Exact orthogonal quantization noise variance (excludes parallel shrinkage component!)
        kf_norm2 = kf.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-7)
        proj_c = (kf_hat * kf).sum(dim=-1, keepdim=True) / kf_norm2
        quant_var = (kf_hat - proj_c * kf).pow(2).mean(dim=-1)  # [B, H, M]

        # Step 6: Inverse rotation back to model space
        k_out = torch.matmul(kf_hat, R.transpose(-2, -1)).to(k.dtype)
        v_out = torch.matmul(vf_hat, R.transpose(-2, -1)).to(v.dtype)

        # Step 7: OPPOSITE-SIGN UNIFIED NET CURVATURE COMPENSATION LAW!
        # Folding under-estimates (+fold_var), Quantization over-estimates (-quant_var)!
        if cfg.use_unified_signed_curv:
            net_var = fold_var - quant_var
            extra_meta += float(B * H * M * 2)  # 1 FP16 scalar net_var per slot (or block)
        else:
            net_var = torch.zeros_like(quant_var)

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
            timestamps=folded.timestamps,
            positions=folded.positions,
            multiplicity=folded.multiplicity,
            net_var_coeff=net_var,
            orig_len=T,
            stats=stats,
            key_quant_var=quant_var,
            key_fold_var=fold_var,
            slot_bitwidths=slot_bits,
        )


class BaselineStackCompressor(BaseKVCompressor):
    """Realistic SOTA-stacking baseline: Evict/Merge (e.g. SnapKV / DynamicKV) -> Quantize (e.g. TurboQuant / KIVI)."""

    def __init__(self, seq_comp: BaseKVCompressor, quant_comp: BaseKVCompressor, name: str):
        self.seq_comp = seq_comp
        self.quant_comp = quant_comp
        self.name = name
        self._raw_seq_caches: List[CompressedLayerKV] = []

    def begin_prefill(self, num_layers: int, meta: PrefillMeta) -> None:
        self._raw_seq_caches = []
        self.seq_comp.begin_prefill(num_layers, meta)
        self.quant_comp.begin_prefill(num_layers, meta)

    def _quantize_seq_cache(
        self, layer_idx: int, s_cache: CompressedLayerKV, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, M, D = s_cache.k_hat.shape
        T = s_cache.orig_len
        sub_meta = PrefillMeta(
            item_ids=torch.zeros((B, M), device=s_cache.k_hat.device, dtype=torch.long),
            timestamps=s_cache.timestamps,
            actions=torch.zeros((B, M), device=s_cache.k_hat.device, dtype=torch.long),
            positions=s_cache.positions,
            attn_type=meta.attn_type,
            num_layers=meta.num_layers,
        )
        q_cache = self.quant_comp.compress_layer(layer_idx, s_cache.k_hat, s_cache.v_hat, sub_meta)
        orig_bytes = float(B * H * T * D * 2 * 2)
        stats = CompressionStats(
            orig_tokens=T,
            comp_tokens=M,
            head_dim=D,
            num_kv_heads=H,
            batch_size=B,
            orig_bytes=orig_bytes,
            comp_bytes=q_cache.stats.comp_bytes,
            extra_meta_bytes=q_cache.stats.extra_meta_bytes + float(B * H * M * 4),
        )
        return CompressedLayerKV(
            k_hat=q_cache.k_hat,
            v_hat=q_cache.v_hat,
            timestamps=s_cache.timestamps,
            positions=s_cache.positions,
            multiplicity=s_cache.multiplicity,
            net_var_coeff=q_cache.net_var_coeff,
            orig_len=T,
            stats=stats,
            key_quant_var=q_cache.key_quant_var,
            key_fold_var=s_cache.key_fold_var,
            slot_bitwidths=q_cache.slot_bitwidths,
        )

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        s_cache = self.seq_comp.compress_layer(layer_idx, k, v, meta)
        self._raw_seq_caches.append(s_cache)
        return self._quantize_seq_cache(layer_idx, s_cache, meta)

    def progressive_update(
        self, layer_idx: int, layer_caches: List[CompressedLayerKV], meta: PrefillMeta
    ) -> List[CompressedLayerKV]:
        # Let seq_comp (e.g., DynamicKV) progressively trim preceding layers, then re-quantize trimmed layers
        old_lens = [c.k_hat.shape[2] for c in self._raw_seq_caches]
        self._raw_seq_caches = self.seq_comp.progressive_update(layer_idx, self._raw_seq_caches, meta)
        for l_idx in range(len(self._raw_seq_caches)):
            if self._raw_seq_caches[l_idx].k_hat.shape[2] != old_lens[l_idx]:
                layer_caches[l_idx] = self._quantize_seq_cache(l_idx, self._raw_seq_caches[l_idx], meta)
        return layer_caches
