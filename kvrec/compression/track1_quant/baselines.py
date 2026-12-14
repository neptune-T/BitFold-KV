"""Track 1 KV Quantization Baselines (2024-2026 SOTA).

Includes:
1. RTNQuantCompressor: Standard per-token group-wise uniform asymmetric quantization.
2. KIVICompressor (ICML'24): Per-channel Key quant + Per-token Value quant + FP16 recent residual.
3. QuaRotKVCompressor: Randomized Hadamard rotation + uniform quantization.
4. TurboQuantCompressor (ICLR'26 style): Random orthogonal rotation + optimal Gaussian Lloyd-Max
   codebook + 1-bit QJL unbiased inner-product residual estimator for Keys.
5. SoftmaxJensenDebiasCompressor (mid-2026 *Quantized Keys Steal Attention* style):
   Standard quantization + Softmax-only Jensen bias correction (disabled on non-Softmax SiLU!).
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch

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


def _pack_quant_result(
    k: torch.Tensor,
    k_hat: torch.Tensor,
    v_hat: torch.Tensor,
    meta: PrefillMeta,
    k_bits: float,
    v_bits: float,
    extra_meta_bytes: float,
    net_var_coeff: Optional[torch.Tensor] = None,
    slot_bits: Optional[torch.Tensor] = None,
) -> CompressedLayerKV:
    B, H, T, D = k.shape
    orig_bytes = float(B * H * T * D * 2 * 2)
    comp_bytes = float(B * H * T * D * (k_bits + v_bits) / 8.0)

    k_err_var = (k_hat.float() - k.float()).pow(2).mean(dim=-1)  # [B, H, T]
    zeros = torch.zeros((B, H, T), device=k.device, dtype=torch.float32)
    if net_var_coeff is None:
        net_var_coeff = zeros
    if slot_bits is None:
        slot_bits = torch.full((B, H, T), 0.5 * (k_bits + v_bits), device=k.device)

    stats = CompressionStats(
        orig_tokens=T,
        comp_tokens=T,
        head_dim=D,
        num_kv_heads=H,
        batch_size=B,
        orig_bytes=orig_bytes,
        comp_bytes=comp_bytes,
        extra_meta_bytes=extra_meta_bytes,
    )
    mult = torch.ones((B, H, T), device=k.device, dtype=torch.float32)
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
        key_quant_var=k_err_var,
        key_fold_var=zeros,
        slot_bitwidths=slot_bits,
    )


class RTNQuantCompressor(BaseKVCompressor):
    """Baseline 1: Uniform Asymmetric Group-Wise RTN Quantization (Per-Token K & V)."""

    def __init__(self, bits: int = 4, group_size: int = 32):
        self.bits = bits
        self.group_size = group_size
        self.name = f"T1_RTN_{bits}bit"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        k_hat, km = uniform_asym_quant_dequant(k, self.bits, dim=-1, group_size=self.group_size)
        v_hat, vm = uniform_asym_quant_dequant(v, self.bits, dim=-1, group_size=self.group_size)
        return _pack_quant_result(k, k_hat, v_hat, meta, self.bits, self.bits, km + vm)


class KIVICompressor(BaseKVCompressor):
    """Baseline 2: KIVI (ICML'24) - Per-Channel Key Quant + Per-Token Value Quant + Residual Window."""

    def __init__(self, bits: int = 4, group_size: int = 32, residual_len: int = 16):
        self.bits = bits
        self.group_size = group_size
        self.residual_len = residual_len
        self.name = f"T1_KIVI_{bits}bit"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        res = min(self.residual_len, T // 8)
        q_len = T - res

        if q_len > 0:
            # Per-channel Key quantization along sequence dim=-2
            kq_hat, km = uniform_asym_quant_dequant(
                k[:, :, :q_len, :], self.bits, dim=-2, group_size=self.group_size
            )
            # Per-token Value quantization along head dim=-1
            vq_hat, vm = uniform_asym_quant_dequant(
                v[:, :, :q_len, :], self.bits, dim=-1, group_size=self.group_size
            )
            if res > 0:
                k_hat = torch.cat([kq_hat, k[:, :, q_len:, :]], dim=2)
                v_hat = torch.cat([vq_hat, v[:, :, q_len:, :]], dim=2)
            else:
                k_hat, v_hat = kq_hat, vq_hat
        else:
            k_hat, v_hat, km, vm = k, v, 0.0, 0.0

        eff_bits = (q_len * self.bits + res * 16.0) / float(max(T, 1))
        return _pack_quant_result(k, k_hat, v_hat, meta, eff_bits, eff_bits, km + vm)


class QuaRotKVCompressor(BaseKVCompressor):
    """Baseline 3: QuaRot / Randomized Hadamard Rotation + Uniform Group Quantization."""

    def __init__(self, bits: int = 4, group_size: int = 32, seed: int = 2026):
        self.bits = bits
        self.group_size = group_size
        self.seed = seed
        self.name = f"T1_QuaRot_{bits}bit"
        self._rot_cache: Dict[tuple, torch.Tensor] = {}

    def _get_rot(self, layer_idx: int, d: int, device: torch.device) -> torch.Tensor:
        key = (layer_idx, d, str(device))
        if key not in self._rot_cache:
            self._rot_cache[key] = random_orthogonal_hadamard(d, self.seed + layer_idx * 17, device)
        return self._rot_cache[key]

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        R = self._get_rot(layer_idx, k.shape[-1], k.device)
        kr = torch.matmul(k.float(), R)
        vr = torch.matmul(v.float(), R)
        kr_hat, km = uniform_asym_quant_dequant(kr, self.bits, dim=-1, group_size=self.group_size)
        vr_hat, vm = uniform_asym_quant_dequant(vr, self.bits, dim=-1, group_size=self.group_size)
        k_hat = torch.matmul(kr_hat, R.transpose(-2, -1)).to(k.dtype)
        v_hat = torch.matmul(vr_hat, R.transpose(-2, -1)).to(v.dtype)
        return _pack_quant_result(k, k_hat, v_hat, meta, self.bits, self.bits, km + vm)


class TurboQuantCompressor(BaseKVCompressor):
    """Baseline 4: TurboQuant (Google Research, ICLR'26) — Random Rotation + Polar/Gaussian
    Lloyd-Max Codebook + 1-bit QJL Unbiased Inner-Product Residual for Keys.

    Note: Even though QJL makes E[q^T k_hat] = q^T k strictly unbiased, its non-zero residual
    variance Var(q^T (k_hat - k)) STILL triggers Softmax Jensen & HSTU SiLU curvature drift,
    and Values have no QJL rescue against long-tail collapse!
    """

    def __init__(
        self,
        bits: int = 3,
        use_qjl: bool = True,
        seed: int = 2026,
        fp16_sink_pin: int = 0,
        fp16_recent_pin: int = 0,
        norm_correction: bool = False,
        name: Optional[str] = None,
    ):
        self.bits = bits
        self.use_qjl = use_qjl and (bits >= 2)
        self.seed = seed
        self.fp16_sink_pin = fp16_sink_pin
        self.fp16_recent_pin = fp16_recent_pin
        self.norm_correction = norm_correction
        default_name = f"T1_TurboQuant_{bits}bit" if self.use_qjl else f"T1_PolarQuant_{bits}bit"
        self.name = name or default_name
        self._rot_cache: Dict[tuple, torch.Tensor] = {}
        self._qjl_cache: Dict[tuple, torch.Tensor] = {}

    def _get_mats(self, layer_idx: int, d: int, device: torch.device):
        key = (layer_idx, d, str(device))
        if key not in self._rot_cache:
            self._rot_cache[key] = random_orthogonal_hadamard(d, self.seed + layer_idx * 31, device)
            gen = torch.Generator(device="cpu").manual_seed(self.seed + 999 + layer_idx * 31)
            # Random Gaussian projection matrix S for 1-bit QJL: E[sqrt(pi/2)/d * S^T sign(S r)] = r
            self._qjl_cache[key] = torch.randn((d, d), generator=gen, dtype=torch.float32).to(device)
        return self._rot_cache[key], self._qjl_cache[key]

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        B, H, T, D = k.shape
        R, S = self._get_mats(layer_idx, D, k.device)

        n_sink = min(self.fp16_sink_pin, T // 8) if self.fp16_sink_pin > 0 else 0
        n_rec = min(self.fp16_recent_pin, max(0, T - n_sink) // 4) if self.fp16_recent_pin > 0 else 0
        q_start, q_end = n_sink, T - n_rec
        if q_end <= q_start:
            return _pack_quant_result(k, k.clone(), v.clone(), meta, 16.0, 16.0, 0.0)

        k_q = k[:, :, q_start:q_end, :]
        v_q = v[:, :, q_start:q_end, :]
        kr = torch.matmul(k_q.float(), R)
        vr = torch.matmul(v_q.float(), R)

        # Value: b-bit optimal Gaussian Lloyd-Max codebook (with optional official radial norm correction)
        cb_v = get_gaussian_codebook(self.bits, k.device)
        vr_hat, vm = codebook_quant_dequant(vr, cb_v, unbiased_radial_scale=self.norm_correction)

        if self.use_qjl:
            # Key: (b - 1)-bit Gaussian Lloyd-Max + 1-bit QJL unbiased residual!
            cb_k = get_gaussian_codebook(self.bits - 1, k.device)
            kr_base, km_base = codebook_quant_dequant(kr, cb_k, unbiased_radial_scale=self.norm_correction)
            r = kr - kr_base
            r_norm = r.norm(dim=-1, keepdim=True).clamp_min(1e-7)
            proj = torch.matmul(r, S.transpose(-2, -1))
            z = torch.where(proj >= 0, 1.0, -1.0)
            # Exact unbiased QJL reconstruction in rotated space
            r_hat = (math.sqrt(math.pi / 2.0) / float(D)) * r_norm * torch.matmul(z, S)
            kr_hat = kr_base + r_hat
            # Extra metadata: 1 FP16 residual norm per quantized token vector (2 bytes)
            km = km_base + float(r_norm.numel() * 2)
        else:
            cb_k = get_gaussian_codebook(self.bits, k.device)
            kr_hat, km = codebook_quant_dequant(kr, cb_k, unbiased_radial_scale=self.norm_correction)

        k_hat_q = torch.matmul(kr_hat, R.transpose(-2, -1)).to(k.dtype)
        v_hat_q = torch.matmul(vr_hat, R.transpose(-2, -1)).to(v.dtype)

        if n_sink > 0 or n_rec > 0:
            k_hat = k.clone()
            v_hat = v.clone()
            k_hat[:, :, q_start:q_end, :] = k_hat_q
            v_hat[:, :, q_start:q_end, :] = v_hat_q
            n_q = q_end - q_start
            n_pin = T - n_q
            eff_bits = (n_q * float(self.bits) + n_pin * 16.0) / float(T)
        else:
            k_hat, v_hat = k_hat_q, v_hat_q
            eff_bits = float(self.bits)
        return _pack_quant_result(k, k_hat, v_hat, meta, eff_bits, eff_bits, km + vm)


class SoftmaxJensenDebiasCompressor(BaseKVCompressor):
    """Baseline 5: 2026 *Quantized Keys Steal Attention* style (KIVI/RTN + Softmax-only Jensen debias)."""

    def __init__(self, bits: int = 3, group_size: int = 32):
        self.bits = bits
        self.group_size = group_size
        self.name = f"T1_JensenDebias_{bits}bit"

    def compress_layer(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta
    ) -> CompressedLayerKV:
        k_hat, km = uniform_asym_quant_dequant(k, self.bits, dim=-1, group_size=self.group_size)
        v_hat, vm = uniform_asym_quant_dequant(v, self.bits, dim=-1, group_size=self.group_size)

        # Analytical uniform quantization variance sigma^2 = Delta^2 / 12 estimated per token
        k_var = (k_hat.float() - k.float()).pow(2).mean(dim=-1)
        # Literature 2026 method only derives Softmax Jensen bias (not HSTU SiLU!)
        if meta.attn_type == "softmax":
            net_var = -k_var
            extra_var_bytes = float(k_var.numel() * 2)  # 1 FP16 var scalar per token
        else:
            net_var = torch.zeros_like(k_var)
            extra_var_bytes = 0.0

        return _pack_quant_result(
            k, k_hat, v_hat, meta, self.bits, self.bits, km + vm + extra_var_bytes, net_var_coeff=net_var
        )
