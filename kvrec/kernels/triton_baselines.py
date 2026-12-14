"""Fair Optimized Triton System Baselines for ICML Systems Evaluation (Table 6 & Table 7).

Provides apples-to-apples optimized Triton kernels on A800 (Ampere sm_80) so BitFold-KV is
compared against production-grade fused kernels rather than only eager PyTorch:
  1. `triton_bf16_hstu_flash_decode`: Fully-fused GQA Split-K Triton Tensor-Core BF16 HSTU SiLU
     FlashDecoding (ZERO [B, H, T] HBM allocation) — fair apples-to-apples full-precision HSTU!
  2. `triton_int8_flash_decode`: Fully-fused GQA Split-K Triton INT8 (1-byte/elem, 2.0x KV)
     FlashDecoding for BOTH Softmax & HSTU — exact Ampere A800 bandwidth equivalent of vLLM FP8 KV!
  3. `unfused_bitfold_decode`: Unpacks `PackedBitPlaneKV` to BF16 HBM then calls PyTorch SDPA /
     Triton BF16 HSTU — cleanly separates algorithmic compression from Triton kernel fusion!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from kvrec.kernels.triton_bitplane_attn import (
    PackedBitPlaneKV,
    unpack_2bit_strided,
    unpack_3bit_planar,
)

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


@dataclass
class PackedInt8KV:
    """Per-token symmetric INT8 KV Cache (1 byte/scalar + FP16 per-token scale -> ~1.97x vs BF16)."""
    k_i8: torch.Tensor       # [B, H_kv, M, D] int8
    v_i8: torch.Tensor       # [B, H_kv, M, D] int8
    k_scale: torch.Tensor    # [B, H_kv, M] float16
    v_scale: torch.Tensor    # [B, H_kv, M] float16
    orig_len: int

    def nbytes_actual(self) -> int:
        return int(
            self.k_i8.numel() * self.k_i8.element_size()
            + self.v_i8.numel() * self.v_i8.element_size()
            + self.k_scale.numel() * self.k_scale.element_size()
            + self.v_scale.numel() * self.v_scale.element_size()
        )


@torch.no_grad()
def pack_int8_kv(k: torch.Tensor, v: torch.Tensor, orig_len: Optional[int] = None) -> PackedInt8KV:
    """Pack [B, H_kv, M, D] BF16/FP16 KV into real contiguous int8 tensors + FP16 per-token scales."""
    kf = k.float()
    vf = v.float()
    ks = kf.abs().amax(dim=-1).clamp_min(1e-6) / 127.0
    vs = vf.abs().amax(dim=-1).clamp_min(1e-6) / 127.0
    k_i8 = torch.round(kf / ks.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    v_i8 = torch.round(vf / vs.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    return PackedInt8KV(
        k_i8=k_i8,
        v_i8=v_i8,
        k_scale=ks.to(torch.float16).contiguous(),
        v_scale=vs.to(torch.float16).contiguous(),
        orig_len=int(orig_len if orig_len is not None else k.shape[2]),
    )


if HAS_TRITON:
    @triton.jit
    def _bf16_hstu_splitk_kernel(
        Q_ptr, K_ptr, V_ptr, Out_ptr,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_km, stride_kd,
        stride_ob, stride_oh, stride_os, stride_od,
        M,
        INV_ORIG_LEN,
        SCALE,
        G: tl.constexpr,
        G_PAD: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        h_kv = tl.program_id(1)
        pid_s = tl.program_id(2)

        g_offs = tl.arange(0, G_PAD)
        g_mask = g_offs < G
        d_offs = tl.arange(0, D)

        q_h_offs = (h_kv * G + g_offs).to(tl.int64)
        q_ptrs = Q_ptr + b_idx.to(tl.int64) * stride_qb + q_h_offs[:, None] * stride_qh + d_offs[None, :].to(tl.int64) * stride_qd
        q_tile = tl.load(q_ptrs, mask=g_mask[:, None], other=0.0).to(tl.float16)

        tiles_total = tl.cdiv(M, BLOCK_M)
        tiles_per_split = tl.cdiv(tiles_total, NUM_SPLITS)
        t_start = pid_s * tiles_per_split
        t_end = tl.minimum(tiles_total, t_start + tiles_per_split)

        k_base = K_ptr + b_idx.to(tl.int64) * stride_kb + h_kv.to(tl.int64) * stride_kh
        v_base = V_ptr + b_idx.to(tl.int64) * stride_kb + h_kv.to(tl.int64) * stride_kh

        acc = tl.zeros([G_PAD, D], dtype=tl.float32)
        m_offs_base = tl.arange(0, BLOCK_M)

        for tile_idx in range(t_start, t_end):
            m_offs = tile_idx * BLOCK_M + m_offs_base
            m_mask = m_offs < M
            kv_offs = m_offs[:, None].to(tl.int64) * stride_km + d_offs[None, :].to(tl.int64) * stride_kd
            k_tile = tl.load(k_base + kv_offs, mask=m_mask[:, None], other=0.0).to(tl.float16)
            v_tile = tl.load(v_base + kv_offs, mask=m_mask[:, None], other=0.0).to(tl.float16)

            scores = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * SCALE
            w = scores * tl.sigmoid(scores) * INV_ORIG_LEN
            w = tl.where(m_mask[None, :], w, 0.0)
            acc += tl.dot(w.to(tl.float16), v_tile, out_dtype=tl.float32)

        o_ptrs = (
            Out_ptr
            + b_idx.to(tl.int64) * stride_ob
            + q_h_offs[:, None] * stride_oh
            + pid_s.to(tl.int64) * stride_os
            + d_offs[None, :].to(tl.int64) * stride_od
        )
        tl.store(o_ptrs, acc, mask=g_mask[:, None])


    @triton.jit
    def _int8_flash_decode_splitk_kernel(
        Q_ptr, K_i8_ptr, V_i8_ptr, K_sc_ptr, V_sc_ptr,
        Out_ptr, Lse_ptr,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_km, stride_kd,
        stride_sb, stride_sh, stride_sm,
        stride_ob, stride_oh, stride_os, stride_od,
        stride_lb, stride_lh, stride_ls,
        M,
        INV_ORIG_LEN,
        SCALE,
        IS_SOFTMAX: tl.constexpr,
        G: tl.constexpr,
        G_PAD: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        h_kv = tl.program_id(1)
        pid_s = tl.program_id(2)

        g_offs = tl.arange(0, G_PAD)
        g_mask = g_offs < G
        d_offs = tl.arange(0, D)

        q_h_offs = (h_kv * G + g_offs).to(tl.int64)
        q_ptrs = Q_ptr + b_idx.to(tl.int64) * stride_qb + q_h_offs[:, None] * stride_qh + d_offs[None, :].to(tl.int64) * stride_qd
        q_tile = tl.load(q_ptrs, mask=g_mask[:, None], other=0.0).to(tl.float16)

        tiles_total = tl.cdiv(M, BLOCK_M)
        tiles_per_split = tl.cdiv(tiles_total, NUM_SPLITS)
        t_start = pid_s * tiles_per_split
        t_end = tl.minimum(tiles_total, t_start + tiles_per_split)

        k_base = K_i8_ptr + b_idx.to(tl.int64) * stride_kb + h_kv.to(tl.int64) * stride_kh
        v_base = V_i8_ptr + b_idx.to(tl.int64) * stride_kb + h_kv.to(tl.int64) * stride_kh
        ks_base = K_sc_ptr + b_idx.to(tl.int64) * stride_sb + h_kv.to(tl.int64) * stride_sh
        vs_base = V_sc_ptr + b_idx.to(tl.int64) * stride_sb + h_kv.to(tl.int64) * stride_sh

        acc = tl.zeros([G_PAD, D], dtype=tl.float32)
        m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([G_PAD], dtype=tl.float32)
        m_offs_base = tl.arange(0, BLOCK_M)

        for tile_idx in range(t_start, t_end):
            m_offs = tile_idx * BLOCK_M + m_offs_base
            m_mask = m_offs < M
            kv_offs = m_offs[:, None].to(tl.int64) * stride_km + d_offs[None, :].to(tl.int64) * stride_kd
            s_offs = m_offs.to(tl.int64) * stride_sm

            k_sc = tl.load(ks_base + s_offs, mask=m_mask, other=0.0).to(tl.float32)
            v_sc = tl.load(vs_base + s_offs, mask=m_mask, other=0.0).to(tl.float32)
            k_i8 = tl.load(k_base + kv_offs, mask=m_mask[:, None], other=0).to(tl.float16)
            v_i8 = tl.load(v_base + kv_offs, mask=m_mask[:, None], other=0).to(tl.float16)

            scores = tl.dot(q_tile, tl.trans(k_i8), out_dtype=tl.float32) * (SCALE * k_sc[None, :])
            if IS_SOFTMAX:
                scores = tl.where(m_mask[None, :], scores, -float("inf"))
                m_ij = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new[:, None])
                p = tl.where(m_mask[None, :], p, 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]
                pw = (p * v_sc[None, :]).to(tl.float16)
                acc += tl.dot(pw, v_i8, out_dtype=tl.float32)
                m_i = m_new
            else:
                w = scores * tl.sigmoid(scores) * INV_ORIG_LEN
                w = tl.where(m_mask[None, :], w, 0.0)
                wv = (w * v_sc[None, :]).to(tl.float16)
                acc += tl.dot(wv, v_i8, out_dtype=tl.float32)

        if IS_SOFTMAX:
            acc = acc / tl.maximum(l_i[:, None], 1e-12)
            lse = m_i + tl.log(tl.maximum(l_i, 1e-12))
            l_ptrs = Lse_ptr + b_idx.to(tl.int64) * stride_lb + q_h_offs * stride_lh + pid_s.to(tl.int64) * stride_ls
            tl.store(l_ptrs, lse, mask=g_mask)

        o_ptrs = (
            Out_ptr
            + b_idx.to(tl.int64) * stride_ob
            + q_h_offs[:, None] * stride_oh
            + pid_s.to(tl.int64) * stride_os
            + d_offs[None, :].to(tl.int64) * stride_od
        )
        tl.store(o_ptrs, acc, mask=g_mask[:, None])


def _auto_splits(B: int, H_kv: int, M: int) -> int:
    par = B * H_kv
    if par >= 128:
        return 1
    if M >= 16384:
        return max(1, min(16, 128 // max(par, 1)))
    return max(1, min(8, 128 // max(par, 1)))


def triton_bf16_hstu_flash_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    orig_len: Optional[int] = None,
    num_splits: int = 0,
) -> torch.Tensor:
    """Fused Split-K Triton BF16 HSTU SiLU FlashDecoding (fair apples-to-apples full-precision HSTU)."""
    assert HAS_TRITON, "Triton is required for triton_bf16_hstu_flash_decode"
    B, H_q, T_q, D = q.shape
    assert T_q == 1
    _, H_kv, M, _ = k.shape
    G = H_q // H_kv
    G_PAD = max(16, 1 << (G - 1).bit_length())
    ns = num_splits if num_splits > 0 else _auto_splits(B, H_kv, M)
    inv_orig = 1.0 / float(max(orig_len if orig_len is not None else M, 1))
    scale = 1.0 / math.sqrt(D)

    q_3d = q.squeeze(2).contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    partial = torch.empty((B, H_q, ns, D), device=q.device, dtype=torch.float32)

    grid = (B, H_kv, ns)
    _bf16_hstu_splitk_kernel[grid](
        q_3d, k_c, v_c, partial,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        k_c.stride(0), k_c.stride(1), k_c.stride(2), k_c.stride(3),
        partial.stride(0), partial.stride(1), partial.stride(2), partial.stride(3),
        M, inv_orig, scale,
        G=G, G_PAD=G_PAD, D=D, BLOCK_M=64, NUM_SPLITS=ns,
        num_warps=4, num_stages=2,
    )
    out = partial.sum(dim=2, keepdim=True) if ns > 1 else partial
    return out.to(q.dtype)


def triton_int8_flash_decode(
    q: torch.Tensor,
    kv8: PackedInt8KV,
    attn_type: str = "softmax",
    num_splits: int = 0,
) -> torch.Tensor:
    """Fused Split-K Triton INT8 (1B/elem, 2.0x KV) FlashDecoding for Softmax or HSTU."""
    assert HAS_TRITON, "Triton is required for triton_int8_flash_decode"
    B, H_q, T_q, D = q.shape
    assert T_q == 1
    _, H_kv, M, _ = kv8.k_i8.shape
    G = H_q // H_kv
    G_PAD = max(16, 1 << (G - 1).bit_length())
    ns = num_splits if num_splits > 0 else _auto_splits(B, H_kv, M)
    is_sm = attn_type == "softmax"
    inv_orig = 1.0 / float(max(kv8.orig_len, 1))
    scale = 1.0 / math.sqrt(D)

    q_3d = q.squeeze(2).contiguous()
    partial = torch.empty((B, H_q, ns, D), device=q.device, dtype=torch.float32)
    lse = torch.empty((B, H_q, ns), device=q.device, dtype=torch.float32)

    grid = (B, H_kv, ns)
    _int8_flash_decode_splitk_kernel[grid](
        q_3d, kv8.k_i8, kv8.v_i8, kv8.k_scale, kv8.v_scale,
        partial, lse,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        kv8.k_i8.stride(0), kv8.k_i8.stride(1), kv8.k_i8.stride(2), kv8.k_i8.stride(3),
        kv8.k_scale.stride(0), kv8.k_scale.stride(1), kv8.k_scale.stride(2),
        partial.stride(0), partial.stride(1), partial.stride(2), partial.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        M, inv_orig, scale,
        IS_SOFTMAX=is_sm, G=G, G_PAD=G_PAD, D=D, BLOCK_M=64, NUM_SPLITS=ns,
        num_warps=4, num_stages=2,
    )
    if ns == 1:
        return partial.to(q.dtype)
    if is_sm:
        w = F.softmax(lse, dim=-1).unsqueeze(-1)
        return (partial * w).sum(dim=2, keepdim=True).to(q.dtype)
    return partial.sum(dim=2, keepdim=True).to(q.dtype)


@torch.no_grad()
def unfused_bitfold_decode(
    q: torch.Tensor,
    kv: PackedBitPlaneKV,
    attn_type: str = "softmax",
) -> torch.Tensor:
    """Unfused BitFold baseline: unpacks uint8 bit-planes to BF16 HBM then runs SDPA / Triton BF16 HSTU."""
    B, H_q, T_q, D = q.shape
    _, H_kv, M, _ = kv.shape_info
    G = H_q // H_kv
    k_rot = kv.k_base_cb[unpack_2bit_strided(kv.k_base_u8)] * kv.k_base_scale.float().unsqueeze(-1)
    v_rot = kv.v_base_cb[unpack_2bit_strided(kv.v_base_u8)] * kv.v_base_scale.float().unsqueeze(-1)
    if kv.m_res > 0 and kv.k_res_lo_u8 is not None:
        k_rot[:, :, :kv.m_res, :] += (
            kv.k_res_cb[unpack_3bit_planar(kv.k_res_lo_u8, kv.k_res_hi_u8)] * kv.k_res_scale.float().unsqueeze(-1)
        )
        v_rot[:, :, :kv.m_res, :] += (
            kv.v_res_cb[unpack_3bit_planar(kv.v_res_lo_u8, kv.v_res_hi_u8)] * kv.v_res_scale.float().unsqueeze(-1)
        )
    k_bf16 = (torch.matmul(k_rot, kv.rot.t()) * kv.k_cscale.unsqueeze(2) + kv.k_mu.unsqueeze(2)).to(q.dtype)
    v_bf16 = (torch.matmul(v_rot, kv.rot.t()) * kv.v_cscale.unsqueeze(2) + kv.v_mu.unsqueeze(2)).to(q.dtype)

    if attn_type == "softmax":
        k_exp = k_bf16[:, :, None, :, :].expand(B, H_kv, G, M, D).reshape(B, H_q, M, D)
        v_exp = v_bf16[:, :, None, :, :].expand(B, H_kv, G, M, D).reshape(B, H_q, M, D)
        return F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
    return triton_bf16_hstu_flash_decode(q, k_bf16, v_bf16, orig_len=kv.orig_len)
