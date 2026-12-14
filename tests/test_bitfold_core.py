"""Core Algorithmic, Bit-Packing & System Invariant Unit Tests for BitFold-KV.

Runs on CPU or CUDA via either `pytest tests/test_bitfold_core.py` or `python3 tests/test_bitfold_core.py`.
Verifies:
  1. Bit-exact round-trip packing for 2-bit strided quarters & 3-bit planar bit-planes (0 bit error).
  2. Exact odd-polynomial Lloyd-Max codebook reconstruction (`_solve_odd_poly_4`).
  3. Exact algebraic Query/Output rotation & channel-whitening folding identity.
  4. Exact FlashDecoding Log-Sum-Exp merge (`_merge_packed_and_pin_lse` vs joint Softmax).
  5. O(1) Elastic HBM Demotion (`demote_drop_residual_inplace`) & `PackedBitPlaneKV.concat_batch`.
  6. RecBitFoldCompressor end-to-end Softmax + Meta HSTU SiLU compression & honest byte accounting.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression.base import PrefillMeta
from kvrec.compression.rec_bitfold import RecBitFoldCompressor, RecBitFoldConfig
from kvrec.compression.sota_2025_2026 import (
    KVQuantCompressor,
    KVzipCompressor,
    KeyDiffCompressor,
)
from kvrec.compression.track1_quant import TurboQuantCompressor
from kvrec.compression.track1_quant.utils import get_gaussian_codebook, random_orthogonal_hadamard
from kvrec.kernels.triton_bitplane_attn import (
    PackedBitPlaneKV,
    _solve_odd_poly_4,
    pack_2bit_strided,
    pack_3bit_planar,
    pack_recbitfold_kv,
    ref_bitplane_decode,
    unpack_2bit_strided,
    unpack_3bit_planar,
)
from kvrec.models.triton_hf_engine import _merge_packed_and_pin_lse


class TestBitFoldCore(unittest.TestCase):
    def test_bitplane_pack_unpack_bit_exact(self) -> None:
        torch.manual_seed(42)
        for head_dim in (64, 128, 256):
            idx2 = torch.randint(0, 4, (2, 4, 37, head_dim), dtype=torch.long)
            p2 = pack_2bit_strided(idx2)
            self.assertEqual(p2.dtype, torch.uint8)
            self.assertEqual(tuple(p2.shape), (2, 4, 37, head_dim // 4))
            self.assertTrue(torch.equal(idx2, unpack_2bit_strided(p2)))

            idx3 = torch.randint(0, 8, (2, 4, 37, head_dim), dtype=torch.long)
            lo2, hi1 = pack_3bit_planar(idx3)
            self.assertEqual(lo2.dtype, torch.uint8)
            self.assertEqual(tuple(lo2.shape), (2, 4, 37, head_dim // 4))
            self.assertEqual(tuple(hi1.shape), (2, 4, 37, head_dim // 8))
            self.assertTrue(torch.equal(idx3, unpack_3bit_planar(lo2, hi1)))

    def test_lloyd_max_polynomial_exactness(self) -> None:
        cb2 = get_gaussian_codebook(2, torch.device("cpu")).tolist()
        b = (cb2[3] - 3.0 * cb2[2]) / 3.0
        a = 2.0 * cb2[2] - 0.25 * b
        for i, target in enumerate(cb2):
            x = i - 1.5
            val = x * (a + b * x * x)
            self.assertLess(abs(val - target), 1e-6)

        cb3 = tuple(get_gaussian_codebook(3, torch.device("cpu")).tolist())
        a3, b3, c3, d3 = _solve_odd_poly_4(cb3)
        for i, target in enumerate(cb3):
            x = i - 3.5
            x2 = x * x
            val = x * (a3 + x2 * (b3 + x2 * (c3 + x2 * d3)))
            self.assertLess(abs(val - target), 1e-6)

    def test_algebraic_rotation_whitening_folding_identity(self) -> None:
        """Verify q^T ((K_rot R^T) * s_k + mu_k) == ((q * s_k) R)^T K_rot + q^T mu_k."""
        torch.manual_seed(7)
        D, M = 128, 64
        R = random_orthogonal_hadamard(D, seed=2026, device=torch.device("cpu")).float()
        q = torch.randn(4, D)
        k_rot = torch.randn(M, D)
        v_rot = torch.randn(M, D)
        s_k = torch.rand(D) * 3.0 + 0.1
        mu_k = torch.randn(D) * 5.0
        s_v = torch.rand(D) * 2.0 + 0.2
        mu_v = torch.randn(D) * 2.0

        k_full = (k_rot @ R.t()) * s_k + mu_k
        v_full = (v_rot @ R.t()) * s_v + mu_v
        scores_ref = (q @ k_full.t()) / math.sqrt(D)
        out_ref = F.softmax(scores_ref, dim=-1) @ v_full

        q_fold = ((q * s_k) @ R) / math.sqrt(D)
        q_bias = (q * mu_k).sum(dim=-1, keepdim=True) / math.sqrt(D)
        scores_fold = q_fold @ k_rot.t() + q_bias
        out_fold = ((F.softmax(scores_fold, dim=-1) @ v_rot) @ R.t()) * s_v + mu_v

        self.assertLess((scores_ref - scores_fold).abs().max().item(), 1e-4)
        self.assertLess((out_ref - out_fold).abs().max().item(), 1e-4)

    def test_lse_merge_matches_joint_softmax(self) -> None:
        torch.manual_seed(99)
        B, H_q, H_kv, M, P, D = 2, 8, 2, 128, 36, 64
        G = H_q // H_kv
        scale = 1.0 / math.sqrt(D)

        q = torch.randn(B, H_q, 1, D)
        k_body = torch.randn(B, H_kv, M, D)
        v_body = torch.randn(B, H_kv, M, D)
        k_pin = torch.randn(B, H_kv, P, D)
        v_pin = torch.randn(B, H_kv, P, D)

        k_exp_b = k_body[:, :, None, :, :].expand(B, H_kv, G, M, D).reshape(B, H_q, M, D)
        v_exp_b = v_body[:, :, None, :, :].expand(B, H_kv, G, M, D).reshape(B, H_q, M, D)
        sc_b = torch.matmul(q, k_exp_b.transpose(-2, -1)) * scale
        lse_b = torch.logsumexp(sc_b, dim=-1)
        out_b = torch.matmul(F.softmax(sc_b, dim=-1), v_exp_b)

        merged = _merge_packed_and_pin_lse(q, out_b, lse_b, k_pin, v_pin, scale)

        k_joint = torch.cat([k_body, k_pin], dim=2)[:, :, None, :, :].expand(B, H_kv, G, M + P, D).reshape(B, H_q, M + P, D)
        v_joint = torch.cat([v_body, v_pin], dim=2)[:, :, None, :, :].expand(B, H_kv, G, M + P, D).reshape(B, H_q, M + P, D)
        out_joint = torch.matmul(F.softmax(torch.matmul(q, k_joint.transpose(-2, -1)) * scale, dim=-1), v_joint)

        self.assertLess((merged - out_joint).abs().max().item(), 1e-5)

    def test_packed_kv_elastic_demotion_and_concat_batch(self) -> None:
        torch.manual_seed(11)
        B, H_kv, M, D = 2, 4, 256, 64
        k = torch.randn(B, H_kv, M, D)
        v = torch.randn(B, H_kv, M, D)
        prio = torch.rand(B, H_kv, M)

        pk1 = pack_recbitfold_kv(k[:1], v[:1], res_ratio=0.35, orig_len=M, priority=prio[:1])
        pk2 = pack_recbitfold_kv(k[1:], v[1:], res_ratio=0.35, orig_len=M, priority=prio[1:])
        merged = PackedBitPlaneKV.concat_batch([pk1, pk2])
        self.assertEqual(merged.shape_info, (2, H_kv, M, D))
        self.assertGreater(merged.m_res, 0)

        bytes_t0 = merged.nbytes_actual()
        q = torch.randn(2, H_kv * 2, 1, D)
        out_t0 = ref_bitplane_decode(q, merged, attn_type="softmax")
        self.assertTrue(torch.isfinite(out_t0).all())

        merged.demote_drop_residual_inplace()
        bytes_t1 = merged.nbytes_actual()
        self.assertEqual(merged.m_res, 0)
        self.assertIsNone(merged.k_res_lo_u8)
        self.assertLess(bytes_t1, bytes_t0)
        out_t1 = ref_bitplane_decode(q, merged, attn_type="softmax")
        self.assertTrue(torch.isfinite(out_t1).all())
        self.assertGreater(F.cosine_similarity(out_t0.reshape(-1), out_t1.reshape(-1), dim=0).item(), 0.90)

    def test_recbitfold_compressor_softmax_and_hstu(self) -> None:
        torch.manual_seed(2026)
        B, H, T, D = 1, 4, 256, 64
        for attn_type in ("softmax", "silu"):
            k = torch.randn(B, H, T, D)
            v = torch.randn(B, H, T, D)
            k[..., 0] = k[..., 0] * 15.0 + 4.0

            pos = torch.arange(T).unsqueeze(0)
            rarity = torch.linspace(0.0, 1.0, T).unsqueeze(0)
            meta = PrefillMeta(
                item_ids=pos,
                timestamps=pos,
                actions=torch.zeros_like(pos),
                positions=pos,
                attn_type=attn_type,
                num_layers=4,
                last_window_attn=torch.rand(B, H, T),
                valid_mask=torch.ones((B, T), dtype=torch.bool),
                token_rarity=rarity,
            )
            cfg = RecBitFoldConfig(
                target_keep_ratio=0.50,
                base_bits=2,
                res_bits=3,
                target_res_ratio=0.35,
                use_channel_whitening=True,
                per_head_selection=True,
                fp16_recent_pin=16,
            )
            comp = RecBitFoldCompressor(cfg)
            layer_kv = comp.compress_layer(0, k, v, meta)
            self.assertLessEqual(layer_kv.k_hat.shape[2], T)
            self.assertGreater(layer_kv.stats.memory_saving_pct, 75.0)
            self.assertTrue(torch.isfinite(layer_kv.k_hat).all())
            self.assertTrue(torch.isfinite(layer_kv.v_hat).all())

    def test_query_agnostic_and_lowbit_baselines(self) -> None:
        torch.manual_seed(123)
        B, H, T, D = 1, 4, 256, 64
        k = torch.randn(B, H, T, D)
        v = torch.randn(B, H, T, D)
        k[..., 0] = k[..., 0] * 12.0 + 3.0
        pos = torch.arange(T).unsqueeze(0)
        meta = PrefillMeta(
            item_ids=pos,
            timestamps=pos,
            actions=torch.zeros_like(pos),
            positions=pos,
            attn_type="softmax",
            num_layers=4,
            last_window_attn=torch.rand(B, H, T),
            kvzip_max_attn=torch.rand(B, H, T),
            valid_mask=torch.ones((B, T), dtype=torch.bool),
            token_rarity=torch.linspace(0.0, 1.0, T).unsqueeze(0),
        )
        for comp in (
            KVQuantCompressor(bits=3, outlier_pct=0.01),
            KVQuantCompressor(bits=2, outlier_pct=0.01),
            KeyDiffCompressor(keep_ratio=0.50),
            KeyDiffCompressor(keep_ratio=0.50, quant_bits=4),
            KVzipCompressor(keep_ratio=0.50),
            KVzipCompressor(keep_ratio=0.50, quant_bits=3),
            TurboQuantCompressor(bits=3, use_qjl=True),
            TurboQuantCompressor(bits=2, use_qjl=True),
        ):
            out = comp.compress_layer(0, k, v, meta)
            self.assertTrue(torch.isfinite(out.k_hat).all(), comp.name)
            self.assertTrue(torch.isfinite(out.v_hat).all(), comp.name)
            self.assertGreater(out.stats.compression_ratio, 1.5, comp.name)
            self.assertLess(out.stats.memory_saving_pct, 99.0, comp.name)

    def test_turboquant_official_parity_pin_and_norm(self) -> None:
        from kvrec.compression import TurboQuantCompressor
        from kvrec.compression.base import PrefillMeta

        torch.manual_seed(11)
        B, H, T, D = 1, 2, 128, 64
        k = torch.randn(B, H, T, D)
        v = torch.randn(B, H, T, D)
        pos = torch.arange(T).unsqueeze(0)
        meta = PrefillMeta(item_ids=pos, timestamps=pos, actions=torch.zeros_like(pos), positions=pos, attn_type="softmax", num_layers=1)

        for use_qjl in (False, True):
            comp = TurboQuantCompressor(bits=3, use_qjl=use_qjl, fp16_sink_pin=4, fp16_recent_pin=16, norm_correction=True)
            out = comp.compress_layer(0, k, v, meta)
            self.assertTrue(torch.allclose(out.k_hat[:, :, :4, :], k[:, :, :4, :]))
            self.assertTrue(torch.allclose(out.k_hat[:, :, -16:, :], k[:, :, -16:, :]))
            self.assertTrue(torch.allclose(out.v_hat[:, :, :4, :], v[:, :, :4, :]))
            self.assertTrue(torch.isfinite(out.k_hat).all())
            self.assertGreater(out.stats.compression_ratio, 2.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
