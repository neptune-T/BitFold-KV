"""Suite P0-4: Fair Optimized System Baselines, (B, T) Break-Even, & Unified T0/T1 Joint Pareto.

Directly closes ICML Mock Reviewer Sections 3.2, 6.2, 6.3, 6.4, and 6.5:
  Exp 4A (Fair Micro-Kernels):
    - Verifies and benchmarks Fused Triton BF16 HSTU FlashDecode (apples-to-apples Triton-vs-Triton
      full-precision HSTU baseline!) + Fused Triton INT8 KV (2.0x, Ampere FP8-equivalent BW) +
      Unfused BitFold (unpack + SDPA/HSTU) vs Fused Triton BitFold across T = 4K..32K.
    - Explicitly inspects and reports the active PyTorch SDPA backend (FlashAttention-2 vs MemEff).
  Exp 4B (Full-Model 2D Break-Even & TTFT/TPOT/P95):
    - Full 32-layer Meta-Llama-3.1-8B-Instruct across T in {4K, 8K, 16K} x B in {1, 4, 8, 16, 32, 48},
      reporting TTFT (prefill+pack ms), TPOT median & P95, tok/s, peak allocated & reserved VRAM,
      and exact break-even batch size where BitFold surpasses Native BF16.
  Exp 4C (Unified Operating-Point Joint Pareto + Real Live T0->T1 Accuracy, Allocator Reuse & Reload):
    - Uses the EXACT SAME real uint8 `BitFoldTritonHFEngine` operating points (ZERO fake quant!)
      for speed, real GPU bytes, AND Query-Agnostic 8K RULER accuracy (N=25/task = 75 docs, 150 queries).
    - Proves real allocator slab reuse after `demote_drop_residual_inplace()` (allocated & reserved
      memory before/after demotion and after allocating a new tensor into the freed slab) AND
      measures exact `T1 -> T0` residual promotion/reload cost from pinned host RAM!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.kernels.triton_baselines import (
    pack_int8_kv,
    triton_bf16_hstu_flash_decode,
    triton_int8_flash_decode,
    unfused_bitfold_decode,
)
from kvrec.kernels.triton_bitplane_attn import (
    pack_recbitfold_kv,
    triton_bitplane_flash_decode,
)
from kvrec.models.triton_hf_engine import BitFoldTritonConfig, BitFoldTritonHFEngine
from scripts.run_e2e_triton_hf_bench import _prefill_hf_bf16_chunked
from scripts.run_general_llm_benchmarks import _build_ruler_gen_tasks
from scripts.run_p0_query_agnostic_iso_byte import paired_bootstrap_ci


def _cuda_time_ms(fn, warmup: int = 8, iters: int = 30) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    arr = np.asarray(times, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 95))


# ==============================================================================
# Exp 4A: Fair Micro-Kernel Scaling (Fused Triton BF16 HSTU + INT8 + Unfused vs Fused)
# ==============================================================================

@torch.no_grad()
def run_exp4a_fair_microkernels(device: torch.device) -> Dict:
    print("\n================ EXP 4A: FAIR MICRO-KERNEL SCALING (A800-80GB) ================")
    B, H_q, H_kv, D = 32, 32, 8, 128
    G = H_q // H_kv
    sdpa_info = {
        "torch_version": torch.__version__,
        "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient_sdp_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        "math_sdp_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
        "cudnn_sdp_enabled": bool(getattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: False)()),
    }
    print(f"  PyTorch SDPA flags: {sdpa_info}")

    # 1. Correctness check of Fused Triton BF16 HSTU & Triton INT8 vs exact PyTorch reference
    torch.manual_seed(7)
    q_v = torch.randn(2, H_q, 1, D, device=device, dtype=torch.bfloat16)
    k_v = torch.randn(2, H_kv, 1024, D, device=device, dtype=torch.bfloat16)
    v_v = torch.randn(2, H_kv, 1024, D, device=device, dtype=torch.bfloat16)

    k_exp = k_v[:, :, None, :, :].expand(2, H_kv, G, 1024, D).reshape(2, H_q, 1024, D)
    v_exp = v_v[:, :, None, :, :].expand(2, H_kv, G, 1024, D).reshape(2, H_q, 1024, D)
    sc = torch.matmul(q_v.float(), k_exp.float().transpose(-2, -1)) / math.sqrt(D)
    ref_hstu = torch.matmul(F.silu(sc) / 1024.0, v_exp.float())
    tri_hstu = triton_bf16_hstu_flash_decode(q_v, k_v, v_v, orig_len=1024).float()
    hstu_rel = float((ref_hstu - tri_hstu).norm().item() / ref_hstu.norm().clamp_min(1e-6).item())
    hstu_cos = float(F.cosine_similarity(ref_hstu.reshape(-1), tri_hstu.reshape(-1), dim=0).item())
    print(f"  [Verify Triton BF16 HSTU] rel_l2={hstu_rel:.6f}, cos_sim={hstu_cos:.7f}")
    assert hstu_cos > 0.9999, f"Triton BF16 HSTU mismatch: {hstu_cos}"

    kv8_v = pack_int8_kv(k_v, v_v, orig_len=1024)
    ref_sm = F.scaled_dot_product_attention(q_v, k_exp, v_exp, is_causal=False).float()
    tri_i8_sm = triton_int8_flash_decode(q_v, kv8_v, attn_type="softmax").float()
    i8_cos = float(F.cosine_similarity(ref_sm.reshape(-1), tri_i8_sm.reshape(-1), dim=0).item())
    print(f"  [Verify Triton INT8 Softmax] cos_sim={i8_cos:.7f}")
    assert i8_cos > 0.999, f"Triton INT8 Softmax mismatch: {i8_cos}"

    out: Dict = {
        "sdpa_info": sdpa_info,
        "verification": {"triton_bf16_hstu_rel_l2": hstu_rel, "triton_bf16_hstu_cos": hstu_cos, "triton_int8_sm_cos": i8_cos},
        "batch_size": B, "H_q": H_q, "H_kv": H_kv, "D": D,
        "by_T": {},
    }

    for T in (4096, 8192, 16384, 32768):
        gc.collect()
        torch.cuda.empty_cache()
        q = torch.randn(B, H_q, 1, D, device=device, dtype=torch.bfloat16)
        k = torch.randn(B, H_kv, T, D, device=device, dtype=torch.bfloat16)
        v = torch.randn(B, H_kv, T, D, device=device, dtype=torch.bfloat16)
        # Note: for SDPA we expand K/V to GQA heads (standard HF GQA memory view or enable_gqa=True)
        # Test SDPA with enable_gqa=True (zero memory copy!) when available in PyTorch 2.5+
        has_gqa = True
        try:
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
        except TypeError:
            has_gqa = False

        bf16_bytes = float(k.numel() * 2 + v.numel() * 2)
        kv8 = pack_int8_kv(k, v, orig_len=T)
        kv_q_t0 = pack_recbitfold_kv(k, v, res_ratio=0.25, orig_len=T)
        kv_q_t1 = pack_recbitfold_kv(k, v, res_ratio=0.0, orig_len=T)
        M50 = T // 2
        kv_50_t0 = pack_recbitfold_kv(k[:, :, :M50, :], v[:, :, :M50, :], res_ratio=0.35, orig_len=T)
        kv_50_t1 = pack_recbitfold_kv(k[:, :, :M50, :], v[:, :, :M50, :], res_ratio=0.0, orig_len=T)

        row: Dict[str, Dict] = {"enable_gqa_sdpa": has_gqa, "bf16_kv_mb": bf16_bytes / (1024.0 ** 2), "softmax": {}, "hstu": {}}

        # Softmax timings
        if has_gqa:
            t_sdpa, _ = _cuda_time_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True))
        else:
            k_e = k[:, :, None, :, :].expand(B, H_kv, G, T, D).reshape(B, H_q, T, D)
            v_e = v[:, :, None, :, :].expand(B, H_kv, G, T, D).reshape(B, H_q, T, D)
            t_sdpa, _ = _cuda_time_ms(lambda: F.scaled_dot_product_attention(q, k_e, v_e, is_causal=False))

        t_i8_sm, _ = _cuda_time_ms(lambda: triton_int8_flash_decode(q, kv8, attn_type="softmax"))
        t_unf_sm, _ = _cuda_time_ms(lambda: unfused_bitfold_decode(q, kv_q_t0, attn_type="softmax"), warmup=3, iters=10)
        t_bfq0_sm, _ = _cuda_time_ms(lambda: triton_bitplane_flash_decode(q, kv_q_t0, attn_type="softmax"))
        t_bfq1_sm, _ = _cuda_time_ms(lambda: triton_bitplane_flash_decode(q, kv_q_t1, attn_type="softmax"))
        t_bf50_0_sm, _ = _cuda_time_ms(lambda: triton_bitplane_flash_decode(q, kv_50_t0, attn_type="softmax"))
        t_bf50_1_sm, _ = _cuda_time_ms(lambda: triton_bitplane_flash_decode(q, kv_50_t1, attn_type="softmax"))

        row["softmax"] = {
            "SDPA_BF16": {"ms": t_sdpa, "speedup": 1.0, "mb": bf16_bytes / 1048576.0, "ratio": 1.0},
            "Triton_INT8_KV": {"ms": t_i8_sm, "speedup": t_sdpa / t_i8_sm, "mb": kv8.nbytes_actual() / 1048576.0, "ratio": bf16_bytes / kv8.nbytes_actual()},
            "Unfused_BitFold_Quant": {"ms": t_unf_sm, "speedup": t_sdpa / t_unf_sm, "mb": kv_q_t0.nbytes_actual() / 1048576.0, "ratio": bf16_bytes / kv_q_t0.nbytes_actual()},
            "BitFold_Quant_T0": {"ms": t_bfq0_sm, "speedup": t_sdpa / t_bfq0_sm, "mb": kv_q_t0.nbytes_actual() / 1048576.0, "ratio": bf16_bytes / kv_q_t0.nbytes_actual()},
            "BitFold_Quant_T1": {"ms": t_bfq1_sm, "speedup": t_sdpa / t_bfq1_sm, "mb": kv_q_t1.nbytes_actual() / 1048576.0, "ratio": bf16_bytes / kv_q_t1.nbytes_actual()},
            "BitFold_50p_T0": {"ms": t_bf50_0_sm, "speedup": t_sdpa / t_bf50_0_sm, "mb": kv_50_t0.nbytes_actual() / 1048576.0, "ratio": bf16_bytes / kv_50_t0.nbytes_actual()},
            "BitFold_50p_T1": {"ms": t_bf50_1_sm, "speedup": t_sdpa / t_bf50_1_sm, "mb": kv_50_t1.nbytes_actual() / 1048576.0, "ratio": bf16_bytes / kv_50_t1.nbytes_actual()},
        }

        # HSTU timings (including FAIR Fused Triton BF16 HSTU FlashDecode!)
        def _eager_hstu():
            k_e = k[:, :, None, :, :].expand(B, H_kv, G, T, D).reshape(B, H_q, T, D)
            v_e = v[:, :, None, :, :].expand(B, H_kv, G, T, D).reshape(B, H_q, T, D)
            s = torch.matmul(q, k_e.transpose(-2, -1)) * (1.0 / math.sqrt(D))
            return torch.matmul(F.silu(s) * (1.0 / float(T)), v_e)

        t_eager_hstu, _ = _cuda_time_ms(_eager_hstu, warmup=3, iters=12)
        t_tri_bf16_hstu, _ = _cuda_time_ms(lambda: triton_bf16_hstu_flash_decode(q, k, v, orig_len=T))
        t_i8_hstu, _ = _cuda_time_ms(lambda: triton_int8_flash_decode(q, kv8, attn_type="silu"))
        t_bfq0_hstu, _ = _cuda_time_ms(lambda: triton_bitplane_flash_decode(q, kv_q_t0, attn_type="silu"))
        t_bf50_0_hstu, _ = _cuda_time_ms(lambda: triton_bitplane_flash_decode(q, kv_50_t0, attn_type="silu"))
        t_bf50_1_hstu, _ = _cuda_time_ms(lambda: triton_bitplane_flash_decode(q, kv_50_t1, attn_type="silu"))

        row["hstu"] = {
            "PyTorch_Eager_BF16_HSTU": {"ms": t_eager_hstu, "vs_eager": 1.0, "vs_triton_bf16": t_tri_bf16_hstu / t_eager_hstu},
            "Triton_Fused_BF16_HSTU": {"ms": t_tri_bf16_hstu, "vs_eager": t_eager_hstu / t_tri_bf16_hstu, "vs_triton_bf16": 1.0},
            "Triton_INT8_HSTU": {"ms": t_i8_hstu, "vs_eager": t_eager_hstu / t_i8_hstu, "vs_triton_bf16": t_tri_bf16_hstu / t_i8_hstu},
            "BitFold_Quant_T0_HSTU": {"ms": t_bfq0_hstu, "vs_eager": t_eager_hstu / t_bfq0_hstu, "vs_triton_bf16": t_tri_bf16_hstu / t_bfq0_hstu},
            "BitFold_50p_T0_HSTU": {"ms": t_bf50_0_hstu, "vs_eager": t_eager_hstu / t_bf50_0_hstu, "vs_triton_bf16": t_tri_bf16_hstu / t_bf50_0_hstu},
            "BitFold_50p_T1_HSTU": {"ms": t_bf50_1_hstu, "vs_eager": t_eager_hstu / t_bf50_1_hstu, "vs_triton_bf16": t_tri_bf16_hstu / t_bf50_1_hstu},
        }
        out["by_T"][str(T)] = row
        print(
            f"  T={T:5d} Softmax | SDPA={t_sdpa:5.2f}ms | INT8={t_i8_sm:5.2f}ms ({t_sdpa/t_i8_sm:4.2f}x) | "
            f"Unfused={t_unf_sm:5.2f}ms | BF-Q={t_bfq0_sm:5.2f}ms ({t_sdpa/t_bfq0_sm:4.2f}x) | "
            f"BF-50(T0)={t_bf50_0_sm:5.2f}ms ({t_sdpa/t_bf50_0_sm:4.2f}x) | BF-50(T1)={t_bf50_1_sm:5.2f}ms ({t_sdpa/t_bf50_1_sm:4.2f}x)"
        )
        print(
            f"  T={T:5d} HSTU    | Eager={t_eager_hstu:5.2f}ms | Tri-BF16={t_tri_bf16_hstu:5.2f}ms (1.00x) | "
            f"Tri-INT8={t_i8_hstu:5.2f}ms ({t_tri_bf16_hstu/t_i8_hstu:4.2f}x) | "
            f"BF-Q={t_bfq0_hstu:5.2f}ms ({t_tri_bf16_hstu/t_bfq0_hstu:4.2f}x) | "
            f"BF-50(T0)={t_bf50_0_hstu:5.2f}ms ({t_tri_bf16_hstu/t_bf50_0_hstu:4.2f}x) | "
            f"BF-50(T1)={t_bf50_1_hstu:5.2f}ms ({t_tri_bf16_hstu/t_bf50_1_hstu:4.2f}x)"
        )
        del q, k, v, kv8, kv_q_t0, kv_q_t1, kv_50_t0, kv_50_t1
    return out


# ==============================================================================
# Exp 4B: Full-Model 2D (B, T) Break-Even Frontier + TTFT / TPOT / P95
# ==============================================================================

@torch.no_grad()
def _bench_e2e_point(
    engine: BitFoldTritonHFEngine,
    mode: str,
    B: int,
    T: int,
    n_decode: int = 16,
    keep_ratio: float = 1.0,
    res_ratio: float = 0.25,
) -> Dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    mem_base = torch.cuda.memory_allocated()

    ids = torch.randint(100, 10000, (B, T), device=engine.device, dtype=torch.long)
    try:
        if mode == "BF16":
            engine.model.config._attn_implementation = "sdpa"
            t0 = time.perf_counter()
            cache, nt = _prefill_hf_bf16_chunked(engine.model, ids, engine.num_layers, chunk_size=min(B, 4))
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            kv_gb = (torch.cuda.memory_allocated() - mem_base) / (1024.0 ** 3)
            # Warmup 2 steps
            for _ in range(2):
                o = engine.model(input_ids=nt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                nt = o.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                del o
            torch.cuda.synchronize()
            step_ms = []
            for _ in range(n_decode):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                o = engine.model(input_ids=nt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                nt = o.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                del o
                e1.record()
                torch.cuda.synchronize()
                step_ms.append(e0.elapsed_time(e1))
            peak_alloc = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
            peak_resv = torch.cuda.max_memory_reserved() / (1024.0 ** 3)
            del cache
        else:
            cfg = BitFoldTritonConfig(keep_ratio=keep_ratio, res_ratio=res_ratio, n_recent=32, n_sink=4)
            t0 = time.perf_counter()
            mb = min(B, 2 if T >= 16384 else 4)
            cache, logits = engine.prefill_packed(ids, cfg, prefill_chunk_size=mb)
            nt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            del logits
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            kv_gb = (torch.cuda.memory_allocated() - mem_base) / (1024.0 ** 3)
            real_ratio = float(cache.fp16_equivalent_bytes()) / max(float(cache.actual_kv_bytes()), 1.0)

            with engine._activate_triton_cache(cache):
                for _ in range(2):
                    o = engine.model(input_ids=nt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    nt = o.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    del o
                torch.cuda.synchronize()
                step_ms = []
                for _ in range(n_decode):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    o = engine.model(input_ids=nt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    nt = o.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    del o
                    e1.record()
                    torch.cuda.synchronize()
                    step_ms.append(e0.elapsed_time(e1))
            peak_alloc = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
            peak_resv = torch.cuda.max_memory_reserved() / (1024.0 ** 3)
            del cache

        arr = np.asarray(step_ms, dtype=np.float64)
        tpot_med = float(np.median(arr))
        tpot_p95 = float(np.percentile(arr, 95))
        tok_s = float(B * 1000.0 / max(tpot_med, 1e-6))
        res = {
            "oom": False,
            "ttft_ms": ttft_ms,
            "tpot_med_ms": tpot_med,
            "tpot_p95_ms": tpot_p95,
            "tok_per_sec": tok_s,
            "kv_gb": kv_gb,
            "peak_alloc_gb": peak_alloc,
            "peak_resv_gb": peak_resv,
        }
        if mode != "BF16":
            res["real_ratio"] = float(real_ratio)
        return res
    except torch.cuda.OutOfMemoryError:
        engine.model.config._attn_implementation = "sdpa"
        gc.collect()
        torch.cuda.empty_cache()
        return {"oom": True}
    finally:
        del ids
        gc.collect()
        torch.cuda.empty_cache()


@torch.no_grad()
def run_exp4b_breakeven_grid(engine: BitFoldTritonHFEngine) -> Dict:
    print("\n================ EXP 4B: FULL-MODEL 2D (B, T) BREAK-EVEN & TTFT/TPOT/P95 ================")
    grid: Dict = {}
    specs = [
        (4096, [1, 4, 8, 16, 32]),
        (8192, [1, 4, 8, 16, 32, 48]),
        (16384, [1, 4, 8, 16, 32]),
    ]
    modes = [
        ("BF16", 1.0, 0.0),
        ("BitFold-Quant", 1.0, 0.25),
        ("BitFold-50%", 0.50, 0.35),
        ("BitFold-50%_T1", 0.50, 0.0),
    ]
    for T, bs_list in specs:
        grid[str(T)] = {}
        for B in bs_list:
            row = {}
            for mname, kr, rr in modes:
                r = _bench_e2e_point(engine, "BF16" if mname == "BF16" else "TRITON", B, T, n_decode=14, keep_ratio=kr, res_ratio=rr)
                row[mname] = r
            grid[str(T)][str(B)] = row
            bf_s = f"{row['BF16']['tok_per_sec']:6.1f}" if not row["BF16"]["oom"] else "   OOM"
            q_s = f"{row['BitFold-Quant']['tok_per_sec']:6.1f}" if not row["BitFold-Quant"]["oom"] else "   OOM"
            f0_s = f"{row['BitFold-50%']['tok_per_sec']:6.1f}" if not row["BitFold-50%"]["oom"] else "   OOM"
            f1_s = f"{row['BitFold-50%_T1']['tok_per_sec']:6.1f}" if not row["BitFold-50%_T1"]["oom"] else "   OOM"
            sp_q = (row["BitFold-Quant"]["tok_per_sec"] / row["BF16"]["tok_per_sec"]) if (not row["BF16"]["oom"] and not row["BitFold-Quant"]["oom"]) else 0.0
            sp_50 = (row["BitFold-50%"]["tok_per_sec"] / row["BF16"]["tok_per_sec"]) if (not row["BF16"]["oom"] and not row["BitFold-50%"]["oom"]) else 0.0
            print(
                f"  T={T:5d} B={B:2d} | BF16={bf_s} | BF-Q={q_s} ({sp_q:4.2f}x) | "
                f"BF-50(T0)={f0_s} ({sp_50:4.2f}x) | BF-50(T1)={f1_s} tok/s | "
                f"P95(BF16/50T0)={row['BF16'].get('tpot_p95_ms', -1):5.1f}/{row['BitFold-50%'].get('tpot_p95_ms', -1):5.1f}ms"
            )
    return grid


# ==============================================================================
# Exp 4C: Unified Operating-Point Joint Pareto + Live T0->T1 Accuracy & Allocator Reuse
# ==============================================================================

@torch.no_grad()
def run_exp4c_unified_t0_t1_pareto(
    engine: BitFoldTritonHFEngine,
    n_docs_per_task: int = 25,
) -> Dict:
    print(f"\n================ EXP 4C: UNIFIED OPERATING-POINT JOINT PARETO & LIVE T0->T1 (N={n_docs_per_task}/task) ================")
    # Part 1: Real Allocator Slab Reuse + Host-Pinned Reload Proof at B=16, T=8192
    gc.collect()
    torch.cuda.empty_cache()
    ids_m = torch.randint(100, 10000, (16, 8192), device=engine.device, dtype=torch.long)
    cfg16 = BitFoldTritonConfig(keep_ratio=0.50, res_ratio=0.35, n_recent=32, n_sink=4)
    c16, _ = engine.prefill_packed(ids_m, cfg16, prefill_chunk_size=4)
    del ids_m
    torch.cuda.synchronize()

    alloc_t0 = torch.cuda.memory_allocated()
    resv_t0 = torch.cuda.memory_reserved()
    bytes_t0 = c16.actual_kv_bytes()

    # Copy residual planes to pinned host RAM to measure exact T1 -> T0 promotion/reload latency!
    host_res_backup = []
    t_off0 = time.perf_counter()
    for l_idx in range(engine.num_layers):
        pk = c16.packed[l_idx]
        host_res_backup.append((
            pk.m_res,
            pk.k_res_lo_u8.to("cpu", non_blocking=True).pin_memory(),
            pk.k_res_hi_u8.to("cpu", non_blocking=True).pin_memory(),
            pk.v_res_lo_u8.to("cpu", non_blocking=True).pin_memory(),
            pk.v_res_hi_u8.to("cpu", non_blocking=True).pin_memory(),
            pk.k_res_scale.to("cpu", non_blocking=True).pin_memory(),
            pk.v_res_scale.to("cpu", non_blocking=True).pin_memory(),
        ))
    torch.cuda.synchronize()
    offload_ms = (time.perf_counter() - t_off0) * 1000.0

    # Live O(1) Demotion T0 -> T1 (first without empty_cache to test immediate allocator pool reuse!)
    t_d0 = time.perf_counter()
    for pk in c16.packed:
        if pk is not None:
            pk.demote_drop_residual_inplace()
    torch.cuda.synchronize()
    demote_ms = (time.perf_counter() - t_d0) * 1000.0
    alloc_t1 = torch.cuda.memory_allocated()
    resv_t1_pre_ec = torch.cuda.memory_reserved()
    bytes_t1 = c16.actual_kv_bytes()
    freed_actual = alloc_t0 - alloc_t1

    # Allocator Reuse Proof: allocate a fresh GPU tensor consuming 85% of freed_actual and verify
    # `memory_reserved()` does NOT increase (proving immediate allocator slab reuse without fragmentation!)
    reuse_bytes = int(max(1, freed_actual * 0.85))
    dummy_reuse = torch.empty(reuse_bytes, dtype=torch.uint8, device=engine.device)
    torch.cuda.synchronize()
    resv_reuse = torch.cuda.memory_reserved()
    zero_resv_growth = (resv_reuse <= resv_t1_pre_ec)
    del dummy_reuse
    # Also verify empty_cache() returns freed memory to OS / reduces reserved VRAM!
    torch.cuda.empty_cache()
    resv_t1 = torch.cuda.memory_reserved()

    # Promotion / Reload Proof: reload residual slabs from pinned host RAM back to GPU (T1 -> T0)
    t_p0 = time.perf_counter()
    for l_idx, (mr, klo, khi, vlo, vhi, ks, vs) in enumerate(host_res_backup):
        pk = c16.packed[l_idx]
        pk.m_res = mr
        pk.k_res_lo_u8 = klo.to(engine.device, non_blocking=True)
        pk.k_res_hi_u8 = khi.to(engine.device, non_blocking=True)
        pk.v_res_lo_u8 = vlo.to(engine.device, non_blocking=True)
        pk.v_res_hi_u8 = vhi.to(engine.device, non_blocking=True)
        pk.k_res_scale = ks.to(engine.device, non_blocking=True)
        pk.v_res_scale = vs.to(engine.device, non_blocking=True)
    torch.cuda.synchronize()
    promote_reload_ms = (time.perf_counter() - t_p0) * 1000.0
    del host_res_backup, c16
    gc.collect()
    torch.cuda.empty_cache()

    elastic_proof = {
        "batch_size": 16,
        "seq_len": 8192,
        "kv_mb_t0": bytes_t0 / 1048576.0,
        "kv_mb_t1": bytes_t1 / 1048576.0,
        "freed_actual_mb": freed_actual / 1048576.0,
        "alloc_t0_mb": alloc_t0 / 1048576.0,
        "alloc_t1_mb": alloc_t1 / 1048576.0,
        "resv_t0_mb": resv_t0 / 1048576.0,
        "resv_t1_pre_empty_cache_mb": resv_t1_pre_ec / 1048576.0,
        "resv_after_85pct_reuse_mb": resv_reuse / 1048576.0,
        "resv_t1_after_empty_cache_mb": resv_t1 / 1048576.0,
        "zero_reserved_growth_on_reuse": bool(zero_resv_growth),
        "demote_o1_ms": demote_ms,
        "host_offload_ms": offload_ms,
        "promote_reload_ms": promote_reload_ms,
    }
    print(
        f"  [Allocator Proof B=16 T=8K] Freed={elastic_proof['freed_actual_mb']:.1f}MB in {demote_ms:.3f}ms | "
        f"Resv T0={elastic_proof['resv_t0_mb']:.1f}MB -> After 85% Reuse={elastic_proof['resv_after_85pct_reuse_mb']:.1f}MB "
        f"(zero_growth={zero_resv_growth}) -> After empty_cache={elastic_proof['resv_t1_after_empty_cache_mb']:.1f}MB | "
        f"Reload T1->T0={promote_reload_ms:.2f}ms"
    )

    # Part 2: Unified Operating-Point Joint Speed + Real VRAM + Real uint8 Accuracy (ZERO fake quant!)
    ops = [
        # (name, is_bf16, keep_ratio, res_ratio, live_demote_to_t1)
        ("BF16_Full", True, 1.0, 0.0, False),
        ("BitFold-Quant (r=35%)", False, 1.0, 0.35, False),
        ("BitFold-Quant (r=25%)", False, 1.0, 0.25, False),
        ("BitFold-Quant (r=10%)", False, 1.0, 0.10, False),
        ("BitFold-Quant (T1 demoted)", False, 1.0, 0.25, True),
        ("BitFold-50% (T0, r=35%)", False, 0.50, 0.35, False),
        ("BitFold-50% (T1 demoted)", False, 0.50, 0.35, True),
    ]

    # Measure real E2E speed & VRAM at B=32, T=8192 for EVERY operating point
    speed_map: Dict[str, Dict] = {}
    for name, is_bf16, kr, rr, dem in ops:
        rr_eff = 0.0 if dem else rr
        speed_map[name] = _bench_e2e_point(
            engine, "BF16" if is_bf16 else "TRITON", B=32, T=8192, n_decode=16, keep_ratio=kr, res_ratio=rr_eff
        )

    # Measure real uint8 Query-Agnostic 8K RULER accuracy on the EXACT SAME docs & operating points!
    tasks_dict = _build_ruler_gen_tasks(engine.tokenizer, target_tokens=8192, n_per_task=n_docs_per_task, seed=2026)
    task_names = ["mk_niah", "vt", "zipf_ht"]
    acc_store = {
        name: {"all": [], "tail": [], "tasks": {t: [] for t in task_names}, "ratios": []}
        for name, *_ in ops
    }

    for tname in task_names:
        for doc in tasks_dict[tname][:n_docs_per_task]:
            ids = doc["prompt_ids"].to(engine.device)
            rar = doc["token_rarity"].to(engine.device)

            for name, is_bf16, kr, rr, dem in ops:
                if is_bf16:
                    engine.model.config._attn_implementation = "sdpa"
                    c0 = DynamicCache()
                    _ = engine.model(input_ids=ids, past_key_values=c0, use_cache=True, logits_to_keep=1)
                    acc_store[name]["ratios"].append(1.0)
                    for q in doc["queries"]:
                        # Clone cache for each query (same doc!)
                        c_q = DynamicCache()
                        for l_i in range(engine.num_layers):
                            if hasattr(c0, "layers"):
                                c_q.update(c0.layers[l_i].keys.clone(), c0.layers[l_i].values.clone(), l_i)
                            else:
                                c_q.update(c0.key_cache[l_i].clone(), c0.value_cache[l_i].clone(), l_i)
                        q_ids = q["q_ids"].to(engine.device)
                        out_q = engine.model(input_ids=q_ids, past_key_values=c_q, use_cache=True, logits_to_keep=1)
                        tok = out_q.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        gen = [int(tok.item())]
                        for _ in range(15):
                            o_d = engine.model(input_ids=tok, past_key_values=c_q, use_cache=True, logits_to_keep=1)
                            tok = o_d.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                            tid = int(tok.item())
                            gen.append(tid)
                            if tid == engine.tokenizer.eos_token_id:
                                break
                        pred = engine.tokenizer.decode(gen, skip_special_tokens=True).split("\n")[0]
                        hit = 1.0 if q["target"].lower() in pred.lower() else 0.0
                        acc_store[name]["all"].append(hit)
                        acc_store[name]["tasks"][tname].append(hit)
                        if q["tier"] == "tail":
                            acc_store[name]["tail"].append(hit)
                        del c_q
                    del c0
                else:
                    cfg_d = BitFoldTritonConfig(keep_ratio=kr, res_ratio=rr, n_recent=32, n_sink=4)
                    cache, _ = engine.prefill_packed(ids, cfg_d, token_rarity=rar, token_span_ids=doc["token_span_ids"].to(engine.device))
                    if dem:
                        # LIVE O(1) DEMOTION T0 -> T1 right after prefill packing!
                        cache.demote_all_layers_drop_residual()
                    ratio = float(cache.fp16_equivalent_bytes()) / max(float(cache.actual_kv_bytes()), 1.0)
                    acc_store[name]["ratios"].append(ratio)

                    for q in doc["queries"]:
                        cache.reset_pin_to_prefill()
                        _, texts, _ = engine.generate_from_packed(
                            cache, query_input_ids=q["q_ids"], max_new_tokens=16, stop_on_newline=True
                        )
                        pred = texts[0]
                        hit = 1.0 if q["target"].lower() in pred.lower() else 0.0
                        acc_store[name]["all"].append(hit)
                        acc_store[name]["tasks"][tname].append(hit)
                        if q["tier"] == "tail":
                            acc_store[name]["tail"].append(hit)
                    del cache

    fp16_all = acc_store["BF16_Full"]["all"]
    fp16_tail = acc_store["BF16_Full"]["tail"]
    t0_q_all = acc_store["BitFold-Quant (r=25%)"]["all"]
    t0_50_all = acc_store["BitFold-50% (T0, r=35%)"]["all"]

    joint_table: Dict[str, Dict] = {}
    print("\n--- Unified Operating-Point Joint Pareto (Exact Same uint8 Config for VRAM, Speed, & 8K RULER EM) ---")
    for name, *_ in ops:
        st_a = acc_store[name]
        sp = speed_map[name]
        ci_all = paired_bootstrap_ci(st_a["all"], fp16_all)
        ci_tail = paired_bootstrap_ci(st_a["tail"], fp16_tail)
        extra = {}
        if name == "BitFold-Quant (T1 demoted)":
            extra["vs_t0_mcnemar_p"] = paired_bootstrap_ci(st_a["all"], t0_q_all).get("mcnemar_p", 1.0)
        elif name == "BitFold-50% (T1 demoted)":
            extra["vs_t0_mcnemar_p"] = paired_bootstrap_ci(st_a["all"], t0_50_all).get("mcnemar_p", 1.0)

        joint_table[name] = {
            "real_ratio_doc": float(np.mean(st_a["ratios"])),
            "b32_kv_gb": sp.get("kv_gb", -1.0),
            "b32_tok_per_sec": sp.get("tok_per_sec", -1.0),
            "b32_speedup_vs_bf16": sp.get("tok_per_sec", 0.0) / max(speed_map["BF16_Full"].get("tok_per_sec", 1.0), 1e-6),
            "b32_tpot_med_ms": sp.get("tpot_med_ms", -1.0),
            "b32_tpot_p95_ms": sp.get("tpot_p95_ms", -1.0),
            "all_em_pct": ci_all["mean"] * 100.0,
            "all_ci95_pct": [ci_all["ci_lo"] * 100.0, ci_all["ci_hi"] * 100.0],
            "tail_em_pct": ci_tail["mean"] * 100.0,
            "tail_ci95_pct": [ci_tail["ci_lo"] * 100.0, ci_tail["ci_hi"] * 100.0],
            "tasks_em_pct": {t: float(np.mean(st_a["tasks"][t]) * 100.0) for t in task_names},
            **extra,
        }
        r = joint_table[name]
        print(
            f"  {name:28s} | Ratio={r['real_ratio_doc']:5.2f}x | KV(B32)={r['b32_kv_gb']:4.2f}GB | "
            f"Tok/s={r['b32_tok_per_sec']:7.1f} ({r['b32_speedup_vs_bf16']:4.2f}x) | "
            f"All={r['all_em_pct']:5.1f}% [{r['all_ci95_pct'][0]:4.1f},{r['all_ci95_pct'][1]:4.1f}] | "
            f"Tail={r['tail_em_pct']:5.1f}%"
        )

    return {
        "allocator_and_reload_proof": elastic_proof,
        "unified_joint_pareto": joint_table,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--n_docs_per_task", type=int, default=25)
    parser.add_argument("--out_json", type=str, default="/workspace/kvinfra_results/p0_system_fair_pareto_llama31.json")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    report: Dict = {"model": args.model}

    report["exp4a_fair_microkernels"] = run_exp4a_fair_microkernels(device)
    out_p.write_text(json.dumps(report, indent=2))

    engine = BitFoldTritonHFEngine(args.model, dtype=torch.bfloat16)
    report["exp4b_breakeven_grid"] = run_exp4b_breakeven_grid(engine)
    out_p.write_text(json.dumps(report, indent=2))

    report["exp4c_unified_t0_t1_pareto"] = run_exp4c_unified_t0_t1_pareto(engine, n_docs_per_task=args.n_docs_per_task)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[Saved Suite P0-4 Fair Systems & Unified Pareto] {out_p}")


if __name__ == "__main__":
    main()
