"""V3-4 Official Baseline Parity Audit (TurboQuant MSE/Prod + ExpectedAttention Real-Q)
& Fixed SCBench Multi-Query Shared-Context Re-Evaluation (Zero Q6 Truncation Artifact).

Directly addresses ICML V2 Reviewer P0-4 (Baseline Parity Audit) & Section 5.3 (SCBench Ceiling Effect):
  Part A — Official Parity Audit:
    - TurboQuant_MSE (2b/3b/4b, official sink=4 + recent=32 FP16 pin + radial norm correction)
    - TurboQuant_Prod (2b/3b/4b, QJL + official sink=4 + recent=32 FP16 pin + radial norm correction)
    - ExpectedAttention (25% & 50%, calibrated on REAL extracted per-head RoPE queries Q!)
    - Evaluated side-by-side against FP16, BitFold-Quant, and BitFold-50% on:
      (1) Llama-3.1-8B 8K RULER (N=50/task = 350 queries, exact same seed=2026)
      (2) Qwen3-8B 8K RULER (N=50/task = 350 queries, exact same seed=2026)
      (3) OpenOneRec-8B & OpenOneRec-1.7B Amazon Reviews 2023 (N=500 users, exact same seed=42)
  Part B — Fixed SCBench Multi-Query Shared Context (Tokenizer-Calibrated Length, ALL 6 Query Types Intact!):
    - Re-runs SCBench on BOTH Qwen3-8B (N=40x6=240) AND Llama-3.1-8B (N=50x6=300) with tokenizer-calibrated
      length so q6_var_track (at 87% depth) is NEVER truncated on Qwen3!
    - Logs full per-query-type breakdown (q1..q6), document-clustered 95% Bootstrap CIs,
      paired diff_vs_fp16 CIs, and McNemar p-values.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression import (
    ExpectedAttentionCompressor,
    IdentityCompressor,
    KVQuantCompressor,
    KVzipCompressor,
    KeyDiffCompressor,
    MiKVCompressor,
    RecBitFoldCompressor,
    RecBitFoldConfig,
    ThinKVHybridCompressor,
    TurboQuantCompressor,
)
from kvrec.models.hf_wrapper import HFGenRecWrapper
from scripts.run_p0_genrec_large_n_stats import build_amazon2023_text_prompts, non_inferiority_bootstrap
from scripts.run_p0_query_agnostic_iso_byte import (
    evaluate_ruler_suite,
    evaluate_scbench_reuse,
)


def _calibrate_with_real_q(wrapper: HFGenRecWrapper, methods: List[Tuple[object, str, bool]], target_tokens: int = 4096) -> Dict[int, float]:
    """Calibrate methods, passing REAL extracted RoPE queries Q to ExpectedAttentionCompressor!"""
    from scripts.run_general_llm_benchmarks import _build_ruler_gen_tasks
    cal_tasks = _build_ruler_gen_tasks(wrapper.tokenizer, target_tokens=target_tokens, n_per_task=1, seed=999)
    cal_batches = []
    for tname in ("mk_niah", "vt", "zipf_ht"):
        doc = cal_tasks[tname][0]
        cal_batches.append((doc["prompt_ids"], None, None, doc["token_rarity"], doc["token_span_ids"]))
    cal_post, q_norm2 = wrapper.extract_calibration_kv(cal_batches, pre_rope=False)
    cal_q = wrapper.last_calib_q_samples
    cal_pre, _ = wrapper.extract_calibration_kv(cal_batches, pre_rope=True)
    for comp, _, use_pre in methods:
        if isinstance(comp, ExpectedAttentionCompressor):
            comp.calibrate(cal_post, layer_q_samples=cal_q)
        else:
            comp.calibrate(cal_pre if use_pre else cal_post)
    del cal_post, cal_pre
    gc.collect()
    torch.cuda.empty_cache()
    return q_norm2


def _build_parity_llm_methods() -> List[Tuple[object, str, bool]]:
    return [
        (IdentityCompressor(), "1x", False),
        (TurboQuantCompressor(bits=4, use_qjl=False, fp16_sink_pin=4, fp16_recent_pin=32, norm_correction=True, name="TurboQuant_MSE_4b_Parity"), "4x", False),
        (TurboQuantCompressor(bits=3, use_qjl=False, fp16_sink_pin=4, fp16_recent_pin=32, norm_correction=True, name="TurboQuant_MSE_3b_Parity"), "5x", False),
        (TurboQuantCompressor(bits=2, use_qjl=False, fp16_sink_pin=4, fp16_recent_pin=32, norm_correction=True, name="TurboQuant_MSE_2b_Parity"), "7x", False),
        (TurboQuantCompressor(bits=4, use_qjl=True, fp16_sink_pin=4, fp16_recent_pin=32, norm_correction=True, name="TurboQuant_Prod_4b_Parity"), "4x", False),
        (TurboQuantCompressor(bits=3, use_qjl=True, fp16_sink_pin=4, fp16_recent_pin=32, norm_correction=True, name="TurboQuant_Prod_3b_Parity"), "5x", False),
        (TurboQuantCompressor(bits=2, use_qjl=True, fp16_sink_pin=4, fp16_recent_pin=32, norm_correction=True, name="TurboQuant_Prod_2b_Parity"), "7x", False),
        (ExpectedAttentionCompressor(keep_ratio=0.50, recent_ratio=0.25, name="ExpAttn_50p_RealQ_Parity"), "2x", False),
        (ExpectedAttentionCompressor(keep_ratio=0.25, recent_ratio=0.25, name="ExpAttn_25p_RealQ_Parity"), "4x", False),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=1.0, base_bits=2, res_bits=3, target_res_ratio=0.25,
            use_calibrated_slots=False, use_user_entropy_tilt=False, use_channel_whitening=True,
            whiten_k_power=1.0, whiten_v_power=0.5, fp16_recent_pin=32, use_calibrated_curv=False,
        ), name="BitFold-Quant"), "6x", False),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=0.50, base_bits=2, res_bits=3, target_res_ratio=0.35,
            use_calibrated_slots=False, use_user_entropy_tilt=False, use_channel_whitening=True,
            whiten_k_power=1.0, whiten_v_power=0.5, attn_anchor_weight=0.35, fp16_recent_pin=32,
            use_calibrated_curv=False, per_head_selection=True,
        ), name="BitFold-50%"), "9x", True),
    ]


def _build_scbench_methods() -> List[Tuple[object, str, bool]]:
    return [
        (IdentityCompressor(), "1x", False),
        (KVQuantCompressor(bits=3, outlier_pct=0.01, name="KVQuant_3bit"), "4x", True),
        (TurboQuantCompressor(bits=3, use_qjl=False, fp16_sink_pin=4, fp16_recent_pin=32, norm_correction=True, name="TurboQuant_MSE_3b"), "5x", False),
        (MiKVCompressor(high_ratio=0.25, high_bits=4, low_bits=2, name="MiKV_4b2b"), "6x", False),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=1.0, base_bits=2, res_bits=3, target_res_ratio=0.25,
            use_calibrated_slots=False, use_user_entropy_tilt=False, use_channel_whitening=True,
            whiten_k_power=1.0, whiten_v_power=0.5, fp16_recent_pin=32, use_calibrated_curv=False,
        ), name="BitFold-Quant"), "6x", False),
        (KVzipCompressor(keep_ratio=0.50, quant_bits=4, name="KVzip_50p_Q4b"), "8x", False),
        (KeyDiffCompressor(keep_ratio=0.50, quant_bits=4, name="KeyDiff_50p_Q4b"), "8x", False),
        (ThinKVHybridCompressor(high_ratio=0.20, mid_ratio=0.35, high_bits=4, low_bits=2, name="ThinKV_Hyb_55p"), "8x", False),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=0.50, base_bits=2, res_bits=3, target_res_ratio=0.35,
            use_calibrated_slots=False, use_user_entropy_tilt=False, use_channel_whitening=True,
            whiten_k_power=1.0, whiten_v_power=0.5, attn_anchor_weight=0.35, fp16_recent_pin=32,
            use_calibrated_curv=False, per_head_selection=True,
        ), name="BitFold-50%"), "9x", True),
    ]


@torch.no_grad()
def run_genrec_turboquant_parity(model_name: str, data_path: str = "/dev/shm/kvinfra/data/amazon2023") -> Dict:
    print(f"\n================ V3-4 GENREC TURBOQUANT PARITY ({model_name}, N=500) ================", flush=True)
    wrapper = HFGenRecWrapper(model_name, dtype=torch.bfloat16)
    gargs = SimpleNamespace(
        data_path=data_path,
        target_prompt_tokens=4096,
        num_eval_users=500,
        num_calib_users=8,
        num_neg_candidates=99,
        cand_chunk_size=16,
        max_stream_records=600000,
        seed=42,
        categories=["raw_review_Books", "raw_review_Electronics"],
    )
    records, _ = build_amazon2023_text_prompts(gargs, wrapper.tokenizer)
    calib_recs = records[:8]
    eval_recs = records[8:508]

    suite = [
        (IdentityCompressor(), False, False),
        (TurboQuantCompressor(bits=3, use_qjl=False, fp16_sink_pin=4, fp16_recent_pin=32, norm_correction=True, name="TurboQuant_MSE_3b_Parity"), False, False),
        (TurboQuantCompressor(bits=3, use_qjl=True, fp16_sink_pin=4, fp16_recent_pin=32, norm_correction=True, name="TurboQuant_Prod_3b_Parity"), False, False),
        (TurboQuantCompressor(bits=2, use_qjl=False, fp16_sink_pin=4, fp16_recent_pin=32, norm_correction=True, name="TurboQuant_MSE_2b_Parity"), False, False),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=1.0, base_bits=2, res_bits=3, target_res_ratio=0.25,
            use_channel_whitening=True, per_head_selection=True, fp16_recent_pin=32,
        ), name="BitFold-Quant"), False, True),
    ]
    cal_batches = [(r["prompt_ids"], None, r["token_actions"], r["token_rarity"], r["token_span_ids"]) for r in calib_recs]
    cal_post, q_norm2 = wrapper.extract_calibration_kv(cal_batches, pre_rope=False)
    for comp, _, _ in suite:
        comp.calibrate(cal_post)
    del cal_post

    store = {c.name: {"saves": [], "ratios": [], "ndcg": [], "nll": [], "tier": []} for c, _, _ in suite}
    for u_i, rec in enumerate(eval_recs):
        shared = wrapper.prefill_shared_context(
            rec["prompt_ids"], token_rarity=rec["token_rarity"], token_span_ids=rec["token_span_ids"],
            need_attn_weights=True, need_kvzip_probe=False, need_pre_rope=False,
        )
        for comp, use_pre, use_curv in suite:
            cache, layers, st = wrapper.compress_from_shared(shared, comp, pre_rope=use_pre)
            q_curv = q_norm2 if use_curv else None
            nll, _ = wrapper.score_continuation_nll(cache, layers, rec["target_ids"], q_norm2_over_d=q_curv)
            cand_scores = wrapper.score_candidate_items_ndcg(cache, layers, rec["cand_ids"], chunk_size=16, q_norm2_over_d=q_curv)
            rank = int((cand_scores[1:] > cand_scores[0]).sum().item())
            ndcg = (1.0 / math.log2(rank + 2.0)) if rank < 100 else 0.0
            s = store[comp.name]
            s["saves"].append(st["memory_saving_pct"])
            s["ratios"].append(st["compression_ratio"])
            s["ndcg"].append(ndcg)
            s["nll"].append(nll)
            s["tier"].append(int(rec["target_tier"]))
            del cache, layers
        del shared
        if (u_i + 1) % 100 == 0:
            print(f"  [GenRec Parity {model_name}] {u_i+1}/{len(eval_recs)} users...", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    fp_all = store["FP16_Full"]["ndcg"]
    tiers = np.asarray(store["FP16_Full"]["tier"], dtype=np.int64)
    tail_mask = (tiers == 3)
    fp_tail = [x for x, m in zip(fp_all, tail_mask) if m]

    summary = {}
    for comp, _, _ in suite:
        s = store[comp.name]
        all_ni = non_inferiority_bootstrap(s["ndcg"], fp_all)
        tail_ni = non_inferiority_bootstrap([x for x, m in zip(s["ndcg"], tail_mask) if m], fp_tail)
        ppl = float(math.exp(min(float(np.mean(s["nll"])), 20.0)))
        summary[comp.name] = {
            "memory_saving_pct": float(np.mean(s["saves"])),
            "compression_ratio": float(np.mean(s["ratios"])),
            "PPL": ppl,
            "all": all_ni,
            "tail": tail_ni,
        }
        print(
            f"  {comp.name:28s} | {summary[comp.name]['compression_ratio']:4.2f}x | PPL={ppl:7.2f} | "
            f"dAll={all_ni['rel_drop_pct']:+6.2f}% UB95={all_ni['ub95']:+6.2f}% NI2={all_ni['ni_pass_2pct']} | "
            f"dTail={tail_ni['rel_drop_pct']:+6.2f}%",
            flush=True,
        )
    del wrapper
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n_ruler", type=int, default=50)
    p.add_argument("--out_json", type=str, default="/dev/shm/tmp/v3_parity_and_scbench.json")
    args = p.parse_args()

    out: Dict = {"llm_parity_ruler8k": {}, "scbench_fixed": {}, "genrec_parity_n500": {}}

    # 1. Llama-3.1-8B: Parity RULER 8K + Fixed SCBench (N=50x6=300)
    w_l = HFGenRecWrapper("NousResearch/Meta-Llama-3.1-8B-Instruct", dtype=torch.bfloat16)
    m_par = _build_parity_llm_methods()
    qn = _calibrate_with_real_q(w_l, m_par)
    out["llm_parity_ruler8k"]["Llama-3.1-8B"] = evaluate_ruler_suite(
        w_l, m_par, qn, target_tokens=8192, n_per_task=args.n_ruler, seed=2026, suite_label="llama_parity_8k"
    )
    m_sc = _build_scbench_methods()
    qn_sc = _calibrate_with_real_q(w_l, m_sc)
    out["scbench_fixed"]["Llama-3.1-8B"] = evaluate_scbench_reuse(
        w_l, m_sc, qn_sc, target_tokens=8192, n_docs=50, seed=2027
    )
    del w_l
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Qwen3-8B: Parity RULER 8K + Fixed SCBench (N=40x6=240, ZERO Q6 truncation!)
    w_q = HFGenRecWrapper("Qwen/Qwen3-8B", dtype=torch.bfloat16)
    m_par_q = _build_parity_llm_methods()
    qn_q = _calibrate_with_real_q(w_q, m_par_q)
    out["llm_parity_ruler8k"]["Qwen3-8B"] = evaluate_ruler_suite(
        w_q, m_par_q, qn_q, target_tokens=8192, n_per_task=args.n_ruler, seed=2026, suite_label="qwen3_parity_8k"
    )
    m_sc_q = _build_scbench_methods()
    qn_sc_q = _calibrate_with_real_q(w_q, m_sc_q)
    out["scbench_fixed"]["Qwen3-8B"] = evaluate_scbench_reuse(
        w_q, m_sc_q, qn_sc_q, target_tokens=8192, n_docs=40, seed=2027
    )
    del w_q
    gc.collect()
    torch.cuda.empty_cache()

    # 3. OpenOneRec-8B & 1.7B: TurboQuant MSE/Prod Official Parity on N=500 Users
    out["genrec_parity_n500"]["OpenOneRec-8B"] = run_genrec_turboquant_parity("OpenOneRec/OneRec-8B")
    out["genrec_parity_n500"]["OpenOneRec-1.7B"] = run_genrec_turboquant_parity("OpenOneRec/OneRec-1.7B")

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved V3-4 Baseline Parity & Fixed SCBench -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
