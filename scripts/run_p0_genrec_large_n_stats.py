"""Suite P0-5: Large-N (N=500 Users) OpenOneRec-8B & 1.7B Evaluation with Formal Non-Inferiority
Paired Bootstrap Statistics & Stacking Counterexample Diagnosis.

Directly closes ICML Mock Reviewer P0-3 (1.7B DynKV+KIVI counterexample), P0-5 (small OpenOneRec N),
and P0-6 (invalid p=0.947 equivalence claim -> formal Non-Inferiority Paired Bootstrap CI at delta=1%, 2%).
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression import (
    BaselineStackCompressor,
    DynamicKVCompressor,
    IdentityCompressor,
    KIVICompressor,
    KVQuantCompressor,
    MiKVCompressor,
    RecBitFoldCompressor,
    RecBitFoldConfig,
    ThinKVHybridCompressor,
    TurboQuantCompressor,
)
from kvrec.models.hf_wrapper import HFGenRecWrapper
from scripts.run_openonerec_a800 import build_amazon2023_text_prompts


def non_inferiority_bootstrap(
    method_scores: List[float],
    fp16_scores: List[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """User-level Paired Bootstrap CI & Formal Non-Inferiority Tests on relative NDCG degradation.

    Degradation (%) = 100 * (mean(FP16) - mean(Method)) / mean(FP16).
    Positive = worse than FP16; Negative = better than FP16.
    Non-inferiority at margin delta (e.g., 1.0% or 2.0%) holds when 95% upper bound UB95 < delta!
    """
    m = np.asarray(method_scores, dtype=np.float64)
    f = np.asarray(fp16_scores, dtype=np.float64)
    n = len(m)
    if n == 0 or float(f.mean()) <= 1e-12:
        return {"n": n, "mean": 0.0, "fp16_mean": 0.0, "rel_drop_pct": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "ub95": 0.0, "ni_p_1pct": 1.0, "ni_p_2pct": 1.0}
    point_drop = 100.0 * (float(f.mean()) - float(m.mean())) / float(f.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    f_b = f[idx].mean(axis=1)
    m_b = m[idx].mean(axis=1)
    drops = 100.0 * (f_b - m_b) / np.maximum(f_b, 1e-12)
    return {
        "n": n,
        "mean": float(m.mean()),
        "fp16_mean": float(f.mean()),
        "rel_drop_pct": float(point_drop),
        "ci95_lo": float(np.percentile(drops, 2.5)),
        "ci95_hi": float(np.percentile(drops, 97.5)),
        "ub95": float(np.percentile(drops, 95.0)),
        "ni_pass_1pct": bool(np.percentile(drops, 95.0) < 1.0),
        "ni_pass_2pct": bool(np.percentile(drops, 95.0) < 2.0),
        "ni_p_1pct": float(np.mean(drops >= 1.0)),
        "ni_p_2pct": float(np.mean(drops >= 2.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="OpenOneRec/OneRec-8B")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--target_prompt_tokens", type=int, default=4096)
    parser.add_argument("--num_eval_users", type=int, default=500)
    parser.add_argument("--num_calib_users", type=int, default=8)
    parser.add_argument("--num_neg_candidates", type=int, default=99)
    parser.add_argument("--cand_chunk_size", type=int, default=16)
    parser.add_argument("--max_stream_records", type=int, default=600000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_json", type=str, default="/workspace/kvinfra_results/p0_genrec_large_n_8b.json")
    args = parser.parse_args()
    args.categories = ["raw_review_Books", "raw_review_Electronics"]

    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)
    records, meta = build_amazon2023_text_prompts(args, wrapper.tokenizer)
    calib_recs = records[: args.num_calib_users]
    eval_recs = records[args.num_calib_users : args.num_calib_users + args.num_eval_users]
    avg_len = float(np.mean([r["prompt_ids"].shape[1] for r in eval_recs]))
    print(f"[P0-5 Large-N GenRec] {args.model} | Calib={len(calib_recs)} (disjoint), Eval={len(eval_recs)} users, avg_len={avg_len:.0f}")

    # Suite of key Iso-Byte GenRec contenders
    suite: List[Tuple[object, bool, bool]] = [
        # (compressor, use_pre_rope, use_curv_mask)
        (IdentityCompressor(), False, False),
        (KVQuantCompressor(bits=3, outlier_pct=0.01, name="KVQuant_3bit"), True, False),
        (TurboQuantCompressor(bits=3, use_qjl=True), False, False),
        (MiKVCompressor(high_ratio=0.25, high_bits=4, low_bits=2, name="MiKV_4b2b"), False, False),
        (ThinKVHybridCompressor(high_ratio=0.20, mid_ratio=0.35, high_bits=4, low_bits=2, name="ThinKV_Hyb_55p"), False, False),
        (BaselineStackCompressor(DynamicKVCompressor(keep_ratio=0.50), KIVICompressor(bits=2, group_size=64), name="DynKV+KIVI_2b"), False, False),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=1.0, base_bits=2, res_bits=3, target_res_ratio=0.25,
            use_channel_whitening=True, per_head_selection=True, fp16_recent_pin=32,
        ), name="BitFold-Quant"), False, True),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=0.50, base_bits=2, res_bits=3, target_res_ratio=0.35,
            use_channel_whitening=True, per_head_selection=True, fp16_recent_pin=32,
        ), name="BitFold-50%"), True, True),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=0.50, base_bits=2, res_bits=3, target_res_ratio=0.0,
            use_channel_whitening=True, per_head_selection=True, fp16_recent_pin=32,
        ), name="BitFold-50% (T1)"), True, True),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=0.30, base_bits=2, res_bits=3, target_res_ratio=0.30,
            use_channel_whitening=True, per_head_selection=True, fp16_recent_pin=32,
        ), name="BitFold-30%"), True, True),
    ]

    # Calibrate on strictly disjoint calibration users
    cal_batches = [
        (r["prompt_ids"], None, r["token_actions"], r["token_rarity"], r["token_span_ids"])
        for r in calib_recs
    ]
    cal_post, q_norm2 = wrapper.extract_calibration_kv(cal_batches, pre_rope=False)
    cal_pre, _ = wrapper.extract_calibration_kv(cal_batches, pre_rope=True)
    for comp, use_pre, _ in suite:
        comp.calibrate(cal_pre if use_pre else cal_post)
    del cal_post, cal_pre
    gc.collect()
    torch.cuda.empty_cache()

    store = {
        comp.name: {"saves": [], "ratios": [], "ndcg": [], "nll": [], "tier": []}
        for comp, _, _ in suite
    }
    t0 = time.perf_counter()

    for u_i, rec in enumerate(eval_recs):
        shared = wrapper.prefill_shared_context(
            rec["prompt_ids"],
            token_rarity=rec["token_rarity"],
            token_span_ids=rec["token_span_ids"],
            need_attn_weights=True,
            need_kvzip_probe=False,
            need_pre_rope=True,
        )
        for comp, use_pre, use_curv in suite:
            cache, layers, st = wrapper.compress_from_shared(shared, comp, pre_rope=use_pre)
            q_curv = q_norm2 if use_curv else None
            nll, _ = wrapper.score_continuation_nll(cache, layers, rec["target_ids"], q_norm2_over_d=q_curv)
            cand_scores = wrapper.score_candidate_items_ndcg(
                cache, layers, rec["cand_ids"], chunk_size=args.cand_chunk_size, q_norm2_over_d=q_curv
            )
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

        if (u_i + 1) % 25 == 0 or (u_i + 1) == len(eval_recs):
            print(f"  [P0-5 {args.model}] {u_i+1}/{len(eval_recs)} users ({(time.perf_counter()-t0)/60:.1f} min)...", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    fp_all = store["FP16_Full"]["ndcg"]
    tiers = np.asarray(store["FP16_Full"]["tier"], dtype=np.int64)
    head_mask = (tiers == 1)
    tail_mask = (tiers == 3)
    fp_head = [x for x, m in zip(fp_all, head_mask) if m]
    fp_tail = [x for x, m in zip(fp_all, tail_mask) if m]

    summary: Dict[str, Dict] = {}
    print(f"\n================ P0-5 LARGE-N NON-INFERIORITY RESULTS ({args.model}, N={len(eval_recs)}, Head={len(fp_head)}, Tail={len(fp_tail)}) ================")
    for comp, _, _ in suite:
        s = store[comp.name]
        avg_save = float(np.mean(s["saves"]))
        avg_ratio = float(100.0 / max(100.0 - avg_save, 1e-6))
        m_head = [x for x, m in zip(s["ndcg"], head_mask) if m]
        m_tail = [x for x, m in zip(s["ndcg"], tail_mask) if m]

        ni_all = non_inferiority_bootstrap(s["ndcg"], fp_all)
        ni_head = non_inferiority_bootstrap(m_head, fp_head)
        ni_tail = non_inferiority_bootstrap(m_tail, fp_tail)
        ppl = float(math.exp(min(20.0, float(np.mean(s["nll"])))))

        summary[comp.name] = {
            "memory_saving_pct": avg_save,
            "compression_ratio": avg_ratio,
            "PPL": ppl,
            "all": ni_all,
            "head": ni_head,
            "tail": ni_tail,
        }
        print(
            f"  {comp.name:18s} | {avg_ratio:5.2f}x ({avg_save:4.1f}%) | PPL={ppl:5.2f} | "
            f"All={ni_all['mean']:.4f} (Δ={ni_all['rel_drop_pct']:+5.2f}% [{ni_all['ci95_lo']:+5.2f},{ni_all['ci95_hi']:+5.2f}], UB95={ni_all['ub95']:+5.2f}%, NI2%={'PASS' if ni_all['ni_pass_2pct'] else 'FAIL'}) | "
            f"Tail={ni_tail['mean']:.4f} (Δ={ni_tail['rel_drop_pct']:+5.2f}%, UB95={ni_tail['ub95']:+5.2f}%)"
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "model": args.model,
        "num_eval_users": len(eval_recs),
        "num_calib_users": len(calib_recs),
        "n_head": len(fp_head),
        "n_tail": len(fp_tail),
        "avg_prompt_tokens": avg_len,
        "summary": summary,
    }, indent=2))
    print(f"\n[Saved P0-5 Large-N GenRec Non-Inferiority] {out_p}")


if __name__ == "__main__":
    main()
