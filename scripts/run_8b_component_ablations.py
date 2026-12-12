"""ICML Table: 8B-Scale Component Ablation Study (OpenOneRec-8B @ 8K, Amazon Reviews 2023).

Systematically ablates EVERY algorithmic module of RecBitFoldV26 at matched ~86% (7.1x)
compression on N=60 real Amazon Reviews 2023 8K user histories with paired t-tests:
  1. Full RecBitFoldV26 (all modules ON)
  2. w/o Online Per-Channel Affine Whitening
  3. w/o Pre-RoPE Canonical Un-Rotation
  4. w/o Per-KV-Head Independent Selection
  5. w/o Theorem 1 Opposite-Sign Curvature Cancellation
  6. w/o Entropy-Damped Multiplicity n_eff
  7. w/o Long-Tail Rarity Priority
  8. w/o 2D Cross-Layer Adaptive Allocation (Uniform flat M & r)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression import IdentityCompressor, RecBitFoldCompressor, RecBitFoldConfig
from kvrec.eval import relative_drop_pct
from kvrec.models.hf_wrapper import HFGenRecWrapper
from scripts.run_openonerec_a800 import build_amazon2023_text_prompts


def main() -> None:
    p = argparse.ArgumentParser(description="OpenOneRec-8B 8K Component Ablation Study (ICML Table)")
    p.add_argument("--model", type=str, default="OpenOneRec/OneRec-8B")
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--max_stream_records", type=int, default=3850000)
    p.add_argument("--target_tokens", type=int, default=8192)
    p.add_argument("--num_calib_users", type=int, default=4)
    p.add_argument("--num_eval_users", type=int, default=60)
    p.add_argument("--cand_chunk_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_json", type=str, default="results/icml/ablation_8b_8k_N60.json")
    args = p.parse_args()

    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)
    L = wrapper.num_layers
    upd_m = max(2, L // 6)

    amz_args = argparse.Namespace(
        data_path=args.data_path,
        categories=["raw_review_Books", "raw_review_Electronics"],
        target_prompt_tokens=args.target_tokens,
        num_eval_users=args.num_eval_users,
        num_calib_users=args.num_calib_users,
        num_neg_candidates=99,
        max_stream_records=args.max_stream_records,
        seed=args.seed,
    )
    records, _ = build_amazon2023_text_prompts(amz_args, wrapper.tokenizer)
    calib_recs = records[: args.num_calib_users]
    eval_recs = records[args.num_calib_users :]
    avg_len = float(np.mean([r["prompt_ids"].shape[1] for r in eval_recs]))
    print(f"[8B Component Ablation] {args.model} (L={L}) | N={len(eval_recs)} users | avg_tokens={avg_len:.0f}")

    calib_batches = [(r["prompt_ids"], None, None, r["token_rarity"], r["token_span_ids"]) for r in calib_recs]
    calib_pre, q_norm2 = wrapper.extract_calibration_kv(calib_batches, pre_rope=True)
    calib_post, _ = wrapper.extract_calibration_kv(calib_batches, pre_rope=False)

    base_kw = dict(
        target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
        use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
        attn_anchor_weight=0.50, use_span_local_fold=True,
        use_entropy_multiplicity=True, multiplicity_power=0.30, per_head_selection=True,
        use_calibrated_slots=True, use_progressive_bits=True, use_calibrated_curv=True,
        w_tail=0.50, w_mult=0.35, w_recent=0.15,
    )

    def _mk(name: str, pre_rope: bool = True, use_curv_mask: bool = True, **overrides):
        kw = dict(base_kw)
        kw.update(overrides)
        return (name, RecBitFoldCompressor(RecBitFoldConfig(**kw), name=name), pre_rope, use_curv_mask)

    suite = [
        ("FP16_Full", IdentityCompressor(), False, False),
        _mk("Full_RecBitFoldV26"),
        _mk("wo_ChannelWhitening", use_channel_whitening=False),
        _mk("wo_PreRoPE_Folding", pre_rope=False),
        _mk("wo_PerHeadSelection", per_head_selection=False),
        _mk("wo_CurvatureCancel", use_calibrated_curv=False, use_curv_mask=False),
        _mk("wo_EntropyMultiplicity", use_entropy_multiplicity=False),
        _mk("wo_TailRarityPriority", w_tail=0.0, w_mult=0.50, w_recent=0.50, attn_anchor_weight=0.95),
        _mk("wo_2D_AdaptiveDepth", use_calibrated_slots=False, use_progressive_bits=False),
    ]

    results: Dict[str, Dict] = {}
    fp_ndcg_arr = None
    fp_ref = None

    for name, comp, use_pre, use_curv in suite:
        comp.calibrate(calib_pre if use_pre else calib_post)
        nlls, ndcgs, head_n, tail_n, saves = [], [], [], [], []
        qn_arg = q_norm2 if use_curv else None
        for rec in eval_recs:
            cache, clayers, st = wrapper.prefill_and_compress(
                rec["prompt_ids"], comp,
                token_rarity=rec["token_rarity"],
                token_span_ids=rec["token_span_ids"],
                collect_attn_weights=(name != "FP16_Full"),
                pre_rope=use_pre,
            )
            saves.append(st["memory_saving_pct"])
            nll, _ = wrapper.score_continuation_nll(cache, clayers, rec["target_ids"], q_norm2_over_d=qn_arg)
            nlls.append(nll)
            scores = wrapper.score_candidate_items_ndcg(
                cache, clayers, rec["cand_ids"], chunk_size=args.cand_chunk_size, q_norm2_over_d=qn_arg
            )
            rank = int((scores > scores[0]).sum().item()) + 1
            nd = (1.0 / math.log2(rank + 1.0)) if rank <= 100 else 0.0
            ndcgs.append(nd)
            if rec["target_tier"] == 0:
                head_n.append(nd)
            elif rec["target_tier"] == 2:
                tail_n.append(nd)
            del cache, clayers

        nd_arr = np.array(ndcgs, dtype=np.float64)
        if name == "FP16_Full":
            fp_ndcg_arr = nd_arr
            p_val = 1.0
        else:
            _, p_val = sp_stats.ttest_rel(fp_ndcg_arr, nd_arr)
            p_val = float(p_val) if np.isfinite(p_val) else 1.0

        m = {
            "memory_saving_pct": float(np.mean(saves)),
            "compression_ratio": float(100.0 / max(100.0 - float(np.mean(saves)), 1e-6)),
            "PPL": float(math.exp(min(float(np.mean(nlls)), 20.0))),
            "NLL": float(np.mean(nlls)),
            "NDCG@100": float(np.mean(ndcgs)),
            "Head_NDCG@100": float(np.mean(head_n)) if head_n else 0.0,
            "Tail_NDCG@100": float(np.mean(tail_n)) if tail_n else 0.0,
            "paired_t_p": p_val,
            "per_user_ndcg": [float(x) for x in ndcgs],
            "per_user_nll": [float(x) for x in nlls],
        }
        if name == "FP16_Full":
            fp_ref = m
        m["dAll_pct"] = relative_drop_pct(m["NDCG@100"], fp_ref["NDCG@100"])
        m["dHead_pct"] = relative_drop_pct(m["Head_NDCG@100"], fp_ref["Head_NDCG@100"])
        m["dTail_pct"] = relative_drop_pct(m["Tail_NDCG@100"], fp_ref["Tail_NDCG@100"])
        results[name] = m
        print(
            f"  {name:26s} | Save={m['memory_saving_pct']:5.1f}% ({m['compression_ratio']:4.2f}x) | "
            f"PPL={m['PPL']:6.3f} | NDCG={m['NDCG@100']:.4f} ({m['dAll_pct']:+6.2f}%, p={p_val:.3f}) | "
            f"Head={m['Head_NDCG@100']:.4f} ({m['dHead_pct']:+6.2f}%) | Tail={m['Tail_NDCG@100']:.4f} ({m['dTail_pct']:+6.2f}%)"
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "model": args.model,
                "num_layers": L,
                "avg_prompt_tokens": avg_len,
                "num_eval_users": len(eval_recs),
                "results": results,
            },
            indent=2,
        )
    )
    print(f"\n[Saved 8B Component Ablation] {out_p}")


if __name__ == "__main__":
    main()
