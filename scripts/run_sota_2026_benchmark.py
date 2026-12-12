"""2025-2026 Top-Venue SOTA Head-to-Head Benchmark Runner (ICLR'25 / NeurIPS'25 / ICLR'26 / ICML'26).

Evaluates 6 cutting-edge Training-Free 2025-2026 KV Cache Compression SOTAs:
  - MiKV (ICLR 2025): Importance-aware mixed-precision context preservation
  - PolarQuant (NeurIPS 2025): Recursive 2D polar coordinate quantization
  - KeepKV (2025/2026): Electoral-Votes multiplicity-tracked ZIP-Merging
  - Expected Attention (2025/2026): Closed-form Gaussian query-agnostic eviction
  - CriticalKV (ICML 2026): Output-perturbation value-norm weighted eviction
  - ThinKV / HqeKV (ICLR 2026 Oral): 3-tier hybrid quantization + eviction
directly against RecBitFold across 3 modes:
  --mode ckpt       : Converged HSTU / Softmax-GR checkpoints (KuaiRand-2048, ML-20M 12L)
  --mode hf_amazon  : OpenOneRec-8B on Amazon Reviews 2023 (8K tok)
  --mode hf_ruler   : Query-Agnostic RULER-Zipfian @ 8K on OpenOneRec-8B (80 queries)
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression import (
    BaselineStackCompressor,
    CriticalKVCompressor,
    ExpectedAttentionCompressor,
    IdentityCompressor,
    KIVICompressor,
    KeepKVCompressor,
    MiKVCompressor,
    PolarQuantCompressor,
    RecBitFoldCompressor,
    RecBitFoldConfig,
    ThinKVHybridCompressor,
)
from kvrec.eval import relative_drop_pct


def run_ckpt_mode(args: argparse.Namespace) -> None:
    from scripts.run_benchmark import collect_calibration_samples, evaluate_compressor, load_model_and_data

    device = torch.device(args.device)
    model, backbone, train_ds, eval_ds, meta, seq_len, future_steps = load_model_and_data(args.ckpt, device)
    calib_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False)
    calib_kv, calib_q = collect_calibration_samples(model, calib_loader, meta, seq_len - 1, device, max_batches=4)

    suite = [
        IdentityCompressor(),
        MiKVCompressor(high_ratio=0.25, high_bits=4, low_bits=2, group_size=32),
        PolarQuantCompressor(bits=2, residual_len=16),
        KeepKVCompressor(keep_ratio=0.50),
        ExpectedAttentionCompressor(keep_ratio=0.50),
        CriticalKVCompressor(keep_ratio=0.50),
        ThinKVHybridCompressor(high_ratio=0.20, mid_ratio=0.35, group_size=32),
        BaselineStackCompressor(
            KeepKVCompressor(keep_ratio=0.40),
            KIVICompressor(bits=2, group_size=32, residual_len=8),
            name="SOTA26_KeepKV40+KIVI2b",
        ),
        RecBitFoldCompressor(
            RecBitFoldConfig(target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.40),
            name="RecBitFold_Final_50p_3b",
        ),
        RecBitFoldCompressor(
            RecBitFoldConfig(target_keep_ratio=0.40, base_bits=2, res_bits=3, target_res_ratio=0.45),
            name="RecBitFold_Final_40p_2b",
        ),
        RecBitFoldCompressor(
            RecBitFoldConfig(target_keep_ratio=0.30, base_bits=2, res_bits=3, target_res_ratio=0.40),
            name="RecBitFold_Final_30p_2b",
        ),
    ]

    results: Dict[str, Dict[str, float]] = {}
    base_weights = None
    fp_ndcg = fp_tail = None
    print(f"\n[SOTA-2026 CKPT] {args.ckpt} ({backbone}, seq={seq_len})")
    for comp in suite:
        sig = inspect.signature(comp.calibrate)
        if "layer_q_samples" in sig.parameters:
            comp.calibrate(calib_kv, layer_q_samples=calib_q)
        else:
            comp.calibrate(calib_kv)
        m, w_list = evaluate_compressor(
            model, comp, eval_loader, meta, seq_len, future_steps, device,
            max_batches=args.max_eval_batches, base_weights_cache=base_weights,
        )
        if comp.name == "FP16_Full":
            base_weights = w_list
            fp_ndcg, fp_tail = m["NDCG@100"], m["Tail_NDCG@100"]
        results[comp.name] = m
        da = relative_drop_pct(m["NDCG@100"], fp_ndcg) if fp_ndcg else 0.0
        dt = relative_drop_pct(m["Tail_NDCG@100"], fp_tail) if fp_tail else 0.0
        print(
            f"  {comp.name:28s} | Save={m['memory_saving_pct']:5.1f}% ({m['compression_ratio']:5.2f}x) "
            f"| NDCG={m['NDCG@100']:.4f} ({da:+6.2f}%) | Tail={m['Tail_NDCG@100']:.4f} ({dt:+6.2f}%)"
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"ckpt": args.ckpt, "backbone": backbone, "results": results}, indent=2))
    print(f"[Saved] {out_p}")


def run_hf_amazon_mode(args: argparse.Namespace) -> None:
    from kvrec.models.hf_wrapper import HFGenRecWrapper
    from scripts.run_openonerec_a800 import build_amazon2023_text_prompts

    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)
    amz_args = argparse.Namespace(
        data_path=args.data_path,
        categories=["raw_review_Books", "raw_review_Electronics"],
        target_prompt_tokens=args.target_tokens,
        num_eval_users=args.num_eval_users,
        num_calib_users=args.num_calib_users,
        num_neg_candidates=99,
        max_stream_records=args.max_stream_records,
        seed=42,
    )
    records, meta = build_amazon2023_text_prompts(amz_args, wrapper.tokenizer)
    calib_recs = records[: args.num_calib_users]
    eval_recs = records[args.num_calib_users :]
    avg_len = float(np.mean([r["prompt_ids"].shape[1] for r in eval_recs]))
    print(f"\n[SOTA-2026 HF-AMAZON] {args.model} | {len(calib_recs)} calib + {len(eval_recs)} eval | avg_tokens={avg_len:.0f}")

    upd_m = max(2, wrapper.num_layers // 6)
    suite = [
        (IdentityCompressor(), False, False),
        (MiKVCompressor(high_ratio=0.25, high_bits=4, low_bits=2, group_size=64), True, False),
        (PolarQuantCompressor(bits=2, residual_len=32), False, False),
        (KeepKVCompressor(keep_ratio=0.50), True, False),
        (ExpectedAttentionCompressor(keep_ratio=0.50), False, False),
        (CriticalKVCompressor(keep_ratio=0.50), True, False),
        (ThinKVHybridCompressor(high_ratio=0.20, mid_ratio=0.35, group_size=64), True, False),
        (
            BaselineStackCompressor(
                KeepKVCompressor(keep_ratio=0.40),
                KIVICompressor(bits=2, group_size=64, residual_len=16),
                name="SOTA26_KeepKV40+KIVI2b",
            ),
            True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=1.00, base_bits=2, res_bits=3, target_res_ratio=0.10,
                    min_res_ratio=0.04, max_res_ratio=0.30,
                    use_calibrated_slots=False, use_user_entropy_tilt=False, update_interval=upd_m,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.55,
                ),
                name="RecBitFoldV2_Quant_2.3b",
            ),
            True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
                    recent_ratio=0.22, anchor_ratio=0.62,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.75, use_span_local_fold=True, use_entropy_multiplicity=True,
                    multiplicity_power=0.55, per_head_selection=True,
                ),
                name="RecBitFoldV26_Bal_50p_3b",
            ),
            True, True,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.30, base_bits=2, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
                    recent_ratio=0.22, anchor_ratio=0.62,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.75, use_span_local_fold=True, use_entropy_multiplicity=True,
                    multiplicity_power=0.55, per_head_selection=True,
                ),
                name="RecBitFoldV26_Bal_30p_2b",
            ),
            True, True,
        ),
    ]

    calib_batches = [(r["prompt_ids"], None, r["token_actions"], r["token_rarity"], r["token_span_ids"]) for r in calib_recs]
    calib_post, _ = wrapper.extract_calibration_kv(calib_batches, pre_rope=False)
    calib_pre, _ = wrapper.extract_calibration_kv(calib_batches, pre_rope=True)

    results = {}
    fp_ndcg = fp_tail = None
    for comp, needs_attn, use_pre in suite:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        comp.calibrate(calib_pre if use_pre else calib_post)
        ndcgs, head_n, tail_n, nlls, saves, ratios = [], [], [], [], [], []
        for rec in eval_recs:
            cache, layers, stats = wrapper.prefill_and_compress(
                rec["prompt_ids"], comp,
                token_actions=rec["token_actions"], token_rarity=rec["token_rarity"],
                token_span_ids=rec["token_span_ids"], collect_attn_weights=needs_attn, pre_rope=use_pre,
            )
            saves.append(stats["memory_saving_pct"])
            ratios.append(stats["compression_ratio"])
            nll, _ = wrapper.score_continuation_nll(cache, layers, rec["target_ids"])
            nlls.append(nll)
            scores = wrapper.score_candidate_items_ndcg(cache, layers, rec["cand_ids"], chunk_size=args.cand_chunk_size)
            rank = int((scores[1:] > scores[0]).sum().item())
            nd = (1.0 / math.log2(rank + 2.0)) if rank < 100 else 0.0
            ndcgs.append(nd)
            if rec["target_tier"] == 1:
                head_n.append(nd)
            elif rec["target_tier"] == 3:
                tail_n.append(nd)

        peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
        arr = np.array(ndcgs, dtype=np.float64)
        se = float(arr.std(ddof=1) / math.sqrt(max(len(arr), 1))) if len(arr) > 1 else 0.0
        results[comp.name] = {
            "memory_saving_pct": float(np.mean(saves)),
            "compression_ratio": float(np.mean(ratios)),
            "NDCG@100": float(arr.mean()),
            "NDCG@100_SE": se,
            "Head_NDCG@100": float(np.mean(head_n)) if head_n else float("nan"),
            "Tail_NDCG@100": float(np.mean(tail_n)) if tail_n else float("nan"),
            "PPL": float(math.exp(min(20.0, float(np.mean(nlls))))),
            "peak_vram_gb": peak_gb,
            "per_user_ndcg": [float(x) for x in ndcgs],
            "per_user_tier": [int(r["target_tier"]) for r in eval_recs],
        }
        r = results[comp.name]
        if comp.name == "FP16_Full":
            fp_ndcg, fp_tail = r["NDCG@100"], r["Tail_NDCG@100"]
        da = relative_drop_pct(r["NDCG@100"], fp_ndcg) if fp_ndcg else 0.0
        dt = relative_drop_pct(r["Tail_NDCG@100"], fp_tail) if fp_tail else 0.0
        print(
            f"  {comp.name:28s} | Save={r['memory_saving_pct']:5.1f}% ({r['compression_ratio']:5.2f}x) "
            f"| NDCG={r['NDCG@100']:.4f} ({da:+6.2f}%) | Tail={r['Tail_NDCG@100']:.4f} ({dt:+6.2f}%) | PPL={r['PPL']:.2f} | VRAM={peak_gb:.1f}G"
        )
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"model": args.model, "meta": meta, "avg_tokens": avg_len, "results": results}, indent=2))


def run_hf_ruler_mode(args: argparse.Namespace) -> None:
    from kvrec.models.hf_wrapper import HFGenRecWrapper
    from scripts.run_ruler_heavytail_a800 import build_zipfian_archives

    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)
    archives = build_zipfian_archives(
        wrapper.tokenizer, num_archives=args.num_archives + 3,
        target_tokens=args.target_tokens, queries_per_tier=2,
    )
    calib_a, eval_a = archives[:3], archives[3:]
    avg_len = float(np.mean([a["prompt_ids"].shape[1] for a in eval_a]))
    n_q = sum(len(a["queries"]) for a in eval_a)
    print(f"\n[SOTA-2026 HF-RULER] {args.model} | {len(eval_a)} archives ({n_q} queries) | avg_tokens={avg_len:.0f}")

    upd_m = max(2, wrapper.num_layers // 6)
    suite = [
        (IdentityCompressor(), False, False),
        (MiKVCompressor(high_ratio=0.25, high_bits=4, low_bits=2, group_size=64), True, False),
        (PolarQuantCompressor(bits=2, residual_len=32), False, False),
        (KeepKVCompressor(keep_ratio=0.50), True, False),
        (ExpectedAttentionCompressor(keep_ratio=0.50), False, False),
        (CriticalKVCompressor(keep_ratio=0.50), True, False),
        (ThinKVHybridCompressor(high_ratio=0.20, mid_ratio=0.35, group_size=64), True, False),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=1.00, base_bits=2, res_bits=3, target_res_ratio=0.10,
                    min_res_ratio=0.04, max_res_ratio=0.30,
                    use_calibrated_slots=False, use_user_entropy_tilt=False, update_interval=upd_m,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.55,
                ),
                name="RecBitFoldV2_Quant_2.3b",
            ),
            True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
                    recent_ratio=0.20, anchor_ratio=0.65,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.35, use_span_local_fold=True, use_entropy_multiplicity=True,
                    multiplicity_power=0.55, per_head_selection=True,
                ),
                name="RecBitFoldV26_Bal_50p_3b",
            ),
            True, True,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.35, base_bits=2, res_bits=3, target_res_ratio=0.40, update_interval=upd_m,
                    recent_ratio=0.20, anchor_ratio=0.65,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.35, use_span_local_fold=True, use_entropy_multiplicity=True,
                    multiplicity_power=0.55, per_head_selection=True,
                ),
                name="RecBitFoldV26_Bal_35p_2b",
            ),
            True, True,
        ),
    ]

    calib_batches = [(a["prompt_ids"], None, None, a["token_rarity"], a["token_span_ids"]) for a in calib_a]
    calib_post, _ = wrapper.extract_calibration_kv(calib_batches, pre_rope=False)
    calib_pre, _ = wrapper.extract_calibration_kv(calib_batches, pre_rope=True)

    results = {}
    for comp, needs_attn, use_pre in suite:
        torch.cuda.empty_cache()
        comp.calibrate(calib_pre if use_pre else calib_post)
        acc_all, acc_h, acc_t, mrrs, nlls, saves, ratios, tiers = [], [], [], [], [], [], [], []
        for a in eval_a:
            cache, layers, stats = wrapper.prefill_and_compress(
                a["prompt_ids"], comp, token_rarity=a["token_rarity"], token_span_ids=a["token_span_ids"],
                collect_attn_weights=needs_attn, pre_rope=use_pre,
            )
            saves.append(stats["memory_saving_pct"])
            ratios.append(stats["compression_ratio"])
            for q in a["queries"]:
                off = q["answer_offset"]
                nll, _ = wrapper.score_continuation_nll(cache, layers, q["target_ids"], answer_offset=off)
                nlls.append(nll)
                scores = wrapper.score_candidate_items_ndcg(cache, layers, q["cand_ids"], chunk_size=args.cand_chunk_size, answer_offset=off)
                rank = int((scores[1:] > scores[0]).sum().item())
                hit = 1.0 if rank == 0 else 0.0
                acc_all.append(hit)
                mrrs.append(1.0 / float(rank + 1))
                tiers.append(q["tier"])
                (acc_h if q["tier"] == "head" else acc_t).append(hit)

        arr = np.array(acc_all, dtype=np.float64) * 100.0
        se = float(arr.std(ddof=1) / math.sqrt(max(len(arr), 1))) if len(arr) > 1 else 0.0
        results[comp.name] = {
            "memory_saving_pct": float(np.mean(saves)),
            "compression_ratio": float(np.mean(ratios)),
            "Acc@1_All": float(arr.mean()),
            "Acc@1_SE": se,
            "Acc@1_Head": float(np.mean(acc_h)) * 100.0 if acc_h else float("nan"),
            "Acc@1_Tail": float(np.mean(acc_t)) * 100.0 if acc_t else float("nan"),
            "MRR": float(np.mean(mrrs)),
            "Code_NLL": float(np.mean(nlls)),
            "per_sample_hit": [float(x) for x in acc_all],
            "per_sample_tier": tiers,
        }
        r = results[comp.name]
        print(
            f"  {comp.name:28s} | Save={r['memory_saving_pct']:5.1f}% ({r['compression_ratio']:5.2f}x) "
            f"| All={r['Acc@1_All']:5.1f}% (Head={r['Acc@1_Head']:5.1f}%, Tail={r['Acc@1_Tail']:5.1f}%) | MRR={r['MRR']:.4f} | NLL={r['Code_NLL']:.3f}"
        )
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"model": args.model, "avg_tokens": avg_len, "num_queries": len(acc_all), "results": results}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="2025-2026 SOTA Head-to-Head KV Compression Benchmark")
    p.add_argument("--mode", type=str, required=True, choices=["ckpt", "hf_amazon", "hf_ruler"])
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--model", type=str, default="OpenOneRec/OneRec-8B")
    p.add_argument("--data_path", type=str, default="data/amazon2023")
    p.add_argument("--max_stream_records", type=int, default=2500000)
    p.add_argument("--target_tokens", type=int, default=8192)
    p.add_argument("--num_eval_users", type=int, default=60)
    p.add_argument("--num_calib_users", type=int, default=4)
    p.add_argument("--num_archives", type=int, default=20)
    p.add_argument("--cand_chunk_size", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_eval_batches", type=int, default=64)
    p.add_argument("--out_json", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.mode == "ckpt":
        run_ckpt_mode(args)
    elif args.mode == "hf_amazon":
        run_hf_amazon_mode(args)
    else:
        run_hf_ruler_mode(args)


if __name__ == "__main__":
    main()
