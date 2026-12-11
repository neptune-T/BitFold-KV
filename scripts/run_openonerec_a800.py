"""A800 Production Evaluation Script: OpenOneRec-1.7B / 8B (or Qwen-GR) on Amazon Reviews 2023.

Evaluates ALL key methods (FP16, KIVI, TurboQuant, SnapKV, DynamicKV, DynKV+TurboQ, RecBitFold)
on long (4K-10K token) real Amazon Reviews 2023 user interaction prompts, measuring:
  - Exact KV Memory Saving (%) & Compression Ratio
  - Real A800 GPU Peak VRAM (GB) & Prefill/Decode Latency (ms)
  - Candidate Ranking NDCG@100 (Overall / Head / Tail) & Continuation Perplexity

Usage on your A800 (80GB):
    python scripts/run_openonerec_a800.py \
        --model OpenOneRec/OneRec-1.7B \
        --categories raw_review_Books raw_review_Electronics \
        --target_prompt_tokens 8192 \
        --num_eval_users 50 \
        --num_neg_candidates 199 \
        --out_json results/openonerec_1.7b_amz23.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression import (
    BaselineStackCompressor,
    CaMKVMergerCompressor,
    DynamicKVCompressor,
    IdentityCompressor,
    KIVICompressor,
    PyramidKVCompressor,
    RecBitFoldCompressor,
    RecBitFoldConfig,
    SnapKVCompressor,
    TurboQuantCompressor,
)
from kvrec.eval import relative_drop_pct
from kvrec.models.hf_wrapper import HFGenRecWrapper


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OpenOneRec-1.7B / 8B KV Compression on Amazon Reviews 2023 (A800)")
    p.add_argument("--model", type=str, default="OpenOneRec/OneRec-1.7B")
    p.add_argument("--data_path", type=str, default=None, help="Local Amazon 2023 JSONL dir/file (optional)")
    p.add_argument(
        "--categories",
        type=str,
        nargs="+",
        default=["raw_review_Books", "raw_review_Electronics"],
    )
    p.add_argument("--target_prompt_tokens", type=int, default=8192, help="Target user history length (up to 10K)")
    p.add_argument("--num_eval_users", type=int, default=32)
    p.add_argument("--num_calib_users", type=int, default=4)
    p.add_argument("--num_neg_candidates", type=int, default=99, help="Negatives per user for exact NDCG@100")
    p.add_argument("--cand_chunk_size", type=int, default=16, help="Candidate batch size (use 8 for 8B)")
    p.add_argument("--max_stream_records", type=int, default=300000)
    p.add_argument("--methods", type=str, nargs="*", default=None, help="Optional subset of method names to run")
    p.add_argument("--out_json", type=str, default="results/openonerec_a800.json")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_amazon2023_text_prompts(args: argparse.Namespace, tokenizer) -> Tuple[List[Dict], Dict]:
    """Stream Amazon Reviews 2023 (.jsonl / .jsonl.gz or HF) into long (4K-10K token) histories."""
    import gzip

    user_hist: Dict[str, List[Tuple[int, str, str, float, str]]] = defaultdict(list)
    item_counts: Dict[str, int] = defaultdict(int)
    item_text: Dict[str, str] = {}

    if args.data_path:
        path = Path(args.data_path)
        if path.is_dir():
            files = sorted(list(path.glob("*.jsonl")) + list(path.glob("*.jsonl.gz")))
        else:
            files = [path]
        seen = 0
        for fp in files:
            cat = fp.name.replace(".jsonl.gz", "").replace(".jsonl", "")
            opener = gzip.open if fp.suffix == ".gz" else open
            with opener(fp, "rt", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    uid = rec.get("user_id")
                    iid = rec.get("parent_asin") or rec.get("asin")
                    title = (rec.get("title") or "").strip()[:80]
                    text = (rec.get("text") or "").strip()[:120]
                    ts = int(rec.get("timestamp", 0)) // 1000
                    rating = float(rec.get("rating", 4.0))
                    if uid and iid:
                        desc = f"[{cat}] ID:{iid} Title:{title}"
                        item_text[iid] = desc
                        item_counts[iid] += 1
                        user_hist[uid].append((ts, iid, f"{desc} Rating:{rating:.0f} Note:{text}", rating, cat))
                        seen += 1
                        if seen >= args.max_stream_records:
                            break
    else:
        from datasets import load_dataset

        seen = 0
        for cat in args.categories:
            ds = load_dataset("McAuley-Lab/Amazon-Reviews-2023", cat, split="full", streaming=True, trust_remote_code=True)
            for rec in ds:
                uid = rec.get("user_id")
                iid = rec.get("parent_asin") or rec.get("asin")
                title = (rec.get("title") or "").strip()[:80]
                text = (rec.get("text") or "").strip()[:120]
                ts = int(rec.get("timestamp", 0)) // 1000
                rating = float(rec.get("rating", 4.0))
                if uid and iid:
                    desc = f"[{cat}] ID:{iid} Title:{title}"
                    item_text[iid] = desc
                    item_counts[iid] += 1
                    user_hist[uid].append((ts, iid, f"{desc} Rating:{rating:.0f} Note:{text}", rating, cat))
                    seen += 1
                    if seen >= args.max_stream_records:
                        break

    # Compute Head (top 10%), Mid (10-50%), Tail (bottom 50%) item popularity tiers + empirical self-info
    sorted_items = sorted(item_counts.keys(), key=lambda x: -item_counts[x])
    n_items = len(sorted_items)
    total_cnt = float(sum(item_counts.values()) + n_items)
    head_cut = max(1, int(0.10 * n_items))
    mid_cut = max(head_cut + 1, int(0.50 * n_items))
    item_tier = {}
    item_si_raw = {}
    for rank, iid in enumerate(sorted_items):
        item_tier[iid] = 1 if rank < head_cut else (2 if rank < mid_cut else 3)
        p_i = (item_counts[iid] + 1.0) / total_cnt
        item_si_raw[iid] = -math.log(max(p_i, 1e-12))
    si_min = min(item_si_raw.values()) if item_si_raw else 0.0
    si_max = max(item_si_raw.values()) if item_si_raw else 1.0
    si_den = max(si_max - si_min, 1e-6)
    item_si_norm = {iid: (v - si_min) / si_den for iid, v in item_si_raw.items()}

    # Pick longest users to genuinely stress 4K-10K KV caches
    users_sorted = sorted(user_hist.items(), key=lambda kv: -len(kv[1]))
    need_total = args.num_calib_users + args.num_eval_users
    rng = random.Random(args.seed)

    built = []
    for uid, events in users_sorted:
        if len(events) < 8:
            continue
        events.sort(key=lambda x: x[0])
        target_ev = events[-1]
        hist_evs = events[:-1]

        # Build aligned token sequence + causal token_rarity / token_actions / token_span_ids
        header = "User chronological interaction history:\n"
        ids = tokenizer.encode(header, add_special_tokens=True)
        rarity = [1.0] * len(ids)
        actions = [2] * len(ids)
        spans = [0] * len(ids)

        for i, ev in enumerate(hist_evs):
            _, ev_iid, ev_full, ev_rating, _ = ev
            act_val = 2 if ev_rating >= 4.5 else (1 if ev_rating >= 3.5 else 0)
            si_n = item_si_norm.get(ev_iid, 0.5)
            # Split structural item identity/title from verbose review prose for fine-grained rarity
            if " Note:" in ev_full:
                head_part, note_part = ev_full.split(" Note:", 1)
                struct_str = f"{i+1}. {head_part}"
                note_str = f" Note:{note_part}\n"
            else:
                struct_str = f"{i+1}. {ev_full}\n"
                note_str = ""

            s_ids = tokenizer.encode(struct_str, add_special_tokens=False)
            ids.extend(s_ids)
            # Protect ALL item ID/title headers strongly while still tilting toward long-tail items
            rarity.extend([0.76 + 0.24 * si_n] * len(s_ids))
            actions.extend([act_val] * len(s_ids))
            spans.extend([i + 1] * len(s_ids))

            if note_str:
                n_ids = tokenizer.encode(note_str, add_special_tokens=False)
                ids.extend(n_ids)
                rarity.extend([0.10 + 0.20 * si_n] * len(n_ids))
                actions.extend([act_val] * len(n_ids))
                spans.extend([i + 1] * len(n_ids))

        suffix = "Predict the next recommended item:\n"
        suf_ids = tokenizer.encode(suffix, add_special_tokens=False)
        ids.extend(suf_ids)
        rarity.extend([1.0] * len(suf_ids))
        actions.extend([2] * len(suf_ids))
        spans.extend([len(hist_evs) + 1] * len(suf_ids))

        # Keep the latest `target_prompt_tokens` tokens (chronological tail!)
        if len(ids) > args.target_prompt_tokens:
            ids = ids[-args.target_prompt_tokens :]
            rarity = rarity[-args.target_prompt_tokens :]
            actions = actions[-args.target_prompt_tokens :]
            spans = spans[-args.target_prompt_tokens :]

        tgt_iid = target_ev[1]
        tgt_text = item_text[tgt_iid]
        tgt_ids = tokenizer.encode(tgt_text, add_special_tokens=False)

        # Sample candidate negatives from catalog
        neg_iids = []
        while len(neg_iids) < args.num_neg_candidates:
            cand = rng.choice(sorted_items)
            if cand != tgt_iid:
                neg_iids.append(cand)
        cand_ids = [torch.tensor([tgt_ids], dtype=torch.long)] + [
            torch.tensor([tokenizer.encode(item_text[nid], add_special_tokens=False)], dtype=torch.long)
            for nid in neg_iids
        ]

        built.append(
            {
                "uid": uid,
                "prompt_ids": torch.tensor([ids], dtype=torch.long),
                "token_rarity": torch.tensor([rarity], dtype=torch.float32),
                "token_actions": torch.tensor([actions], dtype=torch.long),
                "token_span_ids": torch.tensor([spans], dtype=torch.long),
                "target_tier": item_tier[tgt_iid],
                "target_ids": torch.tensor([tgt_ids], dtype=torch.long),
                "cand_ids": cand_ids,
            }
        )
        if len(built) >= need_total:
            break

    return built, {"num_items": n_items, "num_users_built": len(built)}


def build_a800_suite(num_layers: int):
    """Returns list of `(compressor, needs_attn, use_pre_rope, use_curv_mask)`."""
    upd_m = max(2, num_layers // 6)
    return [
        (IdentityCompressor(), False, False, False),
        (KIVICompressor(bits=3, group_size=64, residual_len=32), False, False, False),
        (KIVICompressor(bits=2, group_size=64, residual_len=32), False, False, False),
        (TurboQuantCompressor(bits=3, use_qjl=False), False, False, False),
        (TurboQuantCompressor(bits=2, use_qjl=False), False, False, False),
        (TurboQuantCompressor(bits=3, use_qjl=True), False, False, False),
        (SnapKVCompressor(keep_ratio=0.50), True, False, False),
        (PyramidKVCompressor(keep_ratio=0.50), True, False, False),
        (CaMKVMergerCompressor(keep_ratio=0.50), True, False, False),
        (DynamicKVCompressor(keep_ratio=0.50, update_interval=upd_m), True, False, False),
        (
            BaselineStackCompressor(
                DynamicKVCompressor(keep_ratio=0.40, update_interval=upd_m),
                KIVICompressor(bits=2, group_size=64, residual_len=16),
                name="Stack_DynKV40+KIVI2b",
            ),
            True, False, False,
        ),
        # Proven Post-RoPE RecBitFold (respects Qwen3 k_norm smoothing + 2KB/L DC centering + Sink/Recent FP16!)
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=1.00, base_bits=2, res_bits=3, target_res_ratio=0.35,
                    use_calibrated_slots=False, use_user_entropy_tilt=False, update_interval=upd_m,
                ),
                name="RecBitFold_QuantOnly_3b",
            ),
            False, False, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.40, update_interval=upd_m
                ),
                name="RecBitFold_50p_3b",
            ),
            False, False, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.40, base_bits=2, res_bits=3, target_res_ratio=0.45, update_interval=upd_m
                ),
                name="RecBitFold_40p_2b",
            ),
            False, False, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.30, base_bits=2, res_bits=3, target_res_ratio=0.40, update_interval=upd_m
                ),
                name="RecBitFold_30p_2b",
            ),
            False, False, False,
        ),
        # Pre-RoPE v1 ablation
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.40, base_bits=2, res_bits=3, target_res_ratio=0.45, update_interval=upd_m,
                    use_channel_whitening=False,
                ),
                name="RecBitFold_PreRoPE_40p_2b",
            ),
            False, True, False,
        ),
        # ==================== RecBitFold v2 (Per-Channel Whitening + Item-Span Attn-Guided Pre-RoPE) ====================
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=1.00, base_bits=2, res_bits=3, target_res_ratio=0.35,
                    use_calibrated_slots=False, use_user_entropy_tilt=False, update_interval=upd_m,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.55,
                ),
                name="RecBitFoldV2_Quant_3b",
            ),
            True, False, False,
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
            True, False, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
                    recent_ratio=0.22, anchor_ratio=0.53,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.60, use_span_local_fold=True, use_entropy_multiplicity=True,
                ),
                name="RecBitFoldV2_PreRoPE_50p_3b",
            ),
            True, True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.40, base_bits=3, res_bits=3, target_res_ratio=0.25, update_interval=upd_m,
                    recent_ratio=0.22, anchor_ratio=0.53,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.60, use_span_local_fold=True, use_entropy_multiplicity=True,
                ),
                name="RecBitFoldV2_PreRoPE_40p_3b",
            ),
            True, True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.35, base_bits=3, res_bits=3, target_res_ratio=0.20, update_interval=upd_m,
                    recent_ratio=0.22, anchor_ratio=0.53,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.60, use_span_local_fold=True, use_entropy_multiplicity=True,
                ),
                name="RecBitFoldV2_PreRoPE_35p_3b",
            ),
            True, True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.40, base_bits=2, res_bits=3, target_res_ratio=0.40, update_interval=upd_m,
                    recent_ratio=0.22, anchor_ratio=0.53,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.60, use_span_local_fold=True, use_entropy_multiplicity=True,
                ),
                name="RecBitFoldV2_PreRoPE_40p_2b",
            ),
            True, True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.30, base_bits=2, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
                    recent_ratio=0.22, anchor_ratio=0.53,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.60, use_span_local_fold=True, use_entropy_multiplicity=True,
                ),
                name="RecBitFoldV2_PreRoPE_30p_2b",
            ),
            True, True, False,
        ),
        # ==================== RecBitFold v2.5 (Per-KV-Head Independent Anchors + Pre-RoPE Span Fold + Per-Head Bit-Planes!) ====================
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
                    recent_ratio=0.22, anchor_ratio=0.58,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.70, use_span_local_fold=True, use_entropy_multiplicity=True,
                    per_head_selection=True,
                ),
                name="RecBitFoldV25_PH_50p_3b",
            ),
            True, True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.40, base_bits=2, res_bits=3, target_res_ratio=0.40, update_interval=upd_m,
                    recent_ratio=0.22, anchor_ratio=0.58,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.70, use_span_local_fold=True, use_entropy_multiplicity=True,
                    per_head_selection=True,
                ),
                name="RecBitFoldV25_PH_40p_2b",
            ),
            True, True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.30, base_bits=2, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
                    recent_ratio=0.22, anchor_ratio=0.58,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.70, use_span_local_fold=True, use_entropy_multiplicity=True,
                    per_head_selection=True,
                ),
                name="RecBitFoldV25_PH_30p_2b",
            ),
            True, True, False,
        ),
        # ==================== RecBitFold v2.6 (Head-Tail Balanced + Damped Entropy Multiplicity gamma=0.55) ====================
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
            True, True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.40, base_bits=2, res_bits=3, target_res_ratio=0.40, update_interval=upd_m,
                    recent_ratio=0.22, anchor_ratio=0.62,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.75, use_span_local_fold=True, use_entropy_multiplicity=True,
                    multiplicity_power=0.55, per_head_selection=True,
                ),
                name="RecBitFoldV26_Bal_40p_2b",
            ),
            True, True, False,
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
            True, True, False,
        ),
    ]


def main() -> None:
    args = parse_args()
    print(f"[A800] Loading {args.model}...")
    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)

    print(f"[A800] Building Amazon Reviews 2023 long prompts (target={args.target_prompt_tokens} tokens)...")
    records, meta = build_amazon2023_text_prompts(args, wrapper.tokenizer)
    calib_recs = records[: args.num_calib_users]
    eval_recs = records[args.num_calib_users :]
    avg_len = float(np.mean([r["prompt_ids"].shape[1] for r in eval_recs]))
    print(f"[A800] Ready: {len(calib_recs)} calib + {len(eval_recs)} eval users | avg_tokens={avg_len:.0f}")

    calib_batches = [
        (r["prompt_ids"], None, r["token_actions"], r["token_rarity"], r["token_span_ids"])
        for r in calib_recs
    ]
    suite = build_a800_suite(wrapper.num_layers)
    if args.methods:
        allow = set(args.methods)
        suite = [item for item in suite if item[0].name in allow]

    need_post = any(not pre for (_, _, pre, _) in suite)
    need_pre = any(pre for (_, _, pre, _) in suite)
    calib_kv_post, q_norm2 = wrapper.extract_calibration_kv(calib_batches, pre_rope=False) if need_post else ({}, {})
    calib_kv_pre, q_norm2_pre = wrapper.extract_calibration_kv(calib_batches, pre_rope=True) if need_pre else ({}, {})
    if not q_norm2:
        q_norm2 = q_norm2_pre

    results = {}

    for comp, needs_attn, use_pre_rope, use_curv_mask in suite:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        comp.calibrate(calib_kv_pre if use_pre_rope else calib_kv_post)

        q_curv = q_norm2 if use_curv_mask else None
        ndcgs, head_ndcgs, tail_ndcgs, nlls, savings, ratios, prefill_ms, dec_ms = [], [], [], [], [], [], [], []
        for rec in eval_recs:
            cache, layers, stats = wrapper.prefill_and_compress(
                rec["prompt_ids"],
                comp,
                token_actions=rec["token_actions"],
                token_rarity=rec["token_rarity"],
                token_span_ids=rec["token_span_ids"],
                collect_attn_weights=needs_attn,
                pre_rope=use_pre_rope,
            )
            savings.append(stats["memory_saving_pct"])
            ratios.append(stats["compression_ratio"])
            prefill_ms.append(stats["prefill_ms"] + stats["compress_ms"])

            nll, d_ms = wrapper.score_continuation_nll(cache, layers, rec["target_ids"], q_norm2_over_d=q_curv)
            nlls.append(nll)
            dec_ms.append(d_ms)

            # Candidate ranking NDCG@100 (target is index 0)
            cand_scores = wrapper.score_candidate_items_ndcg(
                cache, layers, rec["cand_ids"], chunk_size=args.cand_chunk_size, q_norm2_over_d=q_curv
            )
            rank = int((cand_scores[1:] > cand_scores[0]).sum().item())
            ndcg = (1.0 / math.log2(rank + 2.0)) if rank < 100 else 0.0
            ndcgs.append(ndcg)
            if rec["target_tier"] == 1:
                head_ndcgs.append(ndcg)
            elif rec["target_tier"] == 3:
                tail_ndcgs.append(ndcg)

        peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
        ndcg_arr = np.array(ndcgs, dtype=np.float64)
        se_ndcg = float(ndcg_arr.std(ddof=1) / math.sqrt(max(len(ndcg_arr), 1))) if len(ndcg_arr) > 1 else 0.0
        results[comp.name] = {
            "memory_saving_pct": float(np.mean(savings)),
            "compression_ratio": float(np.mean(ratios)),
            "NDCG@100": float(ndcg_arr.mean()),
            "NDCG@100_SE": se_ndcg,
            "Head_NDCG@100": float(np.mean(head_ndcgs)) if head_ndcgs else float("nan"),
            "Tail_NDCG@100": float(np.mean(tail_ndcgs)) if tail_ndcgs else float("nan"),
            "PPL": float(math.exp(min(20.0, float(np.mean(nlls))))),
            "prefill_comp_ms": float(np.mean(prefill_ms)),
            "decode_ms": float(np.mean(dec_ms)),
            "peak_vram_gb": peak_gb,
            "per_user_ndcg": [float(x) for x in ndcgs],
            "per_user_nll": [float(x) for x in nlls],
            "per_user_tier": [int(r["target_tier"]) for r in eval_recs],
        }
        r = results[comp.name]
        print(
            f"  Done {comp.name:<24} | Save={r['memory_saving_pct']:5.1f}% ({r['compression_ratio']:4.2f}x) "
            f"| NDCG@100={r['NDCG@100']:.4f} | Tail={r['Tail_NDCG@100']:.4f} | PPL={r['PPL']:.2f} | VRAM={peak_gb:.1f}GB"
        )
        # Incrementally persist results after every method
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            json.dump({"model": args.model, "meta": meta, "results": results}, f, indent=2)

    if "FP16_Full" in results:
        base = results["FP16_Full"]
        print(f"\n==================== A800 OPENONEREC RESULTS ({args.model}) ====================")
        print(f"| {'Method':<28} | {'Save%':>6} | {'Ratio':>5} | {'NDCG@100':>8} | {'ΔAll%':>7} | {'Tail':>6} | {'ΔTail%':>7} | {'PPL':>6} | {'VRAM':>6} |")
        print("|" + "|".join(["-" * w for w in [30, 8, 7, 10, 9, 8, 9, 8, 8]]) + "|")
        for name, r in results.items():
            da = relative_drop_pct(r["NDCG@100"], base["NDCG@100"])
            dt = relative_drop_pct(r["Tail_NDCG@100"], base["Tail_NDCG@100"])
            print(
                f"| {name:<28} | {r['memory_saving_pct']:6.1f} | {r['compression_ratio']:5.2f} | "
                f"{r['NDCG@100']:8.4f} | {da:+7.2f} | {r['Tail_NDCG@100']:6.4f} | {dt:+7.2f} | "
                f"{r['PPL']:6.2f} | {r['peak_vram_gb']:5.1f}G |"
            )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        json.dump({"model": args.model, "meta": meta, "results": results}, f, indent=2)
    print(f"[A800] Saved results to {out_p}")


if __name__ == "__main__":
    main()
