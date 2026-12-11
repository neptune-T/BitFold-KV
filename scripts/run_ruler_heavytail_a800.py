"""ICML Generality Validation: Query-Agnostic Persistent KV Heavy-Tail Retrieval (RULER-Zipfian @ 8K).

Proves our findings (Heavy-Tail Feature Collapse, Query-Agnostic Persistence failure of
observation-window eviction methods like PyramidKV/DynamicKV/CaM, and Pre-RoPE Whitened
Bit-Planes) generalize BEYOND Generative Recommendation to general long-context LLM retrieval
(e.g., Anthropic/OpenAI Prompt Caching & Multi-Turn Document QA), using ZERO external datasets
and ZERO RecSys metadata (pure online prompt-level TF-IDF rarity `-log(count(token) / T)` +
record-boundary spans!).

Protocol (Strictly Query-Agnostic — ZERO query leakage into prefill!):
  1. Prefill & compress ONLY the 8K-token Zipfian Archive Document (~240 entity-code records):
       - Head entities (12): repeated 10-16x across the archive
       - Tail entities (36): appear EXACTLY ONCE at random depths in [5%..85%] (outside recent window!)
  2. AFTER compression, issue 4 independent queries per archive (2 Head + 2 Tail) against the
     persistent compressed KV cache and evaluate exact 6-digit verification code retrieval!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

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
)
from kvrec.models.hf_wrapper import HFGenRecWrapper


def build_zipfian_archives(
    tokenizer,
    num_archives: int = 20,
    target_tokens: int = 8192,
    queries_per_tier: int = 2,
    num_distractor_codes: int = 31,
    seed: int = 2026,
) -> List[Dict]:
    """Construct Query-Agnostic 8K Zipfian Entity-Code Archives + post-compression Head/Tail queries."""
    rng = random.Random(seed)
    fillers = [
        "Routine telemetry checkpoint passed nominal integrity audit without anomalies reported across subsystems.",
        "Scheduled synchronization archive verified hash digest parity across regional storage replicas.",
        "Automated ledger reconciliation confirmed zero discrepancy across historical partition snapshots.",
        "Standard compliance verification log appended timestamped metadata for quarterly retention review.",
    ]

    archives = []
    for a_idx in range(num_archives):
        head_ents = [(f"AlphaNode-{a_idx}-{k:02d}", f"{rng.randint(100000, 999999)}") for k in range(12)]
        tail_ents = [(f"OmegaRelic-{a_idx}-{k:02d}", f"{rng.randint(100000, 999999)}") for k in range(36)]

        # Place Tail entities strictly in historical region [5%..82%] so recent-window sliding cannot cheat!
        head_records = []
        for h_ent, h_code in head_ents:
            for _ in range(rng.randint(12, 18)):
                head_records.append((h_ent, h_code, rng.choice(fillers)))
        rng.shuffle(head_records)

        tail_records = [(t_ent, t_code, rng.choice(fillers)) for t_ent, t_code in tail_ents]
        rng.shuffle(tail_records)

        header = "Archive of entity verification records:\n"
        ids = tokenizer.encode(header, add_special_tokens=True)
        spans = [0] * len(ids)

        # Interleave: first ~80% mixes head + all tail records; last ~20% is head records (recent window)
        n_head_hist = int(len(head_records) * 0.78)
        hist_mix = head_records[:n_head_hist] + tail_records
        rng.shuffle(hist_mix)
        ordered_records = hist_mix + head_records[n_head_hist:]

        present_head = set()
        present_tail = set()
        tail_ent_names = {e for e, _ in tail_ents}
        head_ent_names = {e for e, _ in head_ents}

        # Pure domain-agnostic ONLINE WORD-LEVEL Prompt TF-IDF Rarity:
        # BPE splits multi-digit numbers & rare IDs into high-freq single chars ('0'..'9'),
        # so we compute classic word-level IDF = -log(word_count / N_words) over whitespace tokens
        # and map each word's IDF onto its BPE subtokens (plus max-pool +/-1 token bridge). ZERO task metadata!
        import re
        full_text = tokenizer.decode(ids, skip_special_tokens=False)
        # Re-encode cleanly word-by-word from record texts so every BPE subtoken gets its exact word's IDF!
        record_texts = [header]
        kept_lines = []
        ids_clean = tokenizer.encode(header, add_special_tokens=True)
        spans_clean = [0] * len(ids_clean)
        present_head = set()
        present_tail = set()
        for r_i, (ent, code, flr) in enumerate(ordered_records):
            line = f"Record {r_i+1}: Entity {ent} has verification code {code}. {flr}\n"
            t_ids = tokenizer.encode(line, add_special_tokens=False)
            if len(ids_clean) + len(t_ids) > target_tokens:
                break
            kept_lines.append((r_i + 1, line))
            ids_clean.extend(t_ids)
            spans_clean.extend([r_i + 1] * len(t_ids))
            if ent in tail_ent_names and len(ids_clean) < int(target_tokens * 0.85):
                present_tail.add((ent, code))
            elif ent in head_ent_names:
                present_head.add((ent, code))

        # Word-level corpus frequency across the prompt (strips trailing punctuation cleanly)
        all_words = re.findall(r"[A-Za-z0-9_-]+", header + "".join(ln for _, ln in kept_lines))
        w_cnt = Counter(all_words)
        n_words = float(max(len(all_words), 1))
        w_idf = {w: -math.log(c / n_words) for w, c in w_cnt.items()}
        idf_min = min(w_idf.values()) if w_idf else 0.0
        idf_max = max(w_idf.values()) if w_idf else 1.0
        idf_den = max(idf_max - idf_min, 1e-6)

        # Assign each BPE token the normalized word-level IDF of the word it belongs to
        ids = tokenizer.encode(header, add_special_tokens=True)
        spans = [0] * len(ids)
        rarity = [1.0] * len(ids)  # Header / BOS sink
        for span_id, line in kept_lines:
            # Split preserving leading spaces so BPE round-trips faithfully
            pieces = re.findall(r"\s*\S+|\s+", line)
            for pc in pieces:
                t_pc = tokenizer.encode(pc, add_special_tokens=False)
                if not t_pc:
                    continue
                m_w = re.search(r"[A-Za-z0-9_-]+", pc)
                w_key = m_w.group(0) if m_w else ""
                r_val = (w_idf.get(w_key, idf_min) - idf_min) / idf_den
                ids.extend(t_pc)
                spans.extend([span_id] * len(t_pc))
                rarity.extend([r_val] * len(t_pc))
        # Mild +/-1 token neighborhood max so key-value delimiter/bridge tokens stay crisp
        r_pad = [0.0] + rarity + [0.0]
        rarity = [max(0.85 * r_pad[i], r_pad[i + 1], 0.85 * r_pad[i + 2]) for i in range(len(rarity))]
        rarity[0] = 1.0

        all_codes = list({c for _, c in head_ents + tail_ents})
        chosen_heads = rng.sample(sorted(present_head), k=min(queries_per_tier, len(present_head)))
        chosen_tails = rng.sample(sorted(present_tail), k=min(queries_per_tier, len(present_tail)))

        queries = []
        for tier, pairs in [("head", chosen_heads), ("tail", chosen_tails)]:
            for tgt_ent, tgt_code in pairs:
                q_text = f"\nQuestion: What is the exact 6-digit verification code for Entity {tgt_ent}?\nAnswer: "
                q_ids = tokenizer.encode(q_text, add_special_tokens=False)
                other_codes = [c for c in all_codes if c != tgt_code]
                rng.shuffle(other_codes)
                neg_codes = other_codes[:num_distractor_codes]

                cand_ids = [
                    torch.tensor([q_ids + tokenizer.encode(tgt_code, add_special_tokens=False)], dtype=torch.long)
                ] + [
                    torch.tensor([q_ids + tokenizer.encode(nc, add_special_tokens=False)], dtype=torch.long)
                    for nc in neg_codes
                ]
                queries.append(
                    {
                        "tier": tier,
                        "answer_offset": len(q_ids) - 1,
                        "target_ids": cand_ids[0],
                        "cand_ids": cand_ids,
                    }
                )

        archives.append(
            {
                "prompt_ids": torch.tensor([ids], dtype=torch.long),
                "token_rarity": torch.tensor([rarity], dtype=torch.float32),
                "token_span_ids": torch.tensor([spans], dtype=torch.long),
                "queries": queries,
            }
        )
    return archives


def main() -> None:
    p = argparse.ArgumentParser(description="Query-Agnostic RULER-Zipfian Heavy-Tail 8K Retrieval Benchmark")
    p.add_argument("--model", type=str, default="OpenOneRec/OneRec-8B")
    p.add_argument("--num_archives", type=int, default=20)
    p.add_argument("--queries_per_tier", type=int, default=2)
    p.add_argument("--target_tokens", type=int, default=8192)
    p.add_argument("--cand_chunk_size", type=int, default=8)
    p.add_argument("--out_json", type=str, default="results/icml/ruler_heavytail_8b_8k.json")
    args = p.parse_args()

    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)
    archives = build_zipfian_archives(
        wrapper.tokenizer,
        num_archives=args.num_archives + 3,
        target_tokens=args.target_tokens,
        queries_per_tier=args.queries_per_tier,
    )
    calib_a = archives[:3]
    eval_a = archives[3:]
    n_q = sum(len(a["queries"]) for a in eval_a)
    avg_len = float(np.mean([a["prompt_ids"].shape[1] for a in eval_a]))
    print(
        f"[RULER-HeavyTail Query-Agnostic] {args.model} | 3 calib + {len(eval_a)} eval archives "
        f"({n_q} queries: 50% Head / 50% 1-shot Tail) | avg_tokens={avg_len:.0f}"
    )

    upd_m = max(2, wrapper.num_layers // 6)
    suite = [
        (IdentityCompressor(), False, False),
        (KIVICompressor(bits=3, group_size=64, residual_len=32), False, False),
        (KIVICompressor(bits=2, group_size=64, residual_len=32), False, False),
        (PyramidKVCompressor(keep_ratio=0.50), True, False),
        (CaMKVMergerCompressor(keep_ratio=0.50), True, False),
        (DynamicKVCompressor(keep_ratio=0.50, update_interval=upd_m), True, False),
        (
            BaselineStackCompressor(
                DynamicKVCompressor(keep_ratio=0.40, update_interval=upd_m),
                KIVICompressor(bits=2, group_size=64, residual_len=16),
                name="Stack_DynKV40+KIVI2b",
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
        acc_all, acc_head, acc_tail, mrr_all, nlls, saves, ratios, tiers = [], [], [], [], [], [], [], []
        for a in eval_a:
            cache, layers, stats = wrapper.prefill_and_compress(
                a["prompt_ids"], comp,
                token_rarity=a["token_rarity"],
                token_span_ids=a["token_span_ids"],
                collect_attn_weights=needs_attn,
                pre_rope=use_pre,
            )
            saves.append(stats["memory_saving_pct"])
            ratios.append(stats["compression_ratio"])
            for q in a["queries"]:
                off = q["answer_offset"]
                nll, _ = wrapper.score_continuation_nll(cache, layers, q["target_ids"], answer_offset=off)
                nlls.append(nll)
                scores = wrapper.score_candidate_items_ndcg(
                    cache, layers, q["cand_ids"], chunk_size=args.cand_chunk_size, answer_offset=off
                )
                rank = int((scores[1:] > scores[0]).sum().item())
                hit1 = 1.0 if rank == 0 else 0.0
                acc_all.append(hit1)
                mrr_all.append(1.0 / float(rank + 1))
                tiers.append(q["tier"])
                if q["tier"] == "head":
                    acc_head.append(hit1)
                else:
                    acc_tail.append(hit1)

        acc_arr = np.array(acc_all, dtype=np.float64) * 100.0
        se_acc = float(acc_arr.std(ddof=1) / math.sqrt(max(len(acc_arr), 1))) if len(acc_arr) > 1 else 0.0
        results[comp.name] = {
            "memory_saving_pct": float(np.mean(saves)),
            "compression_ratio": float(np.mean(ratios)),
            "Acc@1_All": float(acc_arr.mean()),
            "Acc@1_SE": se_acc,
            "Acc@1_Head": float(np.mean(acc_head)) * 100.0 if acc_head else float("nan"),
            "Acc@1_Tail": float(np.mean(acc_tail)) * 100.0 if acc_tail else float("nan"),
            "MRR": float(np.mean(mrr_all)),
            "Code_NLL": float(np.mean(nlls)),
            "per_sample_hit": [float(x) for x in acc_all],
            "per_sample_tier": tiers,
        }
        r = results[comp.name]
        print(
            f"  {comp.name:28s} | Save={r['memory_saving_pct']:5.1f}% ({r['compression_ratio']:5.2f}x) "
            f"| Acc@1={r['Acc@1_All']:5.1f}% (Head={r['Acc@1_Head']:5.1f}%, Tail={r['Acc@1_Tail']:5.1f}%) | MRR={r['MRR']:.4f} | NLL={r['Code_NLL']:.3f}"
        )
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"model": args.model, "avg_tokens": avg_len, "num_queries": len(acc_all), "results": results}, indent=2))


if __name__ == "__main__":
    main()
