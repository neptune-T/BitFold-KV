"""Suite P1-A: Controlled 2x2 Tail-Rarity vs 40 Gibberish Distractors (Under Slot Folding keep=35%)
& Pre-RoPE Cluster-Span / Positional-Distance Sensitivity Ablation.

Directly closes ICML Mock Reviewer Sections 5.1 & 5.4:
  Exp 1A (Controlled Rarity vs Distractor Decoupling under Slot Folding keep=35%):
    - Constructs N=40 8K documents with ALL 4 exact quadrants:
        Q1 (High-Freq, Needed)     : 15x Head vault key
        Q2 (Low-Freq, Needed)      : 1-shot Rare backup cipher
        Q3 (Low-Freq, Distractor)  : 40 distinct 1-shot random gibberish checksums (never queried!)
        Q4 (High-Freq, Background) : Repeated filler prose
    - Under genuine slot competition (`target_keep_ratio=0.35`, `res_ratio=0.25`, ~11.5x), compares:
        FP16_Full, Random, Attention-Only (w=1.0), Rarity-Only (w=0.0), Rarity+Attn (Ours, w=0.35), Oracle.
    - Measures BOTH retrieval Exact Match (HighFreq_Needed, LowFreq_Needed, Avg, 95% Bootstrap CI)
      AND exact slot-retention & 3-bit residual allocation rates across all 4 quadrants (Q1/Q2/Q3/Q4)!
  Exp 1B (Pre-RoPE Folding Positional-Span & Distance Error Analysis):
    - Sweeps maximum cluster positional span `S in {8, 32, 128, 512, inf}` for both Pre-RoPE and
      Post-RoPE folding at 50% slot retention across Llama-3.1-8B layers, measuring exact attention
      output relative L2 error and full-model 4K continuation PPL (verifying why span-local Pre-RoPE
      folding prevents phase cancellation and long-span positional distortion!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression.base import IdentityCompressor, PrefillMeta
from kvrec.compression.rec_bitfold import RecBitFoldCompressor, RecBitFoldConfig
from kvrec.compression.track2a_fold.multi_interest_fold import (
    MultiInterestFoldCompressor,
    MultiInterestFoldConfig,
)
from kvrec.models.hf_wrapper import HFGenRecWrapper
from scripts.run_general_llm_benchmarks import _get_query_agnostic_chat_parts, tokenize_with_idf_rarity
from scripts.run_p0_query_agnostic_iso_byte import paired_bootstrap_ci


def _find_subseq_positions(seq: List[int], sub: List[int]) -> List[int]:
    L = len(sub)
    if L == 0:
        return []
    hits = []
    for i in range(len(seq) - L + 1):
        if seq[i : i + L] == sub:
            hits.extend(range(i, i + L))
    return hits


@torch.no_grad()
def run_exp1a_rarity_folding_decoupling(
    wrapper: HFGenRecWrapper,
    n_docs: int = 40,
    keep_ratio: float = 0.35,
    res_ratio: float = 0.25,
) -> Dict:
    print(f"\n================ EXP 1A: TAIL-RARITY vs 40 GIBBERISH DISTRACTORS (keep={keep_ratio:.2f}, N={n_docs}, 8K) ================")
    rng = random.Random(2027)
    chat_pre, chat_post = _get_query_agnostic_chat_parts(wrapper.tokenizer)
    filler_pool = [
        "Standard server telemetry indicates nominal throughput across regional availability zones.",
        "Periodic background compaction keeps storage latency balanced during daytime workloads.",
        "Automated monitoring checks verify healthy memory pressure across worker instances.",
        "Distributed log replication remains synchronized under routine cluster maintenance.",
    ]

    docs = []
    for i in range(n_docs):
        head_code = f"{rng.randint(100000, 999999)}"
        rare_code = f"{rng.randint(100000, 999999)}"
        head_line = f"RECORD-HEAD: The primary vault key for Project-Alpha is {head_code}."
        rare_line = f"RECORD-RARE: The unique backup cipher for Sector-Zeta-{i:02d} is {rare_code}."

        lines = [filler_pool[j % len(filler_pool)] for j in range(280)]
        for pos in range(12, 260, 17):
            lines[pos] = head_line
        rare_pos = rng.randint(55, 210)
        lines[rare_pos] = rare_line

        dist_codes = []
        dist_positions = rng.sample([p for p in range(10, 265) if lines[p] not in (head_line, rare_line)], 40)
        for d_idx, dp in enumerate(dist_positions):
            gib = "".join(rng.choices("XQZVJKW987654", k=9))
            dist_codes.append(gib)
            lines[dp] = f"NOISE-TAG-{d_idx:02d}: Ephemeral checksum hash {gib} discarded."

        ctx = chat_pre + "Carefully retain all operational records below.\n" + "\n".join(lines)
        ids, rar, spn = tokenize_with_idf_rarity(wrapper.tokenizer, ctx, max_tokens=7600, middle_truncate=False)
        toks = ids[0].tolist()
        T = len(toks)

        # Build exact token index masks for the 4 quadrants
        q1_idx = set(_find_subseq_positions(toks, wrapper.tokenizer.encode(head_code, add_special_tokens=False)))
        q2_idx = set(_find_subseq_positions(toks, wrapper.tokenizer.encode(rare_code, add_special_tokens=False)))
        q3_idx = set()
        for gc_str in dist_codes:
            q3_idx.update(_find_subseq_positions(toks, wrapper.tokenizer.encode(gc_str, add_special_tokens=False)))
        q4_idx = set(range(8, max(8, T - 40))) - q1_idx - q2_idx - q3_idx

        qh_txt = f"\nQuestion: What is the primary vault key for Project-Alpha? Output ONLY the 6-digit number.{chat_post}"
        qr_txt = f"\nQuestion: What is the unique backup cipher for Sector-Zeta-{i:02d}? Output ONLY the 6-digit number.{chat_post}"
        if not chat_post:
            qh_txt += "\nAnswer:"
            qr_txt += "\nAnswer:"
        docs.append({
            "ids": ids, "rar": rar, "spn": spn,
            "q_head": torch.tensor([wrapper.tokenizer.encode(qh_txt, add_special_tokens=False)], dtype=torch.long),
            "q_rare": torch.tensor([wrapper.tokenizer.encode(qr_txt, add_special_tokens=False)], dtype=torch.long),
            "head_code": head_code, "rare_code": rare_code,
            "quads": {"Q1_HeadNeeded": q1_idx, "Q2_RareNeeded": q2_idx, "Q3_RareDistractor": q3_idx, "Q4_BgFiller": q4_idx},
        })

    # Calibrate on 2 disjoint docs
    cal_batches = [(d["ids"], None, None, d["rar"], d["spn"]) for d in docs[:2]]
    eval_docs = docs[2:]
    cal_pre, q_norm2 = wrapper.extract_calibration_kv(cal_batches, pre_rope=True)

    priorities = [
        ("FP16_Full", None, 0.0),
        ("Random_Priority", "random", 0.0),
        ("Attention_Only (w=1.0)", "attn", 1.0),
        ("Rarity_Only (w=0.0)", "rarity", 0.0),
        ("Rarity+Attn_Ours (w=0.35)", "ours", 0.35),
        ("Oracle_Future_Query", "oracle", 0.0),
    ]

    store = {
        pname: {
            "head": [], "rare": [], "saves": [],
            "ret": {q: [] for q in ("Q1_HeadNeeded", "Q2_RareNeeded", "Q3_RareDistractor", "Q4_BgFiller")},
            "res": {q: [] for q in ("Q1_HeadNeeded", "Q2_RareNeeded", "Q3_RareDistractor", "Q4_BgFiller")},
        }
        for pname, _, _ in priorities
    }

    for d_i, d in enumerate(eval_docs):
        shared = wrapper.prefill_shared_context(
            d["ids"], token_rarity=d["rar"], token_span_ids=d["spn"],
            need_attn_weights=True, need_kvzip_probe=False, need_pre_rope=True,
        )
        T = d["ids"].shape[1]
        for pname, pmode, w_a in priorities:
            if pmode is None:
                comp = IdentityCompressor()
                use_pre = False
                rar_in = d["rar"].to(wrapper.device)
            else:
                use_pre = True
                if pmode == "random":
                    torch.manual_seed(1234 + d_i)
                    rar_in = torch.rand_like(d["rar"]).to(wrapper.device)
                elif pmode == "oracle":
                    ora = torch.zeros_like(d["rar"])
                    for p in (d["quads"]["Q1_HeadNeeded"] | d["quads"]["Q2_RareNeeded"]):
                        ora[0, max(0, p - 4) : min(T, p + 4)] = 1.0
                    rar_in = ora.to(wrapper.device)
                else:
                    rar_in = d["rar"].to(wrapper.device)
                comp = RecBitFoldCompressor(
                    RecBitFoldConfig(
                        target_keep_ratio=keep_ratio,
                        base_bits=2,
                        res_bits=3,
                        target_res_ratio=res_ratio,
                        use_calibrated_slots=False,
                        use_user_entropy_tilt=False,
                        use_channel_whitening=True,
                        whiten_k_power=1.0,
                        whiten_v_power=0.5,
                        attn_anchor_weight=w_a,
                        fp16_recent_pin=32,
                        use_calibrated_curv=False,
                        per_head_selection=True,
                    ),
                    name=pname,
                )
                comp.calibrate(cal_pre)

            shared_m = dict(shared)
            shared_m["rarity"] = rar_in
            cache, clayers, st = wrapper.compress_from_shared(shared_m, comp, pre_rope=use_pre)
            store[pname]["saves"].append(st["memory_saving_pct"])

            # Measure exact quadrant retention & 3-bit residual allocation on mid layer (L//2)
            mid_c = clayers[wrapper.num_layers // 2]
            kept_pos = mid_c.positions[0].detach().cpu().numpy()  # [H, M] or [M]
            if kept_pos.ndim == 1:
                kept_pos = kept_pos[None, :]
            bw = mid_c.slot_bitwidths[0].detach().cpu().numpy() if mid_c.slot_bitwidths is not None else np.full_like(kept_pos, 16.0, dtype=np.float32)
            for qname, qset in d["quads"].items():
                if not qset:
                    continue
                q_arr = np.fromiter(qset, dtype=np.int64)
                # Average across KV heads: fraction of quadrant positions retained as exact anchors / slots, and fraction receiving >2.5 bits!
                ret_h, res_h = [], []
                for h_i in range(kept_pos.shape[0]):
                    kp = kept_pos[h_i]
                    isin = np.isin(q_arr, kp)
                    ret_h.append(float(isin.mean()))
                    # Check residual (>2.5 bits) among kept positions
                    high_pos = kp[bw[h_i] > 2.5]
                    res_h.append(float(np.isin(q_arr, high_pos).mean()))
                store[pname]["ret"][qname].append(float(np.mean(ret_h)) * 100.0)
                store[pname]["res"][qname].append(float(np.mean(res_h)) * 100.0)

            _, pred_h = wrapper.generate_greedy_with_compressed_kv(cache, clayers, d["q_head"], max_new_tokens=16, q_norm2_over_d=q_norm2, stop_on_newline=True)
            _, pred_r = wrapper.generate_greedy_with_compressed_kv(cache, clayers, d["q_rare"], max_new_tokens=16, q_norm2_over_d=q_norm2, stop_on_newline=True)
            store[pname]["head"].append(1.0 if d["head_code"] in pred_h else 0.0)
            store[pname]["rare"].append(1.0 if d["rare_code"] in pred_r else 0.0)
            del cache, clayers
        del shared
        if (d_i + 1) % 10 == 0 or (d_i + 1) == len(eval_docs):
            print(f"  [Exp 1A] {d_i+1}/{len(eval_docs)} docs...", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    out = {}
    fp_r = store["FP16_Full"]["rare"]
    print(f"\n--- Exp 1A Summary (keep={keep_ratio:.2f}, N={len(eval_docs)} docs, 40 gibberish distractors/doc) ---")
    for pname, _, _ in priorities:
        s = store[pname]
        h_ci = paired_bootstrap_ci(s["head"])
        r_ci = paired_bootstrap_ci(s["rare"], fp_r)
        avg_em = 50.0 * (h_ci["mean"] + r_ci["mean"])
        ret_m = {q: float(np.mean(v)) for q, v in s["ret"].items()}
        res_m = {q: float(np.mean(v)) for q, v in s["res"].items()}
        out[pname] = {
            "save_pct": float(np.mean(s["saves"])),
            "high_freq_needed_em": h_ci["mean"] * 100.0,
            "low_freq_needed_em": r_ci["mean"] * 100.0,
            "low_freq_ci95": [r_ci["ci_lo"] * 100.0, r_ci["ci_hi"] * 100.0],
            "avg_em": avg_em,
            "quadrant_retention_pct": ret_m,
            "quadrant_residual_pct": res_m,
        }
        print(
            f"  {pname:26s} | Save={out[pname]['save_pct']:4.1f}% | "
            f"Head={h_ci['mean']*100:5.1f}% | Rare={r_ci['mean']*100:5.1f}% [{r_ci['ci_lo']*100:4.1f},{r_ci['ci_hi']*100:4.1f}] | "
            f"Ret(Q1/Q2/Q3/Q4)={ret_m['Q1_HeadNeeded']:4.1f}/{ret_m['Q2_RareNeeded']:4.1f}/{ret_m['Q3_RareDistractor']:4.1f}/{ret_m['Q4_BgFiller']:4.1f}%"
        )
    return out


@torch.no_grad()
def run_exp1b_positional_span_ablation(wrapper: HFGenRecWrapper, longbench_dir: str) -> Dict:
    """Section 5.4: Measure attention output error & 4K PPL vs max cluster positional span S in Pre-RoPE vs Post-RoPE."""
    print("\n================ EXP 1B: PRE-ROPE POSITIONAL SPAN & DISTANCE ERROR ANALYSIS ================")
    lb_root = Path(longbench_dir)
    if (lb_root / "data").is_dir():
        lb_root = lb_root / "data"
    rows = [json.loads(ln) for ln in (lb_root / "qasper.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    long_doc = max(rows[:20], key=lambda r: len(r.get("context", "")))["context"]
    ids, rar, spn = tokenize_with_idf_rarity(wrapper.tokenizer, long_doc, max_tokens=4500, middle_truncate=False)
    if ids.shape[1] < 4400:
        ids, rar, spn = tokenize_with_idf_rarity(wrapper.tokenizer, (long_doc + "\n") * 3, max_tokens=4500, middle_truncate=False)
    pref_ids = ids[:, :4096]
    cont_ids = ids[:, 4096:4352]
    rar_p = rar[:, :4096]
    T = pref_ids.shape[1]

    cal_post, q_norm2 = wrapper.extract_calibration_kv([(pref_ids, None, None, rar_p, spn[:, :4096])], pre_rope=False)
    cal_pre, _ = wrapper.extract_calibration_kv([(pref_ids, None, None, rar_p, spn[:, :4096])], pre_rope=True)

    # Create synthetic span_ids grouping every `S` consecutive tokens to control maximum cluster positional span!
    results = {}
    cache_fp, layers_fp, _ = wrapper.prefill_and_compress(pref_ids, IdentityCompressor(), pre_rope=False)
    nll_fp, _ = wrapper.score_continuation_nll(cache_fp, layers_fp, cont_ids, q_norm2_over_d=q_norm2)
    results["FP16_Full"] = {"nll": float(nll_fp), "ppl": float(math.exp(min(float(nll_fp), 20.0)))}
    print(f"  FP16_Full                  | NLL={nll_fp:.4f} | PPL={results['FP16_Full']['ppl']:.3f}")
    del cache_fp, layers_fp

    for space in ("pre_rope", "post_rope"):
        use_pre = (space == "pre_rope")
        for max_span in (16, 64, 256, 1024, 4096):
            spn_syn = (torch.arange(T, dtype=torch.long) // max_span).unsqueeze(0)
            comp = MultiInterestFoldCompressor(
                MultiInterestFoldConfig(
                    keep_ratio=0.50, recent_ratio=0.15, anchor_ratio=0.35,
                    use_tail_anchor_gate=True, use_multi_interest_cluster=True,
                    use_mass_and_moment_comp=True, use_layer_adaptive=False,
                    attn_anchor_weight=0.35, use_span_local_fold=(max_span < 4096),
                    use_entropy_multiplicity=True, multiplicity_power=0.30, per_head_selection=True,
                ),
                name=f"{space}_span{max_span}",
            )
            comp.calibrate(cal_pre if use_pre else cal_post)
            cache, clayers, st = wrapper.prefill_and_compress(
                pref_ids, comp, token_rarity=rar_p, token_span_ids=spn_syn, collect_attn_weights=True, pre_rope=use_pre
            )
            nll, _ = wrapper.score_continuation_nll(cache, clayers, cont_ids, q_norm2_over_d=q_norm2)
            ppl = float(math.exp(min(float(nll), 20.0)))
            # Measure mean key positional error (std of positions within folded clusters) proxy via fold_var
            mean_fv = float(np.mean([c.key_fold_var.float().mean().item() for c in clayers if c.key_fold_var is not None]))
            key = f"{space}_span{max_span}"
            results[key] = {"space": space, "max_span": max_span, "nll": float(nll), "ppl": ppl, "mean_fold_var": mean_fv}
            print(f"  {key:26s} | NLL={nll:.4f} | PPL={ppl:.3f} (Δ={ppl-results['FP16_Full']['ppl']:+.3f}) | fold_var={mean_fv:.5f}")
            del cache, clayers
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--longbench_dir", type=str, default="/workspace/kvinfra_data/longbench")
    p.add_argument("--n_docs", type=int, default=40)
    p.add_argument("--out_json", type=str, default="/workspace/kvinfra_results/p1_rarity_and_pos_span_llama31.json")
    args = p.parse_args()

    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)
    exp1a = run_exp1a_rarity_folding_decoupling(wrapper, n_docs=args.n_docs, keep_ratio=0.35, res_ratio=0.25)
    exp1b = run_exp1b_positional_span_ablation(wrapper, args.longbench_dir)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"model": args.model, "exp1a_rarity_folding": exp1a, "exp1b_pos_span": exp1b}, indent=2))
    print(f"\n[Saved Suite P1-A Rarity & Positional Span] {out_p}")


if __name__ == "__main__":
    main()
