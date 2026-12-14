"""Suite P0-3: Strict Query-Agnostic Iso-Byte Pareto (4x/6x/8x/12x), Large-N RULER (N=100),
True Multi-Query Shared-Context Cache Reuse (SCBench-Protocol), & Ultra-Long 16K/32K Scaling.

Directly closes ICML Mock Reviewer P0-2, P0-3, P0-5, and Section 5.2:
  1. Missing Query-Agnostic & Pre-RoPE Baselines:
     - KVzip (NeurIPS 2025, faithful chunked teacher-forced context reconstruction, + KVzip+KIVI hybrid)
     - KVQuant (NeurIPS 2024, Pre-RoPE per-channel K + per-token V + 1% dense-and-sparse FP16 outliers)
     - TurboQuant (ICLR 2026, random orthogonal rotation + Gaussian Lloyd-Max + 1-bit QJL unbiased residual)
     - KeyDiff (2025/2026, strictly query-agnostic angular-diversity key selection, + KeyDiff+KIVI hybrid)
     - ExpectedAttention (2025/2026), KIVI (ICML 2024), MiKV (ICLR 2025), ThinKV (ICLR 2026 Oral)
  2. Strict Iso-Byte Matching across 4 budget tiers: ~4x, ~6x, ~8x, ~12x.
  3. Large-Sample Statistical Rigor: N=100 docs/task (with 2000-resample Paired Bootstrap 95% CI
     and exact McNemar two-sided p-values; calibration strictly disjoint from test sets!).
  4. True SCBench Multi-Query Shared-Context Cache Reuse:
     Compresses each 8K context ONCE with ZERO query visibility, then serves 6 heterogeneous queries
     (Early Rare Entity, Mid Numeric Fact, Late Rare Code, Multi-Hop Cross-Section Synthesis,
      Head Dominant Concept, and 3-Update Variable State Tracking) from the SAME compressed KV cache.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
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
    ExpectedAttentionCompressor,
    IdentityCompressor,
    KIVICompressor,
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
from scripts.run_general_llm_benchmarks import (
    _build_ruler_gen_tasks,
    _get_query_agnostic_chat_parts,
    tokenize_with_idf_rarity,
)


# ==============================================================================
# Statistical Rigor: Paired Bootstrap 95% CI & Exact McNemar Test
# ==============================================================================

def paired_bootstrap_ci(
    vals: List[float],
    ref_vals: Optional[List[float]] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean()) if n > 0 else 0.0
    if n <= 1:
        return {"mean": mean, "ci_lo": mean, "ci_hi": mean, "n": n}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    out = {
        "mean": mean,
        "ci_lo": float(np.percentile(boot_means, 2.5)),
        "ci_hi": float(np.percentile(boot_means, 97.5)),
        "n": n,
    }
    if ref_vals is not None and len(ref_vals) == n:
        ref = np.asarray(ref_vals, dtype=np.float64)
        diff = arr - ref
        boot_diff = diff[idx].mean(axis=1)
        out["diff_vs_ref"] = float(diff.mean())
        out["diff_ci_lo"] = float(np.percentile(boot_diff, 2.5))
        out["diff_ci_hi"] = float(np.percentile(boot_diff, 97.5))
        # Exact McNemar two-sided binomial p-value for binary 0/1 outcomes
        b01 = int(np.sum((ref > 0.5) & (arr <= 0.5)))  # ref right, method wrong
        b10 = int(np.sum((ref <= 0.5) & (arr > 0.5)))  # ref wrong, method right
        m = b01 + b10
        if m == 0:
            p_mcnemar = 1.0
        else:
            k_min = min(b01, b10)
            p_tail = sum(math.comb(m, k) * (0.5 ** m) for k in range(k_min + 1))
            p_mcnemar = min(1.0, 2.0 * p_tail)
        out["mcnemar_b01"] = b01
        out["mcnemar_b10"] = b10
        out["mcnemar_p"] = float(p_mcnemar)
    return out


# ==============================================================================
# SCBench-Protocol True Multi-Query Shared-Context Builder (6 Heterogeneous Queries/Doc)
# ==============================================================================

def build_scbench_multi_query_docs(
    tokenizer,
    target_tokens: int = 8192,
    n_docs: int = 50,
    seed: int = 2027,
) -> List[Dict]:
    """Build N long documents; each is compressed ONCE (0 query visibility) and serves 6 diverse queries:
      q1_tail_early : 1-shot rare entity key-value planted at ~15% depth
      q2_mid_fact   : specific numeric parameter planted at ~48% depth
      q3_late_code  : 1-shot rare authorization token planted at ~82% depth
      q4_multihop   : 2-hop cross-section lookup (section A @ 22% -> link code -> section B @ 72%)
      q5_head_freq  : dominant frequent entity repeated 15x across the document
      q6_var_track  : state variable updated 3 times across [18%, 52%, 86%] (return final value)
    """
    rng = random.Random(seed)
    chat_pre, chat_post = _get_query_agnostic_chat_parts(tokenizer)
    fillers = [
        "Quarterly reliability audits confirmed deterministic replication across geographically isolated storage shards with balanced tail latencies.",
        "Distributed scheduling pipelines verify telemetry integrity and enforce strict checkpoint rotation across multi-tenant compute pools.",
        "Operational compliance ledgers record periodic capacity migrations, thermal throttling thresholds, and automated failover rehearsals.",
        "Archival ingestion services maintain verifiable digest chains for immutable audit trails across heterogeneous storage tiers.",
    ]
    domains = ["ORBITAL", "QUANTUM", "CRYSTAL", "NEBULA", "VORTEX", "SOLARIS", "COBALT", "ZENITH", "AETHER", "TITAN"]

    docs: List[Dict] = []
    # Calibrate filler line count to exact tokenizer token-per-line rate so ALL 6 facts
    # (including q6_var_track's final update at 0.87 depth) stay strictly inside target_tokens!
    sample_toks = [len(tokenizer.encode(f"Entry 0000: {f}\n", add_special_tokens=False)) for f in fillers]
    avg_tok_per_line = max(12.0, float(np.mean(sample_toks)))
    # Reserve ~550 tokens for header, 15 head mentions, 8 inserts, and word-level BPE margin
    approx_fillers = max(40, int((target_tokens - 550) / avg_tok_per_line))
    for d in range(n_docs):
        # 1. Early rare tail key
        rare_k1 = f"ARC-{d:03d}-{rng.randint(10, 99)}"
        rare_v1 = f"{rng.randint(100000, 999999)}"
        # 2. Mid numeric fact
        mid_sys = f"Reactor-{chr(65 + (d % 26))}{d % 9}"
        mid_val = f"{rng.randint(1100, 9899)}kPa"
        # 3. Late rare code
        late_k = f"Vault-{d:03d}Z"
        late_v = f"{rng.randint(100000, 999999)}"
        # 4. Two-hop cross-section link
        hop_src = f"Node-{d:03d}A"
        hop_mid = f"Relay-{rng.randint(100, 999)}"
        hop_ans = f"{rng.randint(10000, 99999)}"
        # 5. Frequent head entity (15x mentions)
        head_name = f"Cluster-{rng.choice(domains)}-{d % 7}"
        head_code = f"{rng.randint(1000, 9999)}"
        # 6. 3-update state variable
        var_name = f"STATE_REG_{d:02d}"
        v_init = f"{rng.randint(100, 399)}"
        v_mid = f"{rng.randint(400, 699)}"
        v_fin = f"{rng.randint(700, 999)}"

        body = [f"Entry {i:04d}: {rng.choice(fillers)}\n" for i in range(approx_fillers)]
        # Sprinkle 15 head mentions uniformly
        for m in range(15):
            pos = int(len(body) * (0.05 + 0.06 * m))
            body.insert(min(pos, len(body)), f"Status update: {head_name} operates on standard port {head_code}.\n")

        # Insert targeted facts at diverse depths
        inserts = [
            (0.14, f"Archive Record: The secret identifier for {rare_k1} is {rare_v1}.\n"),
            (0.18, f"Register Update: SET {var_name} = {v_init}.\n"),
            (0.24, f"Routing Table: {hop_src} forwards all packets directly to {hop_mid}.\n"),
            (0.48, f"Sensor Reading: Nominal pressure for {mid_sys} is {mid_val}.\n"),
            (0.54, f"Register Update: SET {var_name} = {v_mid}.\n"),
            (0.72, f"Endpoint Directory: {hop_mid} terminates at final code {hop_ans}.\n"),
            (0.82, f"Security Ledger: Authorization PIN for {late_k} is {late_v}.\n"),
            (0.87, f"Register Update: SET {var_name} = {v_fin}.\n"),
        ]
        # Insert from back to front so relative fractional positions stay accurate!
        for frac, line in reversed(inserts):
            body.insert(int(len(body) * frac), line)

        doc_text = chat_pre + "Carefully retain all operational records, variables, and identifiers in the document below.\n" + "".join(body)
        ids, rarity, spans = tokenize_with_idf_rarity(tokenizer, doc_text, max_tokens=target_tokens, middle_truncate=False)

        def _mk_q(q_str: str, q_type: str, target: str) -> Dict:
            full_q = f"\nQuestion: {q_str} Answer with ONLY the exact value.{chat_post}"
            if not chat_post:
                full_q += "\nAnswer:"
            return {
                "q_type": q_type,
                "q_ids": torch.tensor([tokenizer.encode(full_q, add_special_tokens=False)], dtype=torch.long),
                "target": target,
            }

        queries = [
            _mk_q(f"What is the secret identifier for {rare_k1}?", "q1_tail_early", rare_v1),
            _mk_q(f"What is the nominal pressure for {mid_sys}?", "q2_mid_fact", mid_val),
            _mk_q(f"What is the authorization PIN for {late_k}?", "q3_late_code", late_v),
            _mk_q(f"Following the routing table from {hop_src}, what is the final code at its destination relay?", "q4_multihop", hop_ans),
            _mk_q(f"What standard port does {head_name} operate on?", "q5_head_freq", head_code),
            _mk_q(f"What is the FINAL value assigned to {var_name}?", "q6_var_track", v_fin),
        ]
        docs.append({"prompt_ids": ids, "token_rarity": rarity, "token_span_ids": spans, "queries": queries})
    return docs


# ==============================================================================
# Method Builders (Strict Iso-Byte Tiers: 1x, ~4x, ~6x, ~8x, ~12x)
# ==============================================================================

def build_iso_byte_methods(
    num_layers: int,
    full_suite: bool = True,
) -> List[Tuple[object, str, bool]]:
    """Returns list of `(compressor, tier_tag, use_pre_rope)`."""
    # Note: KVQuant (NeurIPS'24) explicitly uses Pre-RoPE per-channel Keys (`pre_rope=True`)!
    # BitFold-50%/30% uses Pre-RoPE folding (`pre_rope=True`); BitFold-Quant uses Post-RoPE (`pre_rope=False`).
    methods: List[Tuple[object, str, bool]] = [
        (IdentityCompressor(), "1x", False),
    ]

    if full_suite:
        # ---- Tier 4x (~75% saving) ----
        methods.extend([
            (KVQuantCompressor(bits=4, outlier_pct=0.01, name="KVQuant_4bit"), "4x", True),
            (TurboQuantCompressor(bits=4, use_qjl=True), "4x", False),
            (KVzipCompressor(keep_ratio=0.25, name="KVzip_25p"), "4x", False),
            (KeyDiffCompressor(keep_ratio=0.25, name="KeyDiff_25p"), "4x", False),
            (ExpectedAttentionCompressor(keep_ratio=0.25, name="ExpAttn_25p"), "4x", False),
            (KIVICompressor(bits=4, group_size=64), "4x", False),
        ])

    # ---- Tier 6x (~83% saving) ----
    methods.extend([
        (KVQuantCompressor(bits=3, outlier_pct=0.01, name="KVQuant_3bit"), "6x", True),
        (TurboQuantCompressor(bits=3, use_qjl=True), "6x", False),
        (KVzipCompressor(keep_ratio=0.17, name="KVzip_17p"), "6x", False),
        (KeyDiffCompressor(keep_ratio=0.17, name="KeyDiff_17p"), "6x", False),
        (MiKVCompressor(high_ratio=0.25, high_bits=4, low_bits=2, name="MiKV_4b2b"), "6x", False),
        (KIVICompressor(bits=2, group_size=64), "6x", False),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=1.0, base_bits=2, res_bits=3, target_res_ratio=0.15,
            use_channel_whitening=True, per_head_selection=True, fp16_recent_pin=32,
        ), name="BitFold-Quant"), "6x", False),
    ])

    # ---- Tier 8x (~87.5% saving) ----
    methods.extend([
        (KVzipCompressor(keep_ratio=0.50, quant_bits=4, name="KVzip_50p_Q4b"), "8x", False),
        (KeyDiffCompressor(keep_ratio=0.50, quant_bits=4, name="KeyDiff_50p_Q4b"), "8x", False),
        (KVQuantCompressor(bits=2, outlier_pct=0.01, name="KVQuant_2bit"), "8x", True),
        (TurboQuantCompressor(bits=2, use_qjl=True), "8x", False),
        (ThinKVHybridCompressor(high_ratio=0.20, mid_ratio=0.35, high_bits=4, low_bits=2, name="ThinKV_Hyb_55p"), "8x", False),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=0.50, base_bits=2, res_bits=3, target_res_ratio=0.35,
            use_channel_whitening=True, per_head_selection=True, fp16_recent_pin=32,
        ), name="BitFold-50%"), "8x", True),
    ])

    # ---- Tier 12x (~91.7% saving) ----
    methods.extend([
        (KVzipCompressor(keep_ratio=0.33, quant_bits=3, name="KVzip_33p_Q3b"), "12x", False),
        (KeyDiffCompressor(keep_ratio=0.33, quant_bits=3, name="KeyDiff_33p_Q3b"), "12x", False),
        (ThinKVHybridCompressor(high_ratio=0.12, mid_ratio=0.23, high_bits=4, low_bits=2, name="ThinKV_Hyb_35p"), "12x", False),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=0.50, base_bits=2, res_bits=3, target_res_ratio=0.0,
            use_channel_whitening=True, per_head_selection=True, fp16_recent_pin=32,
        ), name="BitFold-50% (T1)"), "12x", True),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=0.30, base_bits=2, res_bits=3, target_res_ratio=0.30,
            use_channel_whitening=True, per_head_selection=True, fp16_recent_pin=32,
        ), name="BitFold-30%"), "12x", True),
    ])

    return methods


def calibrate_methods(
    wrapper: HFGenRecWrapper,
    methods: List[Tuple[object, str, bool]],
    cal_tokens: int = 4096,
    cal_seed: int = 1337,
) -> Dict[int, float]:
    """Calibrate all methods on strictly DISJOINT calibration documents (zero test leakage!)."""
    cal_tasks = _build_ruler_gen_tasks(wrapper.tokenizer, target_tokens=cal_tokens, n_per_task=2, seed=cal_seed)
    cal_batches = [
        (it["prompt_ids"], None, None, it["token_rarity"], it["token_span_ids"])
        for t in ("mk_niah", "vt", "zipf_ht")
        for it in cal_tasks[t][:1]
    ]
    cal_post, q_norm2 = wrapper.extract_calibration_kv(cal_batches, pre_rope=False)
    cal_pre, _ = wrapper.extract_calibration_kv(cal_batches, pre_rope=True)
    for comp, _, use_pre in methods:
        comp.calibrate(cal_pre if use_pre else cal_post)
    del cal_post, cal_pre
    gc.collect()
    torch.cuda.empty_cache()
    return q_norm2


@torch.no_grad()
def evaluate_ruler_suite(
    wrapper: HFGenRecWrapper,
    methods: List[Tuple[object, str, bool]],
    q_norm2: Dict[int, float],
    target_tokens: int,
    n_per_task: int,
    seed: int = 2026,
    suite_label: str = "iso8k",
) -> Dict:
    print(f"\n==================== SUITE {suite_label.upper()} (T={target_tokens}, N={n_per_task}/task) ====================")
    tasks_dict = _build_ruler_gen_tasks(wrapper.tokenizer, target_tokens=target_tokens, n_per_task=n_per_task, seed=seed)
    task_names = ["mk_niah", "vt", "zipf_ht"]

    # Per-method storage of binary per-query EM outcomes (exact alignment across methods for paired bootstrap!)
    per_m: Dict[str, Dict] = {
        comp.name: {
            "tier": tier,
            "saves": [],
            "ratios": [],
            "prefill_ms": [],
            "kvzip_probe_ms": [],
            "compress_ms": [],
            "task_em": {t: [] for t in task_names},
            "tail_em": [],
            "head_em": [],
            "all_em": [],
        }
        for comp, tier, _ in methods
    }

    need_kvzip = any(getattr(c, "needs_kvzip_probe", False) for c, _, _ in methods)
    need_pre = any(up for _, _, up in methods)

    total_docs = n_per_task * len(task_names)
    done = 0
    t_suite0 = time.perf_counter()

    for tname in task_names:
        docs = tasks_dict[tname][:n_per_task]
        for d_i, doc in enumerate(docs):
            shared = wrapper.prefill_shared_context(
                doc["prompt_ids"],
                token_rarity=doc["token_rarity"],
                token_span_ids=doc["token_span_ids"],
                need_attn_weights=True,
                need_kvzip_probe=need_kvzip,
                need_pre_rope=need_pre,
            )
            for comp, tier, use_pre in methods:
                cache, clayers, st = wrapper.compress_from_shared(shared, comp, pre_rope=use_pre)
                rec = per_m[comp.name]
                rec["saves"].append(st["memory_saving_pct"])
                rec["ratios"].append(st["compression_ratio"])
                rec["prefill_ms"].append(st["prefill_ms"])
                rec["kvzip_probe_ms"].append(st["kvzip_probe_ms"])
                rec["compress_ms"].append(st["compress_ms"])

                for q in doc["queries"]:
                    _, pred = wrapper.generate_greedy_with_compressed_kv(
                        cache, clayers, q["q_ids"], max_new_tokens=16, q_norm2_over_d=q_norm2, stop_on_newline=True
                    )
                    hit = 1.0 if q["target"].lower() in pred.lower() else 0.0
                    rec["task_em"][tname].append(hit)
                    rec["all_em"].append(hit)
                    if q["tier"] == "tail":
                        rec["tail_em"].append(hit)
                    elif q["tier"] == "head":
                        rec["head_em"].append(hit)
                del cache, clayers
            del shared
            done += 1
            if done % 15 == 0 or done == total_docs:
                el = time.perf_counter() - t_suite0
                print(f"  [{suite_label}] Progress {done}/{total_docs} docs ({el/60:.1f} min elapsed)...", flush=True)
                gc.collect()
                torch.cuda.empty_cache()

    fp16_all = per_m["FP16_Full"]["all_em"]
    fp16_tail = per_m["FP16_Full"]["tail_em"]

    summary: Dict[str, Dict] = {}
    print(f"\n--- Results Summary: {suite_label.upper()} (T={target_tokens}, N={n_per_task}/task, {len(fp16_all)} queries) ---")
    for comp, tier, _ in methods:
        rec = per_m[comp.name]
        avg_save = float(np.mean(rec["saves"]))
        avg_ratio = float(100.0 / max(100.0 - avg_save, 1e-6))
        all_ci = paired_bootstrap_ci(rec["all_em"], fp16_all)
        tail_ci = paired_bootstrap_ci(rec["tail_em"], fp16_tail)
        head_ci = paired_bootstrap_ci(rec["head_em"])
        t_scores = {t: float(np.mean(rec["task_em"][t]) * 100.0) for t in task_names}

        summary[comp.name] = {
            "tier": tier,
            "memory_saving_pct": avg_save,
            "compression_ratio": avg_ratio,
            "prefill_ms": float(np.mean(rec["prefill_ms"])),
            "kvzip_probe_ms": float(np.mean(rec["kvzip_probe_ms"])),
            "compress_ms": float(np.mean(rec["compress_ms"])),
            "all_em_pct": all_ci["mean"] * 100.0,
            "all_ci95_pct": [all_ci["ci_lo"] * 100.0, all_ci["ci_hi"] * 100.0],
            "all_mcnemar_p_vs_fp16": all_ci.get("mcnemar_p", 1.0),
            "tail_em_pct": tail_ci["mean"] * 100.0,
            "tail_ci95_pct": [tail_ci["ci_lo"] * 100.0, tail_ci["ci_hi"] * 100.0],
            "tail_mcnemar_p_vs_fp16": tail_ci.get("mcnemar_p", 1.0),
            "head_em_pct": head_ci["mean"] * 100.0,
            "tasks_em_pct": t_scores,
            "n_queries_all": len(rec["all_em"]),
            "n_queries_tail": len(rec["tail_em"]),
        }
        print(
            f"  [{tier:3s}] {comp.name:20s} | {avg_ratio:5.2f}x ({avg_save:4.1f}%) | "
            f"All={all_ci['mean']*100:5.1f}% [{all_ci['ci_lo']*100:4.1f},{all_ci['ci_hi']*100:4.1f}] | "
            f"Tail={tail_ci['mean']*100:5.1f}% [{tail_ci['ci_lo']*100:4.1f},{tail_ci['ci_hi']*100:4.1f}] | "
            f"MK={t_scores['mk_niah']:5.1f} VT={t_scores['vt']:5.1f} ZF={t_scores['zipf_ht']:5.1f} | "
            f"p_fp16={all_ci.get('mcnemar_p',1.0):.3g}"
        )
    return {
        "target_tokens": target_tokens,
        "n_per_task": n_per_task,
        "seed": seed,
        "summary": summary,
    }


@torch.no_grad()
def evaluate_scbench_reuse(
    wrapper: HFGenRecWrapper,
    methods: List[Tuple[object, str, bool]],
    q_norm2: Dict[int, float],
    target_tokens: int = 8192,
    n_docs: int = 50,
    seed: int = 2027,
) -> Dict:
    """True Multi-Query Shared-Context Cache Reuse (SCBench-Protocol)."""
    print(f"\n==================== SUITE SCBENCH MULTI-QUERY REUSE (T={target_tokens}, N={n_docs} docs x 6 queries = {n_docs*6}) ====================")
    docs = build_scbench_multi_query_docs(wrapper.tokenizer, target_tokens=target_tokens, n_docs=n_docs, seed=seed)
    q_types = ["q1_tail_early", "q2_mid_fact", "q3_late_code", "q4_multihop", "q5_head_freq", "q6_var_track"]

    per_m: Dict[str, Dict] = {
        comp.name: {
            "tier": tier,
            "saves": [],
            "prefill_ms": [],
            "kvzip_probe_ms": [],
            "compress_ms": [],
            "doc_avg_em": [],     # doc-clustered mean across 6 queries (proper clustered bootstrap unit!)
            "by_qtype": {qt: [] for qt in q_types},
            "all_em": [],
        }
        for comp, tier, _ in methods
    }

    need_kvzip = any(getattr(c, "needs_kvzip_probe", False) for c, _, _ in methods)
    need_pre = any(up for _, _, up in methods)
    t0 = time.perf_counter()

    for d_i, doc in enumerate(docs):
        shared = wrapper.prefill_shared_context(
            doc["prompt_ids"],
            token_rarity=doc["token_rarity"],
            token_span_ids=doc["token_span_ids"],
            need_attn_weights=True,
            need_kvzip_probe=need_kvzip,
            need_pre_rope=need_pre,
        )
        for comp, tier, use_pre in methods:
            # Compress ONCE per doc (0 query visibility), then serve ALL 6 heterogeneous queries from the SAME cache!
            cache, clayers, st = wrapper.compress_from_shared(shared, comp, pre_rope=use_pre)
            rec = per_m[comp.name]
            rec["saves"].append(st["memory_saving_pct"])
            rec["prefill_ms"].append(st["prefill_ms"])
            rec["kvzip_probe_ms"].append(st["kvzip_probe_ms"])
            rec["compress_ms"].append(st["compress_ms"])
            doc_hits = []
            for q in doc["queries"]:
                _, pred = wrapper.generate_greedy_with_compressed_kv(
                    cache, clayers, q["q_ids"], max_new_tokens=16, q_norm2_over_d=q_norm2, stop_on_newline=True
                )
                hit = 1.0 if q["target"].lower() in pred.lower() else 0.0
                rec["by_qtype"][q["q_type"]].append(hit)
                rec["all_em"].append(hit)
                doc_hits.append(hit)
            rec["doc_avg_em"].append(float(np.mean(doc_hits)))
            del cache, clayers
        del shared
        if (d_i + 1) % 10 == 0 or (d_i + 1) == n_docs:
            print(f"  [scbench] Progress {d_i+1}/{n_docs} docs ({(time.perf_counter()-t0)/60:.1f} min)...", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    fp16_doc = per_m["FP16_Full"]["doc_avg_em"]
    fp16_all = per_m["FP16_Full"]["all_em"]
    summary: Dict[str, Dict] = {}
    print(f"\n--- Results Summary: SCBENCH MULTI-QUERY CACHE REUSE ({n_docs} docs x 6 queries) ---")
    for comp, tier, _ in methods:
        rec = per_m[comp.name]
        avg_save = float(np.mean(rec["saves"]))
        avg_ratio = float(100.0 / max(100.0 - avg_save, 1e-6))
        # Doc-clustered paired bootstrap CI (accounts for within-document query correlation!)
        doc_ci = paired_bootstrap_ci(rec["doc_avg_em"], fp16_doc)
        all_ci = paired_bootstrap_ci(rec["all_em"], fp16_all)
        qt_scores = {qt: float(np.mean(rec["by_qtype"][qt]) * 100.0) for qt in q_types}
        total_prefill_ms = float(np.mean(rec["prefill_ms"]) + np.mean(rec["kvzip_probe_ms"]) + np.mean(rec["compress_ms"]))

        summary[comp.name] = {
            "tier": tier,
            "memory_saving_pct": avg_save,
            "compression_ratio": avg_ratio,
            "amortized_setup_ms": total_prefill_ms,
            "kvzip_probe_ms": float(np.mean(rec["kvzip_probe_ms"])),
            "overall_em_pct": doc_ci["mean"] * 100.0,
            "doc_clustered_ci95_pct": [doc_ci["ci_lo"] * 100.0, doc_ci["ci_hi"] * 100.0],
            "diff_vs_fp16_ci95_pct": [doc_ci.get("diff_ci_lo", 0.0) * 100.0, doc_ci.get("diff_ci_hi", 0.0) * 100.0],
            "mcnemar_p_vs_fp16": all_ci.get("mcnemar_p", 1.0),
            "by_qtype_em_pct": qt_scores,
        }
        q_str = " ".join(f"{qt[:2]}={qt_scores[qt]:4.0f}" for qt in q_types)
        print(
            f"  [{tier:3s}] {comp.name:20s} | {avg_ratio:5.2f}x ({avg_save:4.1f}%) | "
            f"Overall={doc_ci['mean']*100:5.1f}% [{doc_ci['ci_lo']*100:4.1f},{doc_ci['ci_hi']*100:4.1f}] | "
            f"{q_str} | setup={total_prefill_ms:6.0f}ms"
        )
    return {
        "target_tokens": target_tokens,
        "n_docs": n_docs,
        "queries_per_doc": 6,
        "seed": seed,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--suites", type=str, default="iso8k,scbench,long16k,long32k")
    parser.add_argument("--n_iso8k", type=int, default=100)
    parser.add_argument("--n_scbench", type=int, default=50)
    parser.add_argument("--n_long16k", type=int, default=60)
    parser.add_argument("--n_long32k", type=int, default=25)
    parser.add_argument("--out_json", type=str, default="/workspace/kvinfra_results/p0_query_agnostic_iso_byte_llama31.json")
    args = parser.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)

    methods_full = build_iso_byte_methods(wrapper.num_layers, full_suite=True)
    # Compact core Iso-Byte contenders for 16K/32K ultra-long scaling (6x / 8x / 12x)
    core_names = {
        "FP16_Full", "KVQuant_3bit", "TurboQuant_3bit", "KVzip_50p_Q4b", "KeyDiff_50p_Q4b",
        "KIVI_2bit", "MiKV_4b2b", "ThinKV_Hyb_55p",
        "BitFold-Quant", "BitFold-50%", "BitFold-50% (T1)", "BitFold-30%",
    }
    methods_core = [m for m in methods_full if m[0].name in core_names]

    print(f"Calibrating {len(methods_full)} methods on disjoint calibration docs (seed=1337)...", flush=True)
    q_norm2 = calibrate_methods(wrapper, methods_full, cal_tokens=4096, cal_seed=1337)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    report: Dict = {
        "model": args.model,
        "num_layers": wrapper.num_layers,
        "suites": {},
    }

    def _save() -> None:
        out_p.write_text(json.dumps(report, indent=2))
        print(f"[Checkpoint saved] {out_p}", flush=True)

    if "iso8k" in suites:
        report["suites"]["iso8k"] = evaluate_ruler_suite(
            wrapper, methods_full, q_norm2, target_tokens=8192, n_per_task=args.n_iso8k, seed=2026, suite_label="iso8k"
        )
        _save()

    if "scbench" in suites:
        report["suites"]["scbench"] = evaluate_scbench_reuse(
            wrapper, methods_core, q_norm2, target_tokens=8192, n_docs=args.n_scbench, seed=2027
        )
        _save()

    if "long16k" in suites:
        report["suites"]["long16k"] = evaluate_ruler_suite(
            wrapper, methods_core, q_norm2, target_tokens=16384, n_per_task=args.n_long16k, seed=2028, suite_label="long16k"
        )
        _save()

    if "long32k" in suites:
        report["suites"]["long32k"] = evaluate_ruler_suite(
            wrapper, methods_core, q_norm2, target_tokens=32768, n_per_task=args.n_long32k, seed=2029, suite_label="long32k"
        )
        _save()

    print(f"\n[ALL REQUESTED P0-3 SUITES COMPLETE] {out_p}")


if __name__ == "__main__":
    main()
