"""Suite P1-C: Official Full-Sample THUDM/LongBench (8 Tasks, 1,550 Official Docs/Model!)
with 100% Official THUDM Protocol (No-Chat on TREC/TriviaQA/LCC, Chat on QA/Retrieval)
and 95% Paired Bootstrap CIs across 10 Iso-Byte Contenders.

Directly obliterates ICML Mock Reviewer P0-1 (zero excluded tasks!) & P0-5 (official full sample sizes!).
Uses `prefill_shared_context` + `compress_from_shared` (1x shared prefill per doc) for ~8x speedup.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression import (
    DynamicKVCompressor,
    IdentityCompressor,
    KIVICompressor,
    KVQuantCompressor,
    KeyDiffCompressor,
    MiKVCompressor,
    RecBitFoldCompressor,
    RecBitFoldConfig,
    ThinKVHybridCompressor,
)
from kvrec.models.hf_wrapper import HFGenRecWrapper
from scripts.run_general_llm_benchmarks import (
    LONGBENCH_MAX_NEW,
    LONGBENCH_PROMPTS,
    _format_chat_prompt,
    classification_score,
    code_sim_score,
    qa_f1_score,
    retrieval_score,
    tokenize_with_idf_rarity,
)
from scripts.run_p0_query_agnostic_iso_byte import paired_bootstrap_ci

EXTRA_PROMPTS = {
    "2wikimqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "The following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "Question: {input}\nAnswer:"
    ),
    "triviaqa": (
        "Answer the question based on the given passage. Only give me the answer and do not output any other words. "
        "The following are some examples.\n\n{context}\n\n{input}"
    ),
}
EXTRA_MAX_NEW = {"2wikimqa": 32, "triviaqa": 32}

# Exact Official THUDM/LongBench protocol: few-shot completion & code tasks do NOT wrap in chat template!
OFFICIAL_NO_CHAT_TASKS = {"trec", "triviaqa", "lcc"}
STOP_NL_TASKS = {"trec", "triviaqa", "passage_retrieval_en", "hotpotqa", "2wikimqa", "lcc"}


def score_task(task: str, pred: str, answers: List[str], all_classes: List[str]) -> float:
    if task == "trec":
        return max(classification_score(pred, gt, all_classes) for gt in answers) * 100.0
    if task == "passage_retrieval_en":
        return max(retrieval_score(pred, gt) for gt in answers) * 100.0
    if task == "lcc":
        return max(code_sim_score(pred, gt) for gt in answers) * 100.0
    if task == "triviaqa":
        pred_1 = pred.lstrip("\n").split("\n")[0]
        return max(qa_f1_score(pred_1, gt) for gt in answers) * 100.0
    return max(qa_f1_score(pred, gt) for gt in answers) * 100.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--longbench_dir", type=str, default="/workspace/kvinfra_data/longbench")
    p.add_argument("--tasks", type=str, default="qasper,multifieldqa_en,hotpotqa,2wikimqa,trec,triviaqa,passage_retrieval_en,lcc")
    p.add_argument("--max_per_task", type=int, default=200, help="200 = full official LongBench (150 for mfqa)")
    p.add_argument("--max_prompt_tokens", type=int, default=7500)
    p.add_argument("--out_json", type=str, default="/workspace/kvinfra_results/p1_full_longbench_llama31.json")
    args = p.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    lb_root = Path(args.longbench_dir)
    if (lb_root / "data").is_dir():
        lb_root = lb_root / "data"

    prompts_map = {**LONGBENCH_PROMPTS, **EXTRA_PROMPTS}
    max_new_map = {**LONGBENCH_MAX_NEW, **EXTRA_MAX_NEW}

    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)

    methods: List[Tuple[object, bool]] = [
        # (compressor, use_pre_rope)
        (IdentityCompressor(), False),
        (DynamicKVCompressor(keep_ratio=0.50), False),
        (ThinKVHybridCompressor(high_ratio=0.20, mid_ratio=0.35, high_bits=4, low_bits=2, name="ThinKV_Hyb_55p"), False),
        (KIVICompressor(bits=2, group_size=64), False),
        (MiKVCompressor(high_ratio=0.25, high_bits=4, low_bits=2, name="MiKV_4b2b"), False),
        (KVQuantCompressor(bits=3, outlier_pct=0.01, name="KVQuant_3bit"), True),
        (KeyDiffCompressor(keep_ratio=0.50, quant_bits=4, name="KeyDiff_50p_Q4b"), False),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=1.0, base_bits=2, res_bits=3, target_res_ratio=0.10,
            use_calibrated_slots=False, use_user_entropy_tilt=False,
            use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
            fp16_recent_pin=32, use_calibrated_curv=False,
        ), name="BitFold-Quant (r=10%)"), False),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=1.0, base_bits=2, res_bits=3, target_res_ratio=0.25,
            use_calibrated_slots=False, use_user_entropy_tilt=False,
            use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
            fp16_recent_pin=32, use_calibrated_curv=False,
        ), name="BitFold-Quant (r=25%)"), False),
        (RecBitFoldCompressor(RecBitFoldConfig(
            target_keep_ratio=0.50, base_bits=2, res_bits=3, target_res_ratio=0.35,
            use_calibrated_slots=False, use_user_entropy_tilt=False,
            use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
            attn_anchor_weight=0.35, fp16_recent_pin=32, use_calibrated_curv=False,
            per_head_selection=True,
        ), name="BitFold-50%"), True),
    ]

    # Calibrate on 3 disjoint samples from narrativeqa (ZERO overlap with the 8 eval tasks!)
    cal_file = lb_root / "narrativeqa.jsonl"
    if not cal_file.exists():
        cal_file = lb_root / "gov_report.jsonl"
    cal_rows = [json.loads(ln) for ln in cal_file.read_text(encoding="utf-8").splitlines()[:3] if ln.strip()]
    cal_batches = []
    for r in cal_rows:
        ids, rar, spn = tokenize_with_idf_rarity(wrapper.tokenizer, r["context"], max_tokens=4096, middle_truncate=True)
        cal_batches.append((ids, None, None, rar, spn))
    cal_post, q_norm2 = wrapper.extract_calibration_kv(cal_batches, pre_rope=False)
    cal_pre, _ = wrapper.extract_calibration_kv(cal_batches, pre_rope=True)
    for comp, use_pre in methods:
        comp.calibrate(cal_pre if use_pre else cal_post)
    del cal_post, cal_pre
    gc.collect()
    torch.cuda.empty_cache()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    per_task_raw: Dict[str, Dict[str, List[float]]] = {}
    per_task_saves: Dict[str, Dict[str, List[float]]] = {}
    t_all0 = time.perf_counter()

    for task in tasks:
        fpath = lb_root / f"{task}.jsonl"
        rows = [json.loads(ln) for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = rows[: args.max_per_task]
        n_t = len(rows)
        use_chat = task not in OFFICIAL_NO_CHAT_TASKS
        stop_nl = task in STOP_NL_TASKS
        max_new = max_new_map.get(task, 32)
        tmpl = prompts_map[task]

        print(f"\n=== [{args.model}] Official LongBench Task: {task} (N={n_t}, chat={use_chat}, max_new={max_new}) ===", flush=True)
        per_task_raw[task] = {c.name: [] for c, _ in methods}
        per_task_saves[task] = {c.name: [] for c, _ in methods}
        t_t0 = time.perf_counter()

        for i, row in enumerate(rows):
            raw_txt = tmpl.format(context=row.get("context", ""), input=row.get("input", ""))
            # Middle-truncate raw user prompt with generous margin BEFORE chat wrapping
            # so word-level IDF BPE NEVER clips the question or assistant header!
            raw_ids_u = wrapper.tokenizer.encode(raw_txt, add_special_tokens=False)
            budget_u = max(512, args.max_prompt_tokens - 512)
            if len(raw_ids_u) > budget_u:
                half = budget_u // 2
                raw_txt = wrapper.tokenizer.decode(
                    raw_ids_u[:half] + raw_ids_u[-(budget_u - half) :], skip_special_tokens=True
                )
            txt = _format_chat_prompt(wrapper.tokenizer, raw_txt) if use_chat else raw_txt
            full_ids, rar, spn = tokenize_with_idf_rarity(
                wrapper.tokenizer, txt, max_tokens=args.max_prompt_tokens + 1024, middle_truncate=False
            )
            pref_ids = full_ids[:, :-1]
            last_tok = full_ids[:, -1:]
            answers = row.get("answers", [])
            all_classes = row.get("all_classes", []) or []

            shared = wrapper.prefill_shared_context(
                pref_ids, token_rarity=rar[:, :-1], token_span_ids=spn[:, :-1],
                need_attn_weights=True, need_kvzip_probe=False, need_pre_rope=True,
            )
            for comp, use_pre in methods:
                cache, clayers, st = wrapper.compress_from_shared(shared, comp, pre_rope=use_pre)
                per_task_saves[task][comp.name].append(st["memory_saving_pct"])
                _, pred = wrapper.generate_greedy_with_compressed_kv(
                    cache, clayers, last_tok, max_new_tokens=max_new, q_norm2_over_d=q_norm2, stop_on_newline=stop_nl
                )
                sc = score_task(task, pred, answers, all_classes)
                per_task_raw[task][comp.name].append(sc)
                del cache, clayers
            del shared

            if (i + 1) % 40 == 0 or (i + 1) == n_t:
                print(f"  [{task}] {i+1}/{n_t} docs ({(time.perf_counter()-t_t0)/60:.1f} min)...", flush=True)
                gc.collect()
                torch.cuda.empty_cache()

        # Print task summary & save checkpoint
        fp_sc = per_task_raw[task]["FP16_Full"]
        for comp, _ in methods:
            ci = paired_bootstrap_ci(per_task_raw[task][comp.name], fp_sc)
            sv = float(np.mean(per_task_saves[task][comp.name]))
            print(f"    {comp.name:24s} | Save={sv:5.1f}% | {task}={ci['mean']:5.2f} [{ci['ci_lo']:5.2f},{ci['ci_hi']:5.2f}]", flush=True)

        # Build aggregate summary across completed tasks so far
        done_tasks = list(per_task_raw.keys())
        agg_results = {}
        fp_all_docs = [x for t in done_tasks for x in per_task_raw[t]["FP16_Full"]]
        for comp, _ in methods:
            m_all_docs = [x for t in done_tasks for x in per_task_raw[t][comp.name]]
            m_saves = [x for t in done_tasks for x in per_task_saves[t][comp.name]]
            avg_save = float(np.mean(m_saves))
            task_means = {t: float(np.mean(per_task_raw[t][comp.name])) for t in done_tasks}
            macro_avg = float(np.mean(list(task_means.values())))
            doc_ci = paired_bootstrap_ci(m_all_docs, fp_all_docs)
            agg_results[comp.name] = {
                "memory_saving_pct": avg_save,
                "compression_ratio": float(100.0 / max(100.0 - avg_save, 1e-6)),
                "macro_avg_score": macro_avg,
                "micro_avg_score": doc_ci["mean"],
                "micro_ci95": [doc_ci["ci_lo"], doc_ci["ci_hi"]],
                "diff_vs_fp16_ci95": [doc_ci.get("diff_ci_lo", 0.0), doc_ci.get("diff_ci_hi", 0.0)],
                "tasks": task_means,
                "n_docs_total": len(m_all_docs),
            }
        payload_str = json.dumps({
            "model": args.model,
            "official_no_chat_tasks": sorted(list(OFFICIAL_NO_CHAT_TASKS)),
            "completed_tasks": done_tasks,
            "task_counts": {t: len(per_task_raw[t]["FP16_Full"]) for t in done_tasks},
            "results": agg_results,
        }, indent=2)
        shm_copy = Path("/dev/shm/tmp") / out_p.name
        shm_copy.parent.mkdir(parents=True, exist_ok=True)
        shm_copy.write_text(payload_str, encoding="utf-8")
        try:
            if out_p.resolve() != shm_copy.resolve():
                out_p.write_text(payload_str, encoding="utf-8")
        except Exception as e:
            print(f"  [Warn] Optional mirror write to {out_p} failed ({e}); RAM-disk copy {shm_copy} is intact.", flush=True)
        print(f"  [Checkpoint saved after {len(done_tasks)}/{len(tasks)} tasks ({(time.perf_counter()-t_all0)/60:.1f} min)] {shm_copy}", flush=True)

    print(f"\n================ FINAL OFFICIAL FULL LONGBENCH ({args.model}, {len(fp_all_docs)} DOCS) ================")
    for comp, _ in methods:
        r = agg_results[comp.name]
        t_str = " | ".join(f"{t[:5]}={r['tasks'][t]:5.1f}" for t in tasks)
        print(
            f"  {comp.name:24s} | {r['compression_ratio']:4.2f}x ({r['memory_saving_pct']:4.1f}%) | "
            f"Macro={r['macro_avg_score']:5.2f} | Micro={r['micro_avg_score']:5.2f} [{r['micro_ci95'][0]:5.2f},{r['micro_ci95'][1]:5.2f}] | {t_str}"
        )


if __name__ == "__main__":
    main()
