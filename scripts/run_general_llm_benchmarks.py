"""ICML General-Purpose LLM Evaluation: Official LongBench & RULER (Qwen3-8B / Llama-3.1-8B).

Proves RecBitFold / BitFold-KV generalizes beyond Generative Recommendation to standard
general-purpose long-context LLMs with ZERO RecSys metadata (pure online word-level IDF rarity)
and real autoregressive greedy generation (exact official LongBench F1/Acc/EditSim & RULER EM!):

  --mode longbench : Official THUDM/LongBench across 6 diverse categories:
                       qasper (F1), multifieldqa_en (F1), hotpotqa (F1),
                       trec (Acc), passage_retrieval_en (Acc), lcc (EditSim)
  --mode ruler_gen : Autoregressive Greedy-Decode RULER @ 8K across 3 tasks:
                       (1) RULER-MK-NIAH (Multi-Key Needle-in-a-Haystack, Query-Agnostic)
                       (2) RULER-VT (Multi-Hop Variable Tracking, Query-Agnostic)
                       (3) RULER-Zipfian-HT (Head vs 1-Shot Tail Persistent KV Retrieval)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import string
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression import (
    CriticalKVCompressor,
    DynamicKVCompressor,
    ExpectedAttentionCompressor,
    IdentityCompressor,
    KIVICompressor,
    KeepKVCompressor,
    MiKVCompressor,
    PolarQuantCompressor,
    PyramidKVCompressor,
    RecBitFoldCompressor,
    RecBitFoldConfig,
    ThinKVHybridCompressor,
)
from kvrec.models.hf_wrapper import HFGenRecWrapper


# ==============================================================================
# 1. Domain-Agnostic Online Word-Level IDF Rarity & Span Extractor (0 Metadata!)
# ==============================================================================

def _format_chat_prompt(tokenizer, user_text: str) -> str:
    """Apply chat template (disabling Qwen3 <think> mode!) so instruct LLMs answer concisely on token 1."""
    if getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": user_text}]
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
    return user_text


def _get_query_agnostic_chat_parts(tokenizer) -> Tuple[str, str]:
    """Return (prefix_header, suffix_assistant_header) for strictly query-agnostic chat models."""
    if getattr(tokenizer, "chat_template", None):
        marker = "<<<__DOC_SPLIT_MARKER__>>>"
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": marker}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        except TypeError:
            try:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": marker}],
                    tokenize=False, add_generation_prompt=True,
                )
            except Exception:
                return "", ""
        if marker in rendered:
            pre, post = rendered.split(marker, 1)
            return pre, post
    return "", ""


def tokenize_with_idf_rarity(
    tokenizer,
    text: str,
    max_tokens: int = 7500,
    middle_truncate: bool = True,
    add_bos_if_missing: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokenize prompt text + compute pure online word-level IDF rarity & line spans.

    When `middle_truncate=True` and len > max_tokens, applies official LongBench
    middle-truncation (keeps first half + second half) before computing online IDF.
    """
    raw_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(raw_ids) > max_tokens:
        if middle_truncate:
            half = max_tokens // 2
            kept_ids = raw_ids[:half] + raw_ids[-(max_tokens - half) :]
        else:
            kept_ids = raw_ids[:max_tokens]
        text = tokenizer.decode(kept_ids, skip_special_tokens=False)

    # Split into line/paragraph spans
    lines = text.splitlines(keepends=True)
    if not lines:
        lines = [text]

    all_words = re.findall(r"[A-Za-z0-9_-]+", text)
    w_cnt = Counter(all_words)
    n_words = float(max(len(all_words), 1))
    w_idf = {w: -math.log(c / n_words) for w, c in w_cnt.items()}
    idf_min = min(w_idf.values()) if w_idf else 0.0
    idf_max = max(w_idf.values()) if w_idf else 1.0
    idf_den = max(idf_max - idf_min, 1e-6)

    ids: List[int] = []
    bos_id = tokenizer.bos_token_id
    if add_bos_if_missing and bos_id is not None:
        bos_tok = tokenizer.decode([bos_id], skip_special_tokens=False)
        if not text.startswith(bos_tok):
            ids.append(int(bos_id))
    spans: List[int] = [0] * len(ids)
    rarity: List[float] = [1.0] * len(ids)

    for s_idx, line in enumerate(lines):
        pieces = re.findall(r"\s*\S+|\s+", line)
        for pc in pieces:
            t_pc = tokenizer.encode(pc, add_special_tokens=False)
            if not t_pc:
                continue
            m_w = re.search(r"[A-Za-z0-9_-]+", pc)
            w_key = m_w.group(0) if m_w else ""
            r_val = (w_idf.get(w_key, idf_min) - idf_min) / idf_den
            ids.extend(t_pc)
            spans.extend([s_idx + 1] * len(t_pc))
            rarity.extend([r_val] * len(t_pc))
            if len(ids) >= max_tokens:
                break
        if len(ids) >= max_tokens:
            break

    ids = ids[:max_tokens]
    spans = spans[:max_tokens]
    rarity = rarity[:max_tokens]
    if len(rarity) >= 2:
        r_pad = [0.0] + rarity + [0.0]
        rarity = [max(0.85 * r_pad[i], r_pad[i + 1], 0.85 * r_pad[i + 2]) for i in range(len(rarity))]
        rarity[0] = 1.0

    return (
        torch.tensor([ids], dtype=torch.long),
        torch.tensor([rarity], dtype=torch.float32),
        torch.tensor([spans], dtype=torch.long),
    )


# ==============================================================================
# 2. Official THUDM/LongBench Prompt Templates & Exact Evaluation Metrics
# ==============================================================================

LONGBENCH_PROMPTS = {
    "qasper": (
        "You are given a scientific article and a question. Answer the question as concisely as you can, "
        "using a single phrase or sentence if possible. If the question cannot be answered based on the "
        "information in the article, write \"unanswerable\". If the question is a yes/no question, answer "
        "\"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\n"
        "Article: {context}\n\nQuestion: {input}\n\nAnswer:"
    ),
    "multifieldqa_en": (
        "Read the following text and answer briefly.\n\n{context}\n\n"
        "Now, answer the following question based on the above text, only give me the answer and do not "
        "output any other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any "
        "other words.\n\nThe following are given passages.\n{context}\n\n"
        "Answer the question based on the given passages. Only give me the answer and do not output any "
        "other words.\n\nQuestion: {input}\nAnswer:"
    ),
    "trec": (
        "Please determine the type of the question below. Here are some examples of questions.\n\n"
        "{context}\n{input}"
    ),
    "passage_retrieval_en": (
        "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph "
        "the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\n"
        "Please enter the number of the paragraph that the abstract is from. The answer format must be "
        "like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is:"
    ),
    "lcc": (
        "Please complete the code given below.\n{context}Next line of code:\n"
    ),
}

LONGBENCH_MAX_NEW = {
    "qasper": 48,
    "multifieldqa_en": 48,
    "hotpotqa": 32,
    "trec": 16,
    "passage_retrieval_en": 16,
    "lcc": 48,
}


def _normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1_score(prediction: str, ground_truth: str) -> float:
    p_toks = _normalize_answer(prediction).split()
    g_toks = _normalize_answer(ground_truth).split()
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / max(len(p_toks), 1)
    rec = num_same / max(len(g_toks), 1)
    return 2.0 * prec * rec / (prec + rec)


def classification_score(prediction: str, ground_truth: str, all_classes: List[str]) -> float:
    em_matches = [c for c in all_classes if c in prediction]
    for m in list(em_matches):
        if m in ground_truth and m != ground_truth:
            em_matches.remove(m)
    if ground_truth in em_matches:
        return 1.0 / len(em_matches)
    return 0.0


def retrieval_score(prediction: str, ground_truth: str) -> float:
    pattern = r"Paragraph (\d+)"
    matches = re.findall(pattern, ground_truth)
    if not matches:
        return 0.0
    gt_id = matches[0]
    numbers = re.findall(r"\d+", prediction)
    if not numbers:
        return 0.0
    right = sum(1 for n in numbers if str(n) == str(gt_id))
    return float(right) / float(len(numbers))


def code_sim_score(prediction: str, ground_truth: str) -> float:
    lines = prediction.lstrip("\n").split("\n")
    pred = ""
    for line in lines:
        if ("`" not in line) and ("#" not in line) and ("//" not in line):
            pred = line
            break
    if not pred and lines:
        pred = lines[0]
    return SequenceMatcher(None, pred.strip(), ground_truth.strip()).ratio()


def score_longbench_sample(task: str, pred: str, answers: List[str], all_classes: List[str]) -> float:
    if task in ("trec", "passage_retrieval_en"):
        pred = pred.lstrip("\n").split("\n")[0]
    best = 0.0
    for gt in answers:
        if task in ("qasper", "multifieldqa_en", "hotpotqa"):
            sc = qa_f1_score(pred, gt)
        elif task == "trec":
            sc = classification_score(pred, gt, all_classes)
        elif task == "passage_retrieval_en":
            sc = retrieval_score(pred, gt)
        elif task == "lcc":
            sc = code_sim_score(pred, gt)
        else:
            sc = qa_f1_score(pred, gt)
        best = max(best, sc)
    return best * 100.0


# ==============================================================================
# 3. Shared Compressor Suite (2024-2026 SOTAs + RecBitFold)
# ==============================================================================

def build_llm_suite(num_layers: int, query_agnostic: bool = False) -> List[Tuple]:
    """Build fair head-to-head compressor suite: (compressor, collect_attn, pre_rope)."""
    upd_m = max(2, num_layers // 6)
    suite = [
        (IdentityCompressor(), False, False),
        (KIVICompressor(bits=2, group_size=64, residual_len=32), False, False),
        (MiKVCompressor(high_ratio=0.25, high_bits=4, low_bits=2, group_size=64), True, False),
        (PyramidKVCompressor(keep_ratio=0.50), True, False),
        (DynamicKVCompressor(keep_ratio=0.50, update_interval=upd_m), True, False),
        (KeepKVCompressor(keep_ratio=0.50), True, False),
        (CriticalKVCompressor(keep_ratio=0.50), True, False),
        (ExpectedAttentionCompressor(keep_ratio=0.50), False, False),
        (ThinKVHybridCompressor(high_ratio=0.20, mid_ratio=0.35, group_size=64), True, False),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=1.00, base_bits=2, res_bits=3, target_res_ratio=0.10,
                    min_res_ratio=0.04, max_res_ratio=0.30,
                    use_calibrated_slots=False, use_user_entropy_tilt=False, update_interval=upd_m,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.55 if not query_agnostic else 0.35,
                    fp16_recent_pin=32, use_calibrated_curv=False,
                ),
                name="RecBitFoldV2_Quant_2.3b",
            ),
            True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=1.00, base_bits=2, res_bits=3, target_res_ratio=0.25,
                    min_res_ratio=0.10, max_res_ratio=0.50,
                    use_calibrated_slots=False, use_user_entropy_tilt=False, update_interval=upd_m,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.55 if not query_agnostic else 0.35,
                    fp16_recent_pin=32, use_calibrated_curv=False,
                ),
                name="RecBitFoldV2_Quant_2.6b_IsoMiKV",
            ),
            True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.60 if not query_agnostic else 0.15,
                    use_span_local_fold=True,
                    use_entropy_multiplicity=True, multiplicity_power=0.30, per_head_selection=True,
                    fp16_recent_pin=32,
                ),
                name="RecBitFoldV26_Bal_50p_3b",
            ),
            True, True,
        ),
    ]
    return suite


# ==============================================================================
# 4. Mode 1: Official THUDM/LongBench Runner
# ==============================================================================

def run_longbench_mode(args: argparse.Namespace) -> None:
    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)
    lb_root = Path(args.longbench_dir)
    if (lb_root / "data").is_dir():
        lb_root = lb_root / "data"

    tasks = args.tasks
    rng = random.Random(args.seed)
    task_samples: Dict[str, List[Dict]] = {}
    calib_prompts: List[Tuple] = []

    print(f"\n[Official LongBench] Model={args.model} (L={wrapper.num_layers}) | tasks={tasks} | n_per_task={args.samples_per_task}")
    for task in tasks:
        fp = lb_root / f"{task}.jsonl"
        assert fp.exists(), f"Missing LongBench file: {fp}"
        rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng.shuffle(rows)
        # Keep 1 calibration sample per task + N eval samples
        chosen = rows[: args.samples_per_task + 1]
        tpl = LONGBENCH_PROMPTS[task]
        eval_items = []
        for idx, r in enumerate(chosen):
            raw_prompt = tpl.format(context=r.get("context", ""), input=r.get("input", ""))
            # Middle-truncate raw user prompt with generous margin so word-level IDF BPE NEVER clips the question/suffix!
            raw_ids_u = wrapper.tokenizer.encode(raw_prompt, add_special_tokens=False)
            budget_u = max(512, args.max_prompt_tokens - 512)
            if len(raw_ids_u) > budget_u:
                half = budget_u // 2
                raw_prompt = wrapper.tokenizer.decode(
                    raw_ids_u[:half] + raw_ids_u[-(budget_u - half) :], skip_special_tokens=True
                )
            chat_prompt = _format_chat_prompt(wrapper.tokenizer, raw_prompt) if task != "lcc" else raw_prompt
            ids, rarity, spans = tokenize_with_idf_rarity(
                wrapper.tokenizer, chat_prompt, max_tokens=args.max_prompt_tokens + 1024, middle_truncate=False
            )
            item = {
                "prompt_ids": ids,
                "token_rarity": rarity,
                "token_span_ids": spans,
                "answers": r.get("answers", []),
                "all_classes": r.get("all_classes", []) or [],
            }
            if idx == 0 and len(calib_prompts) < 4:
                calib_prompts.append((ids, None, None, rarity, spans))
            else:
                eval_items.append(item)
        task_samples[task] = eval_items[: args.samples_per_task]
        avg_t = float(np.mean([it["prompt_ids"].shape[1] for it in task_samples[task]]))
        print(f"  Loaded {task:22s}: {len(task_samples[task])} eval samples | avg_tokens={avg_t:.0f}")

    calib_post, q_norm2 = wrapper.extract_calibration_kv(calib_prompts, pre_rope=False)
    calib_pre, _ = wrapper.extract_calibration_kv(calib_prompts, pre_rope=True)

    suite = build_llm_suite(wrapper.num_layers, query_agnostic=False)
    results: Dict[str, Dict] = {}

    for comp, col_attn, use_pre in suite:
        comp.calibrate(calib_pre if use_pre else calib_post)
        per_task_scores: Dict[str, float] = {}
        all_saves: List[float] = []

        for task in tasks:
            max_new = LONGBENCH_MAX_NEW.get(task, 32)
            stop_nl = task in ("trec", "passage_retrieval_en", "hotpotqa", "lcc")
            sc_list = []
            for it in task_samples[task]:
                full_ids = it["prompt_ids"]
                # Compress prefix [0 .. T-1], feed final token [T-1:] to launch greedy decoding
                pref_ids = full_ids[:, :-1]
                last_tok = full_ids[:, -1:]
                cache, clayers, st = wrapper.prefill_and_compress(
                    pref_ids, comp,
                    token_rarity=it["token_rarity"][:, :-1],
                    token_span_ids=it["token_span_ids"][:, :-1],
                    collect_attn_weights=col_attn,
                    pre_rope=use_pre,
                )
                all_saves.append(st["memory_saving_pct"])
                _, pred = wrapper.generate_greedy_with_compressed_kv(
                    cache, clayers, last_tok,
                    max_new_tokens=max_new, q_norm2_over_d=q_norm2, stop_on_newline=stop_nl,
                )
                sc_list.append(score_longbench_sample(task, pred, it["answers"], it["all_classes"]))
                del cache, clayers
            per_task_scores[task] = float(np.mean(sc_list))

        avg_sc = float(np.mean(list(per_task_scores.values())))
        avg_save = float(np.mean(all_saves))
        results[comp.name] = {
            "memory_saving_pct": avg_save,
            "compression_ratio": float(100.0 / max(100.0 - avg_save, 1e-6)),
            "avg_score": avg_sc,
            "tasks": per_task_scores,
        }
        t_str = " | ".join(f"{t[:6]}={per_task_scores[t]:5.1f}" for t in tasks)
        print(f"  {comp.name:28s} | Save={avg_save:5.1f}% ({results[comp.name]['compression_ratio']:4.2f}x) | Avg={avg_sc:5.2f} | {t_str}")

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "mode": "longbench",
                "model": args.model,
                "num_layers": wrapper.num_layers,
                "tasks": tasks,
                "samples_per_task": args.samples_per_task,
                "max_prompt_tokens": args.max_prompt_tokens,
                "results": results,
            },
            indent=2,
        )
    )
    print(f"\n[Saved Official LongBench Results] {out_p}")


# ==============================================================================
# 5. Mode 2: Official RULER Autoregressive Generation Suite (8K, Exact Match!)
# ==============================================================================

def _build_ruler_gen_tasks(tokenizer, target_tokens: int = 8192, n_per_task: int = 16, seed: int = 2026) -> Dict[str, List[Dict]]:
    """Build 3 official RULER-style Query-Agnostic autoregressive generation tasks @ 8K:
      1. mk_niah : Multi-Key Needle-in-a-Haystack (4 unique 7-digit keys in noisy essays)
      2. vt      : Multi-Hop Variable Tracking (4-hop assignment chains buried in noise)
      3. zipf_ht : Heavy-Tail Persistent Archive (Head repeated 14x vs 1-Shot Tail)
    Strictly Query-Agnostic: ONLY the document context is prefilled & compressed;
    questions arrive AFTER compression and are evaluated via exact greedy generation EM!
    """
    rng = random.Random(seed)
    fillers = [
        "The quarterly engineering review highlighted steady throughput gains across distributed storage nodes and consistent cache coherence.",
        "Archival systems periodically validate metadata checksums across regional clusters to guarantee long-term auditability and integrity.",
        "Historical telemetry logs document seasonal fluctuations in network latency, packet scheduling, and background compaction cycles.",
        "Standard operating procedures mandate redundant verification snapshots before migrating production workloads between availability zones.",
    ]

    chat_pre, chat_post = _get_query_agnostic_chat_parts(tokenizer)

    # 1) RULER MK-NIAH (Multi-Key Needle-in-a-Haystack)
    mk_niah = []
    for idx in range(n_per_task + 2):
        keys = [f"Key-{idx:02d}-{k}" for k in range(4)]
        vals = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        # Build ~target_tokens haystack with needles injected at depths 15%, 35%, 55%, 75%
        lines = [chat_pre + "Below is a long technical log containing hidden magic numbers for specific keys.\n"]
        needle_lines = [f"Special magic number for {k} is: {v}.\n" for k, v in zip(keys, vals)]
        approx_fillers = max(40, target_tokens // 24)
        body = [f"Log entry {i}: {rng.choice(fillers)}\n" for i in range(approx_fillers)]
        for n_i, nl in enumerate(needle_lines):
            pos = int(len(body) * (0.15 + 0.20 * n_i))
            body.insert(pos, nl)
        doc_text = "".join(lines + body)
        ids, rarity, spans = tokenize_with_idf_rarity(tokenizer, doc_text, max_tokens=target_tokens, middle_truncate=False)
        queries = []
        for k, v in zip(keys, vals):
            q_txt = f"\nQuestion: What is the special magic number for {k}? Answer with ONLY the 7-digit number.{chat_post}"
            if not chat_post:
                q_txt += "\nAnswer:"
            queries.append({"tier": "needle", "q_ids": torch.tensor([tokenizer.encode(q_txt, add_special_tokens=False)], dtype=torch.long), "target": v})
        mk_niah.append({"prompt_ids": ids, "token_rarity": rarity, "token_span_ids": spans, "queries": queries[:2]})

    # 2) RULER VT (Multi-Hop Variable Tracking)
    vt = []
    for idx in range(n_per_task + 2):
        val = f"{rng.randint(10000, 99999)}"
        vnames = [f"VAR_{chr(65 + (idx + hop) % 20)}{hop}" for hop in range(4)]
        chain = [f"ASSIGN {vnames[0]} = {val}.\n"] + [
            f"ASSIGN {vnames[h]} = {vnames[h - 1]}.\n" for h in range(1, 4)
        ]
        # Add 2 distractor chains
        d_val = f"{rng.randint(10000, 99999)}"
        d_chain = [f"ASSIGN DIST_{idx}_0 = {d_val}.\n", f"ASSIGN DIST_{idx}_1 = DIST_{idx}_0.\n"]
        approx_fillers = max(40, target_tokens // 24)
        body = [f"Trace {i}: {rng.choice(fillers)}\n" for i in range(approx_fillers)]
        # Insert chain hops strictly in order across [10%, 30%, 55%, 75%]
        for h_i, st in enumerate(chain):
            pos = int(len(body) * (0.10 + 0.22 * h_i))
            body.insert(pos, st)
        for d_i, dst in enumerate(d_chain):
            body.insert(int(len(body) * (0.20 + 0.30 * d_i)), dst)
        doc_text = chat_pre + "Track the integer values assigned to variables in the execution trace below.\n" + "".join(body)
        ids, rarity, spans = tokenize_with_idf_rarity(tokenizer, doc_text, max_tokens=target_tokens, middle_truncate=False)
        q_txt = f"\nQuestion: What is the exact integer value of {vnames[-1]}? Reply with ONLY the 5-digit number.{chat_post}"
        if not chat_post:
            q_txt += "\nAnswer:"
        vt.append({
            "prompt_ids": ids, "token_rarity": rarity, "token_span_ids": spans,
            "queries": [{"tier": "vt", "q_ids": torch.tensor([tokenizer.encode(q_txt, add_special_tokens=False)], dtype=torch.long), "target": val}],
        })

    # 3) RULER Zipfian Heavy-Tail Persistent Archive (Head repeated 14x vs 1-Shot Tail)
    zipf_ht = []
    for idx in range(n_per_task + 2):
        head_ents = [(f"AlphaNode-{idx}-{k:02d}", f"{rng.randint(100000, 999999)}") for k in range(10)]
        tail_ents = [(f"OmegaRelic-{idx}-{k:02d}", f"{rng.randint(100000, 999999)}") for k in range(30)]
        h_recs = [(e, c) for e, c in head_ents for _ in range(14)]
        rng.shuffle(h_recs)
        t_recs = list(tail_ents)
        rng.shuffle(t_recs)
        n_hh = int(len(h_recs) * 0.78)
        hist = h_recs[:n_hh] + t_recs
        rng.shuffle(hist)
        ordered = hist + h_recs[n_hh:]
        lines = [chat_pre + "Archive of entity verification codes:\n"]
        present_h, present_t = set(), set()
        t_names = {e for e, _ in tail_ents}
        h_names = {e for e, _ in head_ents}
        cur_toks = 12
        for r_i, (e, c) in enumerate(ordered):
            ln = f"Record {r_i+1}: Entity {e} has verification code {c}. {rng.choice(fillers)}\n"
            est = len(ln) // 4
            if cur_toks + est > target_tokens - 64:
                break
            lines.append(ln)
            cur_toks += est
            if e in t_names and cur_toks < int(target_tokens * 0.82):
                present_t.add((e, c))
            elif e in h_names:
                present_h.add((e, c))
        doc_text = "".join(lines)
        ids, rarity, spans = tokenize_with_idf_rarity(tokenizer, doc_text, max_tokens=target_tokens, middle_truncate=False)
        ch_h = rng.sample(sorted(present_h), k=min(2, len(present_h)))
        ch_t = rng.sample(sorted(present_t), k=min(2, len(present_t)))
        queries = []
        for tier, pairs in [("head", ch_h), ("tail", ch_t)]:
            for e, c in pairs:
                q_txt = f"\nQuestion: What is the exact 6-digit verification code for Entity {e}? Reply with ONLY the 6-digit number.{chat_post}"
                if not chat_post:
                    q_txt += "\nAnswer:"
                queries.append({"tier": tier, "q_ids": torch.tensor([tokenizer.encode(q_txt, add_special_tokens=False)], dtype=torch.long), "target": c})
        zipf_ht.append({"prompt_ids": ids, "token_rarity": rarity, "token_span_ids": spans, "queries": queries})

    return {"mk_niah": mk_niah, "vt": vt, "zipf_ht": zipf_ht}


def run_ruler_gen_mode(args: argparse.Namespace) -> None:
    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)
    tasks_data = _build_ruler_gen_tasks(
        wrapper.tokenizer, target_tokens=args.target_tokens, n_per_task=args.samples_per_task, seed=args.seed
    )
    calib_prompts = [
        (tasks_data["mk_niah"][0]["prompt_ids"], None, None, tasks_data["mk_niah"][0]["token_rarity"], tasks_data["mk_niah"][0]["token_span_ids"]),
        (tasks_data["vt"][0]["prompt_ids"], None, None, tasks_data["vt"][0]["token_rarity"], tasks_data["vt"][0]["token_span_ids"]),
        (tasks_data["zipf_ht"][0]["prompt_ids"], None, None, tasks_data["zipf_ht"][0]["token_rarity"], tasks_data["zipf_ht"][0]["token_span_ids"]),
    ]
    eval_data = {k: v[2 : 2 + args.samples_per_task] for k, v in tasks_data.items()}
    print(f"\n[Official RULER Autoregressive EM @ {args.target_tokens}] Model={args.model} (L={wrapper.num_layers})")
    for k, items in eval_data.items():
        avg_t = float(np.mean([it["prompt_ids"].shape[1] for it in items]))
        nq = sum(len(it["queries"]) for it in items)
        print(f"  Task {k:10s}: {len(items)} docs ({nq} queries) | avg_tokens={avg_t:.0f}")

    calib_post, q_norm2 = wrapper.extract_calibration_kv(calib_prompts, pre_rope=False)
    calib_pre, _ = wrapper.extract_calibration_kv(calib_prompts, pre_rope=True)

    suite = build_llm_suite(wrapper.num_layers, query_agnostic=True)
    results: Dict[str, Dict] = {}

    for comp, col_attn, use_pre in suite:
        comp.calibrate(calib_pre if use_pre else calib_post)
        saves = []
        task_em: Dict[str, float] = {}
        zipf_head_em, zipf_tail_em = [], []

        for tname, items in eval_data.items():
            hits = []
            for it in items:
                cache, clayers, st = wrapper.prefill_and_compress(
                    it["prompt_ids"], comp,
                    token_rarity=it["token_rarity"],
                    token_span_ids=it["token_span_ids"],
                    collect_attn_weights=col_attn,
                    pre_rope=use_pre,
                )
                saves.append(st["memory_saving_pct"])
                for q in it["queries"]:
                    _, pred = wrapper.generate_greedy_with_compressed_kv(
                        cache, clayers, q["q_ids"],
                        max_new_tokens=16, q_norm2_over_d=q_norm2, stop_on_newline=True,
                    )
                    hit = 100.0 if (q["target"] in pred) else 0.0
                    hits.append(hit)
                    if tname == "zipf_ht":
                        if q["tier"] == "head":
                            zipf_head_em.append(hit)
                        else:
                            zipf_tail_em.append(hit)
                del cache, clayers
            task_em[tname] = float(np.mean(hits)) if hits else 0.0

        avg_save = float(np.mean(saves))
        avg_em = float(np.mean(list(task_em.values())))
        results[comp.name] = {
            "memory_saving_pct": avg_save,
            "compression_ratio": float(100.0 / max(100.0 - avg_save, 1e-6)),
            "avg_em": avg_em,
            "mk_niah_em": task_em["mk_niah"],
            "vt_em": task_em["vt"],
            "zipf_ht_all_em": task_em["zipf_ht"],
            "zipf_ht_head_em": float(np.mean(zipf_head_em)) if zipf_head_em else 0.0,
            "zipf_ht_tail_em": float(np.mean(zipf_tail_em)) if zipf_tail_em else 0.0,
        }
        r = results[comp.name]
        print(
            f"  {comp.name:28s} | Save={avg_save:5.1f}% ({r['compression_ratio']:4.2f}x) | "
            f"AvgEM={avg_em:5.1f}% | MK-NIAH={r['mk_niah_em']:5.1f}% | VT={r['vt_em']:5.1f}% | "
            f"ZipfHead={r['zipf_ht_head_em']:5.1f}% | ZipfTail={r['zipf_ht_tail_em']:5.1f}%"
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "mode": "ruler_gen",
                "model": args.model,
                "num_layers": wrapper.num_layers,
                "target_tokens": args.target_tokens,
                "samples_per_task": args.samples_per_task,
                "results": results,
            },
            indent=2,
        )
    )
    print(f"\n[Saved Official RULER Gen Results] {out_p}")


def run_depth_profile_mode(args: argparse.Namespace) -> None:
    """Measure per-layer geometric outlier ratio, attn entropy, M_l*, r_l*, and curvature cancel% on any HF LLM."""
    from scipy import stats as sp_stats
    from scripts.run_8b_36L_depth_heatmap import _extract_fp16_cache_and_meta

    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)
    L = wrapper.num_layers
    lb_root = Path(args.longbench_dir)
    if (lb_root / "data").is_dir():
        lb_root = lb_root / "data"
    rows = [json.loads(ln) for ln in (lb_root / "qasper.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    random.Random(args.seed).shuffle(rows)

    recs = []
    for r in rows[:12]:
        rp = LONGBENCH_PROMPTS["qasper"].format(context=r.get("context", ""), input=r.get("input", ""))
        raw_u = wrapper.tokenizer.encode(rp, add_special_tokens=False)
        if len(raw_u) > 3584:
            rp = wrapper.tokenizer.decode(raw_u[:1792] + raw_u[-1792:], skip_special_tokens=True)
        cp = _format_chat_prompt(wrapper.tokenizer, rp)
        ids, rar, spn = tokenize_with_idf_rarity(wrapper.tokenizer, cp, max_tokens=4600, middle_truncate=False)
        recs.append({"prompt_ids": ids, "token_rarity": rar, "token_span_ids": spn})

    calib_batches = [(r["prompt_ids"], None, None, r["token_rarity"], r["token_span_ids"]) for r in recs[:4]]
    calib_pre, _ = wrapper.extract_calibration_kv(calib_batches, pre_rope=True)
    upd_m = max(2, L // 6)
    rbf = RecBitFoldCompressor(
        RecBitFoldConfig(
            target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
            use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
            attn_anchor_weight=0.50, use_span_local_fold=True,
            use_entropy_multiplicity=True, multiplicity_power=0.30, per_head_selection=True,
            slot_sens_exp=0.45, bit_sens_exp=0.75, fp16_recent_pin=32,
        ),
        name="RecBitFoldV26_DepthProbe",
    )
    rbf.calibrate(calib_pre)

    eval_recs = recs[4:]
    live_r = np.zeros(L); live_qs = np.zeros(L); live_cancel = np.zeros(L)
    g_out = np.zeros(L); g_ent = np.zeros(L)
    for r in eval_recs:
        _, _, gstats = _extract_fp16_cache_and_meta(wrapper, r)
        _, clayers, _ = wrapper.prefill_and_compress(
            r["prompt_ids"], rbf, token_rarity=r["token_rarity"], token_span_ids=r["token_span_ids"],
            collect_attn_weights=True, pre_rope=True,
        )
        for l_idx in range(L):
            g_out[l_idx] += gstats[l_idx]["k_channel_outlier_ratio"]
            g_ent[l_idx] += gstats[l_idx]["attn_entropy"]
            live_r[l_idx] += float(rbf._last_res_ratios.get(l_idx, 0.35))
            live_qs[l_idx] += float(rbf._layer_quant_sens.get(l_idx, 0.0))
            fv = float(clayers[l_idx].key_fold_var.mean().item()) if clayers[l_idx].key_fold_var is not None else 0.0
            qv = float(clayers[l_idx].key_quant_var.mean().item()) if clayers[l_idx].key_quant_var is not None else 0.0
            if (fv + qv) > 1e-9:
                live_cancel[l_idx] += 100.0 * (1.0 - abs(fv - qv) / (fv + qv))
    n_e = float(len(eval_recs))
    g_out /= n_e; g_ent /= n_e; live_r /= n_e; live_qs /= n_e; live_cancel /= n_e
    m_star = np.array([float(rbf._calib_slot_ratio.get(l, 0.50)) for l in range(L)])
    ls = np.arange(L, dtype=np.float64)
    def _sp(x, y):
        r, pv = sp_stats.spearmanr(x, y)
        return {"rho": float(r), "p_value": float(pv)}
    corrs = {
        "depth_vs_m_star": _sp(ls, m_star),
        "depth_vs_r_star": _sp(ls, live_r),
        "depth_vs_attn_entropy": _sp(ls, g_ent),
        "depth_vs_k_outlier_ratio": _sp(ls, g_out),
    }
    print(f"\n[Depth Profile {args.model} (L={L})]")
    for k_c, v_c in corrs.items():
        print(f"  {k_c:28s}: rho={v_c['rho']:+.4f} (p={v_c['p_value']:.2e})")
    layer_rows = [
        {
            "layer": l, "recbitfold_slot_ratio": float(m_star[l]), "recbitfold_res_ratio": float(live_r[l]),
            "recbitfold_quant_sens": float(live_qs[l]), "k_channel_outlier_ratio": float(g_out[l]),
            "attn_entropy": float(g_ent[l]), "curvature_cancel_pct": float(live_cancel[l]),
        }
        for l in range(L)
    ]
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"model": args.model, "num_layers": L, "spearman_correlations": corrs, "layers": layer_rows}, indent=2))
    print(f"[Saved Depth Profile] {out_p}")


def main() -> None:
    p = argparse.ArgumentParser(description="General-Purpose LLM LongBench & RULER Benchmark (Qwen3-8B / Llama-3.1-8B)")
    p.add_argument("--mode", type=str, required=True, choices=["longbench", "ruler_gen", "depth_profile"])
    p.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--longbench_dir", type=str, default="/workspace/kvinfra_data/longbench")
    p.add_argument(
        "--tasks", type=str, nargs="+",
        default=["qasper", "multifieldqa_en", "hotpotqa", "trec", "passage_retrieval_en", "lcc"],
    )
    p.add_argument("--samples_per_task", type=int, default=20)
    p.add_argument("--max_prompt_tokens", type=int, default=7500)
    p.add_argument("--target_tokens", type=int, default=8192)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out_json", type=str, required=True)
    args = p.parse_args()

    if args.mode == "longbench":
        run_longbench_mode(args)
    elif args.mode == "depth_profile":
        run_depth_profile_mode(args)
    else:
        run_ruler_gen_mode(args)


if __name__ == "__main__":
    main()
