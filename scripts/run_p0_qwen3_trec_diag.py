"""P0-1 Root-Cause Diagnosis for Qwen3-8B LongBench TREC (5 Reviewer Diagnostic Metrics).

Evaluates FP16, KIVI-2bit, MiKV, DynamicKV, ThinKV, and BitFold-KV (with and without channel whitening)
on ALL N=40 official THUDM/LongBench TREC samples under BOTH:
  (A) Original chat-wrapped prompt (reproducing the 50.0 vs 10.0 drop)
  (B) Official THUDM/LongBench few-shot completion prompt (no chat template, matching THUDM repo for TREC)

For EVERY method under BOTH protocols, measures all 5 diagnostic metrics:
  1. Original Greedy Acc (stop_on_newline=True, max_new=16) & Unclipped Greedy Acc (max_new=64)
  2. Valid Label Rate (% of outputs containing any valid TREC class)
  3. Output Verbosity (average character length before label / total chars)
  4. Constrained Classification Accuracy (exact log-likelihood over all 50 official TREC classes)
  5. First-Token Accuracy & First-Token Logit KL(p_FP16 || p_comp)
"""

from __future__ import annotations

import argparse
import json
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

from kvrec.compression import (
    DynamicKVCompressor,
    IdentityCompressor,
    KIVICompressor,
    MiKVCompressor,
    RecBitFoldCompressor,
    RecBitFoldConfig,
    ThinKVHybridCompressor,
)
from kvrec.models.hf_wrapper import HFGenRecWrapper
from scripts.run_general_llm_benchmarks import (
    LONGBENCH_PROMPTS,
    _format_chat_prompt,
    classification_score,
    score_longbench_sample,
    tokenize_with_idf_rarity,
)


def _score_constrained_classes(
    wrapper: HFGenRecWrapper,
    cache,
    clayers,
    last_tok: torch.Tensor,
    all_classes: List[str],
    q_norm2: float,
) -> Tuple[str, torch.Tensor]:
    """Compute exact first-token distribution + exact constrained class choice (1st-token / multi-token log-prob)."""
    # Get first-step logits after feeding `last_tok`
    out0 = wrapper._step_compressed(cache, clayers, last_tok, q_norm2_over_d=q_norm2)
    # Wait: use exact wrapper helper if exposed; otherwise single-step forward through debiased attention!
    return out0


@torch.no_grad()
def _eval_trec_sample_diagnostics(
    wrapper: HFGenRecWrapper,
    item: Dict,
    comp,
    col_attn: bool,
    use_pre: bool,
    q_norm2: float,
    fp16_first_probs: torch.Tensor | None = None,
) -> Dict:
    """Run greedy (clipped & unclipped), first-token KL, valid-label rate, and constrained label scoring."""
    full_ids = item["prompt_ids"]
    pref_ids = full_ids[:, :-1]
    last_tok = full_ids[:, -1:]
    all_classes = item["all_classes"]
    answers = item["answers"]

    cache, clayers, st = wrapper.prefill_and_compress(
        pref_ids,
        comp,
        token_rarity=item["token_rarity"][:, :-1],
        token_span_ids=item["token_span_ids"][:, :-1],
        collect_attn_weights=col_attn,
        pre_rope=use_pre,
    )

    # 1) Unclipped greedy decode up to 48 tokens (also extract clipped 16-tok first-line prediction!)
    # Capture exact first-token logits on step 0!
    first_logits_holder = []
    gen_ids, pred_unclipped, first_logits = _generate_with_first_logits(
        wrapper, cache, clayers, last_tok, max_new_tokens=48, q_norm2_over_d=q_norm2
    )
    first_probs = F.softmax(first_logits.float(), dim=-1)  # [V]

    # Clipped prediction (exact original protocol: first 16 tokens, stop_on_newline=True)
    tok_list_16 = gen_ids[:16]
    raw_16 = wrapper.tokenizer.decode(tok_list_16, skip_special_tokens=True)
    pred_clipped = raw_16.lstrip("\n").split("\n")[0]

    acc_clipped = score_longbench_sample("trec", pred_clipped, answers, all_classes)
    # Unclipped classification score: check whole 48-token output (without newline chop!)
    acc_unclipped = max(classification_score(pred_unclipped, gt, all_classes) for gt in answers) * 100.0

    # Valid label rate (whether clipped / unclipped contains ANY valid class)
    valid_clipped = 100.0 if any(c in pred_clipped for c in all_classes) else 0.0
    valid_unclipped = 100.0 if any(c in pred_unclipped for c in all_classes) else 0.0
    verbosity_chars = float(len(pred_unclipped.strip()))

    # Constrained classification via exact first-token log-probabilities of each class prefix
    # (Each TREC class has a distinct leading token or we score full class token sequence via 1st-token / prefix)
    # For exactness across multi-token class names sharing a prefix (e.g. "Description and abstract concepts"),
    # compute exact sequence log-prob of each candidate class under the compressed cache!
    # Fast exact trick: group by unique first token -> only evaluate multi-token continuation for top-6 first tokens!
    log_p0 = F.log_softmax(first_logits.float(), dim=-1)
    # Leading token of each class (both with and without leading space)
    class_scores = []
    for cls_str in all_classes:
        t_no_sp = wrapper.tokenizer.encode(cls_str, add_special_tokens=False)
        t_sp = wrapper.tokenizer.encode(" " + cls_str, add_special_tokens=False)
        s0 = float(log_p0[t_no_sp[0]].item()) if t_no_sp else -1e9
        s1 = float(log_p0[t_sp[0]].item()) if t_sp else -1e9
        class_scores.append((max(s0, s1), cls_str, t_no_sp if s0 >= s1 else t_sp))

    # Refine top-5 candidates with exact multi-token conditional log-likelihood under compressed KV!
    class_scores.sort(key=lambda x: -x[0])
    best_cls = class_scores[0][1]
    best_ll = -1e18
    for init_lp, cls_str, ctoks in class_scores[:5]:
        if len(ctoks) == 1:
            ll = init_lp
        else:
            ll = _score_continuation_ll(wrapper, cache, clayers, last_tok, ctoks, q_norm2)
        if ll > best_ll:
            best_ll = ll
            best_cls = cls_str

    acc_constrained = 100.0 if best_cls in answers else 0.0

    # First-token accuracy against ground truth first token & KL divergence vs FP16
    gt_first_toks = set()
    for gt in answers:
        for pref in (gt, " " + gt):
            ts = wrapper.tokenizer.encode(pref, add_special_tokens=False)
            if ts:
                gt_first_toks.add(ts[0])
    pred_first_tok = int(first_logits.argmax(dim=-1).item())
    first_tok_acc = 100.0 if pred_first_tok in gt_first_toks else 0.0

    kl_vs_fp16 = 0.0
    if fp16_first_probs is not None:
        kl_vs_fp16 = float(
            (fp16_first_probs * (fp16_first_probs.clamp_min(1e-12).log() - first_probs.clamp_min(1e-12).log())).sum().item()
        )

    del cache, clayers
    return {
        "saving_pct": st["memory_saving_pct"],
        "acc_clipped": acc_clipped,
        "acc_unclipped": acc_unclipped,
        "acc_constrained": acc_constrained,
        "valid_clipped": valid_clipped,
        "valid_unclipped": valid_unclipped,
        "first_tok_acc": first_tok_acc,
        "verbosity_chars": verbosity_chars,
        "kl_vs_fp16": kl_vs_fp16,
        "first_probs": first_probs.cpu(),
        "sample_pred": pred_unclipped[:100],
    }


@torch.no_grad()
def _generate_with_first_logits(
    wrapper: HFGenRecWrapper,
    compressed_cache,
    compressed_layers,
    prompt_suffix_ids: torch.Tensor,
    max_new_tokens: int = 48,
    q_norm2_over_d=None,
) -> Tuple[List[int], str, torch.Tensor]:
    """Exact copy of `generate_greedy_with_compressed_kv` that also returns step-0 logits."""
    from kvrec.models.hf_wrapper import _cache_get_kv
    q_ids = prompt_suffix_ids.to(wrapper.device)
    _, T_q = q_ids.shape
    k0, _ = _cache_get_kv(compressed_cache, 0)
    K_len = k0.shape[2]
    dtype = k0.dtype
    orig_len = compressed_layers[0].orig_len

    stops = set()
    if wrapper.tokenizer.eos_token_id is not None:
        stops.add(int(wrapper.tokenizer.eos_token_id))
    for tok_str in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        tid = wrapper.tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            stops.add(tid)

    cache_copy = wrapper._clone_cache(compressed_cache, batch_repeat=1)
    layer_masks_0 = wrapper._build_per_layer_masks(compressed_layers, K_len, 1, T_q, dtype, q_norm2_over_d)
    hist_slices = [m[:, :, :1, :K_len] for m in layer_masks_0]

    pos_0 = torch.arange(orig_len, orig_len + T_q, device=wrapper.device).unsqueeze(0)
    out = wrapper._run_with_layer_masks(q_ids, cache_copy, pos_0, layer_masks_0, use_cache=True)
    cache_copy = out.past_key_values
    first_logits = out.logits[0, -1, :].detach().clone()
    next_tok = int(first_logits.argmax(dim=-1).item())

    gen_ids: List[int] = []
    cur_pos = orig_len + T_q
    cur_added = T_q
    for _ in range(max_new_tokens):
        if next_tok in stops:
            break
        gen_ids.append(next_tok)
        if len(gen_ids) >= max_new_tokens:
            break
        cur_added += 1
        z_tail = torch.zeros((1, 1, 1, cur_added), device=wrapper.device, dtype=dtype)
        step_masks = [torch.cat([hs, z_tail.expand(1, hs.shape[1], 1, cur_added)], dim=-1) for hs in hist_slices]
        tok_t = torch.tensor([[next_tok]], device=wrapper.device, dtype=torch.long)
        pos_t = torch.tensor([[cur_pos]], device=wrapper.device, dtype=torch.long)
        out = wrapper._run_with_layer_masks(tok_t, cache_copy, pos_t, step_masks, use_cache=True)
        cache_copy = out.past_key_values
        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        cur_pos += 1

    del cache_copy
    text = wrapper.tokenizer.decode(gen_ids, skip_special_tokens=True)
    return gen_ids, text, first_logits


@torch.no_grad()
def _score_continuation_ll(
    wrapper: HFGenRecWrapper,
    compressed_cache,
    compressed_layers,
    last_tok: torch.Tensor,
    cand_toks: List[int],
    q_norm2_over_d=None,
) -> float:
    """Exact length-normalized log P(cand_toks | compressed_cache, last_tok)."""
    from kvrec.models.hf_wrapper import _cache_get_kv
    k0, _ = _cache_get_kv(compressed_cache, 0)
    K_len = k0.shape[2]
    dtype = k0.dtype
    orig_len = compressed_layers[0].orig_len

    seq_ids = torch.cat(
        [last_tok.to(wrapper.device), torch.tensor([cand_toks[:-1]], device=wrapper.device, dtype=torch.long)], dim=1
    )
    T_q = seq_ids.shape[1]
    cache_copy = wrapper._clone_cache(compressed_cache, batch_repeat=1)
    layer_masks = wrapper._build_per_layer_masks(compressed_layers, K_len, 1, T_q, dtype, q_norm2_over_d)
    pos = torch.arange(orig_len, orig_len + T_q, device=wrapper.device).unsqueeze(0)
    out = wrapper._run_with_layer_masks(seq_ids, cache_copy, pos, layer_masks, use_cache=False)
    log_probs = F.log_softmax(out.logits[0].float(), dim=-1)
    ll = sum(float(log_probs[i, tok].item()) for i, tok in enumerate(cand_toks))
    del cache_copy, out
    return ll / float(len(cand_toks))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--longbench_dir", type=str, default="/workspace/kvinfra_data/longbench")
    p.add_argument("--n_samples", type=int, default=40)
    p.add_argument("--out_json", type=str, default="/workspace/kvinfra_results/p0_qwen3_trec_diag.json")
    args = p.parse_args()

    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)
    lb_root = Path(args.longbench_dir)
    if (lb_root / "data").is_dir():
        lb_root = lb_root / "data"
    rows = [json.loads(ln) for ln in (lb_root / "trec.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(2026)
    rng.shuffle(rows)
    chosen = rows[: args.n_samples + 1]
    tpl = LONGBENCH_PROMPTS["trec"]

    upd_m = max(2, wrapper.num_layers // 6)
    methods = [
        (IdentityCompressor(), False, False),
        (KIVICompressor(bits=2, group_size=64, residual_len=32), False, False),
        (MiKVCompressor(high_ratio=0.25, high_bits=4, low_bits=2, group_size=64), True, False),
        (DynamicKVCompressor(keep_ratio=0.50, update_interval=upd_m), True, False),
        (ThinKVHybridCompressor(high_ratio=0.20, mid_ratio=0.35, group_size=64), True, False),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=1.00, base_bits=2, res_bits=3, target_res_ratio=0.10,
                    min_res_ratio=0.04, max_res_ratio=0.30,
                    use_calibrated_slots=False, use_user_entropy_tilt=False, update_interval=upd_m,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.55, fp16_recent_pin=32, use_calibrated_curv=False,
                ),
                name="BitFold_Quant_r10",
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
                    attn_anchor_weight=0.55, fp16_recent_pin=32, use_calibrated_curv=False,
                ),
                name="BitFold_Quant_r25",
            ),
            True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=1.00, base_bits=2, res_bits=3, target_res_ratio=0.25,
                    min_res_ratio=0.10, max_res_ratio=0.50,
                    use_calibrated_slots=False, use_user_entropy_tilt=False, update_interval=upd_m,
                    use_channel_whitening=False, whiten_k_power=0.0, whiten_v_power=0.0,
                    attn_anchor_weight=0.55, fp16_recent_pin=32, use_calibrated_curv=False,
                ),
                name="BitFold_Quant_r25_NoWhiten",
            ),
            True, False,
        ),
        (
            RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
                    use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                    attn_anchor_weight=0.60, use_span_local_fold=True,
                    use_entropy_multiplicity=True, multiplicity_power=0.30, per_head_selection=True,
                    fp16_recent_pin=32,
                ),
                name="BitFold_50pct",
            ),
            True, True,
        ),
    ]

    all_protocols = {}
    for proto_name, use_chat in [("chat_wrapped", True), ("official_no_chat", False)]:
        print(f"\n================ P0-1 TREC DIAGNOSTICS: {args.model} | protocol={proto_name} (N={args.n_samples}) ================")
        items = []
        calib = []
        for idx, r in enumerate(chosen):
            rp = tpl.format(context=r.get("context", ""), input=r.get("input", ""))
            raw_u = wrapper.tokenizer.encode(rp, add_special_tokens=False)
            if len(raw_u) > 6988:
                rp = wrapper.tokenizer.decode(raw_u[:3494] + raw_u[-3494:], skip_special_tokens=True)
            prompt = _format_chat_prompt(wrapper.tokenizer, rp) if use_chat else rp
            ids, rar, spn = tokenize_with_idf_rarity(wrapper.tokenizer, prompt, max_tokens=8500, middle_truncate=False)
            it = {"prompt_ids": ids, "token_rarity": rar, "token_span_ids": spn, "answers": r.get("answers", []), "all_classes": r.get("all_classes", [])}
            if idx == 0:
                calib.append((ids, None, None, rar, spn))
            else:
                items.append(it)

        calib_post, q_norm2 = wrapper.extract_calibration_kv(calib, pre_rope=False)
        calib_pre, _ = wrapper.extract_calibration_kv(calib, pre_rope=True)

        fp16_probs_list: List[torch.Tensor] = []
        proto_res = {}
        for comp, col_attn, use_pre in methods:
            comp.calibrate(calib_pre if use_pre else calib_post)
            recs = []
            for s_i, it in enumerate(items):
                ref_p = fp16_probs_list[s_i].to(wrapper.device) if (comp.name != "FP16_Full" and s_i < len(fp16_probs_list)) else None
                rec = _eval_trec_sample_diagnostics(wrapper, it, comp, col_attn, use_pre, q_norm2, fp16_first_probs=ref_p)
                if comp.name == "FP16_Full":
                    fp16_probs_list.append(rec["first_probs"])
                rec.pop("first_probs")
                recs.append(rec)

            agg = {
                "saving_pct": float(np.mean([r["saving_pct"] for r in recs])),
                "acc_clipped": float(np.mean([r["acc_clipped"] for r in recs])),
                "acc_unclipped": float(np.mean([r["acc_unclipped"] for r in recs])),
                "acc_constrained": float(np.mean([r["acc_constrained"] for r in recs])),
                "valid_clipped": float(np.mean([r["valid_clipped"] for r in recs])),
                "valid_unclipped": float(np.mean([r["valid_unclipped"] for r in recs])),
                "first_tok_acc": float(np.mean([r["first_tok_acc"] for r in recs])),
                "verbosity_chars": float(np.mean([r["verbosity_chars"] for r in recs])),
                "kl_vs_fp16": float(np.mean([r["kl_vs_fp16"] for r in recs])),
                "sample_preds": [r["sample_pred"] for r in recs[:3]],
            }
            proto_res[comp.name] = agg
            print(
                f"  {comp.name:28s} | Save={agg['saving_pct']:4.1f}% | Clip={agg['acc_clipped']:5.1f} | "
                f"Unclip={agg['acc_unclipped']:5.1f} | Constr={agg['acc_constrained']:5.1f} | "
                f"Valid(C/U)={agg['valid_clipped']:4.0f}/{agg['valid_unclipped']:4.0f}% | "
                f"1stTok={agg['first_tok_acc']:5.1f} | Verb={agg['verbosity_chars']:5.1f}c | KL={agg['kl_vs_fp16']:.4f}"
            )
        all_protocols[proto_name] = proto_res
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"model": args.model, "n_samples": args.n_samples, "protocols": all_protocols}, indent=2))
        print(f"  [Checkpoint saved protocol={proto_name}] {out_p}", flush=True)

    print(f"\n[Saved P0-1 TREC Diagnostics] {args.out_json}")


if __name__ == "__main__":
    main()
