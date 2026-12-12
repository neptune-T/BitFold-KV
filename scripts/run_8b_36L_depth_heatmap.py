"""ICML Hero Figure Experiment: OpenOneRec-8B 36-Layer 2D Orthogonal Depth Heatmap.

Directly validates the Anti-PyramidKV 2D Depth Orthogonality Law on a real 36-layer 8B
production model (OpenOneRec-8B, GQA 32/8, D=128) on Amazon Reviews 2023 long histories:

  Part A — 36-Layer Geometric & Automatic Allocation Profiles (l = 0..35):
    Measures per-layer key channel outlier ratio, observation-window attention entropy,
    RecBitFold calibrated folding dispersion d_l, live quantization sensitivity s_l,
    automatically allocated (M_l*, r_l*), and per-layer Theorem 1 curvature cancellation.

  Part B — Causal Single-Layer Perturbation Heatmap (l = 0..35):
    Prefills each user ONCE in FP16, then perturbs ONLY layer l along:
      (1) Bit-Precision Axis: 2-bit KIVI & 2-bit Whitened-Hadamard Base quantization
      (2) Slot-Folding Axis:  40% Pre-RoPE Multi-Interest Folding (FP16 precision)
    Measures exact per-layer causal continuation ΔNLL(l) + Spearman rank correlation vs depth!

  Part C — Iso-Byte 2D Depth-Direction Ablation (36L Full Compression @ ~86% Saving):
    Compares Uniform vs PyramidKV-direction vs Wrong-2D vs RecBitFold 2D-Orthogonal
    at the EXACT same byte budget on Continuation PPL & Candidate Ranking NDCG@100 (All/Head/Tail).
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
from scipy import stats as sp_stats
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression import (
    IdentityCompressor,
    KIVICompressor,
    MultiInterestFoldCompressor,
    MultiInterestFoldConfig,
    PrefillMeta,
    RecBitFoldCompressor,
    RecBitFoldConfig,
)
from kvrec.compression.base import CompressedLayerKV, CompressionStats
from kvrec.eval import relative_drop_pct
from kvrec.models.hf_wrapper import HFGenRecWrapper, _cache_get_kv
from scripts.run_openonerec_a800 import build_amazon2023_text_prompts


def _build_cache_with_one_perturbed_layer(
    base_kv: List[tuple],
    target_layer: int,
    perturbed_comp: CompressedLayerKV,
    orig_len: int,
) -> tuple[DynamicCache, List[CompressedLayerKV]]:
    """Replace ONLY `target_layer` in a 36-layer FP16 cache; zero extra prefill cost!"""
    L = len(base_kv)
    new_cache = DynamicCache()
    comp_layers: List[CompressedLayerKV] = []
    # Pad target layer to orig_len so DynamicCache has uniform sequence length across all 36 layers
    for l_idx in range(L):
        k_orig, v_orig = base_kv[l_idx]
        if l_idx == target_layer:
            k_l = perturbed_comp.k_hat.to(k_orig.dtype)
            v_l = perturbed_comp.v_hat.to(v_orig.dtype)
            cur_m = k_l.shape[2]
            if cur_m < orig_len:
                pad_m = orig_len - cur_m
                k_l = torch.nn.functional.pad(k_l, (0, 0, 0, pad_m), value=0.0)
                v_l = torch.nn.functional.pad(v_l, (0, 0, 0, pad_m), value=0.0)
            new_cache.update(k_l, v_l, l_idx)
            comp_layers.append(perturbed_comp)
        else:
            new_cache.update(k_orig.clone(), v_orig.clone(), l_idx)
            B, H, T, D = k_orig.shape
            dev = k_orig.device
            pos = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)
            comp_layers.append(
                CompressedLayerKV(
                    k_hat=k_orig,
                    v_hat=v_orig,
                    timestamps=pos,
                    positions=pos,
                    multiplicity=torch.ones((B, H, T), device=dev, dtype=torch.float32),
                    net_var_coeff=torch.zeros((B, H, T), device=dev, dtype=torch.float32),
                    orig_len=orig_len,
                    stats=CompressionStats(T, T, D, H, B, 1.0, 1.0, 0.0),
                )
            )
    return new_cache, comp_layers


@torch.no_grad()
def _extract_fp16_cache_and_meta(wrapper: HFGenRecWrapper, rec: Dict) -> tuple:
    """Single FP16 prefill returning all 36 layers' (K, V) + observation-window attn + meta."""
    input_ids = rec["prompt_ids"].to(wrapper.device)
    B, T = input_ids.shape
    device = input_ids.device

    win_hidden: Dict[int, torch.Tensor] = {}
    hooks = []
    win = min(16, T)
    for l_idx, layer_mod in enumerate(wrapper.model.model.layers):
        def _mk(idx):
            def _hk(_m, args, kwargs):
                h_in = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                if isinstance(h_in, torch.Tensor):
                    win_hidden[idx] = h_in[:, -win:, :].detach()
            return _hk
        hooks.append(layer_mod.self_attn.register_forward_pre_hook(_mk(l_idx), with_kwargs=True))
    try:
        out = wrapper.model(input_ids=input_ids, use_cache=True, output_attentions=False)
    finally:
        for hk in hooks:
            hk.remove()

    past = out.past_key_values
    if not isinstance(past, DynamicCache):
        past = DynamicCache.from_legacy_cache(past)

    positions = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    base_kv = []
    metas = []
    geom_stats = []
    for l_idx in range(wrapper.num_layers):
        k_l, v_l = _cache_get_kv(past, l_idx)
        base_kv.append((k_l.detach(), v_l.detach()))

        # Geometric diagnostics on layer l: channel outlier ratio & observation-window attn entropy
        kf = k_l.float()  # [1, H_kv, T, D]
        ch_std = kf.std(dim=2).mean(dim=(0, 1))  # [D]
        outlier_ratio = float((ch_std.max() / ch_std.median().clamp_min(1e-6)).item())
        k_kurt = float(((kf - kf.mean(dim=-1, keepdim=True)).pow(4).mean() / kf.var(dim=-1).clamp_min(1e-6).pow(2).mean()).item())

        last_win_attn = None
        attn_entropy = 0.0
        if l_idx in win_hidden:
            attn_mod = wrapper.model.model.layers[l_idx].self_attn
            h_win = win_hidden[l_idx]
            win_len = h_win.shape[1]
            D_h = k_l.shape[-1]
            H_kv = k_l.shape[1]
            q_w = attn_mod.q_proj(h_win)
            H_q = q_w.shape[-1] // D_h
            q_w = q_w.view(B, win_len, H_q, D_h).transpose(1, 2)
            if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
                q_w = attn_mod.q_norm(q_w)
            pos_w = torch.arange(T - win_len, T, device=device).unsqueeze(0).expand(B, win_len)
            q_w_rot = wrapper._apply_rotary_exact(q_w, pos_w, inverse=False)
            n_rep = H_q // H_kv
            k_rep = k_l[:, :, None, :, :].expand(B, H_kv, n_rep, T, D_h).reshape(B, H_q, T, D_h)
            sc = torch.matmul(q_w_rot.float(), k_rep.float().transpose(-2, -1)) / (D_h ** 0.5)
            aw = torch.softmax(sc, dim=-1)  # [1, H_q, win, T]
            ent = -(aw * torch.log(aw.clamp_min(1e-9))).sum(dim=-1).mean()
            attn_entropy = float(ent.item())
            last_win_attn = aw.view(B, H_kv, n_rep, -1, T).mean(dim=2).mean(dim=-2).detach()

        geom_stats.append({
            "k_channel_outlier_ratio": outlier_ratio,
            "k_kurtosis": k_kurt,
            "attn_entropy": attn_entropy,
        })
        metas.append(
            PrefillMeta(
                item_ids=input_ids,
                timestamps=positions.clone(),
                actions=torch.zeros_like(positions),
                positions=positions,
                attn_type="softmax",
                num_layers=wrapper.num_layers,
                last_window_attn=last_win_attn,
                valid_mask=torch.ones((B, T), device=device, dtype=torch.bool),
                token_rarity=rec["token_rarity"].to(device),
                token_span_ids=rec["token_span_ids"].to(device),
            )
        )
    return base_kv, metas, geom_stats


def _eval_36l_schedule(
    wrapper: HFGenRecWrapper,
    comp: RecBitFoldCompressor,
    calib_kv: Dict,
    q_norm2: Dict[int, float],
    eval_recs: List[Dict],
    cand_chunk_size: int = 8,
    pre_rope: bool = True,
) -> Dict:
    """Evaluate a full 36-layer depth-allocation schedule on PPL & 100-candidate NDCG@100."""
    comp.calibrate(calib_kv)
    nlls, ndcgs, head_n, tail_n, saves = [], [], [], [], []
    for rec in eval_recs:
        cache, comp_layers, stats = wrapper.prefill_and_compress(
            rec["prompt_ids"],
            comp,
            token_rarity=rec["token_rarity"],
            token_span_ids=rec["token_span_ids"],
            collect_attn_weights=True,
            pre_rope=pre_rope,
        )
        saves.append(stats["memory_saving_pct"])
        nll, _ = wrapper.score_continuation_nll(cache, comp_layers, rec["target_ids"], q_norm2_over_d=q_norm2)
        nlls.append(nll)
        scores = wrapper.score_candidate_items_ndcg(
            cache, comp_layers, rec["cand_ids"], chunk_size=cand_chunk_size, q_norm2_over_d=q_norm2
        )
        rank = int((scores > scores[0]).sum().item()) + 1
        nd = (1.0 / math.log2(rank + 1.0)) if rank <= 100 else 0.0
        ndcgs.append(nd)
        if rec["target_tier"] == 0:
            head_n.append(nd)
        elif rec["target_tier"] == 2:
            tail_n.append(nd)
        del cache, comp_layers
    return {
        "memory_saving_pct": float(np.mean(saves)),
        "compression_ratio": float(100.0 / max(100.0 - float(np.mean(saves)), 1e-6)),
        "PPL": float(math.exp(min(float(np.mean(nlls)), 20.0))),
        "NLL": float(np.mean(nlls)),
        "NDCG@100": float(np.mean(ndcgs)),
        "Head_NDCG@100": float(np.mean(head_n)) if head_n else 0.0,
        "Tail_NDCG@100": float(np.mean(tail_n)) if tail_n else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="OpenOneRec-8B 36-Layer 2D Orthogonal Depth Heatmap")
    p.add_argument("--model", type=str, default="OpenOneRec/OneRec-8B")
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--max_stream_records", type=int, default=3850000)
    p.add_argument("--target_tokens", type=int, default=4096)
    p.add_argument("--num_calib_users", type=int, default=4)
    p.add_argument("--num_heatmap_users", type=int, default=16)
    p.add_argument("--num_ablation_users", type=int, default=30)
    p.add_argument("--cand_chunk_size", type=int, default=8)
    p.add_argument("--out_json", type=str, default="results/icml/depth_heatmap_8b_36L.json")
    args = p.parse_args()

    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)
    L = wrapper.num_layers
    amz_args = argparse.Namespace(
        data_path=args.data_path,
        categories=["raw_review_Books", "raw_review_Electronics"],
        target_prompt_tokens=args.target_tokens,
        num_eval_users=max(args.num_heatmap_users, args.num_ablation_users),
        num_calib_users=args.num_calib_users,
        num_neg_candidates=99,
        max_stream_records=args.max_stream_records,
        seed=42,
    )
    records, _ = build_amazon2023_text_prompts(amz_args, wrapper.tokenizer)
    calib_recs = records[: args.num_calib_users]
    eval_recs = records[args.num_calib_users :]
    heatmap_recs = eval_recs[: args.num_heatmap_users]
    ablation_recs = eval_recs[: args.num_ablation_users]
    avg_len = float(np.mean([r["prompt_ids"].shape[1] for r in heatmap_recs]))
    print(f"[36L 8B Depth Heatmap] {args.model} (L={L}) | avg_tokens={avg_len:.0f} | N_heat={len(heatmap_recs)} | N_abl={len(ablation_recs)}")

    # Calibrate Pre-RoPE KV & q_norm2
    calib_batches = [(r["prompt_ids"], None, None, r["token_rarity"], r["token_span_ids"]) for r in calib_recs]
    calib_kv_pre, q_norm2 = wrapper.extract_calibration_kv(calib_batches, pre_rope=True)
    calib_kv_post, _ = wrapper.extract_calibration_kv(calib_batches, pre_rope=False)

    # ---------------- PART A: RecBitFold 36L Automatic 2D Profile ----------------
    print("\n================ PART A: 36-LAYER AUTOMATIC 2D ALLOCATION PROFILE ================")
    upd_m = max(2, L // 6)
    rbf_2d = RecBitFoldCompressor(
        RecBitFoldConfig(
            target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
            use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
            attn_anchor_weight=0.50, use_span_local_fold=True,
            use_entropy_multiplicity=True, multiplicity_power=0.30, per_head_selection=True,
            slot_sens_exp=0.45, bit_sens_exp=0.75,
        ),
        name="RecBitFoldV26_2D_Orthogonal",
    )
    rbf_2d.calibrate(calib_kv_pre)
    # Run 4 users to average live per-layer r_l*, quant_sens, fold_var, quant_var
    live_r = np.zeros(L, dtype=np.float64)
    live_qs = np.zeros(L, dtype=np.float64)
    live_fvar = np.zeros(L, dtype=np.float64)
    live_qvar = np.zeros(L, dtype=np.float64)
    live_cancel = np.zeros(L, dtype=np.float64)
    n_prof = min(4, len(heatmap_recs))
    for r in heatmap_recs[:n_prof]:
        _, clayers, _ = wrapper.prefill_and_compress(
            r["prompt_ids"], rbf_2d,
            token_rarity=r["token_rarity"], token_span_ids=r["token_span_ids"],
            collect_attn_weights=True, pre_rope=True,
        )
        for l_idx in range(L):
            live_r[l_idx] += float(rbf_2d._last_res_ratios.get(l_idx, 0.35))
            live_qs[l_idx] += float(rbf_2d._layer_quant_sens.get(l_idx, 0.0))
            fv = float(clayers[l_idx].key_fold_var.mean().item()) if clayers[l_idx].key_fold_var is not None else 0.0
            qv = float(clayers[l_idx].key_quant_var.mean().item()) if clayers[l_idx].key_quant_var is not None else 0.0
            live_fvar[l_idx] += fv
            live_qvar[l_idx] += qv
            if (fv + qv) > 1e-9:
                live_cancel[l_idx] += 100.0 * (1.0 - abs(fv - qv) / (fv + qv))
    live_r /= n_prof
    live_qs /= n_prof
    live_fvar /= n_prof
    live_qvar /= n_prof
    live_cancel /= n_prof

    # ---------------- PART B: CAUSAL SINGLE-LAYER PERTURBATION MATRIX (ALL 36 LAYERS!) ----------------
    print("\n================ PART B: CAUSAL SINGLE-LAYER PERTURBATION (L=0..35) ================")
    probe_kivi2b = KIVICompressor(bits=2, group_size=64, residual_len=16)
    probe_kivi2b.calibrate(calib_kv_post)

    probe_whiten2b = RecBitFoldCompressor(
        RecBitFoldConfig(
            target_keep_ratio=1.00, base_bits=2, res_bits=3, target_res_ratio=0.0,
            use_progressive_bits=False, use_calibrated_slots=False, use_user_entropy_tilt=False,
            use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
            fp16_pin_sink_recent=False,
        ),
        name="Probe_WhitenHadamard_2b",
    )
    probe_whiten2b.calibrate(calib_kv_post)

    probe_fold40 = MultiInterestFoldCompressor(
        MultiInterestFoldConfig(keep_ratio=0.40, use_layer_adaptive=False, recent_ratio=0.15, anchor_ratio=0.25),
        name="Probe_PreRoPE_Fold40p",
    )
    probe_fold40.calibrate(calib_kv_pre)

    dnll_kivi2b = np.zeros(L, dtype=np.float64)
    dnll_whiten2b = np.zeros(L, dtype=np.float64)
    dnll_fold40 = np.zeros(L, dtype=np.float64)
    geom_outlier = np.zeros(L, dtype=np.float64)
    geom_kurt = np.zeros(L, dtype=np.float64)
    geom_ent = np.zeros(L, dtype=np.float64)
    fp16_nlls = []

    for u_idx, rec in enumerate(heatmap_recs):
        base_kv, metas, gstats = _extract_fp16_cache_and_meta(wrapper, rec)
        T_u = int(rec["prompt_ids"].shape[1])
        # Build exact FP16 baseline NLL
        fp_cache = DynamicCache()
        fp_layers = []
        for l_idx in range(L):
            k_l, v_l = base_kv[l_idx]
            fp_cache.update(k_l.clone(), v_l.clone(), l_idx)
            B, H, T, D = k_l.shape
            pos = torch.arange(T, device=k_l.device).unsqueeze(0).expand(B, T)
            fp_layers.append(
                CompressedLayerKV(
                    k_hat=k_l, v_hat=v_l, timestamps=pos, positions=pos,
                    multiplicity=torch.ones((B, H, T), device=k_l.device, dtype=torch.float32),
                    net_var_coeff=torch.zeros((B, H, T), device=k_l.device, dtype=torch.float32),
                    orig_len=T_u,
                    stats=CompressionStats(T, T, D, H, B, 1.0, 1.0, 0.0),
                )
            )
            geom_outlier[l_idx] += gstats[l_idx]["k_channel_outlier_ratio"]
            geom_kurt[l_idx] += gstats[l_idx]["k_kurtosis"]
            geom_ent[l_idx] += gstats[l_idx]["attn_entropy"]

        nll_fp, _ = wrapper.score_continuation_nll(fp_cache, fp_layers, rec["target_ids"], q_norm2_over_d=q_norm2)
        fp16_nlls.append(nll_fp)
        del fp_cache, fp_layers

        probe_whiten2b.begin_prefill(L, metas[0])
        for l_idx in range(L):
            k_l, v_l = base_kv[l_idx]
            meta_l = metas[l_idx]

            # 1) Single-layer KIVI 2-bit perturbation
            c_kivi = probe_kivi2b.compress_layer(l_idx, k_l, v_l, meta_l)
            ca, cl = _build_cache_with_one_perturbed_layer(base_kv, l_idx, c_kivi, T_u)
            nll_q, _ = wrapper.score_continuation_nll(ca, cl, rec["target_ids"], q_norm2_over_d=q_norm2)
            dnll_kivi2b[l_idx] += (nll_q - nll_fp)
            del ca, cl

            # 2) Single-layer Whitened-Hadamard 2-bit perturbation
            c_wh = probe_whiten2b.compress_layer(l_idx, k_l, v_l, meta_l)
            ca, cl = _build_cache_with_one_perturbed_layer(base_kv, l_idx, c_wh, T_u)
            nll_w, _ = wrapper.score_continuation_nll(ca, cl, rec["target_ids"], q_norm2_over_d=q_norm2)
            dnll_whiten2b[l_idx] += (nll_w - nll_fp)
            del ca, cl

            # 3) Single-layer Pre-RoPE 40% Slot-Folding perturbation (FP16 precision!)
            k_pre = wrapper._apply_rotary_exact(k_l, meta_l.positions, inverse=True)
            c_fld = probe_fold40.compress_layer(l_idx, k_pre, v_l, meta_l)
            c_fld.k_hat = wrapper._apply_rotary_exact(c_fld.k_hat.to(k_l.dtype), c_fld.positions, inverse=False)
            ca, cl = _build_cache_with_one_perturbed_layer(base_kv, l_idx, c_fld, T_u)
            nll_f, _ = wrapper.score_continuation_nll(ca, cl, rec["target_ids"], q_norm2_over_d=q_norm2)
            dnll_fold40[l_idx] += (nll_f - nll_fp)
            del ca, cl

        del base_kv, metas
        if (u_idx + 1) % 4 == 0 or (u_idx + 1) == len(heatmap_recs):
            print(f"  Completed causal 36L perturbation for {u_idx + 1}/{len(heatmap_recs)} users...")

    n_u = float(len(heatmap_recs))
    dnll_kivi2b /= n_u
    dnll_whiten2b /= n_u
    dnll_fold40 /= n_u
    geom_outlier /= n_u
    geom_kurt /= n_u
    geom_ent /= n_u

    layer_indices = np.arange(L, dtype=np.float64)
    m_star = np.array([float(rbf_2d._calib_slot_ratio.get(l, 0.50)) for l in range(L)], dtype=np.float64)

    def _sp(x, y):
        r, p = sp_stats.spearmanr(x, y)
        return {"rho": float(r), "p_value": float(p)}

    corrs = {
        "depth_vs_dnll_kivi2b": _sp(layer_indices, dnll_kivi2b),
        "depth_vs_dnll_whiten2b": _sp(layer_indices, dnll_whiten2b),
        "depth_vs_dnll_fold40": _sp(layer_indices, dnll_fold40),
        "depth_vs_r_star": _sp(layer_indices, live_r),
        "depth_vs_m_star": _sp(layer_indices, m_star),
        "depth_vs_attn_entropy": _sp(layer_indices, geom_ent),
        "depth_vs_k_outlier_ratio": _sp(layer_indices, geom_outlier),
        "r_star_vs_m_star": _sp(live_r, m_star),
        "dnll_whiten2b_vs_dnll_fold40": _sp(dnll_whiten2b, dnll_fold40),
    }

    layer_rows = []
    print("\n  L  | dNLL_KIVI2b | dNLL_Wh2b | dNLL_Fold40 |  M_l*  |  r_l*  | OutRatio | AttnEnt | Cancel%")
    for l_idx in range(L):
        row = {
            "layer": l_idx,
            "dnll_kivi2b": float(dnll_kivi2b[l_idx]),
            "dnll_whiten2b": float(dnll_whiten2b[l_idx]),
            "dnll_fold40": float(dnll_fold40[l_idx]),
            "recbitfold_slot_ratio": float(m_star[l_idx]),
            "recbitfold_res_ratio": float(live_r[l_idx]),
            "recbitfold_quant_sens": float(live_qs[l_idx]),
            "recbitfold_curv_lambda": float(rbf_2d._curv_lambda.get(l_idx, 1.0)),
            "k_channel_outlier_ratio": float(geom_outlier[l_idx]),
            "k_kurtosis": float(geom_kurt[l_idx]),
            "attn_entropy": float(geom_ent[l_idx]),
            "fold_var_k": float(live_fvar[l_idx]),
            "quant_var_k": float(live_qvar[l_idx]),
            "curvature_cancel_pct": float(live_cancel[l_idx]),
        }
        layer_rows.append(row)
        print(
            f"  L{l_idx:2d} | {row['dnll_kivi2b']:+11.5f} | {row['dnll_whiten2b']:+9.5f} | "
            f"{row['dnll_fold40']:+11.5f} | {row['recbitfold_slot_ratio']:.4f} | {row['recbitfold_res_ratio']:.4f} | "
            f"{row['k_channel_outlier_ratio']:8.2f} | {row['attn_entropy']:7.3f} | {row['curvature_cancel_pct']:6.1f}%"
        )

    print("\n  [Spearman Rank Correlations across 36 Layers]")
    for k_c, v_c in corrs.items():
        print(f"    {k_c:30s}: rho={v_c['rho']:+.4f} (p={v_c['p_value']:.2e})")

    # ---------------- PART C: ISO-BYTE 2D DEPTH-DIRECTION ABLATION ON 36L 8B ----------------
    print("\n================ PART C: ISO-BYTE 2D DEPTH-DIRECTION ABLATION (36L 8B) ================")
    common_kw = dict(
        target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.35, update_interval=upd_m,
        use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
        attn_anchor_weight=0.50, use_span_local_fold=True,
        use_entropy_multiplicity=True, multiplicity_power=0.30, per_head_selection=True,
    )

    ablation_suite = [
        ("FP16_Full", IdentityCompressor(), False),
        (
            "Uniform_Flat_2D",
            RecBitFoldCompressor(
                RecBitFoldConfig(**common_kw, slot_sens_exp=0.0, bit_sens_exp=0.0, use_calibrated_slots=False, use_progressive_bits=False),
                name="Uniform_Flat_2D",
            ),
            True,
        ),
        (
            "PyramidKV_Dir_SlotsDown_FlatBits",
            RecBitFoldCompressor(
                RecBitFoldConfig(**common_kw, slot_sens_exp=-0.45, bit_sens_exp=0.0, use_calibrated_slots=True, use_progressive_bits=False),
                name="PyramidKV_Dir_SlotsDown_FlatBits",
            ),
            True,
        ),
        (
            "Inverted_Wrong_2D",
            RecBitFoldCompressor(
                RecBitFoldConfig(**common_kw, slot_sens_exp=-0.45, bit_sens_exp=-0.75, use_calibrated_slots=True, use_progressive_bits=True),
                name="Inverted_Wrong_2D",
            ),
            True,
        ),
        (
            "RecBitFold_2D_Orthogonal_Ours",
            RecBitFoldCompressor(
                RecBitFoldConfig(**common_kw, slot_sens_exp=0.45, bit_sens_exp=0.75, use_calibrated_slots=True, use_progressive_bits=True),
                name="RecBitFold_2D_Orthogonal_Ours",
            ),
            True,
        ),
    ]

    abl_results = {}
    fp_ref = None
    for name, comp, use_pre in ablation_suite:
        m = _eval_36l_schedule(
            wrapper, comp, calib_kv_pre if use_pre else calib_kv_post, q_norm2, ablation_recs,
            cand_chunk_size=args.cand_chunk_size, pre_rope=use_pre,
        )
        if name == "FP16_Full":
            fp_ref = m
        m["dAll_pct"] = relative_drop_pct(m["NDCG@100"], fp_ref["NDCG@100"]) if fp_ref else 0.0
        m["dTail_pct"] = relative_drop_pct(m["Tail_NDCG@100"], fp_ref["Tail_NDCG@100"]) if fp_ref else 0.0
        abl_results[name] = m
        print(
            f"  {name:34s} | Save={m['memory_saving_pct']:5.1f}% ({m['compression_ratio']:4.2f}x) | "
            f"PPL={m['PPL']:6.3f} | NDCG={m['NDCG@100']:.4f} ({m['dAll_pct']:+6.2f}%) | "
            f"Tail={m['Tail_NDCG@100']:.4f} ({m['dTail_pct']:+6.2f}%)"
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "model": args.model,
                "num_layers": L,
                "avg_prompt_tokens": avg_len,
                "num_heatmap_users": len(heatmap_recs),
                "num_ablation_users": len(ablation_recs),
                "fp16_mean_nll": float(np.mean(fp16_nlls)),
                "spearman_correlations": corrs,
                "layers_36": layer_rows,
                "iso_byte_depth_ablation": abl_results,
            },
            indent=2,
        )
    )
    print(f"\n[Saved 36L 8B Depth Heatmap] {out_p}")


if __name__ == "__main__":
    main()
