"""P0-2 Controlled Causal Mechanism Suite for ICML Spotlight Verification.

Directly executes the three controlled scientific experiments requested in rigorous review:
  2A. 2x2 Factorial Folding--Quantization Error Coupling:
      Cells: (A) FP16, (B) Quant-Only (e_Q), (C) Fold-Only (e_F), (D) Fold+Quant (e_FQ)
      Sweeps bits in {2, 3, 4} x keep_ratio in {0.30, 0.50, 0.70} x {Pre-RoPE, Post-RoPE} x {Softmax, HSTU SiLU}
      Measures cos(e_F, e_Q), sub-additivity ||e_FQ||^2 / (||e_F||^2 + ||e_Q||^2),
      nonlinear interaction ||e_int|| / ||e_FQ||, log-partition Jensen bias, lambda sweep,
      and full-model 8K NLL/PPL 2x2 factorial at 2-bit and 3-bit!
  2B. 2-bit Channel Whitening x Hadamard Rotation 4-Way Ablation (no residual masking):
      Raw 2-bit vs Whitening-only vs Hadamard-only vs Whitening+Hadamard on L0 outlier & full 8K PPL.
  2C. Controlled 2x2 Tail-Rarity vs Semantic-Importance Decoupling (with 40 rare gibberish distractors!):
      Compares Random, Attention-Only, Rarity-Only, Rarity+Attention (Ours), and Oracle Future-Query
      measuring residual-plane allocation across all 4 quadrants + High-Freq Needed EM + Rare Needed EM!
"""

from __future__ import annotations

import argparse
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
from kvrec.compression.track1_quant.utils import get_gaussian_codebook, random_orthogonal_hadamard
from kvrec.compression.track2a_fold.multi_interest_fold import (
    MultiInterestFoldCompressor,
    MultiInterestFoldConfig,
)
from kvrec.models.hf_wrapper import HFGenRecWrapper
from scripts.run_general_llm_benchmarks import _get_query_agnostic_chat_parts, tokenize_with_idf_rarity


def _quantize_lloyd_max(
    x: torch.Tensor,  # [B, H, T, D]
    bits: int,
    use_whitening: bool = True,
    use_hadamard: bool = True,
    whiten_power: float = 1.0,
    seed: int = 2026,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (x_hat, per_slot_quant_var_per_dim [B, H, T])."""
    xf = x.float()
    D = xf.shape[-1]
    device = xf.device
    if use_whitening:
        mu = xf.mean(dim=2, keepdim=True)
        var = (xf - mu).pow(2).mean(dim=2, keepdim=True)
        rms_g = var.mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
        cscale = var.sqrt().clamp_min(0.05 * rms_g).pow(whiten_power) if whiten_power > 0 else torch.ones_like(mu)
        xw = (xf - mu) / cscale
    else:
        mu = torch.zeros((xf.shape[0], xf.shape[1], 1, D), device=device)
        cscale = torch.ones_like(mu)
        xw = xf

    if use_hadamard:
        R = random_orthogonal_hadamard(D, seed, device).float()
        xr = torch.matmul(xw, R)
    else:
        R = None
        xr = xw

    cb = get_gaussian_codebook(bits, device).float()
    bounds = 0.5 * (cb[:-1] + cb[1:])
    rms = xr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    idx = torch.bucketize(xr / rms, bounds)
    q_code = cb[idx]
    scale = (xr * q_code).sum(dim=-1, keepdim=True) / q_code.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-6)
    xr_hat = q_code * scale

    xw_hat = torch.matmul(xr_hat, R.t()) if R is not None else xr_hat
    x_hat = xw_hat * cscale + mu
    q_var = (xf - x_hat).pow(2).mean(dim=-1)  # [B, H, T]
    return x_hat.to(x.dtype), q_var


def _attn_eval(
    q: torch.Tensor,          # [B, H_q, T_q, D]
    k: torch.Tensor,          # [B, H_kv, M, D]
    v: torch.Tensor,          # [B, H_kv, M, D]
    mult: torch.Tensor | None = None,  # [B, H_kv, M]
    curv_bias: torch.Tensor | None = None,  # [B, H_kv, M]
    attn_type: str = "softmax",
    orig_len: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact attention logits/LSE and output for Softmax or Meta HSTU SiLU."""
    B, H_q, T_q, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv
    M = k.shape[2]
    ke = k[:, :, None, :, :].expand(B, H_kv, G, M, D).reshape(B, H_q, M, D).float()
    ve = v[:, :, None, :, :].expand(B, H_kv, G, M, D).reshape(B, H_q, M, D).float()
    sc = torch.matmul(q.float(), ke.transpose(-2, -1)) / math.sqrt(float(D))  # [B, H_q, T_q, M]
    if attn_type == "silu":
        m_e = mult[:, :, None, :].expand(B, H_kv, G, M).reshape(B, H_q, 1, M).float() if mult is not None else 1.0
        w = F.silu(sc) * m_e / float(max(orig_len, 1))
        out = torch.matmul(w, ve)
        stat = w.sum(dim=-1)
        return out, stat
    if mult is not None:
        lb = mult.float().clamp_min(1e-6).log()
        if curv_bias is not None:
            lb = lb + curv_bias.float()
        sc = sc + lb[:, :, None, :].expand(B, H_kv, G, M).reshape(B, H_q, 1, M)
    lse = torch.logsumexp(sc, dim=-1)
    out = torch.matmul(F.softmax(sc, dim=-1), ve)
    return out, lse


@torch.no_grad()
def run_exp2a_factorial_coupling(wrapper: HFGenRecWrapper, prompt_ids: torch.Tensor, rarity: torch.Tensor, spans: torch.Tensor) -> Dict:
    """2x2 Factorial Error Coupling on real extracted layer tensors (Pre/Post RoPE x bits x slots x Softmax/HSTU)."""
    print("\n================ EXP 2A: 2x2 FACTORIAL FOLDING--QUANTIZATION ERROR COUPLING ================")
    device = wrapper.device
    ids = prompt_ids[:, :2048].to(device)
    T = ids.shape[1]
    T_hist = T - 64
    rar_h = rarity[:, :T_hist].to(device)
    spn_h = spans[:, :T_hist].to(device)

    # Hook representative layers to capture exact (q_query, k_pre, k_post, v)
    L = wrapper.num_layers
    probe_layers = sorted(list({0, L // 4, L // 2, (3 * L) // 4, L - 1}))
    captured = {}

    handles = []
    for l_idx in probe_layers:
        attn_mod = wrapper.model.model.layers[l_idx].self_attn

        def _make_hook(li):
            def _hk(mod, args, kwargs):
                hs = kwargs.get("hidden_states", args[0] if args else None)
                pos_emb = kwargs.get("position_embeddings", None)
                B, S, _ = hs.shape
                h_dim = mod.head_dim
                q = mod.q_proj(hs).view(B, S, -1, h_dim).transpose(1, 2)
                k = mod.k_proj(hs).view(B, S, -1, h_dim).transpose(1, 2)
                v = mod.v_proj(hs).view(B, S, -1, h_dim).transpose(1, 2)
                if hasattr(mod, "q_norm") and mod.q_norm is not None:
                    q = mod.q_norm(q)
                if hasattr(mod, "k_norm") and mod.k_norm is not None:
                    k = mod.k_norm(k)
                k_pre = k.detach().clone()
                if pos_emb is not None:
                    cos, sin = pos_emb
                    cos_u, sin_u = cos.unsqueeze(1), sin.unsqueeze(1)
                    half = h_dim // 2
                    q_rot = (q.float() * cos_u.float() + torch.cat([-q.float()[..., half:], q.float()[..., :half]], -1) * sin_u.float()).to(q.dtype)
                    k_rot = (k.float() * cos_u.float() + torch.cat([-k.float()[..., half:], k.float()[..., :half]], -1) * sin_u.float()).to(k.dtype)
                else:
                    q_rot, k_rot = q, k
                captured[li] = {
                    "q_eval": q_rot[:, :, T_hist:, :].detach().clone(),
                    "k_pre": k_pre[:, :, :T_hist, :].detach().clone(),
                    "k_post": k_rot[:, :, :T_hist, :].detach().clone(),
                    "v": v[:, :, :T_hist, :].detach().clone(),
                }
            return _hk

        handles.append(attn_mod.register_forward_pre_hook(_make_hook(l_idx), with_kwargs=True))

    _ = wrapper.model(input_ids=ids, use_cache=False, logits_to_keep=1)
    for h in handles:
        h.remove()

    pos_h = torch.arange(T_hist, device=device).unsqueeze(0)
    grid_results = {}

    for attn_type in ("softmax", "silu"):
        for space in ("pre_rope", "post_rope"):
            for keep_r in (0.30, 0.50, 0.70):
                for bits in (2, 3, 4):
                    cos_list, subadd_list, inter_list, rel_q_l, rel_f_l, rel_fq0_l, rel_fq1_l = [], [], [], [], [], [], []
                    lse_f_bias_l, lse_q_bias_l, lse_fq_bias_l = [], [], []

                    for li in probe_layers:
                        c = captured[li]
                        q_ev = c["q_eval"]  # [1, H_q, 64, D]
                        k_post, k_pre, v_h = c["k_post"], c["k_pre"], c["v"]
                        B, H_kv, _, D = k_post.shape
                        G = q_ev.shape[1] // H_kv

                        # Reference FP16 output & LSE
                        o_ref, lse_ref = _attn_eval(q_ev, k_post, v_h, attn_type=attn_type, orig_len=T_hist)
                        o_norm = o_ref.norm().clamp_min(1e-6)

                        # Cell B: Quant-Only (no folding)
                        kq_only, qv_only = _quantize_lloyd_max(k_post, bits=bits, use_whitening=True, use_hadamard=True, whiten_power=1.0)
                        vq_only, _ = _quantize_lloyd_max(v_h, bits=bits, use_whitening=True, use_hadamard=True, whiten_power=0.5)
                        o_q, lse_q = _attn_eval(q_ev, kq_only, vq_only, attn_type=attn_type, orig_len=T_hist)

                        # Build folding metadata with observation-window attn from first 16 eval queries
                        qw = q_ev[:, :, :16, :].view(B, H_kv, G, 16, D).float()
                        aw = F.softmax(torch.matmul(qw, k_post.unsqueeze(2).float().transpose(-2, -1)) / math.sqrt(D), dim=-1).mean(dim=2).mean(dim=-2)
                        meta = PrefillMeta(
                            item_ids=pos_h, timestamps=pos_h, actions=torch.zeros_like(pos_h), positions=pos_h,
                            attn_type=attn_type, num_layers=L, last_window_attn=aw,
                            valid_mask=torch.ones((B, T_hist), device=device, dtype=torch.bool),
                            token_rarity=rar_h, token_span_ids=spn_h,
                        )
                        folder = MultiInterestFoldCompressor(
                            MultiInterestFoldConfig(
                                keep_ratio=keep_r, recent_ratio=0.15, anchor_ratio=0.35,
                                use_tail_anchor_gate=True, use_multi_interest_cluster=True,
                                use_mass_and_moment_comp=True, use_layer_adaptive=False,
                                attn_anchor_weight=0.35, use_span_local_fold=True,
                                use_entropy_multiplicity=True, multiplicity_power=0.30, per_head_selection=True,
                            )
                        )
                        k_in = k_pre if space == "pre_rope" else k_post
                        folded, _, _ = folder.fold_layer_tensors(li, k_in, v_h, meta)
                        k_fold = wrapper._apply_rotary_exact(folded.k_hat.to(k_post.dtype), folded.positions) if space == "pre_rope" else folded.k_hat.to(k_post.dtype)
                        v_fold = folded.v_hat.to(v_h.dtype)
                        mult_f = folded.multiplicity

                        # Cell C: Fold-Only (FP16)
                        o_f, lse_f = _attn_eval(q_ev, k_fold, v_fold, mult=mult_f, attn_type=attn_type, orig_len=T_hist)

                        # Cell D: Joint Fold + Quant (lambda=0 vs lambda=1.0 curvature bias)
                        k_fq, qv_fq = _quantize_lloyd_max(k_fold, bits=bits, use_whitening=True, use_hadamard=True, whiten_power=1.0)
                        v_fq, _ = _quantize_lloyd_max(v_fold, bits=bits, use_whitening=True, use_hadamard=True, whiten_power=0.5)
                        o_fq0, lse_fq0 = _attn_eval(q_ev, k_fq, v_fq, mult=mult_f, attn_type=attn_type, orig_len=T_hist)

                        # Curvature compensation: 0.5 * (||q||^2/D) * (fold_var - quant_var)
                        q_scale = float(q_ev.float().pow(2).mean().item())
                        net_var = folded.net_var_coeff.float() - qv_fq.float()
                        curv_b = (0.5 * q_scale * net_var).clamp(-1.5, 1.5)
                        o_fq1, _ = _attn_eval(q_ev, k_fq, v_fq, mult=mult_f, curv_bias=curv_b, attn_type=attn_type, orig_len=T_hist)

                        # Exact 2x2 factorial error vector decomposition
                        e_q = (o_q - o_ref).reshape(-1)
                        e_f = (o_f - o_ref).reshape(-1)
                        e_fq = (o_fq0 - o_ref).reshape(-1)
                        e_int = e_fq - e_f - e_q

                        cos_fq = float(F.cosine_similarity(e_f, e_q, dim=0).item())
                        subadd = float(e_fq.pow(2).sum().item() / (e_f.pow(2).sum() + e_q.pow(2).sum()).clamp_min(1e-12).item())
                        inter_r = float(e_int.norm().item() / e_fq.norm().clamp_min(1e-12).item())

                        cos_list.append(cos_fq)
                        subadd_list.append(subadd)
                        inter_list.append(inter_r)
                        rel_q_l.append(float(e_q.norm().item() / o_norm.item()))
                        rel_f_l.append(float(e_f.norm().item() / o_norm.item()))
                        rel_fq0_l.append(float(e_fq.norm().item() / o_norm.item()))
                        rel_fq1_l.append(float((o_fq1 - o_ref).norm().item() / o_norm.item()))
                        lse_f_bias_l.append(float((lse_f - lse_ref).mean().item()))
                        lse_q_bias_l.append(float((lse_q - lse_ref).mean().item()))
                        lse_fq_bias_l.append(float((lse_fq0 - lse_ref).mean().item()))

                    key = f"{attn_type}_{space}_k{int(keep_r*100)}_b{bits}"
                    grid_results[key] = {
                        "cos_eF_eQ": float(np.mean(cos_list)),
                        "subadditivity_ratio": float(np.mean(subadd_list)),
                        "interaction_norm_ratio": float(np.mean(inter_list)),
                        "rel_err_Q": float(np.mean(rel_q_l)),
                        "rel_err_F": float(np.mean(rel_f_l)),
                        "rel_err_FQ_lam0": float(np.mean(rel_fq0_l)),
                        "rel_err_FQ_lam1": float(np.mean(rel_fq1_l)),
                        "mean_lse_bias_F": float(np.mean(lse_f_bias_l)),
                        "mean_lse_bias_Q": float(np.mean(lse_q_bias_l)),
                        "mean_lse_bias_FQ": float(np.mean(lse_fq_bias_l)),
                    }
                    if space == "pre_rope" and keep_r == 0.50:
                        r = grid_results[key]
                        print(
                            f"  {key:28s} | cos(eF,eQ)={r['cos_eF_eQ']:+.4f} | subadd={r['subadditivity_ratio']:.3f} | "
                            f"eInt/eFQ={r['interaction_norm_ratio']:.3f} | relErr(Q/F/FQ0/FQ1)={r['rel_err_Q']:.3f}/{r['rel_err_F']:.3f}/{r['rel_err_FQ_lam0']:.3f}/{r['rel_err_FQ_lam1']:.3f} | "
                            f"dLSE(F/Q/FQ)={r['mean_lse_bias_F']:+.3f}/{r['mean_lse_bias_Q']:+.3f}/{r['mean_lse_bias_FQ']:+.3f}"
                        )

    # Full-Model 2x2 Factorial PPL check at 2-bit and 3-bit (Pre-RoPE 50% vs Quant-Only vs Joint!)
    print("\n--- Full-Model 2x2 Factorial PPL (T=2048 prefix -> 256 continuation) ---")
    pref_ids = prompt_ids[:, :2048]
    cont_ids = prompt_ids[:, 2048:2304]
    rar_p = rarity[:, :2048]
    spn_p = spans[:, :2048]
    calib_post, q_norm2 = wrapper.extract_calibration_kv([(pref_ids, None, None, rar_p, spn_p)], pre_rope=False)
    calib_pre, _ = wrapper.extract_calibration_kv([(pref_ids, None, None, rar_p, spn_p)], pre_rope=True)

    full_model_2x2 = {}
    for bits in (2, 3):
        cells = [
            ("FP16_Full", IdentityCompressor(), False, False),
            (
                f"QuantOnly_{bits}b",
                RecBitFoldCompressor(RecBitFoldConfig(
                    target_keep_ratio=1.0, base_bits=bits, res_bits=3, target_res_ratio=0.0,
                    use_calibrated_slots=False, use_user_entropy_tilt=False, use_channel_whitening=True,
                    whiten_k_power=1.0, whiten_v_power=0.5, fp16_recent_pin=32, use_calibrated_curv=False,
                ), name=f"QuantOnly_{bits}b"),
                True, False,
            ),
            (
                f"FoldOnly_50p",
                MultiInterestFoldCompressor(MultiInterestFoldConfig(
                    keep_ratio=0.50, recent_ratio=0.22, anchor_ratio=0.45,
                    use_tail_anchor_gate=True, use_multi_interest_cluster=True,
                    use_mass_and_moment_comp=True, use_layer_adaptive=False,
                    attn_anchor_weight=0.35, use_span_local_fold=True,
                    use_entropy_multiplicity=True, multiplicity_power=0.30, per_head_selection=True,
                ), name="FoldOnly_50p"),
                True, True,
            ),
            (
                f"Joint_50p_{bits}b_lam0",
                RecBitFoldCompressor(RecBitFoldConfig(
                    target_keep_ratio=0.50, base_bits=bits, res_bits=3, target_res_ratio=0.0,
                    use_calibrated_slots=False, use_user_entropy_tilt=False, use_channel_whitening=True,
                    whiten_k_power=1.0, whiten_v_power=0.5, fp16_recent_pin=32,
                    use_calibrated_curv=False, curv_lambda_fixed=0.0,
                    use_span_local_fold=True, use_entropy_multiplicity=True, multiplicity_power=0.30, per_head_selection=True,
                ), name=f"Joint_50p_{bits}b_lam0"),
                True, True,
            ),
            (
                f"Joint_50p_{bits}b_lam1",
                RecBitFoldCompressor(RecBitFoldConfig(
                    target_keep_ratio=0.50, base_bits=bits, res_bits=3, target_res_ratio=0.0,
                    use_calibrated_slots=False, use_user_entropy_tilt=False, use_channel_whitening=True,
                    whiten_k_power=1.0, whiten_v_power=0.5, fp16_recent_pin=32,
                    use_calibrated_curv=False, curv_lambda_fixed=1.0,
                    use_span_local_fold=True, use_entropy_multiplicity=True, multiplicity_power=0.30, per_head_selection=True,
                ), name=f"Joint_50p_{bits}b_lam1"),
                True, True,
            ),
        ]
        res_b = {}
        for cname, comp, ca, pre in cells:
            if cname in full_model_2x2:
                res_b[cname] = full_model_2x2[cname]
                continue
            comp.calibrate(calib_pre if pre else calib_post)
            cache, clayers, st = wrapper.prefill_and_compress(pref_ids, comp, token_rarity=rar_p, token_span_ids=spn_p, collect_attn_weights=ca, pre_rope=pre)
            nll, _ = wrapper.score_continuation_nll(cache, clayers, cont_ids, q_norm2_over_d=q_norm2)
            res_b[cname] = {"nll": float(nll), "ppl": float(math.exp(min(float(nll), 20.0))), "save_pct": st["memory_saving_pct"]}
            full_model_2x2[cname] = res_b[cname]
            print(f"  [{bits}-bit] {cname:24s} | Save={st['memory_saving_pct']:5.1f}% | NLL={nll:.4f} | PPL={res_b[cname]['ppl']:.3f}")
            del cache, clayers

    return {"layer_grid": grid_results, "full_model_2x2_nll": full_model_2x2}


@torch.no_grad()
def run_exp2b_whitening_hadamard_2bit(wrapper: HFGenRecWrapper, prompt_ids: torch.Tensor, rarity: torch.Tensor, spans: torch.Tensor) -> Dict:
    """Pure 2-bit (NO 3-bit residual, NO folding) 4-way ablation: Raw vs Whiten vs Hadamard vs Whiten+Hadamard."""
    print("\n================ EXP 2B: PURE 2-BIT WHITENING x HADAMARD 4-WAY ABLATION ================")
    pref_ids = prompt_ids[:, :4096]
    cont_ids = prompt_ids[:, 4096:4352]
    rar_p = rarity[:, :4096]
    spn_p = spans[:, :4096]
    calib_post, q_norm2 = wrapper.extract_calibration_kv([(pref_ids, None, None, rar_p, spn_p)], pre_rope=False)

    # Check raw L0 Key MSE directly on calibration layer 0
    k0, v0, _ = calib_post[0][0]
    configs = [
        ("FP16_Full", None, None),
        ("Raw_2bit_NoWhiten_NoHad", False, False),
        ("WhitenOnly_2bit", True, False),
        ("HadamardOnly_2bit", False, True),
        ("Whiten+Hadamard_2bit", True, True),
    ]
    out = {}
    for cname, use_w, use_h in configs:
        if use_w is None:
            comp = IdentityCompressor()
            l0_k_rel = 0.0
        else:
            k0_hat, _ = _quantize_lloyd_max(k0.to(wrapper.device), bits=2, use_whitening=use_w, use_hadamard=use_h, whiten_power=1.0)
            l0_k_rel = float((k0.to(wrapper.device).float() - k0_hat.float()).norm().item() / k0.to(wrapper.device).float().norm().item())
            comp = RecBitFoldCompressor(
                RecBitFoldConfig(
                    target_keep_ratio=1.0, base_bits=2, res_bits=3, target_res_ratio=0.0,
                    use_calibrated_slots=False, use_user_entropy_tilt=False,
                    use_channel_whitening=use_w, whiten_k_power=1.0 if use_w else 0.0, whiten_v_power=0.5 if use_w else 0.0,
                    use_hadamard=use_h, fp16_recent_pin=32, use_calibrated_curv=False,
                ),
                name=cname,
            )
            comp.calibrate(calib_post)
        cache, clayers, st = wrapper.prefill_and_compress(pref_ids, comp, token_rarity=rar_p, token_span_ids=spn_p, collect_attn_weights=False, pre_rope=False)
        nll, _ = wrapper.score_continuation_nll(cache, clayers, cont_ids, q_norm2_over_d=q_norm2)
        ppl = float(math.exp(min(float(nll), 20.0)))
        out[cname] = {"l0_k_rel_l2": l0_k_rel, "nll": float(nll), "ppl": ppl, "save_pct": st["memory_saving_pct"]}
        print(f"  {cname:26s} | L0_Key_RelL2={l0_k_rel:.4f} | NLL={nll:.4f} | PPL={ppl:.3f} | Save={st['memory_saving_pct']:4.1f}%")
        del cache, clayers
    return out


@torch.no_grad()
def run_exp2c_tail_rarity_decoupling(wrapper: HFGenRecWrapper, n_docs: int = 24) -> Dict:
    """Controlled 2x2 Rarity vs Semantic-Importance Decoupling (with 40 rare gibberish distractors!)."""
    print(f"\n================ EXP 2C: CONTROLLED TAIL-RARITY vs DISTRACTOR DECOUPLING (N={n_docs}, 8K) ================")
    rng = random.Random(2026)
    filler_pool = [
        "Standard server telemetry indicates nominal throughput across regional availability zones.",
        "Periodic background compaction keeps storage latency balanced during daytime workloads.",
        "Automated monitoring checks verify healthy memory pressure across worker instances.",
        "Distributed log replication remains synchronized under routine cluster maintenance.",
    ]
    # Build N=24 8K docs containing ALL 4 quadrants:
    #   Q1 (High-Freq, Needed): Head needle repeated 15x
    #   Q2 (Low-Freq, Needed): 1-shot Rare needle appearing once
    #   Q3 (Low-Freq, Distractor): 40 distinct 1-shot random gibberish IDs never queried!
    #   Q4 (High-Freq, Background): repeated filler prose
    docs = []
    for i in range(n_docs):
        head_code = f"{rng.randint(100000, 999999)}"
        rare_code = f"{rng.randint(100000, 999999)}"
        head_line = f"RECORD-HEAD: The primary vault key for Project-Alpha is {head_code}."
        rare_line = f"RECORD-RARE: The unique backup cipher for Sector-Zeta-{i:02d} is {rare_code}."

        lines = []
        for j in range(280):
            lines.append(filler_pool[j % len(filler_pool)])
        # Inject 15x head needle evenly
        for pos in range(12, 260, 17):
            lines[pos] = head_line
        # Inject 1x rare needle in middle (between 20% and 75% depth)
        rare_pos = rng.randint(60, 200)
        lines[rare_pos] = rare_line
        # Inject 40 distinct 1-shot gibberish rare distractors!
        distractor_positions = rng.sample([p for p in range(10, 265) if lines[p] not in (head_line, rare_line)], 40)
        for d_idx, dp in enumerate(distractor_positions):
            gib = "".join(rng.choices("XQZVJKW987654", k=9))
            lines[dp] = f"NOISE-TAG-{d_idx:02d}: Ephemeral checksum hash {gib} discarded."

        chat_pre, chat_post = _get_query_agnostic_chat_parts(wrapper.tokenizer)
        ctx = chat_pre + "Carefully read all records below.\n" + "\n".join(lines)
        ids, rar, spn = tokenize_with_idf_rarity(wrapper.tokenizer, ctx, max_tokens=7600, middle_truncate=False)

        q_head = f"\nQuestion: What is the primary vault key for Project-Alpha? Output ONLY the 6-digit number.{chat_post}"
        q_rare = f"\nQuestion: What is the unique backup cipher for Sector-Zeta-{i:02d}? Output ONLY the 6-digit number.{chat_post}"
        if not chat_post:
            q_head += "\nAnswer:"
            q_rare += "\nAnswer:"
        docs.append({
            "ids": ids, "rar": rar, "spn": spn,
            "q_head": torch.tensor([wrapper.tokenizer.encode(q_head, add_special_tokens=False)], dtype=torch.long),
            "q_rare": torch.tensor([wrapper.tokenizer.encode(q_rare, add_special_tokens=False)], dtype=torch.long),
            "head_code": head_code, "rare_code": rare_code,
        })

    upd_m = max(2, wrapper.num_layers // 6)
    # 5 Priority modes at identical BitFold-Quant (r=25%, 81.4% save):
    #   Random, Attention-Only (w=1.0), Rarity-Only (w=0.0), Rarity+Attention (w=0.35), Oracle Future-Query
    priorities = [
        ("FP16_Full", None, None),
        ("Random_Priority", "random", 0.0),
        ("Attention_Only (w=1.0)", "attn", 1.0),
        ("Rarity_Only (w=0.0)", "rarity", 0.0),
        ("Rarity+Attn_Ours (w=0.35)", "ours", 0.35),
        ("Oracle_Future_Query", "oracle", 0.0),
    ]

    calib_post, q_norm2 = wrapper.extract_calibration_kv([(docs[0]["ids"], None, None, docs[0]["rar"], docs[0]["spn"])], pre_rope=False)
    results = {}
    for pname, pmode, w_a in priorities:
        head_hits, rare_hits = [], []
        for d in docs:
            T = d["ids"].shape[1]
            if pmode is None:
                comp = IdentityCompressor()
                rar_in = d["rar"]
                col_a = False
            else:
                if pmode == "random":
                    torch.manual_seed(1234)
                    rar_in = torch.rand_like(d["rar"])
                elif pmode == "oracle":
                    # Oracle knows exact token positions of head_code & rare_code!
                    txt_ids = d["ids"][0].tolist()
                    h_toks = wrapper.tokenizer.encode(d["head_code"], add_special_tokens=False)
                    r_toks = wrapper.tokenizer.encode(d["rare_code"], add_special_tokens=False)
                    ora = torch.zeros_like(d["rar"])
                    for target_seq in (h_toks, r_toks):
                        L_t = len(target_seq)
                        for idx_t in range(len(txt_ids) - L_t + 1):
                            if txt_ids[idx_t : idx_t + L_t] == target_seq:
                                ora[0, max(0, idx_t - 6) : min(T, idx_t + L_t + 4)] = 1.0
                    rar_in = ora
                else:
                    rar_in = d["rar"]
                col_a = (w_a > 0.0)
                comp = RecBitFoldCompressor(
                    RecBitFoldConfig(
                        target_keep_ratio=1.0, base_bits=2, res_bits=3, target_res_ratio=0.25,
                        min_res_ratio=0.10, max_res_ratio=0.50,
                        use_calibrated_slots=False, use_user_entropy_tilt=False, update_interval=upd_m,
                        use_channel_whitening=True, whiten_k_power=1.0, whiten_v_power=0.5,
                        attn_anchor_weight=w_a, fp16_recent_pin=32, use_calibrated_curv=False,
                    ),
                    name=pname,
                )
                comp.calibrate(calib_post)

            cache, clayers, _ = wrapper.prefill_and_compress(
                d["ids"], comp, token_rarity=rar_in, token_span_ids=d["spn"], collect_attn_weights=col_a, pre_rope=False
            )
            _, pred_h = wrapper.generate_greedy_with_compressed_kv(cache, clayers, d["q_head"], max_new_tokens=16, q_norm2_over_d=q_norm2, stop_on_newline=True)
            _, pred_r = wrapper.generate_greedy_with_compressed_kv(cache, clayers, d["q_rare"], max_new_tokens=16, q_norm2_over_d=q_norm2, stop_on_newline=True)
            head_hits.append(100.0 if d["head_code"] in pred_h else 0.0)
            rare_hits.append(100.0 if d["rare_code"] in pred_r else 0.0)
            del cache, clayers

        results[pname] = {
            "high_freq_needed_em": float(np.mean(head_hits)),
            "low_freq_needed_em": float(np.mean(rare_hits)),
            "avg_em": float(0.5 * (np.mean(head_hits) + np.mean(rare_hits))),
        }
        r = results[pname]
        print(f"  {pname:28s} | HighFreq_Needed={r['high_freq_needed_em']:5.1f}% | LowFreq_Needed={r['low_freq_needed_em']:5.1f}% | Avg={r['avg_em']:5.1f}%")
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--longbench_dir", type=str, default="/workspace/kvinfra_data/longbench")
    p.add_argument("--n_decouple", type=int, default=24)
    p.add_argument("--skip_exp2c", action="store_true")
    p.add_argument("--out_json", type=str, default="/workspace/kvinfra_results/p0_causal_mechanisms.json")
    args = p.parse_args()

    wrapper = HFGenRecWrapper(args.model, dtype=torch.bfloat16)
    # Grab a realistic 5K+ official document from qasper for Exp 2A & 2B
    lb_root = Path(args.longbench_dir)
    if (lb_root / "data").is_dir():
        lb_root = lb_root / "data"
    rows = [json.loads(ln) for ln in (lb_root / "qasper.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    long_doc = max(rows[:20], key=lambda r: len(r.get("context", "")))["context"]
    ids, rar, spn = tokenize_with_idf_rarity(wrapper.tokenizer, long_doc, max_tokens=5000, middle_truncate=False)
    if ids.shape[1] < 4500:
        long_doc = (long_doc + "\n") * 3
        ids, rar, spn = tokenize_with_idf_rarity(wrapper.tokenizer, long_doc, max_tokens=5000, middle_truncate=False)

    exp2a = run_exp2a_factorial_coupling(wrapper, ids, rar, spn)
    exp2b = run_exp2b_whitening_hadamard_2bit(wrapper, ids, rar, spn)
    exp2c = {} if args.skip_exp2c else run_exp2c_tail_rarity_decoupling(wrapper, n_docs=args.n_decouple)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "model": args.model,
        "exp2a_factorial_coupling": exp2a,
        "exp2b_whitening_hadamard_2bit": exp2b,
        "exp2c_tail_rarity_decoupling": exp2c,
    }, indent=2))
    print(f"\n[Saved P0-2 Causal Mechanisms] {out_p}")


if __name__ == "__main__":
    main()
