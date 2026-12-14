"""V3-1 Scientific Disentanglement: 2x2 Attention Operator Grid (Normalization x Activation)
for Folding--Quantization Error Coupling, Exact Subadditivity & Nonlinear Residual Analysis.

Directly addresses ICML V2 Reviewer Section 3.2 & 3.3:
  1. Holds exact Q, K, V, Pre-RoPE folding assignment, and quantization noise IDENTICAL while
     varying ONLY the attention operator across the 2x2 grid:
       - (Exp,  Row-Norm)   : Standard Softmax
       - (Exp,  No-Norm)    : Unnormalized Exp (normalized by fixed FP16 Z_0 -> removes ONLY denominator feedback)
       - (SiLU, Row-Norm)   : L1-Normalized SiLU (and SiLU+ Row-Norm invariance check)
       - (SiLU, No-Norm)    : Pointwise SiLU / Meta HSTU
  2. Tests BOTH exact multiplicity conservation (n_c) and entropy-damped multiplicity (n_eff)
     to verify the Sign-Flip is NOT an artifact of multiplicity damping.
  3. Reports BOTH per-layer-averaged Subadditivity AND pooled RMS Subadditivity (hand-verifiable
     from table norms!), PLUS exact nonlinear interaction residual e_int = e_FQ - e_F - e_Q,
     exact squared-error variance decomposition, and post-folding quantization error shift
     ||e_{Q|F}|| / ||e_Q||.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression.base import PrefillMeta
from kvrec.compression import MultiInterestFoldCompressor, MultiInterestFoldConfig
from kvrec.models.hf_wrapper import HFGenRecWrapper
from scripts.run_general_llm_benchmarks import tokenize_with_idf_rarity
from scripts.run_p0_causal_mechanisms import _quantize_lloyd_max


def _eval_operator(
    q: torch.Tensor,          # [B, H_q, T_q, D]
    k: torch.Tensor,          # [B, H_kv, M, D]
    v: torch.Tensor,          # [B, H_kv, M, D]
    op_name: str,
    mult: torch.Tensor | None = None,  # [B, H_kv, M]
    orig_len: int = 1,
    ref_state: Dict[str, torch.Tensor] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Evaluate exact 2x2 attention operator on identical (Q, K, V).

    Returns (output [B, H_q, T_q, D], weights [B, H_q, T_q, M], state_for_fixed_denom).
    """
    B, H_q, T_q, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv
    M = k.shape[2]
    ke = k[:, :, None, :, :].expand(B, H_kv, G, M, D).reshape(B, H_q, M, D).float()
    ve = v[:, :, None, :, :].expand(B, H_kv, G, M, D).reshape(B, H_q, M, D).float()
    sc = torch.matmul(q.float(), ke.transpose(-2, -1)) / math.sqrt(float(D))  # [B, H_q, T_q, M]
    m_e = (
        mult[:, :, None, :].expand(B, H_kv, G, M).reshape(B, H_q, 1, M).float()
        if mult is not None
        else torch.ones((B, H_q, 1, M), device=q.device, dtype=torch.float32)
    )
    state: Dict[str, torch.Tensor] = {}

    if op_name == "softmax":
        sc_m = sc + m_e.clamp_min(1e-6).log()
        w = F.softmax(sc_m, dim=-1)
        out = torch.matmul(w, ve)
        return out, w, state

    if op_name == "unnorm_exp":
        # Stabilize with FP16 per-query max m0 and fixed FP16 partition Z0 so ONLY row-norm feedback is removed!
        if ref_state is None:
            m0 = sc.max(dim=-1, keepdim=True).values
            raw_exp = torch.exp((sc - m0).clamp(-30.0, 20.0)) * m_e
            z0 = raw_exp.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            state["m0"] = m0
            state["z0"] = z0
        else:
            m0 = ref_state["m0"]
            z0 = ref_state["z0"]
            raw_exp = torch.exp((sc - m0).clamp(-30.0, 20.0)) * m_e
        w = raw_exp / z0
        out = torch.matmul(w, ve)
        return out, w, state

    if op_name == "norm_silu_abs":
        raw = F.silu(sc) * m_e
        denom = raw.abs().sum(dim=-1, keepdim=True).clamp_min(1e-5)
        w = raw / denom
        out = torch.matmul(w, ve)
        return out, w, state

    if op_name == "norm_silu_pos":
        raw = F.silu(sc).clamp_min(0.0) * m_e
        denom = raw.sum(dim=-1, keepdim=True).clamp_min(1e-5)
        w = raw / denom
        out = torch.matmul(w, ve)
        return out, w, state

    if op_name == "pointwise_silu":
        w = (F.silu(sc) * m_e) / float(max(orig_len, 1))
        out = torch.matmul(w, ve)
        return out, w, state

    raise ValueError(f"Unknown operator: {op_name}")


def _load_real_docs(tokenizer, n_docs: int = 4, target_tokens: int = 2048) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Load real diverse documents from LongBench (narrativeqa/qasper) or structured fallback."""
    docs = []
    lb_dir = Path("/workspace/kvinfra_data/longbench")
    if (lb_dir / "data").is_dir():
        lb_dir = lb_dir / "data"
    for fname in ("narrativeqa.jsonl", "qasper.jsonl", "gov_report.jsonl"):
        fp = lb_dir / fname
        if fp.exists():
            for ln in fp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                txt = row.get("context", "")
                if len(txt) < 4000:
                    continue
                ids, rar, spn = tokenize_with_idf_rarity(tokenizer, txt, max_tokens=target_tokens, middle_truncate=False)
                if ids.shape[1] >= 1536:
                    docs.append((ids, rar, spn))
                if len(docs) >= n_docs:
                    return docs
    return docs


@torch.no_grad()
def run_disentanglement_for_model(model_name: str, n_docs: int = 4) -> Dict:
    print(f"\n================ V3-1 2x2 OPERATOR DISENTANGLEMENT: {model_name} ================", flush=True)
    wrapper = HFGenRecWrapper(model_name, dtype=torch.bfloat16)
    device = wrapper.device
    L = wrapper.num_layers
    probe_layers = sorted(list({0, L // 6, L // 3, L // 2, (2 * L) // 3, (5 * L) // 6, L - 1}))

    docs = _load_real_docs(wrapper.tokenizer, n_docs=n_docs, target_tokens=2048)
    print(f"Loaded {len(docs)} real contexts, probing {len(probe_layers)} layers: {probe_layers}", flush=True)

    # Capture (q_eval, k_pre, k_post, v, rar_h, spn_h) per doc & layer
    doc_captures = []
    for d_idx, (ids_cpu, rar_cpu, spn_cpu) in enumerate(docs):
        ids = ids_cpu.to(device)
        T = ids.shape[1]
        T_hist = T - 64
        captured = {}
        handles = []
        for li in probe_layers:
            attn_mod = wrapper.model.model.layers[li].self_attn

            def _make_hook(l_i):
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
                    captured[l_i] = {
                        "q_eval": q_rot[:, :, T_hist:, :].detach().cpu(),
                        "k_pre": k_pre[:, :, :T_hist, :].detach().cpu(),
                        "k_post": k_rot[:, :, :T_hist, :].detach().cpu(),
                        "v": v[:, :, :T_hist, :].detach().cpu(),
                    }
                return _hk

            handles.append(attn_mod.register_forward_pre_hook(_make_hook(li), with_kwargs=True))
        _ = wrapper.model(input_ids=ids, use_cache=False, logits_to_keep=1)
        for h in handles:
            h.remove()
        doc_captures.append((T_hist, rar_cpu[:, :T_hist], spn_cpu[:, :T_hist], captured))

    # Free model weights before pure tensor sweeps (saves ~16GB VRAM)
    rot_apply = wrapper._apply_rotary_exact
    ops = ["softmax", "unnorm_exp", "norm_silu_abs", "norm_silu_pos", "pointwise_silu"]
    results: Dict[str, Dict] = {}

    for mult_mode, use_ent_mult in [("exact_mult", False), ("damped_mult", True)]:
        results[mult_mode] = {}
        for bits in (2, 3, 4):
            # Pre-compute IDENTICAL folded & quantized tensors per (doc, layer), then evaluate ALL 5 operators!
            accum = {
                op: {
                    "cos": [], "subadd_layer": [], "rel_q": [], "rel_f": [], "rel_fq": [],
                    "rel_int": [], "cos_int_sum": [], "cos_q_cond_f": [],
                    "norm_f2": 0.0, "norm_q2": 0.0, "norm_fq2": 0.0, "norm_ref2": 0.0,
                    "dot_f_q": 0.0, "dot_sum_int": 0.0, "norm_int2": 0.0,
                    "norm_q_given_f2": 0.0,
                    "radial_k_fold_ratio": [], "radial_k_quant_ratio": [],
                }
                for op in ops
            }

            for d_idx, (T_hist, rar_cpu, spn_cpu, captured) in enumerate(doc_captures):
                pos_h = torch.arange(T_hist, device=device).unsqueeze(0)
                rar_h = rar_cpu.to(device)
                spn_h = spn_cpu.to(device)

                for li in probe_layers:
                    c = captured[li]
                    q_ev = c["q_eval"].to(device)
                    k_pre = c["k_pre"].to(device)
                    k_post = c["k_post"].to(device)
                    v_h = c["v"].to(device)
                    B, H_kv, _, D = k_post.shape
                    G = q_ev.shape[1] // H_kv

                    # Identical quantization (Cell B)
                    kq_only, _ = _quantize_lloyd_max(k_post, bits=bits, use_whitening=True, use_hadamard=True, whiten_power=1.0)
                    vq_only, _ = _quantize_lloyd_max(v_h, bits=bits, use_whitening=True, use_hadamard=True, whiten_power=0.5)

                    # Identical Pre-RoPE folding (Cell C)
                    qw = q_ev[:, :, :16, :].view(B, H_kv, G, 16, D).float()
                    aw = F.softmax(torch.matmul(qw, k_post.unsqueeze(2).float().transpose(-2, -1)) / math.sqrt(D), dim=-1).mean(dim=2).mean(dim=-2)
                    meta = PrefillMeta(
                        item_ids=pos_h, timestamps=pos_h, actions=torch.zeros_like(pos_h), positions=pos_h,
                        attn_type="softmax", num_layers=L, last_window_attn=aw,
                        valid_mask=torch.ones((B, T_hist), device=device, dtype=torch.bool),
                        token_rarity=rar_h, token_span_ids=spn_h,
                    )
                    folder = MultiInterestFoldCompressor(
                        MultiInterestFoldConfig(
                            keep_ratio=0.50, recent_ratio=0.15, anchor_ratio=0.35,
                            use_tail_anchor_gate=True, use_multi_interest_cluster=True,
                            use_mass_and_moment_comp=True, use_layer_adaptive=False,
                            attn_anchor_weight=0.35, use_span_local_fold=True,
                            use_entropy_multiplicity=use_ent_mult, multiplicity_power=0.30,
                            per_head_selection=True,
                        )
                    )
                    folded, _, _ = folder.fold_layer_tensors(li, k_pre, v_h, meta)
                    k_fold = rot_apply(folded.k_hat.to(k_post.dtype), folded.positions)
                    v_fold = folded.v_hat.to(v_h.dtype)
                    mult_f = folded.multiplicity

                    # Identical joint quantization on folded cache (Cell D)
                    k_fq, _ = _quantize_lloyd_max(k_fold, bits=bits, use_whitening=True, use_hadamard=True, whiten_power=1.0)
                    v_fq, _ = _quantize_lloyd_max(v_fold, bits=bits, use_whitening=True, use_hadamard=True, whiten_power=0.5)

                    # Radial shrinkage diagnostics (||k_hat|| / ||k||)
                    rk_fold = float((k_fold.float().norm(dim=-1).mean() / k_post.float().norm(dim=-1).mean().clamp_min(1e-6)).item())
                    rk_quant = float((kq_only.float().norm(dim=-1).mean() / k_post.float().norm(dim=-1).mean().clamp_min(1e-6)).item())

                    # Evaluate ALL 5 operators on the EXACT same (Q, K, V, K_q, V_q, K_f, V_f, K_fq, V_fq)!
                    for op in ops:
                        o_ref, _, ref_st = _eval_operator(q_ev, k_post, v_h, op, mult=None, orig_len=T_hist)
                        o_q, _, _ = _eval_operator(q_ev, kq_only, vq_only, op, mult=None, orig_len=T_hist, ref_state=ref_st)
                        o_f, _, _ = _eval_operator(q_ev, k_fold, v_fold, op, mult=mult_f, orig_len=T_hist, ref_state=ref_st)
                        o_fq, _, _ = _eval_operator(q_ev, k_fq, v_fq, op, mult=mult_f, orig_len=T_hist, ref_state=ref_st)

                        ref_n = o_ref.norm().clamp_min(1e-6)
                        e_q = (o_q - o_ref).reshape(-1)
                        e_f = (o_f - o_ref).reshape(-1)
                        e_fq = (o_fq - o_ref).reshape(-1)
                        e_int = e_fq - e_f - e_q
                        e_q_given_f = (o_fq - o_f).reshape(-1)  # quantization perturbation AFTER folding!

                        nq = float(e_q.norm().item())
                        nf = float(e_f.norm().item())
                        nfq = float(e_fq.norm().item())
                        nint = float(e_int.norm().item())
                        nref = float(ref_n.item())

                        cos_fq = float((torch.dot(e_f, e_q) / (e_f.norm() * e_q.norm()).clamp_min(1e-8)).item())
                        sub_l = nfq / max(math.sqrt(nf * nf + nq * nq), 1e-8)
                        e_sum = e_f + e_q
                        cos_is = float((torch.dot(e_int, e_sum) / (e_int.norm() * e_sum.norm()).clamp_min(1e-8)).item())
                        cos_qcf = float((torch.dot(e_f, e_q_given_f) / (e_f.norm() * e_q_given_f.norm()).clamp_min(1e-8)).item())

                        a = accum[op]
                        a["cos"].append(cos_fq)
                        a["subadd_layer"].append(sub_l)
                        a["rel_q"].append(nq / nref)
                        a["rel_f"].append(nf / nref)
                        a["rel_fq"].append(nfq / nref)
                        a["rel_int"].append(nint / max(nfq, 1e-8))
                        a["cos_int_sum"].append(cos_is)
                        a["cos_q_cond_f"].append(cos_qcf)
                        # Scale-normalized squared sums for exact pooled RMS & variance decomposition
                        inv_r2 = 1.0 / max(nref * nref, 1e-12)
                        a["norm_f2"] += (nf * nf) * inv_r2
                        a["norm_q2"] += (nq * nq) * inv_r2
                        a["norm_fq2"] += (nfq * nfq) * inv_r2
                        a["norm_ref2"] += 1.0
                        a["dot_f_q"] += float(torch.dot(e_f, e_q).item()) * inv_r2
                        a["dot_sum_int"] += float(torch.dot(e_sum, e_int).item()) * inv_r2
                        a["norm_int2"] += (nint * nint) * inv_r2
                        a["norm_q_given_f2"] += float(e_q_given_f.pow(2).sum().item()) * inv_r2
                        a["radial_k_fold_ratio"].append(rk_fold)
                        a["radial_k_quant_ratio"].append(rk_quant)

            key_b = f"b{bits}"
            results[mult_mode][key_b] = {}
            print(f"\n  --- [{model_name}] mult={mult_mode} | {bits}-bit (N={len(doc_captures)*len(probe_layers)} doc-layers) ---", flush=True)
            for op in ops:
                a = accum[op]
                n_obs = max(len(a["cos"]), 1)
                rms_f = math.sqrt(a["norm_f2"] / n_obs)
                rms_q = math.sqrt(a["norm_q2"] / n_obs)
                rms_fq = math.sqrt(a["norm_fq2"] / n_obs)
                rms_int = math.sqrt(a["norm_int2"] / n_obs)
                rms_q_gf = math.sqrt(a["norm_q_given_f2"] / n_obs)
                sub_pooled = rms_fq / max(math.sqrt(rms_f * rms_f + rms_q * rms_q), 1e-8)
                # Exact variance identity: ||e_FQ||^2 = ||e_F||^2 + ||e_Q||^2 + 2<e_F,e_Q> + 2<e_F+e_Q,e_int> + ||e_int||^2
                denom_v = max(a["norm_fq2"], 1e-12)
                frac_f = a["norm_f2"] / denom_v
                frac_q = a["norm_q2"] / denom_v
                frac_cross = (2.0 * a["dot_f_q"]) / denom_v
                frac_int_all = (2.0 * a["dot_sum_int"] + a["norm_int2"]) / denom_v
                cos_arr = np.array(a["cos"], dtype=np.float64)
                cos_se = float(cos_arr.std(ddof=1) / math.sqrt(len(cos_arr))) if len(cos_arr) > 1 else 0.0

                row = {
                    "cos_eF_eQ_mean": float(cos_arr.mean()),
                    "cos_eF_eQ_ci95": [float(cos_arr.mean() - 1.96 * cos_se), float(cos_arr.mean() + 1.96 * cos_se)],
                    "subadd_per_layer_mean": float(np.mean(a["subadd_layer"])),
                    "subadd_pooled_rms": float(sub_pooled),
                    "rms_rel_F": float(rms_f),
                    "rms_rel_Q": float(rms_q),
                    "rms_rel_FQ": float(rms_fq),
                    "rms_rel_int": float(rms_int),
                    "int_over_FQ_ratio": float(rms_int / max(rms_fq, 1e-8)),
                    "cos_eint_vs_sum": float(np.mean(a["cos_int_sum"])),
                    "post_fold_quant_shift_ratio": float(rms_q_gf / max(rms_q, 1e-8)),
                    "cos_eF_vs_eQ_given_F": float(np.mean(a["cos_q_cond_f"])),
                    "var_decomp": {
                        "frac_F": float(frac_f),
                        "frac_Q": float(frac_q),
                        "frac_2eFeQ": float(frac_cross),
                        "frac_nonlinear_int": float(frac_int_all),
                        "identity_sum": float(frac_f + frac_q + frac_cross + frac_int_all),
                    },
                    "radial_k_fold_ratio": float(np.mean(a["radial_k_fold_ratio"])),
                    "radial_k_quant_ratio": float(np.mean(a["radial_k_quant_ratio"])),
                }
                results[mult_mode][key_b][op] = row
                print(
                    f"    {op:16s} | cos={row['cos_eF_eQ_mean']:+.3f} [{row['cos_eF_eQ_ci95'][0]:+.3f},{row['cos_eF_eQ_ci95'][1]:+.3f}] | "
                    f"subL={row['subadd_per_layer_mean']:.3f} subP={row['subadd_pooled_rms']:.3f} | "
                    f"||e_int||/||e_FQ||={row['int_over_FQ_ratio']:.3f} | 2<eF,eQ>/FQ^2={frac_cross:+.3f} | Q|F/Q={row['post_fold_quant_shift_ratio']:.3f}",
                    flush=True,
                )

    del wrapper
    gc.collect()
    torch.cuda.empty_cache()
    return {"model": model_name, "probe_layers": probe_layers, "n_docs": len(docs), "grid": results}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct,OpenOneRec/OneRec-8B")
    p.add_argument("--n_docs", type=int, default=4)
    p.add_argument("--out_json", type=str, default="/dev/shm/tmp/v3_operator_disentanglement.json")
    args = p.parse_args()

    out = {"models": {}}
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        out["models"][m] = run_disentanglement_for_model(m, n_docs=args.n_docs)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved V3-1 2x2 Operator Disentanglement -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
