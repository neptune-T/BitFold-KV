"""Comprehensive Track 1 + Track 2A + Joint Synergy Benchmark Runner.

Evaluates ALL baselines, proposed methods, ablations, and Track 1 + Track 2A combination modes
apples-to-apples on persistent multi-request Generative Recommendation inference:
  1. Prefill long user history `items[:, :T_hist]` -> compress KV Cache per layer.
  2. Run `F` future incremental requests `items[:, T_hist : T_hist + F]` (including
     dormant-interest revisits!) against the compressed persistent KV cache.
  3. Report exact Memory Saving (%), Compression Ratio, Effective Bits, Overall NDCG@100,
     ΔNDCG@100 (%), Head / Mid / Tail NDCG@100, Dormant-Interest NDCG@100, plus mechanistic
     ICML diagnostics (Long-Tail Collapse, Attention Entropy, Temporal Drift, Curvature Cancellation).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression import (
    BaseKVCompressor,
    BaselineStackCompressor,
    CaMKVMergerCompressor,
    DynamicKVCompressor,
    H2OCompressor,
    IPWCurvBitPlaneCompressor,
    IPWCurvConfig,
    IdentityCompressor,
    JointBitFoldCompressor,
    JointSynergyConfig,
    KIVICompressor,
    MultiInterestFoldCompressor,
    MultiInterestFoldConfig,
    PrefillMeta,
    PyramidKVCompressor,
    QuaRotKVCompressor,
    RTNQuantCompressor,
    RecBitFoldCompressor,
    RecBitFoldConfig,
    SimpleKVMergerCompressor,
    SnapKVCompressor,
    SoftmaxJensenDebiasCompressor,
    StreamingLLMCompressor,
    TurboQuantCompressor,
    aggregate_layer_stats,
)
from kvrec.data import (
    Amazon2023Config,
    KuaiRandConfig,
    MovieLens20MConfig,
    SyntheticGRConfig,
    build_synthetic_gr_splits,
    load_amazon2023_splits,
    load_kuairand_splits,
    load_movielens20m_splits,
)
from kvrec.eval import (
    compute_ranking_metrics,
    diagnose_attention_entropy,
    diagnose_curvature_cancellation,
    diagnose_tail_value_collapse,
    diagnose_temporal_drift,
    relative_drop_pct,
)
from kvrec.models import HSTUConfig, HSTURecModel, SoftmaxGRConfig, SoftmaxGRModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Track 1 + Track 2A + Joint Synergy KV Benchmark")
    p.add_argument("--ckpt", type=str, required=True, help="Trained backbone checkpoint .pt")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--calib_batches", type=int, default=4, help="Calibration batches for IPW methods")
    p.add_argument("--max_eval_batches", type=int, default=16)
    p.add_argument("--out_json", type=str, default="results/benchmark.json")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_model_and_data(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    backbone = ckpt["backbone"]
    if backbone == "hstu":
        mcfg = HSTUConfig(**ckpt["model_cfg"])
        model = HSTURecModel(mcfg)
    else:
        mcfg = SoftmaxGRConfig(**ckpt["model_cfg"])
        model = SoftmaxGRModel(mcfg)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()

    if ckpt["dataset"] == "synthetic":
        dcfg = SyntheticGRConfig(**ckpt["data_cfg"])
        train_ds, eval_ds, meta = build_synthetic_gr_splits(dcfg)
        seq_len = dcfg.seq_len
        future_steps = dcfg.eval_future_steps
    elif ckpt["dataset"] == "movielens20m":
        dcfg = MovieLens20MConfig(**ckpt["data_cfg"])
        train_ds, eval_ds, meta = load_movielens20m_splits(dcfg)
        seq_len = dcfg.max_seq_len
        future_steps = dcfg.eval_future_steps
    elif ckpt["dataset"] == "kuairand":
        dcfg = KuaiRandConfig(**ckpt["data_cfg"])
        train_ds, eval_ds, meta = load_kuairand_splits(dcfg)
        seq_len = dcfg.max_seq_len
        future_steps = dcfg.eval_future_steps
    else:
        dcfg = Amazon2023Config(**ckpt["data_cfg"])
        train_ds, eval_ds, meta = load_amazon2023_splits(dcfg)
        seq_len = dcfg.max_seq_len
        future_steps = dcfg.eval_future_steps

    return model, backbone, train_ds, eval_ds, meta, seq_len, future_steps


@torch.no_grad()
def collect_calibration_samples(
    model,
    calib_loader: DataLoader,
    meta: Dict,
    seq_len: int,
    device: torch.device,
    max_batches: int = 4,
):
    item_probs_t = torch.from_numpy(meta["item_probs"]).float().to(device)
    item_tiers_t = torch.from_numpy(meta["item_tiers"]).long().to(device)
    item_clusters_t = torch.from_numpy(meta["item_cluster"]).long().to(device)
    id_comp = IdentityCompressor()

    samples: Dict[int, List] = {l: [] for l in range(model.cfg.num_layers)}
    q_samples: Dict[int, List] = {l: [] for l in range(model.cfg.num_layers)}
    for b_idx, batch in enumerate(calib_loader):
        if b_idx >= max_batches:
            break
        items = batch["items"][:, :seq_len].to(device)
        ts = batch["timestamps"][:, :seq_len].to(device)
        act = batch["actions"][:, :seq_len].to(device)
        _, _, raw_info = model.prefill_and_compress(
            items, ts, act, id_comp,
            item_probs=item_probs_t,
            item_tiers=item_tiers_t,
            item_clusters=item_clusters_t,
        )
        pos = torch.arange(seq_len, device=device).unsqueeze(0).expand_as(items)
        valid = items != 0
        for l_idx, info in raw_info.items():
            pmeta = PrefillMeta(
                item_ids=items,
                timestamps=ts,
                actions=act,
                positions=pos,
                attn_type=model.attn_type,
                num_layers=model.cfg.num_layers,
                item_probs=item_probs_t,
                item_tiers=item_tiers_t,
                item_clusters=item_clusters_t,
                valid_mask=valid,
            )
            samples[l_idx].append((info["k"].detach(), info["v"].detach(), pmeta))
            if "q" in info:
                q_samples[l_idx].append(info["q"].detach())
    return samples, q_samples


@torch.no_grad()
def evaluate_compressor(
    model,
    compressor: BaseKVCompressor,
    eval_loader: DataLoader,
    meta: Dict,
    seq_len: int,
    future_steps: int,
    device: torch.device,
    max_batches: int = 16,
    base_weights_cache: List[List[torch.Tensor]] | None = None,
) -> Tuple[Dict[str, float], List[List[torch.Tensor]]]:
    item_probs_t = torch.from_numpy(meta["item_probs"]).float().to(device)
    item_tiers_t = torch.from_numpy(meta["item_tiers"]).long().to(device)
    item_clusters_t = torch.from_numpy(meta["item_cluster"]).long().to(device)

    all_logits = []
    all_targets = []
    all_dormant = []
    agg_stats_list = []
    weights_per_batch: List[List[torch.Tensor]] = []
    diag_tail_list = []
    diag_drift_list = []
    diag_cancel_list = []
    diag_ent_list = []

    t0 = time.time()
    for b_idx, batch in enumerate(eval_loader):
        if b_idx >= max_batches:
            break
        items_full = batch["items"].to(device)
        ts_full = batch["timestamps"].to(device)
        act_full = batch["actions"].to(device)
        int_full = batch["interests"].to(device)

        # History prefix [0 .. seq_len - 1]
        h_items = items_full[:, :seq_len]
        h_ts = ts_full[:, :seq_len]
        h_act = act_full[:, :seq_len]

        # Future incremental query steps: input is token at `seq_len - 1 + f`, target is `seq_len + f`
        # Note: to test pure persistent history KV without leaking query-0 into prefill, we prefill
        # `0 .. seq_len - 1`, then step through tokens `seq_len .. seq_len + future_steps - 1`
        # predicting `seq_len + 1 ..` (or step on `seq_len - 1 .. seq_len + future_steps - 2`
        # after prefilling `0 .. seq_len - 2`!).
        hist_end = seq_len - 1
        h_items = items_full[:, :hist_end]
        h_ts = ts_full[:, :hist_end]
        h_act = act_full[:, :hist_end]

        step_in_items = items_full[:, hist_end : hist_end + future_steps]
        step_in_ts = ts_full[:, hist_end : hist_end + future_steps]
        step_in_act = act_full[:, hist_end : hist_end + future_steps]
        step_targets = items_full[:, hist_end + 1 : hist_end + 1 + future_steps]

        # Identify dormant-interest queries: step's interest differs from the most recent history interest!
        last_hist_int = int_full[:, hist_end - 1 : hist_end]  # [B, 1]
        step_tgt_int = int_full[:, hist_end + 1 : hist_end + 1 + future_steps]
        dormant = (step_tgt_int != last_hist_int)  # [B, F]

        _, layer_caches, raw_info = model.prefill_and_compress(
            h_items,
            h_ts,
            h_act,
            compressor,
            item_probs=item_probs_t,
            item_tiers=item_tiers_t,
            item_clusters=item_clusters_t,
        )
        agg_stats_list.append(aggregate_layer_stats(layer_caches))

        collect_w = (b_idx == 0)
        logits, step_w = model.incremental_eval_steps(
            hist_caches=layer_caches,
            step_items=step_in_items,
            step_timestamps=step_in_ts,
            step_actions=step_in_act,
            start_pos=hist_end,
            curv_damp=1.0,
            return_last_weights=collect_w,
        )

        all_logits.append(logits.float().reshape(-1, logits.shape[-1]).cpu())
        all_targets.append(step_targets.reshape(-1).cpu())
        all_dormant.append(dormant.reshape(-1).cpu())

        if b_idx == 0:
            # Mechanistic diagnostics on batch 0
            # Middle layer Value collapse check (for Track 1 quantizers)
            mid_l = model.cfg.num_layers // 2
            dc = diagnose_tail_value_collapse(
                raw_info[mid_l]["v"], layer_caches[mid_l].v_hat, h_items, item_tiers_t
            )
            if dc:
                diag_tail_list.append(dc)
            cc = diagnose_curvature_cancellation(layer_caches)
            if cc:
                diag_cancel_list.append(cc)
            if step_w is not None:
                weights_per_batch.append([w.cpu() for w in step_w])
                diag_ent_list.append(diagnose_attention_entropy(step_w, model.attn_type))
                if base_weights_cache is not None and len(base_weights_cache) > 0:
                    diag_drift_list.append(
                        diagnose_temporal_drift(base_weights_cache[0], [w.cpu() for w in step_w])
                    )

    elapsed = time.time() - t0
    metrics = compute_ranking_metrics(
        torch.cat(all_logits),
        torch.cat(all_targets),
        item_tiers=item_tiers_t.cpu(),
        dormant_mask=torch.cat(all_dormant),
    )
    # Average compression stats across batches
    for key in agg_stats_list[0].keys():
        metrics[key] = float(sum(d[key] for d in agg_stats_list) / len(agg_stats_list))
    metrics["eval_sec"] = elapsed

    if diag_tail_list:
        metrics.update(diag_tail_list[0])
    if diag_ent_list:
        metrics.update(diag_ent_list[0])
    if diag_drift_list:
        metrics.update(diag_drift_list[0])
    if diag_cancel_list:
        metrics.update(diag_cancel_list[0])

    return metrics, weights_per_batch


def build_compressor_suite() -> List[BaseKVCompressor]:
    """Full comparison suite: FP16 + Track 1 + Track 2A + Joint Synergy (Naive vs Coupled)."""
    return [
        # --- Reference ---
        IdentityCompressor(),
        # --- Track 1: 4-bit & 3-bit & 2-bit Baselines vs Ours ---
        RTNQuantCompressor(bits=4, group_size=32),
        KIVICompressor(bits=4, group_size=32, residual_len=16),
        QuaRotKVCompressor(bits=4, group_size=32),
        RTNQuantCompressor(bits=3, group_size=32),
        KIVICompressor(bits=3, group_size=32, residual_len=16),
        TurboQuantCompressor(bits=3, use_qjl=True),
        SoftmaxJensenDebiasCompressor(bits=3, group_size=32),
        RTNQuantCompressor(bits=2, group_size=32),
        KIVICompressor(bits=2, group_size=32, residual_len=16),
        TurboQuantCompressor(bits=2, use_qjl=True),
        # --- Track 1: Ours + Key Ablations ---
        IPWCurvBitPlaneCompressor(
            IPWCurvConfig(base_bits=3, res_bits=0, res_ratio=0.0, use_bitplane_mixed=False, use_curv_debias=False),
            name="T1_Ours_IPWGeomOnly_3b",
        ),
        IPWCurvBitPlaneCompressor(
            IPWCurvConfig(base_bits=3, res_bits=0, res_ratio=0.0, use_bitplane_mixed=False, use_curv_debias=True),
            name="T1_Ours_IPW+Curv_3b",
        ),
        IPWCurvBitPlaneCompressor(
            IPWCurvConfig(base_bits=2, res_bits=3, res_ratio=0.30, use_bitplane_mixed=True, use_curv_debias=True),
            name="T1_Ours_BitPlane_2.9b",
        ),
        IPWCurvBitPlaneCompressor(
            IPWCurvConfig(base_bits=3, res_bits=3, res_ratio=0.30, use_bitplane_mixed=True, use_curv_debias=True),
            name="T1_Ours_BitPlane_3.9b",
        ),
        # --- Track 2A: Sequence Compression Baselines (50% retention -> ~50% saving) vs Ours ---
        StreamingLLMCompressor(keep_ratio=0.50),
        H2OCompressor(keep_ratio=0.50),
        SnapKVCompressor(keep_ratio=0.50),
        PyramidKVCompressor(keep_ratio=0.50),
        CaMKVMergerCompressor(keep_ratio=0.50),
        SimpleKVMergerCompressor(keep_ratio=0.50),
        MultiInterestFoldCompressor(
            MultiInterestFoldConfig(keep_ratio=0.50, use_mass_and_moment_comp=False),
            name="T2A_Ours_NoMassComp_50p",
        ),
        MultiInterestFoldCompressor(
            MultiInterestFoldConfig(keep_ratio=0.50, use_mass_and_moment_comp=True),
            name="T2A_Ours_MIFold_50p",
        ),
        MultiInterestFoldCompressor(
            MultiInterestFoldConfig(keep_ratio=0.35, use_mass_and_moment_comp=True),
            name="T2A_Ours_MIFold_35p",
        ),
        # --- Joint Track 1 + Track 2A: SOTA Stacking vs Naive Cascade vs Our Coupled Synergy ---
        BaselineStackCompressor(
            SnapKVCompressor(keep_ratio=0.50),
            TurboQuantCompressor(bits=3, use_qjl=True),
            name="Stack_SnapKV50+TurboQ3b",
        ),
        BaselineStackCompressor(
            SnapKVCompressor(keep_ratio=0.40),
            TurboQuantCompressor(bits=2, use_qjl=True),
            name="Stack_SnapKV40+TurboQ2b",
        ),
        BaselineStackCompressor(
            StreamingLLMCompressor(keep_ratio=0.40),
            KIVICompressor(bits=2, group_size=32, residual_len=8),
            name="Stack_Stream40+KIVI2b",
        ),
        JointBitFoldCompressor(
            JointSynergyConfig(
                mode="naive_cascade", keep_ratio=0.50, base_bits=3, res_bits=3, retained_res_ratio=0.35
            ),
            name="Joint_NaiveCascade_50p_3b",
        ),
        JointBitFoldCompressor(
            JointSynergyConfig(
                mode="coupled_synergy",
                keep_ratio=0.50,
                base_bits=3,
                res_bits=3,
                retained_res_ratio=0.40,
                use_unified_signed_curv=False,
            ),
            name="Joint_Coupled_NoCurv_50p_3b",
        ),
        JointBitFoldCompressor(
            JointSynergyConfig(
                mode="coupled_synergy",
                keep_ratio=0.50,
                base_bits=3,
                res_bits=3,
                retained_res_ratio=0.40,
                use_unified_signed_curv=True,
            ),
            name="Joint_Ours_Synergy_50p_3b",
        ),
        JointBitFoldCompressor(
            JointSynergyConfig(
                mode="coupled_synergy",
                keep_ratio=0.40,
                base_bits=2,
                res_bits=3,
                retained_res_ratio=0.45,
                use_unified_signed_curv=True,
            ),
            name="Joint_Ours_Extreme_40p_2b",
        ),
        JointBitFoldCompressor(
            JointSynergyConfig(
                mode="coupled_synergy",
                keep_ratio=0.30,
                base_bits=2,
                res_bits=3,
                retained_res_ratio=0.40,
                use_unified_signed_curv=True,
            ),
            name="Joint_Ours_Ultra_30p_2b",
        ),
        # --- Final Unified RecBitFold (1-Stage Calibrated M_l* + DynamicKV Progressive Bit-Planes!) ---
        DynamicKVCompressor(keep_ratio=0.50, update_interval=2),
        BaselineStackCompressor(
            DynamicKVCompressor(keep_ratio=0.40, update_interval=2),
            TurboQuantCompressor(bits=2, use_qjl=True),
            name="Stack_DynKV40+TurboQ2b",
        ),
        BaselineStackCompressor(
            PyramidKVCompressor(keep_ratio=0.40),
            KIVICompressor(bits=2, group_size=32, residual_len=8),
            name="Stack_PyrKV40+KIVI2b",
        ),
        RecBitFoldCompressor(
            RecBitFoldConfig(target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.40),
            name="RecBitFold_Final_50p_3b",
        ),
        RecBitFoldCompressor(
            RecBitFoldConfig(target_keep_ratio=0.40, base_bits=2, res_bits=3, target_res_ratio=0.45),
            name="RecBitFold_Final_40p_2b",
        ),
        RecBitFoldCompressor(
            RecBitFoldConfig(target_keep_ratio=0.30, base_bits=2, res_bits=3, target_res_ratio=0.40),
            name="RecBitFold_Final_30p_2b",
        ),
    ]


def print_markdown_table(backbone: str, results: Dict[str, Dict[str, float]]) -> None:
    base = results["FP16_Full"]
    b_ndcg = base["NDCG@100"]
    b_tail = base["Tail_NDCG@100"]
    b_dorm = base["Dormant_NDCG@100"]

    print(f"\n==================== BENCHMARK RESULTS ({backbone.upper()}) ====================")
    header = (
        f"| {'Method':<28} | {'Save%':>6} | {'Ratio':>5} | {'EffBit':>6} | {'Tok%':>5} | "
        f"{'NDCG@100':>8} | {'ΔAll%':>7} | {'Head':>6} | {'Tail':>6} | {'ΔTail%':>7} | {'Dorm':>6} | {'ΔDorm%':>7} |"
    )
    sep = "|" + "|".join(["-" * (len(c) + 2) for c in header.strip("|").split("|")]) + "|"
    print(header)
    print(sep)
    for name, m in results.items():
        d_all = relative_drop_pct(m["NDCG@100"], b_ndcg)
        d_tail = relative_drop_pct(m["Tail_NDCG@100"], b_tail)
        d_dorm = relative_drop_pct(m["Dormant_NDCG@100"], b_dorm)
        print(
            f"| {name:<28} | {m['memory_saving_pct']:6.1f} | {m['compression_ratio']:5.2f} | "
            f"{m['effective_bits']:6.2f} | {m['retained_token_ratio']*100:5.1f} | "
            f"{m['NDCG@100']:8.4f} | {d_all:+7.2f} | {m['Head_NDCG@100']:6.4f} | "
            f"{m['Tail_NDCG@100']:6.4f} | {d_tail:+7.2f} | {m['Dormant_NDCG@100']:6.4f} | {d_dorm:+7.2f} |"
        )

    # Print key mechanistic diagnostics
    print("\n--- Mechanistic Diagnostics (ICML Motivation & Synergy Checks) ---")
    print(
        f"  [Attention Entropy (FP16)] mean={base.get('mean_norm_entropy', 0):.3f}, "
        f"shallow={base.get('shallow_norm_entropy', 0):.3f}, deep={base.get('deep_norm_entropy', 0):.3f}"
    )
    for k in [
        "T1_RTN_2bit",
        "T1_TurboQuant_2bit",
        "T1_Ours_BitPlane_2.9b",
        "T1_Ours_BitPlane_3.9b",
        "Joint_Ours_Synergy_50p_3b",
        "Joint_Ours_Extreme_40p_2b",
    ]:
        if k not in results:
            continue
        m = results[k]
        parts = [f"  [{k}]"]
        if "Head_ValRelL2" in m:
            parts.append(
                f"ValRelL2(Head={m.get('Head_ValRelL2', 0):.3f}, Tail={m.get('Tail_ValRelL2', 0):.3f}, "
                f"HeadNorm={m.get('Head_ValNorm', 0):.2f}, TailNorm={m.get('Tail_ValNorm', 0):.2f})"
            )
        if "total_mass_drift" in m:
            parts.append(f"MassDrift={m['total_mass_drift']:+.5f}")
        if "far_50pct_weight_drift" in m:
            parts.append(
                f"Far50Drift={m['far_50pct_weight_drift']:+.5f}, Near20Drift={m['near_20pct_weight_drift']:+.5f}"
            )
        if "curvature_cancellation_pct" in m:
            parts.append(
                f"CurvCancel={m['curvature_cancellation_pct']:.1f}% "
                f"(fold={m['mean_fold_var']:.4f}, quant={m['mean_quant_var']:.4f}, |net|={m['mean_abs_net_var']:.4f})"
            )
        print(" | ".join(parts))


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model, backbone, train_ds, eval_ds, meta, seq_len, future_steps = load_model_and_data(args.ckpt, device)

    calib_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False)

    import inspect

    print(f"[Bench] Collecting calibration KV samples ({args.calib_batches} batches) on {device}...")
    calib_samples, calib_q_samples = collect_calibration_samples(model, calib_loader, meta, seq_len - 1, device, args.calib_batches)

    suite = build_compressor_suite()
    results: Dict[str, Dict[str, float]] = {}
    base_weights: List[List[torch.Tensor]] | None = None

    for comp in suite:
        sig = inspect.signature(comp.calibrate)
        if "layer_q_samples" in sig.parameters:
            comp.calibrate(calib_samples, layer_q_samples=calib_q_samples)
        else:
            comp.calibrate(calib_samples)
        m, w_list = evaluate_compressor(
            model,
            comp,
            eval_loader,
            meta,
            seq_len,
            future_steps,
            device,
            max_batches=args.max_eval_batches,
            base_weights_cache=base_weights,
        )
        if comp.name == "FP16_Full":
            base_weights = w_list
        results[comp.name] = m
        print(
            f"  Done {comp.name:<28} | Save={m['memory_saving_pct']:5.1f}% | "
            f"NDCG@100={m['NDCG@100']:.4f} | Tail={m['Tail_NDCG@100']:.4f} | "
            f"Dorm={m['Dormant_NDCG@100']:.4f} ({m['eval_sec']:.1f}s)"
        )

    print_markdown_table(backbone, results)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        json.dump({"backbone": backbone, "results": results}, f, indent=2)
    print(f"\n[Bench] Saved full JSON results to {out_p}")


if __name__ == "__main__":
    main()
