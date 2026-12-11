"""ICML Mechanistic Theory Verification & Hero-Figure Data Generator.

Produces three publication-ready JSON artifacts for any converged HSTU / Softmax-GR checkpoint:
  1. `depth_profile_2d`: Per-layer [0..L-1] quantization sensitivity, folding dispersion,
     attention entropy, RecBitFold (M_l*, r_l*), AND exact single-layer perturbation NDCG drop
     (quantizing ONLY layer l vs folding ONLY layer l) -> Hero Figure 2 (Anti-PyramidKV 2D Law!).
  2. `curvature_sweep`: Exact Theorem 1 verification sweeping curvature damping lambda in
     [0.0, 0.25, 0.50, 0.75, 1.0, 1.25] + calibrated lambda_l* with fold_var, quant_var,
     cancellation_pct, and NDCG@100 -> Hero Figure 3!
  3. `length_scaling`: Sequence-length scaling law across T in [128, 256, 512, 1024, 2048]
     (up to checkpoint max_seq_len) showing baseline O(T*sigma^2) drift vs RecBitFold -> Hero Figure 4!
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.compression import (
    BaseKVCompressor,
    BaselineStackCompressor,
    CompressedLayerKV,
    DynamicKVCompressor,
    IdentityCompressor,
    JointBitFoldCompressor,
    JointSynergyConfig,
    KIVICompressor,
    MultiInterestFoldCompressor,
    MultiInterestFoldConfig,
    PrefillMeta,
    PyramidKVCompressor,
    RecBitFoldCompressor,
    RecBitFoldConfig,
    TurboQuantCompressor,
)
from kvrec.eval import compute_ranking_metrics, diagnose_curvature_cancellation, relative_drop_pct
from scripts.run_benchmark import collect_calibration_samples, evaluate_compressor, load_model_and_data


class _SingleLayerPerturbCompressor(BaseKVCompressor):
    """Applies `inner` ONLY to `target_layer`; leaves all other layers exact FP16."""

    def __init__(self, target_layer: int, inner: BaseKVCompressor):
        self.target_layer = target_layer
        self.inner = inner
        self.ident = IdentityCompressor()
        self.name = f"SingleL{target_layer}_{inner.name}"

    def compress_layer(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, meta: PrefillMeta) -> CompressedLayerKV:
        if layer_idx == self.target_layer:
            return self.inner.compress_layer(layer_idx, k, v, meta)
        return self.ident.compress_layer(layer_idx, k, v, meta)


@torch.no_grad()
def eval_at_prefix_len(
    model,
    comp: BaseKVCompressor,
    eval_loader: DataLoader,
    meta: Dict,
    full_seq_len: int,
    sub_len: int,
    future_steps: int,
    device: torch.device,
    max_batches: int = 16,
    curv_damp: float = 1.0,
) -> Dict[str, float]:
    """Evaluate compressor on suffix-aligned history length `sub_len` (last `sub_len` items before future)."""
    item_probs_t = torch.from_numpy(meta["item_probs"]).float().to(device)
    item_tiers_t = torch.from_numpy(meta["item_tiers"]).long().to(device)
    item_clusters_t = torch.from_numpy(meta["item_cluster"]).long().to(device)

    all_logits, all_targets = [], []
    cancel_vals = []
    for b_idx, batch in enumerate(eval_loader):
        if b_idx >= max_batches:
            break
        items = batch["items"].to(device)
        ts = batch["timestamps"].to(device)
        act = batch["actions"].to(device)

        hist_end = full_seq_len - 1
        h_start = max(0, hist_end - sub_len + 1)
        h_items = items[:, h_start:hist_end]
        h_ts = ts[:, h_start:hist_end]
        h_act = act[:, h_start:hist_end]

        step_in_i = items[:, hist_end : hist_end + future_steps]
        step_in_t = ts[:, hist_end : hist_end + future_steps]
        step_in_a = act[:, hist_end : hist_end + future_steps]
        f_items = items[:, hist_end + 1 : hist_end + 1 + future_steps]

        _, caches, _ = model.prefill_and_compress(
            h_items, h_ts, h_act, comp,
            item_probs=item_probs_t, item_tiers=item_tiers_t, item_clusters=item_clusters_t,
        )
        if b_idx == 0:
            cc = diagnose_curvature_cancellation(caches)
            if cc:
                cancel_vals.append(cc)

        logits, _ = model.incremental_eval_steps(
            caches, step_in_i, step_in_t, step_in_a, start_pos=h_items.shape[1], curv_damp=curv_damp
        )
        all_logits.append(logits.float().reshape(-1, logits.shape[-1]).cpu())
        all_targets.append(f_items.reshape(-1).cpu())

    m = compute_ranking_metrics(torch.cat(all_logits), torch.cat(all_targets), item_tiers=item_tiers_t.cpu())
    if cancel_vals:
        m.update(cancel_vals[0])
    return m


def main() -> None:
    p = argparse.ArgumentParser(description="ICML Mechanistic Ablations (2D Depth + Curvature Sweep + Length Scaling)")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--max_eval_batches", type=int, default=16)
    p.add_argument("--out_json", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    model, backbone, train_ds, eval_ds, meta, seq_len, future_steps = load_model_and_data(args.ckpt, device)
    eval_gen = torch.Generator().manual_seed(42)
    eval_perm = torch.randperm(len(eval_ds), generator=eval_gen).tolist()
    eval_sub = torch.utils.data.Subset(eval_ds, eval_perm)
    calib_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    eval_loader = DataLoader(eval_sub, batch_size=args.batch_size, shuffle=False)
    kv_samples, q_samples = collect_calibration_samples(model, calib_loader, meta, seq_len, device, max_batches=3)

    L = model.cfg.num_layers
    out: Dict = {"ckpt": args.ckpt, "backbone": backbone, "num_layers": L, "seq_len": seq_len}

    # ---------------- 1) 2D Orthogonal Depth Law Profile (Hero Fig 2) ----------------
    print(f"\n[Exp 1/3] 2D Orthogonal Depth Sensitivity Profile ({backbone}, L={L}, seq={seq_len})...")
    fp16 = eval_at_prefix_len(model, IdentityCompressor(), eval_loader, meta, seq_len, seq_len, future_steps, device, args.max_eval_batches)
    fp_ndcg = fp16["NDCG@100"]

    rbf = RecBitFoldCompressor(RecBitFoldConfig(target_keep_ratio=0.40, base_bits=2, res_bits=3, target_res_ratio=0.45))
    rbf.calibrate(kv_samples, layer_q_samples=q_samples)
    # Run 1 batch to populate live layer quant_sens & progressive res_ratios
    _ = eval_at_prefix_len(model, rbf, eval_loader, meta, seq_len, seq_len, future_steps, device, max_batches=1)

    q_probe = TurboQuantCompressor(bits=2, use_qjl=True)
    f_probe = MultiInterestFoldCompressor(MultiInterestFoldConfig(keep_ratio=0.35, use_layer_adaptive=False))
    q_probe.calibrate(kv_samples)
    f_probe.calibrate(kv_samples)

    depth_rows = []
    for l_idx in range(L):
        mq = eval_at_prefix_len(
            model, _SingleLayerPerturbCompressor(l_idx, q_probe),
            eval_loader, meta, seq_len, seq_len, future_steps, device, max_batches=min(10, args.max_eval_batches),
        )
        mf = eval_at_prefix_len(
            model, _SingleLayerPerturbCompressor(l_idx, f_probe),
            eval_loader, meta, seq_len, seq_len, future_steps, device, max_batches=min(10, args.max_eval_batches),
        )
        row = {
            "layer": l_idx,
            "quant_2b_ndcg_drop_pct": relative_drop_pct(mq["NDCG@100"], fp_ndcg),
            "fold_35p_ndcg_drop_pct": relative_drop_pct(mf["NDCG@100"], fp_ndcg),
            "recbitfold_slot_ratio": float(rbf._calib_slot_ratio.get(l_idx, 0.40)),
            "recbitfold_res_ratio": float(rbf._last_res_ratios.get(l_idx, 0.45)),
            "recbitfold_quant_sens": float(rbf._layer_quant_sens.get(l_idx, 0.0)),
            "recbitfold_curv_lambda": float(rbf._curv_lambda.get(l_idx, 1.0)),
        }
        depth_rows.append(row)
        print(
            f"  L{l_idx:2d} | Quant2b_Drop={row['quant_2b_ndcg_drop_pct']:+6.2f}% | "
            f"Fold35p_Drop={row['fold_35p_ndcg_drop_pct']:+6.2f}% | "
            f"M_l*={row['recbitfold_slot_ratio']:.3f} | r_l*={row['recbitfold_res_ratio']:.3f} | lam*={row['recbitfold_curv_lambda']:.2f}"
        )
    out["depth_profile_2d"] = {"fp16_ndcg": fp_ndcg, "layers": depth_rows}

    # ---------------- 2) Theorem 1: Curvature-Sign Cancellation Sweep (Hero Fig 3) ----------------
    print(f"\n[Exp 2/3] Theorem 1 Curvature-Sign Cancellation Sweep ({backbone})...")
    jb = JointBitFoldCompressor(
        JointSynergyConfig(mode="coupled_synergy", keep_ratio=0.40, base_bits=2, res_bits=3, retained_res_ratio=0.45, use_unified_signed_curv=True)
    )
    jb.calibrate(kv_samples)
    curv_rows = []
    for damp in [0.0, 0.25, 0.50, 0.75, 1.00, 1.25]:
        mc = eval_at_prefix_len(
            model, jb, eval_loader, meta, seq_len, seq_len, future_steps, device, args.max_eval_batches, curv_damp=damp
        )
        row = {
            "curv_damp": damp,
            "NDCG@100": mc["NDCG@100"],
            "dAll_pct": relative_drop_pct(mc["NDCG@100"], fp_ndcg),
            "Tail_NDCG@100": mc["Tail_NDCG@100"],
            "cancellation_pct": float(mc.get("curvature_cancellation_pct", 0.0)),
            "fold_var": float(mc.get("mean_fold_var", 0.0)),
            "quant_var": float(mc.get("mean_quant_var", 0.0)),
        }
        curv_rows.append(row)
        print(f"  damp={damp:.2f} | NDCG={row['NDCG@100']:.4f} (dAll={row['dAll_pct']:+6.2f}%) | cancel={row['cancellation_pct']:.1f}%")
    # Also add RecBitFold calibrated per-layer lambda_l*
    mr = eval_at_prefix_len(model, rbf, eval_loader, meta, seq_len, seq_len, future_steps, device, args.max_eval_batches, curv_damp=1.0)
    out["curvature_sweep"] = {
        "sweep": curv_rows,
        "calibrated_recbitfold": {
            "NDCG@100": mr["NDCG@100"],
            "dAll_pct": relative_drop_pct(mr["NDCG@100"], fp_ndcg),
            "Tail_NDCG@100": mr["Tail_NDCG@100"],
            "cancellation_pct": float(mr.get("curvature_cancellation_pct", 0.0)),
        },
    }

    # ---------------- 3) Sequence-Length Scaling Law (Hero Fig 4) ----------------
    cand_lens = [t for t in [128, 256, 512, 1024, 2048] if t <= seq_len]
    print(f"\n[Exp 3/3] Sequence-Length Scaling Law across T={cand_lens}...")
    scale_comps = [
        IdentityCompressor(),
        PyramidKVCompressor(keep_ratio=0.50),
        DynamicKVCompressor(keep_ratio=0.50, update_interval=max(2, L // 3)),
        TurboQuantCompressor(bits=2, use_qjl=True),
        BaselineStackCompressor(DynamicKVCompressor(0.40, update_interval=max(2, L // 3)), TurboQuantCompressor(2, use_qjl=True), name="Stack_DynKV40+TurboQ2b"),
        BaselineStackCompressor(PyramidKVCompressor(0.40), KIVICompressor(bits=2, group_size=32, residual_len=8), name="Stack_PyrKV40+KIVI2b"),
        RecBitFoldCompressor(RecBitFoldConfig(target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.40), name="RecBitFold_50p_3b"),
        RecBitFoldCompressor(RecBitFoldConfig(target_keep_ratio=0.30, base_bits=2, res_bits=3, target_res_ratio=0.40), name="RecBitFold_30p_2b"),
    ]
    for c in scale_comps:
        sig = inspect.signature(c.calibrate)
        if "layer_q_samples" in sig.parameters:
            c.calibrate(kv_samples, layer_q_samples=q_samples)
        else:
            c.calibrate(kv_samples)

    scaling_res = {}
    for sub_t in cand_lens:
        scaling_res[str(sub_t)] = {}
        fp_t = None
        for c in scale_comps:
            mt = eval_at_prefix_len(model, c, eval_loader, meta, seq_len, sub_t, future_steps, device, max_batches=min(12, args.max_eval_batches))
            if c.name == "FP16_Full":
                fp_t = mt["NDCG@100"]
            da = relative_drop_pct(mt["NDCG@100"], fp_t) if fp_t else 0.0
            scaling_res[str(sub_t)][c.name] = {"NDCG@100": mt["NDCG@100"], "dAll_pct": da, "Tail_NDCG@100": mt["Tail_NDCG@100"]}
        print(
            f"  T={sub_t:4d} | FP16={fp_t:.4f} | PyrKV50={scaling_res[str(sub_t)]['T2A_PyramidKV_50pct']['dAll_pct']:+5.2f}% "
            f"| DynKV50={scaling_res[str(sub_t)]['T2A_DynamicKV_50pct']['dAll_pct']:+5.2f}% "
            f"| StackDynTQ={scaling_res[str(sub_t)]['Stack_DynKV40+TurboQ2b']['dAll_pct']:+5.2f}% "
            f"| RecBitFold_30p={scaling_res[str(sub_t)]['RecBitFold_30p_2b']['dAll_pct']:+5.2f}%"
        )
    out["length_scaling"] = scaling_res

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Saved Mechanistic Ablations] {out_p}")


if __name__ == "__main__":
    main()
