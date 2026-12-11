"""Head-to-Head Benchmark: DynamicKV (arXiv:2412.14838) vs DynamicBitFold (2D Progressive Co-Design).

Compares across BOTH HSTU (Pointwise SiLU + RAB) and Softmax-GR (Softmax + RoPE + GQA):
  - Reference: FP16_Full
  - Pure Sequence Baselines: SnapKV_50p, DynamicKV_50p, DynamicKV_35p, Our MIFold_35p
  - SOTA Joint Stacking (9x-12.5x): SnapKV40+TurboQ2b, DynamicKV40+TurboQ2b, DynamicKV50+TurboQ3b
  - Static Joint Synergy (prev v2): Joint_Ours_Synergy_50p_3b, Joint_Ours_Extreme_40p_2b, Joint_Ours_Ultra_30p_2b
  - NEW DynamicBitFold (2D User-&-Layer-Aware Progressive + Parallel-Axis Merge + Calibrated lambda_l*):
      * DynBitFold_50p_3b (~84% saving, 6x)
      * DynBitFold_40p_2b (~89% saving, 9x)
      * DynBitFold_30p_2b (~92% saving, 12.5x)
      * Ablations: Static (no progressive 2D) vs Full DynamicBitFold!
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
    BaselineStackCompressor,
    DynamicBitFoldCompressor,
    DynamicBitFoldConfig,
    DynamicKVCompressor,
    IdentityCompressor,
    JointBitFoldCompressor,
    JointSynergyConfig,
    MultiInterestFoldCompressor,
    MultiInterestFoldConfig,
    PrefillMeta,
    RecBitFoldCompressor,
    RecBitFoldConfig,
    SnapKVCompressor,
    TurboQuantCompressor,
)
from kvrec.eval import relative_drop_pct
from scripts.run_benchmark import evaluate_compressor, load_model_and_data


@torch.no_grad()
def collect_calib_with_q(model, calib_loader, meta, seq_len, device, max_batches=4):
    item_probs_t = torch.from_numpy(meta["item_probs"]).float().to(device)
    item_tiers_t = torch.from_numpy(meta["item_tiers"]).long().to(device)
    item_clusters_t = torch.from_numpy(meta["item_cluster"]).long().to(device)
    id_comp = IdentityCompressor()

    kv_samples: Dict[int, List] = {l: [] for l in range(model.cfg.num_layers)}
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
            kv_samples[l_idx].append((info["k"].detach(), info["v"].detach(), pmeta))
            q_samples[l_idx].append(info["q"].detach())
    return kv_samples, q_samples


def build_suite():
    return [
        IdentityCompressor(),
        # Sequence-axis baselines incl. DynamicKV (arXiv:2412.14838)
        SnapKVCompressor(keep_ratio=0.50),
        DynamicKVCompressor(keep_ratio=0.50, update_interval=2),
        DynamicKVCompressor(keep_ratio=0.35, update_interval=2),
        MultiInterestFoldCompressor(MultiInterestFoldConfig(keep_ratio=0.35), name="T2A_Ours_MIFold_35p"),
        # SOTA Joint Stacking (DynamicKV / SnapKV + TurboQuant)
        BaselineStackCompressor(
            DynamicKVCompressor(keep_ratio=0.50, update_interval=2),
            TurboQuantCompressor(bits=3, use_qjl=True),
            name="Stack_DynKV50+TurboQ3b",
        ),
        BaselineStackCompressor(
            DynamicKVCompressor(keep_ratio=0.40, update_interval=2),
            TurboQuantCompressor(bits=2, use_qjl=True),
            name="Stack_DynKV40+TurboQ2b",
        ),
        BaselineStackCompressor(
            SnapKVCompressor(keep_ratio=0.40),
            TurboQuantCompressor(bits=2, use_qjl=True),
            name="Stack_SnapKV40+TurboQ2b",
        ),
        # Previous Static Joint Synergy (v2)
        JointBitFoldCompressor(
            JointSynergyConfig(mode="coupled_synergy", keep_ratio=0.50, base_bits=3, res_bits=3, retained_res_ratio=0.40),
            name="Joint_Static_50p_3b",
        ),
        JointBitFoldCompressor(
            JointSynergyConfig(mode="coupled_synergy", keep_ratio=0.40, base_bits=2, res_bits=3, retained_res_ratio=0.45),
            name="Joint_Static_40p_2b",
        ),
        JointBitFoldCompressor(
            JointSynergyConfig(mode="coupled_synergy", keep_ratio=0.30, base_bits=2, res_bits=3, retained_res_ratio=0.40),
            name="Joint_Static_30p_2b",
        ),
        # NEW: DynamicBitFold (2D Progressive + Parallel-Axis Merge + Calibrated Curvature + Tail Priority)
        DynamicBitFoldCompressor(
            DynamicBitFoldConfig(
                target_keep_ratio=0.50, base_bits=3, res_bits=3, target_res_ratio=0.40,
                use_progressive_2d=True, use_calibrated_curv=True,
            ),
            name="DynBitFold_Ours_50p_3b",
        ),
        DynamicBitFoldCompressor(
            DynamicBitFoldConfig(
                target_keep_ratio=0.40, base_bits=2, res_bits=3, target_res_ratio=0.45,
                use_progressive_2d=False, use_calibrated_curv=True,
            ),
            name="DynBitFold_NoProg_40p_2b",
        ),
        DynamicBitFoldCompressor(
            DynamicBitFoldConfig(
                target_keep_ratio=0.40, base_bits=2, res_bits=3, target_res_ratio=0.45,
                use_progressive_2d=True, use_calibrated_curv=True,
            ),
            name="DynBitFold_Ours_40p_2b",
        ),
        DynamicBitFoldCompressor(
            DynamicBitFoldConfig(
                target_keep_ratio=0.30, base_bits=2, res_bits=3, target_res_ratio=0.40,
                use_progressive_2d=True, use_calibrated_curv=True,
            ),
            name="DynBitFold_2Stage_30p_2b",
        ),
        # FINAL: RecBitFold (1-Stage Calibrated Cross-Layer M_l* + Progressive Bit-Plane Shedding!)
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


def run_for_ckpt(ckpt_path: str, out_json: str, device: torch.device):
    model, backbone, train_ds, eval_ds, meta, seq_len, future_steps = load_model_and_data(ckpt_path, device)
    calib_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=32, shuffle=False)

    kv_samples, q_samples = collect_calib_with_q(model, calib_loader, meta, seq_len - 1, device, max_batches=4)
    suite = build_suite()
    results: Dict[str, Dict[str, float]] = {}
    base_weights = None

    print(f"\n==================== DynamicKV vs DynamicBitFold ({backbone.upper()}) ====================")
    for comp in suite:
        sig = inspect.signature(comp.calibrate)
        if "layer_q_samples" in sig.parameters:
            comp.calibrate(kv_samples, layer_q_samples=q_samples)
        else:
            comp.calibrate(kv_samples)

        m, w_list = evaluate_compressor(
            model, comp, eval_loader, meta, seq_len, future_steps, device,
            max_batches=12, base_weights_cache=base_weights,
        )
        if comp.name == "FP16_Full":
            base_weights = w_list
        results[comp.name] = m

        # Inspect discovered layer profiles for DynamicBitFold & DynamicKV
        if isinstance(comp, RecBitFoldCompressor):
            s_r = {l: round(v, 3) for l, v in comp._calib_slot_ratio.items()}
            r_r = {l: round(v, 3) for l, v in comp._last_res_ratios.items()}
            lams = {l: round(v, 2) for l, v in comp._curv_lambda.items()}
            print(f"  [2D Profile {comp.name}] slot_ratio={s_r} | res_ratio={r_r} | lambda*={lams}")

    base = results["FP16_Full"]
    header = (
        f"| {'Method':<26} | {'Save%':>6} | {'Ratio':>5} | {'EffBit':>6} | {'Tok%':>5} | "
        f"{'NDCG@100':>8} | {'ΔAll%':>7} | {'Tail':>6} | {'ΔTail%':>7} | {'Dorm':>6} | {'ΔDorm%':>7} |"
    )
    sep = "|" + "|".join(["-" * (len(c) + 2) for c in header.strip("|").split("|")]) + "|"
    print(header)
    print(sep)
    for name, m in results.items():
        da = relative_drop_pct(m["NDCG@100"], base["NDCG@100"])
        dt = relative_drop_pct(m["Tail_NDCG@100"], base["Tail_NDCG@100"])
        dd = relative_drop_pct(m["Dormant_NDCG@100"], base["Dormant_NDCG@100"])
        print(
            f"| {name:<26} | {m['memory_saving_pct']:6.1f} | {m['compression_ratio']:5.2f} | "
            f"{m['effective_bits']:6.2f} | {m['retained_token_ratio']*100:5.1f} | "
            f"{m['NDCG@100']:8.4f} | {da:+7.2f} | {m['Tail_NDCG@100']:6.4f} | {dt:+7.2f} | "
            f"{m['Dormant_NDCG@100']:6.4f} | {dd:+7.2f} |"
        )

    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        json.dump({"backbone": backbone, "results": results}, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    run_for_ckpt("checkpoints/hstu_synth.pt", "results/hstu_dynbitfold.json", device)
    run_for_ckpt("checkpoints/softmax_gr_synth.pt", "results/softmax_gr_dynbitfold.json", device)


if __name__ == "__main__":
    main()
