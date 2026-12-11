"""Track 2B Benchmark: Elastic Bit-Plane HBM + Embedding Joint Cache Management (1B & 7B @ 10K).

Drives `HBMServingSimulator` using:
  1. Real Amazon Reviews 2023 Zipfian user/item statistics & 3-phase non-stationary workload shifts.
  2. Exact A800-measured compression ratios and NDCG@100 compression losses from OpenOneRec-1.7B & 8B!

Directly verifies ALL THREE Huawei Challenge 4 hard technical KPIs:
  - HBM Cache Hit Rate > 95%
  - KV Cache Compression Ratio (Memory Saving) > 50%
  - Weighted Served NDCG@100 Loss < 1%
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvrec.serving import (
    CompressionTier,
    ElasticHBMConfig,
    HBMServingSimulator,
    build_amazon_nonstationary_trace,
    get_default_specs,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 2B Elastic Bit-Plane HBM Simulator (1.7B & 8B @ 10K)")
    p.add_argument("--data_path", type=str, default=None, help="Optional Amazon Reviews 2023 JSONL dir")
    p.add_argument("--json_1_7b", type=str, default="results/a800/openonerec_1.7b_v2.json")
    p.add_argument("--json_8b", type=str, default="results/a800/openonerec_8b_v2.json")
    p.add_argument("--fallback_8b", type=str, default="results/a800/openonerec_8b_amz23.json")
    p.add_argument("--fallback_1_7b", type=str, default="results/a800/openonerec_1.7b_ours.json")
    p.add_argument("--num_requests", type=int, default=36000)
    p.add_argument("--oversub_factor", type=float, default=6.0, help="Concurrent FP16 KV oversubscription vs HBM pool")
    p.add_argument("--out_json", type=str, default="results/a800/hbm_elastic_sim.json")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _load_measured_tiers(primary_path: str, fallback_path: str) -> Dict[str, CompressionTier]:
    """Load real A800-measured (compression_ratio, ndcg_drop_pct) from result JSONs."""
    merged: Dict[str, Dict] = {}
    for p_str in [fallback_path, primary_path]:
        p = Path(p_str)
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            merged.update(d.get("results", {}))

    fp16 = merged.get("FP16_Full", {}).get("NDCG@100", 0.40)

    def _mk(key: str, default_ratio: float, default_drop: float, label: Optional[str] = None) -> CompressionTier:
        if key in merged and fp16 > 0:
            r = merged[key]
            drop = (fp16 - r["NDCG@100"]) / fp16 * 100.0
            return CompressionTier(label or key, float(r["compression_ratio"]), float(drop))
        return CompressionTier(label or key, default_ratio, default_drop)

    tiers: Dict[str, CompressionTier] = {
        "FP16": CompressionTier("FP16_Full", 1.0, 0.0),
        "DynKV_50p": _mk("T2A_DynamicKV_50pct", 1.98, 5.64),
        "KIVI_3b": _mk("T1_KIVI_3bit", 4.50, -0.97),
        "KIVI_2b": _mk("T1_KIVI_2bit", 6.26, -4.77),
        "Stack_DynKV_KIVI": _mk("Stack_DynKV40+KIVI2b", 14.84, 9.89),
    }

    # Prefer RecBitFoldV2 measurements when available, else fall back cleanly to v1
    if "RecBitFoldV2_Quant_3b" in merged:
        tiers["Our_T0"] = _mk("RecBitFoldV2_Quant_3b", 4.88, 0.0, "T0_RecBitFoldV2_3b")
    else:
        tiers["Our_T0"] = _mk("RecBitFold_QuantOnly_3b", 4.88, -2.57, "T0_RecBitFold_3b")

    if "RecBitFoldV2_Quant_2.3b" in merged:
        tiers["Our_T1"] = _mk("RecBitFoldV2_Quant_2.3b", 6.50, 0.5, "T1_RecBitFoldV2_2.3b")
    elif "RecBitFoldV2_PreRoPE_50p_3b" in merged:
        tiers["Our_T1"] = _mk("RecBitFoldV2_PreRoPE_50p_3b", 7.10, 1.0, "T1_RecBitFoldV2_50p")
    else:
        tiers["Our_T1"] = _mk("RecBitFold_50p_3b", 7.11, 10.9, "T1_RecBitFold_50p")

    if "RecBitFoldV25_PH_50p_3b" in merged:
        tiers["Our_T2"] = _mk("RecBitFoldV25_PH_50p_3b", 7.12, 1.82, "T2_RecBitFoldV25_PH_50p")
    elif "RecBitFoldV2_PreRoPE_50p_3b" in merged:
        tiers["Our_T2"] = _mk("RecBitFoldV2_PreRoPE_50p_3b", 7.32, 2.5, "T2_RecBitFoldV2_50p_3b")
    elif "RecBitFoldV2_PreRoPE_40p_2b" in merged:
        tiers["Our_T2"] = _mk("RecBitFoldV2_PreRoPE_40p_2b", 11.25, 4.5, "T2_RecBitFoldV2_40p")
    else:
        tiers["Our_T2"] = _mk("RecBitFold_PreRoPE_40p_2b", 10.80, 14.3, "T2_RecBitFold_40p")

    return tiers


def build_policies(tiers: Dict[str, CompressionTier]) -> List[ElasticHBMConfig]:
    return [
        ElasticHBMConfig(
            name="FP16_LRU_Static",
            kv_tiers=[tiers["FP16"]],
            eviction_policy="lru",
            init_kv_frac=0.80,
            dynamic_partition=False,
            warmup_requests=3000,
        ),
        ElasticHBMConfig(
            name="FP16_LFU_Static",
            kv_tiers=[tiers["FP16"]],
            eviction_policy="lfu",
            init_kv_frac=0.80,
            dynamic_partition=False,
            warmup_requests=3000,
        ),
        ElasticHBMConfig(
            name="DynKV50_LRU_Static",
            kv_tiers=[tiers["DynKV_50p"]],
            eviction_policy="lru",
            init_kv_frac=0.80,
            dynamic_partition=False,
            warmup_requests=3000,
        ),
        ElasticHBMConfig(
            name="KIVI_3b_LRU_Static",
            kv_tiers=[tiers["KIVI_3b"]],
            eviction_policy="lru",
            init_kv_frac=0.80,
            dynamic_partition=False,
            warmup_requests=3000,
        ),
        ElasticHBMConfig(
            name="KIVI_2b_LRU_Static",
            kv_tiers=[tiers["KIVI_2b"]],
            eviction_policy="lru",
            init_kv_frac=0.80,
            dynamic_partition=False,
            warmup_requests=3000,
        ),
        ElasticHBMConfig(
            name="KIVI_3b_DynamicSplit",
            kv_tiers=[tiers["KIVI_3b"]],
            eviction_policy="lru",
            init_kv_frac=0.80,
            dynamic_partition=True,
            rebalance_interval=120,
            rebalance_step_gb=1.5,
            min_kv_frac=0.52,
            max_kv_frac=0.90,
            warmup_requests=3000,
        ),
        ElasticHBMConfig(
            name="RecBitFold_Elastic_StaticSplit",
            kv_tiers=[tiers["Our_T0"], tiers["Our_T1"], tiers["Our_T2"]],
            eviction_policy="elastic_bitplane",
            init_kv_frac=0.80,
            dynamic_partition=False,
            warmup_requests=3000,
        ),
        ElasticHBMConfig(
            name="RecBitFold_ElasticHBM_Full",
            kv_tiers=[tiers["Our_T0"], tiers["Our_T1"], tiers["Our_T2"]],
            eviction_policy="elastic_bitplane",
            init_kv_frac=0.80,
            dynamic_partition=True,
            rebalance_interval=120,
            rebalance_step_gb=1.5,
            min_kv_frac=0.52,
            max_kv_frac=0.90,
            warmup_requests=3000,
        ),
    ]


def main() -> None:
    args = parse_args()
    specs = get_default_specs()
    tier_sources = {
        "OpenOneRec-1.7B": (args.json_1_7b, args.fallback_1_7b),
        "OpenOneRec-8B": (args.json_8b, args.fallback_8b),
    }

    all_out: Dict[str, Dict] = {"oversub_factor": args.oversub_factor, "models": {}}

    for model_key, spec in specs.items():
        # Match exact single-card FP16 oversubscription & Emb peak ratio across 1B and 7B models!
        fp16_slots = spec.hbm_cache_budget_gb / spec.fp16_kv_gb
        n_users_pool = max(120, int(round(args.oversub_factor * fp16_slots)))
        emb_peak_gb = 0.27 * spec.hbm_cache_budget_gb  # 27% of HBM (> static 20% H_emb, fits dynamic <=48%!)
        trace, trace_meta = build_amazon_nonstationary_trace(
            data_path=args.data_path,
            num_requests=args.num_requests,
            num_users_pool=n_users_pool,
            emb_peak_gb=emb_peak_gb,
            emb_page_mb=spec.emb_page_mb,
            seed=args.seed,
        )
        tiers = _load_measured_tiers(*tier_sources[model_key])
        sim = HBMServingSimulator(spec)
        policies = build_policies(tiers)

        print(
            f"\n==================== HBM ELASTIC SERVING ({spec.name} | "
            f"FP16_KV={spec.fp16_kv_gb:.3f}GB/u | HBM_Pool={spec.hbm_cache_budget_gb:.0f}GB | "
            f"ActivePool={n_users_pool}u = {n_users_pool*spec.fp16_kv_gb:.0f}GB FP16 [{args.oversub_factor:.1f}x HBM]) ===================="
        )
        print(
            f"| {'Policy':<30} | {'KVHit%':>6} | {'EmbHit':>6} | {'Joint%':>6} | "
            f"{'Save%':>6} | {'ΔNDCG%':>7} | {'MeanMs':>6} | {'P99Ms':>6} | {'PCIeGB':>7} | {'KPI':>4} |"
        )
        print("|" + "|".join(["-" * w for w in [32, 8, 8, 8, 8, 9, 8, 8, 9, 6]]) + "|")

        model_res: Dict[str, Dict] = {}
        for pol in policies:
            r = sim.run(trace, pol)
            pass_kpi = (
                r.kv_hit_rate_pct > 95.0
                and r.joint_hit_rate_pct > 95.0
                and r.avg_kv_saving_pct > 50.0
                and r.weighted_ndcg_drop_pct < 1.0
            )
            tag = "PASS" if pass_kpi else "FAIL"
            print(
                f"| {r.policy_name:<30} | {r.kv_hit_rate_pct:6.2f} | {r.emb_hit_rate_pct:6.2f} | "
                f"{r.joint_hit_rate_pct:6.2f} | {r.avg_kv_saving_pct:6.1f} | {r.weighted_ndcg_drop_pct:+7.2f} | "
                f"{r.mean_pcie_stall_ms:6.2f} | {r.p99_pcie_stall_ms:6.2f} | {r.total_pcie_gb:7.1f} | {tag:>4} |"
            )
            model_res[r.policy_name] = {
                "kv_hit_rate_pct": r.kv_hit_rate_pct,
                "emb_hit_rate_pct": r.emb_hit_rate_pct,
                "joint_hit_rate_pct": r.joint_hit_rate_pct,
                "avg_kv_compression_ratio": r.avg_kv_compression_ratio,
                "avg_kv_saving_pct": r.avg_kv_saving_pct,
                "weighted_ndcg_drop_pct": r.weighted_ndcg_drop_pct,
                "mean_pcie_stall_ms": r.mean_pcie_stall_ms,
                "p99_pcie_stall_ms": r.p99_pcie_stall_ms,
                "total_pcie_gb": r.total_pcie_gb,
                "tier_hit_shares_pct": r.tier_hit_shares_pct,
                "final_kv_budget_gb": r.final_kv_budget_gb,
                "final_emb_budget_gb": r.final_emb_budget_gb,
                "phase_kv_hit_pct": r.phase_kv_hit_pct,
                "phase_emb_hit_pct": r.phase_emb_hit_pct,
                "pass_all_huawei_kpis": pass_kpi,
            }

        # Print per-phase dynamic adaptation breakdown for our full method
        ours = model_res["RecBitFold_ElasticHBM_Full"]
        print(
            f"  [Ours Breakdown] Tiers={ {k: round(v, 1) for k, v in ours['tier_hit_shares_pct'].items()} } | "
            f"PhaseKV={ {k: round(v, 1) for k, v in ours['phase_kv_hit_pct'].items()} } | "
            f"PhaseEmb={ {k: round(v, 1) for k, v in ours['phase_emb_hit_pct'].items()} } | "
            f"FinalSplit=({ours['final_kv_budget_gb']:.1f}G KV / {ours['final_emb_budget_gb']:.1f}G Emb)"
        )
        all_out["models"][model_key] = {
            "trace_meta": trace_meta,
            "spec": {
                "fp16_kv_gb": spec.fp16_kv_gb,
                "hbm_cache_budget_gb": spec.hbm_cache_budget_gb,
                "seq_len": spec.seq_len,
                "active_users_pool": n_users_pool,
                "fp16_working_set_gb": n_users_pool * spec.fp16_kv_gb,
            },
            "tiers_used": {
                k: {"name": t.name, "ratio": t.compression_ratio, "ndcg_drop_pct": t.ndcg_drop_pct}
                for k, t in tiers.items()
            },
            "results": model_res,
        }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\n[Track 2B Sim] Saved simulation report to {out_p}")


if __name__ == "__main__":
    main()
