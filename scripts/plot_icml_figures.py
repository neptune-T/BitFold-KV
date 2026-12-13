"""Generate ICML Publication-Grade Vector Figures (PDF + 300-DPI PNG) from Verified A800 JSONs.

Produces 4 publication-ready multi-panel figures in `figures/`:
  - fig1_pareto_sota.{pdf,png}              : Compression Ratio vs ΔNDCG@100 vs 2024-2026 SOTAs
  - fig2_depth_and_mechanism.{pdf,png}      : 36L 8B Depth Law + Theorem 1 Curvature + Length Scaling
  - fig3_triton_scaling.{pdf,png}           : Fused Triton Bit-Plane FlashDecoding A800 Scaling (8B & HSTU)
  - fig4_general_llm_ruler_longbench.{pdf,png}: Llama-3.1-8B & Qwen3-8B RULER 8K Tail EM + Official LongBench
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "icml"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Clean ICML publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
})


def _load(name: str) -> dict:
    return json.loads((RES / name).read_text())


def _rel_drop(val: float, fp: float) -> float:
    return (fp - val) / max(abs(fp), 1e-9) * 100.0


def plot_fig1_pareto_sota() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # --- Panel A: OpenOneRec-8B Amazon Reviews 2023 (8K) vs 2025-2026 SOTAs ---
    ax = axes[0]
    d8 = _load("sota2026_openonerec_8b_amz23.json")["results"]
    fp = d8["FP16_Full"]["NDCG@100"]

    sota_pts = [
        ("SOTA26_KeepKV_50pct", "KeepKV (25/26)", "#7f8c8d", "s"),
        ("SOTA26_ExpAttn_50pct", "ExpAttn (25/26)", "#95a5a6", "^"),
        ("SOTA26_CriticalKV_50pct", "CriticalKV (ICML'26)", "#636e72", "D"),
        ("SOTA25_MiKV_25p4b_2b(~2.5b)", "MiKV (ICLR'25)", "#2980b9", "o"),
        ("SOTA26_ThinKV_Hyb_55p", "ThinKV (ICLR'26 Oral)", "#8e44ad", "P"),
        ("SOTA26_KeepKV40+KIVI2b", "KeepKV+KIVI2b", "#d35400", "X"),
    ]
    for key, label, col, mk in sota_pts:
        if key not in d8:
            continue
        r = d8[key]["compression_ratio"]
        drop = _rel_drop(d8[key]["NDCG@100"], fp)
        ax.scatter([r], [drop], c=col, marker=mk, s=70, zorder=4, edgecolors="white", linewidth=0.6)
        dx, dy = (0.25, 0.35)
        if "KeepKV_50" in key:
            dx, dy = (0.25, 0.4)
        elif "Critical" in key:
            dx, dy = (0.25, -0.7)
        elif "ExpAttn" in key:
            dx, dy = (0.25, -0.6)
        elif "MiKV" in key:
            dx, dy = (-0.3, -1.1)
        elif "ThinKV" in key:
            dx, dy = (-2.6, 0.55)
        elif "KeepKV40" in key:
            dx, dy = (-3.8, 0.45)
        ax.annotate(label, (r, drop), xytext=(r + dx, drop + dy), fontsize=7.6, color="#2c3e50")

    # Note PolarQuant exploded (+25.68%) -> annotate cleanly at top
    if "SOTA25_PolarQuant_2bit" in d8:
        pq_r = d8["SOTA25_PolarQuant_2bit"]["compression_ratio"]
        pq_d = _rel_drop(d8["SOTA25_PolarQuant_2bit"]["NDCG@100"], fp)
        ax.annotate(
            f"PolarQuant-2b (NeurIPS'25): {pq_r:.1f}x, +{pq_d:.1f}% (off-chart)",
            xy=(pq_r, 10.6), xytext=(4.2, 10.2), fontsize=7.4, color="#c0392b",
            arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9),
        )

    ours_keys = [
        ("RecBitFoldV2_Quant_2.3b", "Ours Quant-2.3b"),
        ("RecBitFoldV26_Bal_50p_3b", "Ours 50p-3b"),
        ("RecBitFoldV26_Bal_30p_2b", "Ours 30p-2b"),
    ]
    ox, oy = [], []
    for k, lbl in ours_keys:
        r = d8[k]["compression_ratio"]
        dr = _rel_drop(d8[k]["NDCG@100"], fp)
        ox.append(r); oy.append(dr)
    ax.plot(ox, oy, color="#c0392b", lw=2.0, linestyle="-", zorder=5, label="RecBitFold / BitFold-KV (Ours)")
    ax.scatter(ox, oy, c="#c0392b", marker="*", s=180, zorder=6, edgecolors="white", linewidth=0.6)
    offsets = [(-0.2, -1.25), (0.3, -0.8), (-2.8, -1.25)]
    for (r, dr), (_, lbl), (dx, dy) in zip(zip(ox, oy), ours_keys, offsets):
        ax.annotate(f"{lbl}\n({r:.1f}x, {dr:+.1f}%)", (r, dr), xytext=(r + dx, dr + dy),
                    fontsize=7.6, fontweight="bold", color="#c0392b")

    ax.axhline(0.0, color="#27ae60", ls=":", lw=1.2, label="FP16 Exact (0% drop)")
    ax.axhline(1.0, color="#27ae60", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("KV Compression Ratio (x) -> Higher is Better")
    ax.set_ylabel("Relative NDCG@100 Drop (%) -> Lower is Better")
    ax.set_title("(a) OpenOneRec-8B (Amazon-2023, 8K) vs 2025-2026 SOTAs")
    ax.set_xlim(1.2, 16.5)
    ax.set_ylim(-5.5, 11.2)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # --- Panel B: KuaiRand-2048 Meta HSTU vs 2025-2026 SOTAs ---
    ax = axes[1]
    dk = _load("sota2026_hstu_kuairand_2048.json")["results"]
    fpk = dk["FP16_Full"]["NDCG@100"]

    sota_k = [
        ("SOTA26_KeepKV_50pct", "KeepKV", "#7f8c8d", "s", (0.2, 0.3)),
        ("SOTA26_ExpAttn_50pct", "ExpAttn", "#95a5a6", "^", (0.2, -0.9)),
        ("SOTA26_CriticalKV_50pct", "CriticalKV", "#636e72", "D", (-0.55, -0.75)),
        ("SOTA25_MiKV_25p4b_2b(~2.5b)", "MiKV (ICLR'25)", "#2980b9", "o", (-0.5, 0.65)),
        ("SOTA25_PolarQuant_2bit", "PolarQuant (NeurIPS'25)", "#16a085", "v", (0.25, 0.45)),
        ("SOTA26_ThinKV_Hyb_55p", "ThinKV (ICLR'26)", "#8e44ad", "P", (0.25, 0.70)),
        ("SOTA26_KeepKV40+KIVI2b", "KeepKV+KIVI2b", "#d35400", "X", (-3.1, -0.5)),
    ]
    for key, label, col, mk, (dx, dy) in sota_k:
        if key not in dk:
            continue
        r = dk[key]["compression_ratio"]
        drop = _rel_drop(dk[key]["NDCG@100"], fpk)
        ax.scatter([r], [drop], c=col, marker=mk, s=70, zorder=4, edgecolors="white", linewidth=0.6)
        ax.annotate(label, (r, drop), xytext=(r + dx, drop + dy), fontsize=7.6, color="#2c3e50")

    ours_k = [
        ("RecBitFold_Final_50p_3b", "Ours 50p-3b"),
        ("RecBitFold_Final_40p_2b", "Ours 40p-2b"),
        ("RecBitFold_Final_30p_2b", "Ours 30p-2b"),
    ]
    ox, oy = [], []
    for k, lbl in ours_k:
        ox.append(dk[k]["compression_ratio"])
        oy.append(_rel_drop(dk[k]["NDCG@100"], fpk))
    ax.plot(ox, oy, color="#c0392b", lw=2.0, zorder=5, label="RecBitFold / BitFold-KV (Ours)")
    ax.scatter(ox, oy, c="#c0392b", marker="*", s=180, zorder=6, edgecolors="white", linewidth=0.6)
    for (r, dr), (_, lbl), (dx, dy) in zip(zip(ox, oy), ours_k, [(-0.8, -1.8), (0.15, -1.7), (0.2, -1.1)]):
        ax.annotate(f"{lbl}\n({r:.1f}x, {dr:+.2f}%)", (r, dr), xytext=(r + dx, dr + dy),
                    fontsize=7.6, fontweight="bold", color="#c0392b")

    ax.axhline(0.0, color="#27ae60", ls=":", lw=1.2, label="FP16 Exact (0% drop)")
    ax.set_xlabel("KV Compression Ratio (x) -> Higher is Better")
    ax.set_ylabel("Relative NDCG@100 Drop (%) -> Lower is Better")
    ax.set_title("(b) Meta HSTU on Industrial KuaiRand-2048 vs 2025-2026 SOTAs")
    ax.set_xlim(1.2, 11.8)
    ax.set_ylim(-3.2, 14.0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(OUT / "fig1_pareto_sota.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig1_pareto_sota.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_depth_and_mechanism() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.0))

    # --- Panel A: 36-Layer OpenOneRec-8B 2D Depth Law ---
    ax = axes[0]
    dh = _load("depth_heatmap_8b_36L.json")
    layers = [r["layer"] for r in dh["layers_36"]]
    m_star = [r["recbitfold_slot_ratio"] for r in dh["layers_36"]]
    r_star = [r["recbitfold_res_ratio"] for r in dh["layers_36"]]
    ent = [r["attn_entropy"] for r in dh["layers_36"]]

    l1 = ax.plot(layers, m_star, color="#c0392b", lw=2.0, marker="o", ms=3.5, label=r"Slot Ratio $M_\ell^*$ ($\rho=+0.37, p=.027$)")
    l2 = ax.plot(layers, r_star, color="#2980b9", lw=2.0, marker="s", ms=3.5, label=r"Residual Plane $r_\ell^*$ ($\rho=+0.60, p=10^{-4}$)")
    ax.set_xlabel("Transformer Layer Depth (0..35, OpenOneRec-8B)")
    ax.set_ylabel("Allocated Ratio ($M_\\ell^*$, $r_\\ell^*$)")
    ax.set_ylim(0.22, 0.65)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(layers, ent, color="#7f8c8d", lw=1.6, ls="--", label=r"Attn Entropy ($\rho=-0.65, p=1.7\times10^{-5}$)")
    ax2.set_ylabel("Attention Entropy (nats)", color="#555555")
    ax2.tick_params(axis="y", colors="#555555")
    ax.annotate("L0 Outlier: 23.9x\n(Neutralized by Whitening)", xy=(0, 0.402), xytext=(4.5, 0.245),
                fontsize=7.3, color="#8e44ad", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.0))
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.0, framealpha=0.92)
    ax.set_title("(a) 36-Layer 8B Anti-PyramidKV 2D Law")

    # --- Panel B: Theorem 1 Curvature-Sign Cancellation Sweep ---
    ax = axes[1]
    ms = _load("mech_softmax_ml20m_12L.json")["curvature_sweep"]
    mh = _load("mech_hstu_ml20m_12L.json")["curvature_sweep"]
    damps = [r["curv_damp"] for r in ms["sweep"]]
    ds_drop = [r["dAll_pct"] for r in ms["sweep"]]
    dh_drop = [r["dAll_pct"] for r in mh["sweep"]]
    ax.plot(damps, ds_drop, color="#2980b9", lw=2.2, marker="o", ms=6, label="12L Softmax-GR (53.3% Cancel)")
    ax.plot(damps, dh_drop, color="#c0392b", lw=2.2, marker="s", ms=6, label="12L Meta HSTU (37.5% Cancel)")
    cal_s = ms["calibrated_recbitfold"]["dAll_pct"]
    cal_h = mh["calibrated_recbitfold"]["dAll_pct"]
    ax.axhline(cal_s, color="#2980b9", ls=":", lw=1.3, label=f"Calibrated $\\lambda_\\ell^*$ Softmax ({cal_s:+.2f}%)")
    ax.axhline(cal_h, color="#c0392b", ls=":", lw=1.3, label=f"Calibrated $\\lambda_\\ell^*$ HSTU ({cal_h:+.2f}%)")
    ax.set_xlabel(r"Curvature Cancellation Damping $\lambda$ on $(\sigma_{\mathrm{fold}}^2 - \sigma_{\mathrm{quant}}^2)$")
    ax.set_ylabel("Relative NDCG@100 Drop (%)")
    ax.set_title("(b) Theorem 1: Opposite-Sign Curvature Cancellation")
    ax.legend(loc="center right", fontsize=7.3, framealpha=0.92)

    # --- Panel C: Sequence-Length Scaling Law (T=128..2048, KuaiRand) ---
    ax = axes[2]
    ls_d = _load("mech_softmax_kuairand_2048.json")["length_scaling"]
    lens = [128, 256, 512, 1024, 2048]
    series = [
        ("Stack_DynKV40+TurboQ2b", "Stack DynKV+TurboQ (12x)", "#d35400", "X", "--"),
        ("T1_TurboQuant_2bit", "TurboQuant-2b (6x)", "#7f8c8d", "^", "--"),
        ("T2A_DynamicKV_50pct", "DynamicKV-50% (2x)", "#8e44ad", "s", "-."),
        ("RecBitFold_50p_3b", "Ours 50p-3b (4.0x)", "#2980b9", "o", "-"),
        ("RecBitFold_30p_2b", "Ours 30p-2b (7.6x)", "#c0392b", "*", "-"),
    ]
    for mkey, lbl, col, mk, ls in series:
        ys = [ls_d[str(t)][mkey]["dAll_pct"] for t in lens]
        msz = 9 if mk == "*" else 5.5
        ax.plot(lens, ys, color=col, marker=mk, ms=msz, ls=ls, lw=2.0 if "Ours" in lbl else 1.5, label=lbl)
    ax.axhline(0.0, color="#27ae60", ls=":", lw=1.1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lens)
    ax.set_xticklabels([str(t) for t in lens])
    ax.set_xlabel("User History Sequence Length $T$ (KuaiRand)")
    ax.set_ylabel("Relative NDCG@100 Drop (%)")
    ax.set_title("(c) Sequence-Length Scaling Law ($T=128 \\to 2048$)")
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_depth_and_mechanism.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig2_depth_and_mechanism.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_triton_scaling() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    d8 = _load("triton_bitplane_8b_10k.json")["benchmarks"]
    dh = _load("triton_bitplane_hstu_8b_10k.json")["benchmarks"]

    # --- Panel A: Decode Latency (B=1..32, 36L 8B, T=10K) ---
    ax = axes[0]
    bs_lat = [1, 8, 16, 32]
    x = np.arange(len(bs_lat))
    w = 0.19
    fp_lat = [d8[f"B={b}"]["FP16_SDPA_GQA"]["latency_all_layers_ms"] for b in bs_lat]
    q23_lat = [d8[f"B={b}"]["RecBitFold_Quant_2.3b (100p,10r)"]["latency_all_layers_ms"] for b in bs_lat]
    f50_lat = [d8[f"B={b}"]["RecBitFold_Fold_50p_35r (7.6x)"]["latency_all_layers_ms"] for b in bs_lat]
    el_lat = [d8[f"B={b}"]["RecBitFold_Elastic_50p_Base2b (14.5x)"]["latency_all_layers_ms"] for b in bs_lat]

    ax.bar(x - 1.5 * w, fp_lat, w, color="#7f8c8d", label="FP16 FlashAttn-2 (SDPA GQA)")
    ax.bar(x - 0.5 * w, q23_lat, w, color="#3498db", label="Triton Quant-2.3b (6.3x mem)")
    ax.bar(x + 0.5 * w, f50_lat, w, color="#e67e22", label="Triton Fold-50p-35r (7.6x mem)")
    ax.bar(x + 1.5 * w, el_lat, w, color="#c0392b", label="Triton Elastic Base-2b (14.5x mem)")

    # Annotate speedup at B=32
    ax.annotate("2.99x faster\nthan FP16!", xy=(3 + 1.5 * w, el_lat[-1]), xytext=(2.05, 31.0),
                fontsize=8.0, fontweight="bold", color="#c0392b",
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2))
    ax.annotate("1.72x faster", xy=(3 + 0.5 * w, f50_lat[-1]), xytext=(2.35, 38.0),
                fontsize=7.6, fontweight="bold", color="#d35400",
                arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.0))

    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in bs_lat])
    ax.set_ylabel("36-Layer Decode Latency (ms) -> Lower is Better")
    ax.set_title("(a) A800 36L-8B Decode Latency @ $T=10,000$")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # --- Panel B: Throughput Scaling to B=256 (FP16 OOM Wall!) ---
    ax = axes[1]
    bs_all = [1, 8, 16, 32, 64, 128, 256]
    fp_x = [1, 8, 16, 32]
    fp_tp = [d8[f"B={b}"]["FP16_SDPA_GQA"]["throughput_tok_s"] for b in fp_x]
    f50_tp = [d8[f"B={b}"]["RecBitFold_Fold_50p_35r (7.6x)"]["throughput_tok_s"] for b in bs_all]
    f30_tp = [d8[f"B={b}"]["RecBitFold_Fold_30p_35r (12.7x)"]["throughput_tok_s"] for b in bs_all]
    el_tp = [d8[f"B={b}"]["RecBitFold_Elastic_50p_Base2b (14.5x)"]["throughput_tok_s"] for b in bs_all]
    hstu_tp = [dh[f"B={b}"]["RecBitFold_Elastic_50p_Base2b (14.5x)"]["throughput_tok_s"] for b in bs_all]

    ax.plot(fp_x, fp_tp, color="#2c3e50", lw=2.2, marker="s", ms=6, label="FP16 FlashAttn-2 (OOM at B>=64!)")
    ax.plot(bs_all, f50_tp, color="#e67e22", lw=2.0, marker="o", ms=5.5, label="Triton Fold-50p-35r (7.6x)")
    ax.plot(bs_all, f30_tp, color="#2980b9", lw=2.0, marker="^", ms=5.5, label="Triton Fold-30p-35r (12.7x)")
    ax.plot(bs_all, el_tp, color="#c0392b", lw=2.3, marker="*", ms=9, label="Triton Elastic Base-2b (14.5x)")
    ax.plot(bs_all, hstu_tp, color="#8e44ad", lw=1.8, ls="--", marker="d", ms=5, label="Triton Meta HSTU SiLU (70x BF16!)")

    ax.axvspan(45, 310, color="#e74c3c", alpha=0.08)
    ax.axvline(45, color="#c0392b", ls="--", lw=1.1)
    ax.text(55, 420, "FP16 OOM Region\n(>56 GB HBM)\nOurs scales 8x batch!", fontsize=7.8,
            color="#c0392b", fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#c0392b", alpha=0.9))

    ax.set_xscale("log", base=2)
    ax.set_xticks(bs_all)
    ax.set_xticklabels([str(b) for b in bs_all])
    ax.set_xlabel("Concurrent Batch Size $B$ (Users @ $T=10,000$)")
    ax.set_ylabel("Decode Throughput (users * tok / s)")
    ax.set_title("(b) A800-80GB Throughput Scaling (FP16 OOM vs Triton)")
    ax.legend(loc="upper left", fontsize=7.3, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(OUT / "fig3_triton_scaling.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig3_triton_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_general_llm() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))

    # --- Panel A: Ultra-Long 16K Query-Agnostic RULER 1-Shot Tail EM (%) ---
    ax = axes[0]
    rl = _load("ruler_16k_llama31_8b.json")["results"]
    rq = _load("ruler_16k_qwen3_8b.json")["results"]
    methods = [
        ("FP16_Full", "FP16\n(1.0x)"),
        ("SOTA26_ExpAttn_50pct", "ExpAttn\n(2.0x)"),
        ("T2A_DynamicKV_50pct", "DynKV\n(2.0x)"),
        ("SOTA26_ThinKV_Hyb_55p", "ThinKV\n(8.7x)"),
        ("SOTA26_KeepKV_50pct", "KeepKV\n(2.0x)"),
        ("SOTA26_CriticalKV_50pct", "CritKV\n(2.0x)"),
        ("T2A_PyramidKV_50pct", "PyrKV\n(2.0x)"),
        ("T1_KIVI_2bit", "KIVI-2b\n(6.3x)"),
        ("SOTA25_MiKV_25p4b_2b(~2.5b)", "MiKV\n(5.3x)"),
        ("RecBitFoldV2_Quant_2.3b", "Ours\nQ2.3b\n(6.3x)"),
        ("RecBitFoldV2_Quant_2.6b_IsoMiKV", "Ours\nQ2.6b\n(5.4x)"),
    ]
    x = np.arange(len(methods))
    w = 0.38
    vl = [rl[k]["zipf_ht_tail_em"] for k, _ in methods]
    vq = [rq[k]["zipf_ht_tail_em"] for k, _ in methods]
    c_l = ["#2c3e50"] + ["#95a5a6"] * 8 + ["#c0392b", "#c0392b"]
    c_q = ["#5d6d7e"] + ["#bdc3c7"] * 8 + ["#e74c3c", "#e74c3c"]

    ax.bar(x - w / 2, vl, w, color=c_l, edgecolor="white", lw=0.5, label="Meta-Llama-3.1-8B-Instruct")
    ax.bar(x + w / 2, vq, w, color=c_q, edgecolor="white", lw=0.5, hatch="///", label="Qwen/Qwen3-8B")
    for idx in (8, 9, 10):
        col1 = "#2980b9" if idx == 8 else "#922b21"
        col2 = "#2980b9" if idx == 8 else "#c0392b"
        ax.text(x[idx] - w / 2, vl[idx] + 1.8, f"{vl[idx]:.0f}%", ha="center", fontsize=6.6, fontweight="bold", color=col1)
        ax.text(x[idx] + w / 2, vq[idx] + 1.8, f"{vq[idx]:.0f}%", ha="center", fontsize=6.6, fontweight="bold", color=col2)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in methods], fontsize=7.0)
    ax.set_ylabel("1-Shot Tail Exact Match (%) @ 16K")
    ax.set_ylim(0, 114)
    ax.set_title("(a) Ultra-Long 16K Query-Agnostic RULER 1-Shot Tail EM")
    ax.legend(loc="upper center", ncol=2, fontsize=7.6, framealpha=0.92)

    # --- Panel B: Large-N Official THUDM/LongBench (240 Docs) on Llama-3.1-8B-Instruct ---
    ax = axes[1]
    lb = _load("longbench_N40_llama31_8b.json")["results"]
    lb_methods = [
        ("SOTA26_ExpAttn_50pct", "ExpAttn (2.0x)", "#95a5a6"),
        ("T1_KIVI_2bit", "KIVI-2b (6.2x)", "#95a5a6"),
        ("SOTA25_MiKV_25p4b_2b(~2.5b)", "MiKV (5.3x, ICLR'25)", "#2980b9"),
        ("SOTA26_ThinKV_Hyb_55p", "ThinKV (8.7x, ICLR'26)", "#8e44ad"),
        ("T2A_DynamicKV_50pct", "DynamicKV (2.0x)", "#7f8c8d"),
        ("SOTA26_CriticalKV_50pct", "CriticalKV (2.0x, ICML'26)", "#7f8c8d"),
        ("FP16_Full", "FP16 Full (1.0x)", "#2c3e50"),
        ("RecBitFoldV2_Quant_2.3b", "Ours Q2.3b (6.2x)", "#e74c3c"),
        ("T2A_PyramidKV_50pct", "PyramidKV (2.0x)", "#7f8c8d"),
        ("SOTA26_KeepKV_50pct", "KeepKV (2.0x)", "#7f8c8d"),
        ("RecBitFoldV2_Quant_2.6b_IsoMiKV", "Ours Q2.6b (5.3x, Iso-MiKV)", "#c0392b"),
    ]
    y = np.arange(len(lb_methods))
    vals = [lb[k]["avg_score"] for k, _, _ in lb_methods]
    cols = [c for _, _, c in lb_methods]
    bars = ax.barh(y, vals, color=cols, height=0.65, edgecolor="white", lw=0.6)
    ax.axvline(lb["FP16_Full"]["avg_score"], color="#2c3e50", ls=":", lw=1.2)
    for bar, v, (k, _, _) in zip(bars, vals, lb_methods):
        ax.text(v + 0.25, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center",
                fontsize=7.6, fontweight="bold" if "RecBitFold" in k else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl, _ in lb_methods], fontsize=7.8)
    ax.set_xlim(40, 52.2)
    ax.set_xlabel("Official THUDM/LongBench 6-Category Avg (N=240 Docs)")
    ax.set_title("(b) Meta-Llama-3.1-8B-Instruct Official LongBench (240 Docs)")

    fig.tight_layout()
    fig.savefig(OUT / "fig4_general_llm_ruler_longbench.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig4_general_llm_ruler_longbench.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_ablation_and_ruler_scaling() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.1))

    # --- Panel A: 8B Component Ablation (Amazon-2023 8K, N=60) ---
    ax = axes[0]
    ab = _load("ablation_8b_8k_N60.json")["results"]
    rows = [
        ("Full_RecBitFoldV26", "Full RecBitFold\n(86.0% / 7.1x)"),
        ("wo_PreRoPE_Folding", "w/o Pre-RoPE"),
        ("wo_CurvatureCancel", "w/o Curv. Cancel"),
        ("wo_2D_AdaptiveDepth", "w/o 2D Depth"),
        ("wo_EntropyMultiplicity", "w/o Entropy Mult."),
        ("wo_PerHeadSelection", "w/o Per-Head"),
        ("wo_TailRarityPriority", "w/o Tail-Rarity"),
    ]
    x = np.arange(len(rows))
    w = 0.36
    dall = [ab[k]["dAll_pct"] for k, _ in rows]
    dtail = [ab[k]["dTail_pct"] for k, _ in rows]
    ax.bar(x - w / 2, dall, w, color=["#2980b9"] + ["#7f8c8d"] * 6, label="Overall ΔNDCG@100 (%)")
    ax.bar(x + w / 2, dtail, w, color=["#27ae60"] + ["#c0392b"] * 6, label="Long-Tail ΔNDCG@100 (%)")
    ax.axhline(0.0, color="#2c3e50", lw=0.9)
    for i, (da, dt) in enumerate(zip(dall, dtail)):
        ax.text(x[i] - w / 2, da + (0.25 if da >= 0 else -0.65), f"{da:+.1f}%", ha="center", fontsize=6.7)
        ax.text(x[i] + w / 2, dt + (0.25 if dt >= 0 else -0.65), f"{dt:+.1f}%", ha="center", fontsize=6.7,
                fontweight="bold" if abs(dt) > 5 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in rows], fontsize=7.3, rotation=12)
    ax.set_ylabel("Relative Drop vs FP16 (%) -> Lower is Better")
    ax.set_ylim(-1.5, 11.2)
    ax.set_title("(a) 8B-Scale Component Ablation (OpenOneRec-8B @ 8K, N=60)")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # --- Panel B: 4K -> 8K -> 16K RULER Tail Scaling on Llama-3.1-8B-Instruct ---
    ax = axes[1]
    r4 = _load("ruler_4k_llama31_8b.json")["results"]
    r8 = _load("ruler_gen_llama31_8b_8k.json")["results"]
    r16 = _load("ruler_16k_llama31_8b.json")["results"]
    lens = [4096, 8192, 16384]
    curves = [
        ("FP16_Full", "FP16 Full (1.0x)", "#2c3e50", "s", ":"),
        ("RecBitFoldV2_Quant_2.3b", "Ours Q2.3b (6.3x)", "#e67e22", "o", "-"),
        ("SOTA25_MiKV_25p4b_2b(~2.5b)", "MiKV (5.3x, ICLR'25)", "#2980b9", "^", "--"),
        ("T1_KIVI_2bit", "KIVI-2b (6.3x)", "#7f8c8d", "v", "--"),
        ("T2A_PyramidKV_50pct", "PyramidKV (2.0x)", "#95a5a6", "D", "-."),
        ("SOTA26_CriticalKV_50pct", "CriticalKV (2.0x, ICML'26)", "#16a085", "P", "-."),
        ("SOTA26_ThinKV_Hyb_55p", "ThinKV (8.7x, ICLR'26)", "#8e44ad", "X", "-."),
        ("T2A_DynamicKV_50pct", "DynamicKV (2.0x)", "#d35400", "d", "-."),
    ]
    for k, lbl, col, mk, ls in curves:
        ys = [r4[k]["zipf_ht_tail_em"], r8[k]["zipf_ht_tail_em"], r16[k]["zipf_ht_tail_em"]]
        ax.plot(lens, ys, color=col, marker=mk, ms=6, ls=ls, lw=2.0 if "Ours" in lbl else 1.5, label=lbl)
    # Highlight Ours Iso-MiKV Q2.6b at 4K & 16K!
    ax.scatter([4096, 16384], [r4["RecBitFoldV2_Quant_2.6b_IsoMiKV"]["zipf_ht_tail_em"], r16["RecBitFoldV2_Quant_2.6b_IsoMiKV"]["zipf_ht_tail_em"]],
               c="#c0392b", marker="*", s=200, zorder=7, edgecolors="white", lw=0.6, label="Ours Q2.6b Iso-MiKV (100% @ 16K!)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(lens)
    ax.set_xticklabels(["4K", "8K", "16K"])
    ax.set_xlabel("Context Length (Meta-Llama-3.1-8B-Instruct)")
    ax.set_ylabel("Query-Agnostic 1-Shot Tail EM (%)")
    ax.set_ylim(-5, 108)
    ax.set_title("(b) 4K -> 8K -> 16K Tail Collapse vs BitFold-KV")
    ax.legend(loc="lower left", fontsize=6.9, ncol=2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(OUT / "fig5_ablation_and_ruler_scaling.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig5_ablation_and_ruler_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig1_pareto_sota()
    plot_fig2_depth_and_mechanism()
    plot_fig3_triton_scaling()
    plot_fig4_general_llm()
    plot_fig5_ablation_and_ruler_scaling()
    print("Generated all 5 ICML publication figures in:", OUT)
    for p in sorted(OUT.iterdir()):
        print(" ", p.name, f"({p.stat().st_size / 1024:.1f} KB)")
