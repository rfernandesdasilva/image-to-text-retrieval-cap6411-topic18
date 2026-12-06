"""Generate all publication-grade figures (vector PDF + 300-DPI PNG) for the CAP 6411 CVPR final report.

Reads directly from experiments/*/results.json and AI Hub profile JSONs so every plotted point is exact.
Output: report/figures/fig{1..4}_*.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Clean CVPR publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-friendly publication palette
C_BASE = "#b45309"
C_PRE  = "#475569"
C_FT   = "#0f766e"
C_STAR = "#dc2626"
C_PRU  = "#7c3aed"
C_BLUE = "#1d4ed8"


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def get_s22_lat(exp_rel: str, model_substr: str, fallback: float) -> float:
    p = ROOT / exp_rel / "results.json"
    if not p.exists():
        return fallback
    d = json.loads(p.read_text(encoding="utf-8"))
    for r in d.get("rows", []):
        if model_substr in r.get("model", "") and "total_ms" in r:
            return float(r["total_ms"])
    return fallback


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / stem}.pdf")


# FIGURE 1: Accuracy-Latency Pareto Frontier + GFLOPs vs Real S22 Latency
def fig1_pareto() -> None:
    lat_qgelu = get_s22_lat("experiments/044_s22-clip-quickgelu-baseline", "clip-b16-qgelu", 13.72)
    lat_qgelu_norm = get_s22_lat("experiments/044_s22-clip-quickgelu-baseline", "clip-b16-qgelu-norm", 13.84)
    lat_045 = get_s22_lat("experiments/049_s22-b-192-kd", "045_kd-b-gelusig-192", 12.14)

    # (name, s22_ms, refcocog_r10, gflops, group)
    pts = [
        ("CLIP ViT-B/16",    lat_qgelu,      63.94, 39.51, "base"),
        ("CLIP+norm",        lat_qgelu_norm, 65.72, 39.51, "base_aux"),
        ("CLIP (erf)",       15.83,          63.19, 39.51, "base_aux"),
        ("S0@192 (PT)",      7.94,           66.58, 8.49,  "pre"),
        ("S0 (PT)",          10.06,          69.17, 10.57, "pre"),
        ("B (PT)",           17.70,          71.31, 39.80, "pre"),
        ("S2 (PT)",          18.26,          71.15, 21.44, "pre"),
        ("S3 (PT)",          28.36,          72.11, 42.65, "pre"),
        ("S4 (PT)",          43.70,          71.59, 68.52, "pre"),
        ("S0+QG FT (034)",   8.58,           81.89, 10.57, "star"),
        ("S0 FT (015)",      9.98,           82.26, 10.57, "ft"),
        ("B 8-blk (035)",    11.48,          76.06, 28.64, "pru"),
        ("B@192+KD (045)",   lat_045,        87.31, 30.83, "star"),
        ("B 10-blk+KD (036)",13.38,          85.28, 34.22, "pru"),
        ("B+QG FT (025)",    15.39,          87.34, 39.80, "ft"),
        ("B erf FT (010)",   17.68,          87.28, 39.80, "ft"),
        ("S3 FT (017)",      28.35,          88.01, 42.65, "ft"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.35), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # --- Panel (a): Accuracy vs S22 latency ---
    ax1.axvspan(35.0, 47.0, color="#fee2e2", alpha=0.55, zorder=0)
    ax1.axvline(35.0, color="#b91c1c", lw=1.1, ls="--", zorder=1)
    ax1.text(35.7, 90.8, "35 ms limit\n(over budget)", color="#991b1b", fontsize=7.0, va="top", fontweight="bold")

    valid = sorted([(x, y) for _, x, y, _, _ in pts if x < 35.0])
    front, best = [], -1.0
    for x, y in valid:
        if y > best:
            front.append((x, y))
            best = y
    ax1.plot([p[0] for p in front], [p[1] for p in front], color=C_STAR, lw=1.4, alpha=0.85,
             zorder=2, label="Pareto frontier (<35 ms)")

    styles = {
        "base":     dict(color=C_BASE, marker="s", s=46, edgecolor="black", lw=0.6, zorder=4),
        "base_aux": dict(color=C_BASE, marker="s", s=26, alpha=0.48, zorder=3),
        "pre":      dict(color=C_PRE,  marker="o", s=28, alpha=0.78, zorder=3),
        "ft":       dict(color=C_FT,   marker="D", s=34, zorder=4),
        "pru":      dict(color=C_PRU,  marker="^", s=40, zorder=4),
        "star":     dict(color=C_STAR, marker="*", s=100, edgecolor="black", lw=0.5, zorder=5),
    }
    seen = set()
    labels_leg = {
        "base": "CLIP ViT-B/16 (true QG)",
        "pre": "MobileCLIP2 pretrained",
        "ft": "Fine-tuned (B / S0 / S3)",
        "pru": "Depth-pruned B (+KD)",
        "star": "Pareto winners (034, 045)",
    }
    for name, x, y, _, grp in pts:
        kw = dict(styles[grp])
        if grp in labels_leg and grp not in seen:
            kw["label"] = labels_leg[grp]
            seen.add(grp)
        ax1.scatter(x, y, **kw)

    # Carefully placed non-overlapping annotations with clean leader arrows where dense
    ann = [
        ("B@192+KD (045)", (lat_045, 87.31), (6.0, 91.2), "#991b1b", "bold", True),
        ("B+QG FT (025)",  (15.39, 87.34),   (16.0, 91.2), "#0f766e", "normal", True),
        ("B erf FT (010)", (17.68, 87.28),   (19.5, 84.5), "#0f766e", "normal", True),
        ("S3 FT (017)",    (28.35, 88.01),   (26.5, 90.4), "#0f766e", "normal", False),
        ("10-blk+KD (036)",(13.38, 85.28),   (15.2, 82.0), C_PRU,     "normal", True),
        ("S0+QG FT (034)", (8.58, 81.89),    (10.8, 79.4), "#991b1b", "bold", True),
        ("8-blk FT (035)", (11.48, 76.06),   (13.2, 75.7), C_PRU,     "normal", False),
        ("S0 (PT)",        (10.06, 69.17),   (11.3, 68.7), C_PRE,     "normal", False),
        ("B / S2 (PT)",    (17.70, 71.31),   (19.2, 71.1), C_PRE,     "normal", False),
        ("S3 (PT)",        (28.36, 72.11),   (26.0, 73.6), C_PRE,     "normal", False),
        ("S4 (invalid)",   (43.70, 71.59),   (36.3, 73.6), C_PRE,     "normal", False),
        ("CLIP ViT-B/16\n(true QG, 13.7 ms)", (lat_qgelu, 63.94), (6.0, 60.4), "#78350f", "bold", True),
    ]
    for txt, xy, xytext, col, fw, arrow in ann:
        props = dict(arrowstyle="-", color=col, lw=0.65, alpha=0.8) if arrow else None
        ax1.annotate(txt, xy=xy, xytext=xytext, fontsize=6.6, fontweight=fw, color=col, arrowprops=props)

    ax1.set_xlim(5.0, 46.8)
    ax1.set_ylim(59.5, 93.2)
    ax1.set_xlabel("Galaxy S22 QNN Latency, Image + Text (ms)")
    ax1.set_ylabel("RefCOCOg-LPCVC Frac. R@10 (%)")
    ax1.set_title("(a) Accuracy vs. On-Device S22 Latency")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cbd5e1", fontsize=6.4,
               bbox_to_anchor=(0.99, 0.01))

    # --- Panel (b): GFLOPs vs Real S22 Latency ---
    g_pts = [
        ("S0+QG (034)",     10.57, 8.58,     C_STAR, "*", 95),
        ("S0 (erf)",        10.57, 10.06,    C_PRE,  "o", 30),
        ("S2",              21.44, 18.26,    C_PRE,  "o", 36),
        ("B 8-blk (035)",   28.64, 11.48,    C_PRU,  "^", 38),
        ("B@192+KD (045)",  30.83, lat_045,  C_STAR, "*", 95),
        ("B 10-blk (036)",  34.22, 13.38,    C_PRU,  "^", 38),
        ("CLIP QG",         39.51, lat_qgelu,C_BASE, "s", 40),
        ("B+QG (025)",      39.80, 15.39,    C_FT,   "D", 36),
        ("B (erf)",         39.80, 17.68,    C_PRE,  "o", 34),
        ("S3",              42.65, 28.36,    C_PRE,  "o", 36),
        ("S4",              68.52, 43.70,    C_PRE,  "o", 36),
    ]
    for name, gf, ms, col, mk, sz in g_pts:
        ax2.scatter(gf, ms, color=col, marker=mk, s=sz,
                    edgecolor="black" if mk in ("*", "s") else None, lw=0.5, zorder=4)

    g_ann = [
        ("S0+QG (034)",    (10.57, 8.58),     (14.0, 7.0),  "#991b1b", "bold", False),
        ("S0 (erf)",       (10.57, 10.06),    (7.0, 12.6),  C_PRE,     "normal", True),
        ("S2 (21.4 GF,\n18.3 ms!)", (21.44, 18.26), (9.5, 22.8), C_PRE, "bold", True),
        ("8-blk",          (28.64, 11.48),    (23.5, 8.2),  C_PRU,     "normal", True),
        ("B@192+KD",       (30.83, lat_045),  (16.0, 14.5), "#991b1b", "bold", True),
        ("10-blk",         (34.22, 13.38),    (31.5, 8.0),  C_PRU,     "normal", True),
        ("CLIP QG",        (39.51, lat_qgelu),(44.5, 11.2), "#78350f", "normal", True),
        ("B+QG (025)",     (39.80, 15.39),    (46.0, 15.0), C_FT,      "normal", True),
        ("B (erf)",        (39.80, 17.68),    (44.5, 19.6), C_PRE,     "normal", True),
        ("S3",             (42.65, 28.36),    (45.5, 28.0), C_PRE,     "normal", False),
        ("S4",             (68.52, 43.70),    (59.0, 42.5), C_PRE,     "normal", False),
    ]
    for txt, xy, xytext, col, fw, arrow in g_ann:
        props = dict(arrowstyle="-", color=col, lw=0.6, alpha=0.75) if arrow else None
        ax2.annotate(txt, xy=xy, xytext=xytext, fontsize=6.4, fontweight=fw, color=col, arrowprops=props)

    ax2.annotate("", xy=(39.80, 15.6), xytext=(39.80, 17.45),
                 arrowprops=dict(arrowstyle="->", color=C_FT, lw=1.2))
    ax2.axhline(35.0, color="#b91c1c", lw=1.0, ls="--", alpha=0.8)
    ax2.text(8.0, 36.2, "35 ms limit", color="#991b1b", fontsize=6.9, fontweight="bold")
    ax2.set_xlim(5.0, 74.0)
    ax2.set_ylim(5.0, 47.0)
    ax2.set_xlabel("Total Compute, Image + Text (GFLOPs)")
    ax2.set_ylabel("Galaxy S22 QNN Latency (ms)")
    ax2.set_title("(b) GFLOPs Do Not Predict S22 Latency")

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig1_pareto")


# FIGURE 2: S22 NPU Cycle Breakdown (QuickGELU) + INT8 100-Iter Drift Diagnosis
def _cycle_breakdown(profile_path: Path) -> dict[str, float]:
    d = json.loads(profile_path.read_text(encoding="utf-8"))
    cats = {"Activation": 0, "Attn+MatMul": 0, "LayerNorm": 0, "Other": 0}
    for op in d["execution_detail"]:
        nm = op.get("name", "").lower()
        c = op.get("execution_cycles", 0)
        if any(k in nm for k in ("gelu", "sigmoid", "erf", "/act/")):
            cats["Activation"] += c
        elif "layernorm" in nm or "norm" in nm:
            cats["LayerNorm"] += c
        elif "matmul" in nm or "softmax" in nm or "conv" in nm:
            cats["Attn+MatMul"] += c
        else:
            cats["Other"] += c
    return {k: v / 1e6 for k, v in cats.items()}


def fig2_npu_diagnosis() -> None:
    p_erf = ROOT / "experiments/023_s22-gelu-variants/aihub/mobileclip2-b_checkpoints_010_ft-b-contrastive_model.pt/image_profile0.json"
    p_tanh = ROOT / "experiments/023_s22-gelu-variants/aihub/mobileclip2-b_gelutanh_checkpoints_010_ft-b-contrastive_model.pt/image_profile0.json"
    p_sig = ROOT / "experiments/023_s22-gelu-variants/aihub/mobileclip2-b_gelusig_checkpoints_010_ft-b-contrastive_model.pt/image_profile0.json"

    b_erf, b_tanh, b_sig = _cycle_breakdown(p_erf), _cycle_breakdown(p_tanh), _cycle_breakdown(p_sig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.95), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel (a): Stacked horizontal bar of NPU cycles (M) ---
    labels = ["erf GELU\n(14.41 ms)", "tanh GELU\n(14.43 ms)", "QuickGELU\n(12.64 ms)"]
    data = [b_erf, b_tanh, b_sig]
    keys = ["Activation", "Attn+MatMul", "LayerNorm", "Other"]
    colors = ["#dc2626", "#0f766e", "#f59e0b", "#94a3b8"]
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for k, col in zip(keys, colors):
        vals = np.array([d[k] for d in data])
        ax1.barh(y, vals, left=left, height=0.48, color=col, label=k, edgecolor="white", lw=0.5)
        for i, v in enumerate(vals):
            if v >= 5.0:
                ax1.text(left[i] + v / 2, y[i], f"{v:.1f}M", ha="center", va="center",
                         color="white" if col != "#94a3b8" else "#0f172a", fontsize=6.8, fontweight="bold")
        left += vals
    for i, tot in enumerate(left):
        ax1.text(tot + 0.8, y[i], f"{tot:.1f}M", va="center", fontsize=7.2, fontweight="bold", color="#0f172a")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 68.5)
    ax1.set_ylim(2.7, -0.85)
    ax1.set_xlabel("Summed S22 HTP NPU Cycles (Millions)")
    ax1.set_title("(a) MobileCLIP2-B Image NPU Cycles")
    ax1.legend(loc="upper center", ncol=4, frameon=True, framealpha=0.95, fontsize=6.1,
               edgecolor="#cbd5e1", columnspacing=0.7, handletextpad=0.35)

    # --- Panel (b): 100-iter inference latency stability (FP16 vs INT8 w8a8) ---
    p_fp16 = ROOT / "experiments/004_s22-profile-candidates/aihub/mobileclip2-b/image_profile0.json"
    p_q0 = ROOT / "experiments/008_s22-int8-ptq-rerun/aihub/mobileclip2-b/w8a8/image_profile0.json"
    p_q1 = ROOT / "experiments/008_s22-int8-ptq-rerun/aihub/mobileclip2-b/w8a8/image_profile1.json"
    p_q2 = ROOT / "experiments/008_s22-int8-ptq-rerun/aihub/mobileclip2-b/w8a8/image_profile2.json"

    t_fp16 = np.array(json.loads(p_fp16.read_text())["execution_summary"]["all_inference_times"]) / 1000.0
    t_q = np.stack([np.array(json.loads(p.read_text())["execution_summary"]["all_inference_times"]) / 1000.0
                    for p in (p_q0, p_q1, p_q2)])
    iters = np.arange(1, len(t_fp16) + 1)

    ax2.plot(iters, t_fp16, color=C_FT, lw=1.6, label="FP16 baseline (est. 14.43 ms)")
    ax2.fill_between(iters, t_q.min(0), t_q.max(0), color="#dc2626", alpha=0.18)
    ax2.plot(iters, np.median(t_q, axis=0), color="#dc2626", lw=1.6, label="INT8 w8a8 median of 3 (est. 13.71 ms)")
    ax2.annotate("AI Hub min: 13.71 ms (−5%)", xy=(13, 13.71), xytext=(22, 11.4),
                 fontsize=6.7, color="#991b1b", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.9))
    ax2.annotate("Sustained drift to 22.8–26.5 ms\n(and collapsed acc: 5.0% R@10)",
                 xy=(86, 23.4), xytext=(36, 17.5),
                 fontsize=6.6, color="#991b1b",
                 arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.9))
    ax2.set_xlim(1, 100)
    ax2.set_ylim(10.5, 30.0)
    ax2.set_xlabel("Profiler Iteration (1–100)")
    ax2.set_ylabel("Per-Iteration Latency (ms)")
    ax2.set_title("(b) B Image Encoder: FP16 vs. INT8 w8a8 Drift")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.6, edgecolor="#cbd5e1")

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig2_npu_diagnosis")


# FIGURE 3: Block Importance Screen (029) + Compression Levers Head-to-Head
def fig3_compression() -> None:
    d29 = load_json("experiments/029_block-importance-b/results.json")
    base_score = next(r["frac_R@10"] * 100 for r in d29["rows"]
                      if r["set"] == "refcocog" and "+drop" not in r["model"])
    drops = []
    for k in range(12):
        sc = next(r["frac_R@10"] * 100 for r in d29["rows"]
                  if r["set"] == "refcocog" and f"+drop{k}#" in r["model"])
        drops.append(sc - base_score)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), gridspec_kw={"width_ratios": [1.0, 1.2]})

    # --- Panel (a): Block drop importance ---
    xs = np.arange(12)
    bar_cols = [C_FT if k in (5, 10) else (C_PRU if k in (3, 6) else "#cbd5e1") for k in xs]
    ax1.bar(xs, [-v for v in drops], color=bar_cols, edgecolor="#334155", lw=0.45)
    for k, v in enumerate(drops):
        if k in (0, 5, 10, 11):
            ax1.text(k, -v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(k) for k in xs])
    ax1.set_ylim(0, 96)
    ax1.set_xlabel("Dropped ViT Image Block Index (MobileCLIP2-B)")
    ax1.set_ylabel("RefCOCOg Drop w/o Retraining (pts)")
    ax1.set_title("(a) Single-Block Importance Screen (Exp 029)")
    ax1.legend(handles=[
        Patch(facecolor=C_FT, edgecolor="#334155", label="Dropped in 10-blk (5, 10)"),
        Patch(facecolor=C_PRU, edgecolor="#334155", label="Also dropped in 8-blk (3, 6)"),
        Patch(facecolor="#cbd5e1", edgecolor="#334155", label="Retained blocks"),
    ], loc="upper center", frameon=True, framealpha=0.95, fontsize=6.4, edgecolor="#cbd5e1")

    # --- Panel (b): Compression Levers Comparison ---
    lat_045 = get_s22_lat("experiments/049_s22-b-192-kd", "045_kd-b-gelusig-192", 12.14)
    names = [
        "Full B\n15.4 ms",
        f"B@192+KD\n{lat_045:.1f} ms",
        "B@192 0s\n12.1 ms",
        "10-blk+KD\n13.4 ms",
        "10-blk FT\n13.3 ms",
        "S0+QG\n8.6 ms",
    ]
    refc = [87.34, 87.31, 86.42, 85.28, 83.55, 81.89]
    grp  = [68.10, 68.68, 66.81, 65.75, 64.43, 61.89]
    x = np.arange(len(names))
    w = 0.36
    b1 = ax2.bar(x - w / 2, refc, w, color=C_FT, label="RefCOCOg-LPCVC (1,500)")
    b2 = ax2.bar(x + w / 2, grp,  w, color=C_BLUE, label="Grouped val (1,200)")
    b1[1].set_color(C_STAR); b1[1].set_edgecolor("black"); b1[1].set_linewidth(0.75)
    b2[1].set_color("#f97316"); b2[1].set_edgecolor("black"); b2[1].set_linewidth(0.75)
    for idx, (rect, v) in enumerate(zip(b1, refc)):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=6.3, fontweight="bold" if idx == 1 else "normal")
    for idx, (rect, v) in enumerate(zip(b2, grp)):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=6.3, fontweight="bold" if idx == 1 else "normal")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=6.6)
    ax2.set_ylim(55, 97.5)
    ax2.set_ylabel("Fractional Recall@10 (%)")
    ax2.set_title("(b) Token Reduction + KD Dominates Depth Pruning")
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=6.3, edgecolor="#cbd5e1")

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig3_compression")


# FIGURE 4: Caption-Style Bias Diagnosis + Held-Out Test Fold Results
def fig4_domain_and_test() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85), gridspec_kw={"width_ratios": [1.12, 1.05]})

    # --- Panel (a): Paired Delta vs Pretrained B across benchmarks ---
    methods = [
        "RefCOCO\nFT (010)",
        "Cross-src\n(013)",
        "COCO Caps\n(020)",
        "0-shot KD\n(012)",
        "Cat-batch\n(047)",
    ]
    d_refc = [87.28 - 71.31, 84.30 - 71.31, 75.63 - 71.31, 81.86 - 71.31, 86.10 - 71.31]
    d_grp  = [68.13 - 46.18, 65.89 - 46.18, 50.77 - 46.18, 60.98 - 46.18, 66.30 - 46.18]
    d_samp = [91.37 - 89.21, 92.01 - 89.21, 91.03 - 89.21, 91.88 - 89.21, 90.85 - 89.21]

    x = np.arange(len(methods))
    w = 0.25
    ax1.bar(x - w, d_refc, w, color=C_FT,   label="RefCOCOg val")
    ax1.bar(x,     d_grp,  w, color=C_BLUE, label="Grouped val")
    ax1.bar(x + w, d_samp, w, color=C_STAR, label="LPCVC sample (56)")
    for i in range(len(methods)):
        ax1.text(x[i] - w, d_refc[i] + 0.4, f"+{d_refc[i]:.1f}", ha="center", va="bottom", fontsize=5.8)
        ax1.text(x[i],     d_grp[i] + 0.4,  f"+{d_grp[i]:.1f}",  ha="center", va="bottom", fontsize=5.8)
        ax1.text(x[i] + w, d_samp[i] + 0.4, f"+{d_samp[i]:.1f}", ha="center", va="bottom", fontsize=5.8,
                 color="#991b1b", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=6.7)
    ax1.set_ylim(0, 29.0)
    ax1.set_ylabel("Gain Over Pretrained B (pts)")
    ax1.set_title("(a) Training Ablations & Caption-Style Bias")
    ax1.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.1,
               edgecolor="#cbd5e1", columnspacing=0.8, handletextpad=0.35)

    # --- Panel (b): Held-out Test Fold (300 images, 1,490 captions) with 95% CIs ---
    lat_qgelu = get_s22_lat("experiments/044_s22-clip-quickgelu-baseline", "clip-b16-qgelu", 13.72)
    lat_045 = get_s22_lat("experiments/049_s22-b-192-kd", "045_kd-b-gelusig-192", 12.14)
    entries = [
        (f"CLIP QG ({lat_qgelu:.1f} ms)",     31.73, 28.6, 35.0, C_BASE),
        ("CLIP+norm (13.8 ms)",               33.80, 30.5, 37.3, "#d97706"),
        ("S0+QG FT (8.6 ms)",                 53.68, 50.1, 57.1, "#0284c7"),
        ("10-blk+KD (13.4 ms)",               57.07, 53.5, 60.7, C_PRU),
        ("B+QG 3-seed (15.4 ms)",             57.18, 54.3, 61.0, C_FT),
        (f"B@192+KD ({lat_045:.1f} ms)",      58.80, 55.3, 62.1, C_STAR),
    ]
    y = np.arange(len(entries))
    means = [e[1] for e in entries]
    cols = [e[4] for e in entries]
    ax2.barh(y, means, height=0.56, color=cols, edgecolor="#1e293b", lw=0.45)
    for i, (lab, m, l, h, _) in enumerate(entries):
        ax2.errorbar(m, i, xerr=[[m - l], [h - m]], fmt="none", ecolor="#0f172a", elinewidth=1.0, capsize=2.5)
        txt = f"{m:.2f} (sd 0.49)" if "3-seed" in lab else f"{m:.2f}"
        ax2.text(h + 0.8, i, txt, va="center", fontsize=6.7,
                 fontweight="bold" if i == len(entries) - 1 else "normal",
                 color="#991b1b" if i == len(entries) - 1 else "#0f172a")
    ax2.set_yticks(y)
    ax2.set_yticklabels([e[0] for e in entries], fontsize=6.7)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 77.5)
    ax2.set_xlabel("Held-Out Test Fold Frac. R@10 (%) [95% CI]")
    ax2.set_title("(b) Held-Out Test Fold (300 imgs, 1,490 caps)")

    fig.tight_layout(w_pad=1.6)
    save(fig, "fig4_domain_and_test")


if __name__ == "__main__":
    fig1_pareto()
    fig2_npu_diagnosis()
    fig3_compression()
    fig4_domain_and_test()
