"""Generate publication-grade v2.0 comparison charts from eval_suite_v2.json and v2_stress_final.json."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
RES = ROOT / "docs/research/music-detection/results"
CHARTS = ROOT / "docs/research/music-detection/charts"
CHARTS.mkdir(parents=True, exist_ok=True)

eval_data = json.loads((RES / "eval_suite_v2.json").read_text())
stress_data = json.loads((RES / "v2_stress_final.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_BASE = "#94A3B8"
C_V1 = "#3B82F6"
C_V2 = "#10B981"
C_V2_DARK = "#047857"
C_RED = "#EF4444"


def chart_08_stress_recall():
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=200)
    models = [("base", "Base FireRedVAD", C_BASE),
              ("v1.0", "Music Gate v1.0", C_V1),
              ("v2.0", "Music Gate v2.0 (Recall-First)", C_V2)]

    # Left: Full-clip quiet beds (-9, -18, -24, -30 dB) at 0.50/250ms
    ax = axes[0]
    conds = ["full_-9dB", "full_-18dB", "full_-24dB", "full_-30dB"]
    labels = ["-9 dB", "-18 dB", "-24 dB", "-30 dB"]
    x = np.arange(len(conds))
    w = 0.26
    for idx, (mkey, mlabel, col) in enumerate(models):
        vals = [stress_data[mkey]["stress"][c]["miss_050_250"] / 40 * 100 for c in conds]
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=mlabel, color=col, edgecolor="white", linewidth=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 72)
    ax.set_ylabel("Missed Music Windows (% of 40, lower is better)")
    ax.set_title("Quiet Full-Clip Background Beds (0.50 / 250 ms)")
    ax.legend(frameon=False, loc="upper left")

    # Right: Short transition cues (2s & 1s) at 0.50/250ms
    ax = axes[1]
    conds2 = ["cue_2s_-9dB", "cue_2s_-18dB", "cue_2s_-24dB", "cue_1s_-9dB", "cue_1s_-18dB", "cue_1s_-24dB"]
    labels2 = ["2s\n-9 dB", "2s\n-18 dB", "2s\n-24 dB", "1s\n-9 dB", "1s\n-18 dB", "1s\n-24 dB"]
    x2 = np.arange(len(conds2))
    for idx, (mkey, mlabel, col) in enumerate(models):
        vals = [stress_data[mkey]["stress"][c]["miss_050_250"] / 40 * 100 for c in conds2]
        bars = ax.bar(x2 + (idx - 1) * w, vals, w, label=mlabel, color=col, edgecolor="white", linewidth=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(labels2)
    ax.set_ylim(0, 88)
    ax.set_ylabel("Missed Cue Windows (% of 40, lower is better)")
    ax.set_title("Short 2s & 1s Musical Transition Cues (0.50 / 250 ms)")
    ax.axvline(2.5, color="#CBD5E1", linestyle=":", linewidth=1.3)

    fig.suptitle("Held-Out Stress Benchmark: Quiet-Bed & Short-Cue Miss Rate Reduction (Base vs v1.0 vs v2.0)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS / "08_v2_stress_recall.png")
    plt.close(fig)


def chart_09_reverb_and_regressions():
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=200)

    # Left: Room reverb FA at 0.65/300ms (Musicless operating point)
    ax = axes[0]
    r_keys = ["dry_speech", "reverb_0.4s", "reverb_0.8s", "reverb_1.2s"]
    r_labels = ["Dry Speech", "RT60 = 0.4 s", "RT60 = 0.8 s", "RT60 = 1.2 s"]
    x = np.arange(len(r_keys))
    for mkey, mlabel, col, mk in [
        ("base", "Base FireRedVAD", C_BASE, "o"),
        ("v1.0", "Music Gate v1.0", C_V1, "s"),
        ("v2.0", "Music Gate v2.0", C_V2, "D"),
    ]:
        vals = [stress_data[mkey]["stress"][k]["fa_065_300"] / 40 * 100 for k in r_keys]
        ax.plot(x, vals, marker=mk, linewidth=2.5, markersize=7.5, label=mlabel, color=col)
        for xi, v in zip(x, vals):
            if mkey == "base" and xi == 0:
                offset = -3.8
            elif mkey == "v1.0":
                offset = -4.0 if xi > 0 else 1.8
            elif mkey == "v2.0" and xi == 1:
                offset = -4.2
            else:
                offset = 2.2
            ax.text(xi, v + offset, f"{v:.0f}%", ha="center", fontsize=8.8, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(r_labels)
    ax.set_ylim(0, 58)
    ax.set_ylabel("False Alarm Rate (% of 40 speech clips)")
    ax.set_title("Simulated Room Reverb Robustness (0.65 / 300 ms)")
    ax.legend(frameon=False, loc="upper left")

    # Right: Named real-world edge-case regressions (sustained 300ms probability)
    ax = axes[1]
    reg_keys = ["gerald_riff1", "gerald_riff2", "mike_trimmer"]
    reg_labels = ["1.1s Brass Riff #1\n(Want CATCH)", "1.1s Brass Riff #2\n(Want CATCH)", "2-Stroke Trimmer\n(Want BYPASS)"]
    xr = np.arange(len(reg_keys))
    w = 0.26
    for idx, (mkey, mlabel, col) in enumerate([
        ("base", "Base FireRedVAD", C_BASE),
        ("v1.0", "Music Gate v1.0", C_V1),
        ("v2.0", "Music Gate v2.0", C_V2),
    ]):
        vals = [stress_data[mkey]["regressions"][k]["sustained_300ms"] for k in reg_keys]
        bars = ax.bar(xr + (idx - 1) * w, vals, w, label=mlabel, color=col, edgecolor="white", linewidth=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.axhline(0.65, color=C_RED, linestyle="--", linewidth=1.4, label="Threshold 0.65 (300 ms)")
    ax.axhline(0.50, color="#F59E0B", linestyle=":", linewidth=1.4, label="Threshold 0.50 (250 ms)")
    ax.set_xticks(xr)
    ax.set_xticklabels(reg_labels)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Max Sustained 300 ms Music Probability")
    ax.set_title("Unseen Real-World Regression Snippets")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.2)

    fig.suptitle("Room-Reverb Stability & Real-World Edge-Case Regressions (Zero Training Overlap)",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS / "09_v2_reverb_and_regressions.png")
    plt.close(fig)


def chart_10_operating_curve_and_guards():
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=200)

    # Left: Threshold sweep on canonical test_all (413 windows, min_run=30)
    ax = axes[0]
    for mkey, mlabel, col, mk in [
        ("base", "Base FireRedVAD", C_BASE, "o"),
        ("v1.0", "Music Gate v1.0", C_V1, "s"),
        ("v2.0", "Music Gate v2.0", C_V2, "D"),
    ]:
        sw = eval_data["models"][mkey]["sweep_test_all"]
        xs = [row["m30"]["passShare"] * 100 for row in sw]
        ys = [row["m30"]["r"] * 100 for row in sw]
        ax.plot(xs, ys, marker=mk, linewidth=2.3, markersize=6.5, label=mlabel, color=col)
        for row in sw:
            if row["threshold"] in (0.50, 0.65):
                x0, y0 = row["m30"]["passShare"] * 100, row["m30"]["r"] * 100
                miss = row["m30"]["miss"]
                if mkey == "v2.0" and row["threshold"] == 0.65:
                    xyoff = (-42, -26)
                elif mkey == "v2.0":
                    xyoff = (6, 8)
                elif mkey == "v1.0" and row["threshold"] == 0.50:
                    xyoff = (8, 8)
                elif mkey == "v1.0":
                    xyoff = (8, 6)
                else:
                    xyoff = (8, 2)
                ax.annotate(f"t={row['threshold']:.2f} ({miss}m)",
                            (x0, y0), textcoords="offset points", xytext=xyoff,
                            fontsize=8.0, fontweight="bold", color=col,
                            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.6))
    ax.set_xlabel("Skipped Windows / Pass Share (% of 413 canonical windows)")
    ax.set_ylabel("Frame-Level Music Recall (%)")
    ax.set_title("Recall vs. Bypass Sweep on Frozen test_all (413 windows, 300 ms)")
    ax.set_xlim(15, 52)
    ax.set_ylim(50, 92)
    ax.legend(frameon=False, loc="lower left")

    # Right: Bounded 1.5s edge guard vs raw gate vs 1-window carry on test_v2_all
    ax = axes[1]
    ops = [("0.50_250ms", "0.50 / 250 ms\n(Recall-First)"), ("0.65_300ms", "0.65 / 300 ms\n(Balanced)")]
    xg = np.arange(len(ops))
    w = 0.24
    g_v2 = eval_data["models"]["v2.0"]["guards_test_v2_all"]
    raw_vals = [g_v2[k]["rawPassShare"] * 100 for k, _ in ops]
    edge_vals = [g_v2[k]["edgeGuardPassShare"] * 100 for k, _ in ops]
    carry_vals = [g_v2[k]["oneWinCarryPassShare"] * 100 for k, _ in ops]
    b1 = ax.bar(xg - w, raw_vals, w, label="Raw Window Gate", color=C_V1, edgecolor="white")
    b2 = ax.bar(xg, edge_vals, w, label="Bounded 1.5 s Edge Guard (Recommended)", color=C_V2, edgecolor="white")
    b3 = ax.bar(xg + w, carry_vals, w, label="1-Window Unconditional Carry", color="#F59E0B", edgecolor="white")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(xg)
    ax.set_xticklabels([lbl for _, lbl in ops])
    ax.set_ylim(0, 52)
    ax.set_ylabel("Bypass / Pass Share (% of windows)")
    ax.set_title("Transition Guard Cost on test_v2_all (Music Gate v2.0)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)

    fig.suptitle("Operating-Point Tradeoffs & Bounded Edge-Guard Simulation",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS / "10_v2_operating_curve_and_guards.png")
    plt.close(fig)


if __name__ == "__main__":
    chart_08_stress_recall()
    chart_09_reverb_and_regressions()
    chart_10_operating_curve_and_guards()
    print("Generated charts 08, 09, 10 in", CHARTS)
