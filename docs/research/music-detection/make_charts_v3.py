"""Generate publication-grade Base -> v1.0 -> v2.0 -> v3.0 charts from eval_suite_v3.json,
v3_stress_final.json, and the 91-video / 5,908-window Musicless benchmark summaries.
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
RES = ROOT / "docs/research/music-detection/results"
CHARTS = ROOT / "docs/research/music-detection/charts"
BENCH = ROOT / "ml/data/ibrahim_bench"
CHARTS.mkdir(parents=True, exist_ok=True)

eval_data = json.loads((RES / "eval_suite_v3.json").read_text())
stress_data = json.loads((RES / "v3_stress_final.json").read_text())
ib_v2 = json.loads((BENCH / "v2_eval_summary.json").read_text())
ib_v3 = json.loads((BENCH / "v3_eval_summary.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.8,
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
C_V3 = "#8B5CF6"
C_RED = "#EF4444"


def chart_08_stress_recall():
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=200)
    models = [
        ("base", "Base FireRedVAD", C_BASE),
        ("v1.0", "Music Gate v1.0", C_V1),
        ("v2.0", "Music Gate v2.0", C_V2),
        ("v3.0", "Music Gate v3.0 (L_peak + distill=0)", C_V3),
    ]
    w = 0.20

    ax = axes[0]
    conds = ["full_-9dB", "full_-18dB", "full_-24dB", "full_-30dB"]
    labels = ["-9 dB", "-18 dB", "-24 dB", "-30 dB"]
    x = np.arange(len(conds))
    for idx, (mkey, mlabel, col) in enumerate(models):
        vals = [stress_data[mkey]["stress"][c]["miss_050_250"] / 40 * 100 for c in conds]
        bars = ax.bar(x + (idx - 1.5) * w, vals, w, label=mlabel, color=col, edgecolor="white", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 72)
    ax.set_ylabel("Missed Music Windows (% of 40, lower is better)")
    ax.set_title("Quiet Full-Clip Background Beds (0.50 / 250 ms)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)

    ax = axes[1]
    conds2 = ["cue_2s_-9dB", "cue_2s_-18dB", "cue_2s_-24dB", "cue_1s_-9dB", "cue_1s_-18dB", "cue_1s_-24dB"]
    labels2 = ["2s\n-9 dB", "2s\n-18 dB", "2s\n-24 dB", "1s\n-9 dB", "1s\n-18 dB", "1s\n-24 dB"]
    x2 = np.arange(len(conds2))
    for idx, (mkey, mlabel, col) in enumerate(models):
        vals = [stress_data[mkey]["stress"][c]["miss_050_250"] / 40 * 100 for c in conds2]
        bars = ax.bar(x2 + (idx - 1.5) * w, vals, w, label=mlabel, color=col, edgecolor="white", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(labels2)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Missed Cue Windows (% of 40, lower is better)")
    ax.set_title("Short 2s & 1s Musical Transition Cues (0.50 / 250 ms)")
    ax.axvline(2.5, color="#CBD5E1", linestyle=":", linewidth=1.3)

    fig.suptitle("Held-Out 400-Clip Stress Benchmark: Quiet-Bed & Short-Cue Miss Rates (55.8% -> 64.0% -> 79.5% -> 86.0% Recall)",
                 fontsize=12.4, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS / "08_v2_stress_recall.png")
    plt.close(fig)


def chart_09_reverb_and_regressions():
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=200)

    ax = axes[0]
    r_keys = ["dry_speech", "reverb_0.4s", "reverb_0.8s", "reverb_1.2s"]
    r_labels = ["Dry Speech", "RT60 = 0.4 s", "RT60 = 0.8 s", "RT60 = 1.2 s"]
    x = np.arange(len(r_keys))
    for mkey, mlabel, col, mk in [
        ("base", "Base FireRedVAD", C_BASE, "o"),
        ("v1.0", "Music Gate v1.0", C_V1, "s"),
        ("v2.0", "Music Gate v2.0", C_V2, "D"),
        ("v3.0", "Music Gate v3.0", C_V3, "^"),
    ]:
        vals = [stress_data[mkey]["stress"][k]["fa_065_300"] / 40 * 100 for k in r_keys]
        ax.plot(x, vals, marker=mk, linewidth=2.3, markersize=7.0, label=mlabel, color=col)
    # Annotate Base and v3.0 cleanly
    for xi, k in enumerate(r_keys):
        vb = stress_data["base"]["stress"][k]["fa_065_300"] / 40 * 100
        v3 = stress_data["v3.0"]["stress"][k]["fa_065_300"] / 40 * 100
        ax.text(xi, vb + (2.3 if xi > 0 else -4.0), f"{vb:.0f}%", ha="center", fontsize=8.5, fontweight="bold", color=C_BASE)
        ax.text(xi, v3 + (2.5 if xi != 2 else -4.4), f"{v3:.0f}%", ha="center", fontsize=8.5, fontweight="bold", color=C_V3)
    ax.set_xticks(x)
    ax.set_xticklabels(r_labels)
    ax.set_ylim(0, 56)
    ax.set_ylabel("False Alarm Rate (% of 40 speech clips)")
    ax.set_title("Simulated Room Reverb Robustness (0.65 / 300 ms)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)

    ax = axes[1]
    reg_keys = ["gerald_riff1", "gerald_riff2", "mike_trimmer"]
    reg_labels = ["1.1s Brass Riff #1\n(Want CATCH)", "1.1s Brass Riff #2\n(Want CATCH)", "2-Stroke Trimmer\n(Want BYPASS)"]
    xr = np.arange(len(reg_keys))
    w = 0.20
    for idx, (mkey, mlabel, col) in enumerate([
        ("base", "Base FireRedVAD", C_BASE),
        ("v1.0", "Music Gate v1.0", C_V1),
        ("v2.0", "Music Gate v2.0", C_V2),
        ("v3.0", "Music Gate v3.0", C_V3),
    ]):
        vals = [stress_data[mkey]["regressions"][k]["sustained_300ms"] for k in reg_keys]
        bars = ax.bar(xr + (idx - 1.5) * w, vals, w, label=mlabel, color=col, edgecolor="white", linewidth=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.axhline(0.65, color=C_RED, linestyle="--", linewidth=1.3, label="Threshold 0.65 (300 ms)")
    ax.axhline(0.50, color="#F59E0B", linestyle=":", linewidth=1.3, label="Threshold 0.50 (250 ms)")
    ax.set_xticks(xr)
    ax.set_xticklabels(reg_labels)
    ax.set_ylim(0, 1.20)
    ax.set_ylabel("Max Sustained 300 ms Music Probability")
    ax.set_title("Unseen Real-World Regression Snippets")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.0)

    fig.suptitle("Room-Reverb Stability & Real-World Edge-Case Regressions (Base -> v1.0 -> v2.0 -> v3.0)",
                 fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS / "09_v2_reverb_and_regressions.png")
    plt.close(fig)


def chart_11_ibrahim_91vid():
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=200)

    # Left: Bypass & Speech Bypass at 0.65/300ms across 91 videos / 5,908 windows
    ax = axes[0]
    metrics = ["Total Bypass\n(5,908 win)", "+ 1.5s Edge Guard\n(5,908 win)", "Speech Bypass\n(both_low, 2,689)", "Mike O'Brien\nTrimmer (85 win)"]
    x = np.arange(len(metrics))
    w = 0.24
    # v1.0, v2.0, v3.0
    v1_m = ib_v2["models"]["v1.0"]["0.65_300ms"]
    v2_m = ib_v2["models"]["v2.0"]["0.65_300ms"]
    v3_m = ib_v3["models"]["v3_b65c"]["0.65_300ms"]
    series = [
        ("Music Gate v1.0", C_V1, [v1_m["skipPct"], v1_m["edgeGuardSkipPct"], v1_m["both_low"]["skipPct"], 47 / 85 * 100]),
        ("Music Gate v2.0", C_V2, [v2_m["skipPct"], v2_m["edgeGuardSkipPct"], v2_m["both_low"]["skipPct"], 75 / 85 * 100]),
        ("Music Gate v3.0", C_V3, [v3_m["skipPct"], v3_m["edgeGuardSkipPct"], v3_m["both_low"]["skipPct"], 81 / 85 * 100]),
    ]
    for idx, (lbl, col, vals) in enumerate(series):
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=lbl, color=col, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Bypass / Skip Share (%)")
    ax.set_title("91-Video Bypass & Speech Preservation (0.65 / 300 ms)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)

    # Right: Recall & Gerald Riffs at 0.50/250ms across 91 videos / 5,908 windows
    ax = axes[1]
    r_metrics = ["both_high\n(2,181 win)", "Music Captions\n(844 win)", "Gerald Riff #1\n(sust. 250 ms)", "Gerald Riff #2\n(sust. 250 ms)"]
    xr = np.arange(len(r_metrics))
    v1_50 = ib_v2["models"]["v1.0"]["0.50_250ms"]
    v2_50 = ib_v2["models"]["v2.0"]["0.50_250ms"]
    v3_50 = ib_v3["models"]["v3_b65c"]["0.50_250ms"]
    r_series = [
        ("Music Gate v1.0", C_V1, [v1_50["both_high"]["runPct"], v1_50["generic_music_caption"]["runPct"], 53.1, 24.7]),
        ("Music Gate v2.0", C_V2, [v2_50["both_high"]["runPct"], v2_50["generic_music_caption"]["runPct"], 76.8, 60.5]),
        ("Music Gate v3.0", C_V3, [v3_50["both_high"]["runPct"], v3_50["generic_music_caption"]["runPct"], 87.8, 75.1]),
    ]
    for idx, (lbl, col, vals) in enumerate(r_series):
        bars = ax.bar(xr + (idx - 1) * w, vals, w, label=lbl, color=col, edgecolor="white")
        for bi, (b, v) in enumerate(zip(bars, vals)):
            y_off = 1.2 + (4.2 if (bi < 2 and idx == 1) else 0.0)
            ax.text(b.get_x() + b.get_width() / 2, v + y_off, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(r_metrics)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Detection Rate / Probability (%)")
    ax.set_title("91-Video Recall & Short-Riff Detection (0.50 / 250 ms)")

    fig.suptitle("Independent 91-Video / 5,908-Window Musicless Benchmark (Zero Training Overlap)",
                 fontsize=12.6, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS / "11_ibrahim_91vid_benchmark.png")
    plt.close(fig)


if __name__ == "__main__":
    chart_08_stress_recall()
    chart_09_reverb_and_regressions()
    chart_11_ibrahim_91vid()
    print("Generated charts 08, 09, 11 in", CHARTS)
