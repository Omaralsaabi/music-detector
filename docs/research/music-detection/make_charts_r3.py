"""Generate final Round 1 -> Round 2 -> Round 3 publication-quality charts.

Run with:
    uv run --with matplotlib python docs/research/music-detection/make_charts_r3.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
RES = ROOT / "docs/research/music-detection/results"
OUT = ROOT / "docs/research/music-detection/charts"

PAL = {
    "base": "#64748b",
    "exp_d_low_distill": "#7c3aed",
    "exp_f_bal50_remix": "#0891b2",
    "exp_g_r3_aug": "#2563eb",
    "exp_h_r3_bal50_remix": "#d97706",
    "exp_i_r3_d010_s7": "#9333ea",
    "exp_j_r3_aug_lr1e4_s123": "#0d9488",
    "exp_k_r3_noise_aug": "#ea580c",
    "soup_r3_gk": "#059669",
    "soup_r3_gk73": "#10b981",
}
NAME = {
    "base": "Base FireRedVAD",
    "exp_d_low_distill": "R2 Winner (Exp D)",
    "exp_f_bal50_remix": "R2 Bal50 Remix (Exp F)",
    "exp_g_r3_aug": "R3 Aug (Exp G)",
    "exp_h_r3_bal50_remix": "R3 Bal50 Remix (Exp H)",
    "exp_i_r3_d010_s7": "R3 d=0.10 s7 (Exp I)",
    "exp_j_r3_aug_lr1e4_s123": "R3 lr=1e-4 s123 (Exp J)",
    "exp_k_r3_noise_aug": "R3 + Noise Neg (Exp K)",
    "soup_r3_gk": "Final Soup G+K (Winner)",
    "soup_r3_gk73": "Soup G70+K30",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
})


def load_rows():
    d = ROOT / "ml/data/labeling"
    sp = json.loads((d / "split_r3.json").read_text())
    v2s = {}
    for k in ("train", "val", "test", "test_r3_extra"):
        for v in sp[k]:
            v2s[v] = k
    rows = []
    for c in sorted((d / "clips").iterdir()):
        lp, mp = c / "labels.json", c / "meta.json"
        if not lp.exists():
            continue
        l = json.loads(lp.read_text()); m = json.loads(mp.read_text())
        dur = float(m["frames"]) / 100.0
        vid = m.get("source", {}).get("videoId") or c.name.rsplit("_", 1)[0]
        ms = sum(max(0, min(dur, float(r["end"])) - max(0, float(r["start"]))) for r in l["regions"] if r["label"] == "music")
        ss = sum(max(0, min(dur, float(r["end"])) - max(0, float(r["start"]))) for r in l["regions"] if r["label"] == "singing")
        rows.append({"id": c.name, "vid": vid, "lang": l.get("language") or m.get("language") or "?",
                     "genre": l.get("genre") or m.get("genre") or "?", "split": v2s.get(vid, "?"),
                     "dur": dur, "music": ms, "singing": ss, "other": max(0, dur - ms - ss)})
    return rows


def c01_dataset(rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), gridspec_kw={"width_ratios": [1.3, 1.05]})
    def fam(r):
        if r["singing"] > 0.5 * r["dur"]:
            return "Voices-only\n(recit./adhan/takbir/nasheed/choir)"
        if r["genre"] in ("film", "documentary"):
            return "Film, Doc & History Explainers"
        if r["genre"] in ("news", "gaming", "sport", "music-video", "vlog"):
            return "News / Gaming / Vlog / Sport"
        if r["genre"] in ("kids", "cooking"):
            return "Kids Stories & Cooking"
        if r["genre"] in ("podcast", "lecture"):
            return "Podcasts & Lectures"
        return "Stand-up / Cafe / Rain / Ocean / ASMR"

    fams = [
        "Voices-only\n(recit./adhan/takbir/nasheed/choir)",
        "Stand-up / Cafe / Rain / Ocean / ASMR",
        "Film, Doc & History Explainers",
        "Podcasts & Lectures",
        "Kids Stories & Cooking",
        "News / Gaming / Vlog / Sport",
    ]
    mus = [sum(r["music"] for r in rows if fam(r) == f) / 60 for f in fams]
    sng = [sum(r["singing"] for r in rows if fam(r) == f) / 60 for f in fams]
    oth = [sum(r["other"] for r in rows if fam(r) == f) / 60 for f in fams]
    y = np.arange(len(fams))
    ax1.barh(y, mus, color="#dc2626", alpha=0.88, label="Music (any instrument / duff)")
    ax1.barh(y, sng, left=mus, color="#0ea5e9", alpha=0.88, label="Singing (voices only)")
    ax1.barh(y, oth, left=np.array(mus) + np.array(sng), color="#cbd5e1", alpha=0.95, label="Speech / Ambience / SFX")
    for i, (m, s, o) in enumerate(zip(mus, sng, oth)):
        ax1.text(m + s + o + 1.0, i, f"{m+s+o:.1f}m", va="center", fontsize=8.3, color="#334155")
    ax1.set_yticks(y); ax1.set_yticklabels(fams, fontsize=8.8); ax1.invert_yaxis()
    ax1.set_xlabel("Duration (minutes)"); ax1.set_xlim(0, max(m+s+o for m, s, o in zip(mus, sng, oth)) * 1.18)
    ax1.set_title("A. Labeled Minutes by Content Group (112 Clips, 5.54 h)")
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")

    splits = [("train", "Train\n(42v / 68c)"), ("val", "Val\n(12v / 18c)"),
              ("test", "Test R2\n(12v / 20c)"), ("test_r3_extra", "Test R3 Extra\n(4v / 6c)")]
    ar_m = [sum(r["dur"] for r in rows if r["split"] == k and r["lang"] == "ar") / 60 for k, _ in splits]
    en_m = [sum(r["dur"] for r in rows if r["split"] == k and r["lang"] == "en") / 60 for k, _ in splits]
    x = np.arange(len(splits)); w = 0.36
    ax2.bar(x - w/2, ar_m, w, color="#0f766e", alpha=0.9, label="Arabic (AR)")
    ax2.bar(x + w/2, en_m, w, color="#2563eb", alpha=0.9, label="English (EN)")
    for i in range(len(splits)):
        ax2.text(x[i] - w/2, ar_m[i] + 1.8, f"{ar_m[i]:.0f}m", ha="center", va="bottom", fontsize=7.9)
        ax2.text(x[i] + w/2, en_m[i] + 1.8, f"{en_m[i]:.0f}m", ha="center", va="bottom", fontsize=7.9)
    ax2.set_xticks(x); ax2.set_xticklabels([lbl for _, lbl in splits], fontsize=8.5)
    ax2.set_ylabel("Duration (minutes)"); ax2.set_ylim(0, max(max(ar_m), max(en_m)) * 1.22)
    ax2.set_title("B. Round 3 Split (test_r2 Frozen + test_r3_extra)")
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")

    fig.suptitle("Musicless Round 3 Real Dataset: 70 Unique Channels (34 AR / 36 EN, 5.54 h)", fontsize=13.2, fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(OUT / "01_dataset_composition.png"); plt.close(fig)


def c03_r3_progression(suite):
    """Side-by-side progression from Base -> Round 2 -> Round 3 Aug -> Exp K -> Final Soup G+K."""
    keys = ["base", "exp_d_low_distill", "exp_g_r3_aug", "exp_k_r3_noise_aug", "soup_r3_gk"]
    short = ["Base\nFireRedVAD", "Round 2\nExp D", "Round 3\nExp G", "Round 3+Noise\nExp K", "Final Soup\nG + K (50/50)"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.6))
    x = np.arange(len(keys))
    cols = [PAL[k] for k in keys]

    # Panel A: Combined test_all False Alarms (26 unseen clips)
    fa_all = [suite["models"][k]["splits"]["test_all"]["windows"]["falseAlarms"] for k in keys]
    miss_all = [suite["models"][k]["splits"]["test_all"]["missedMusicSecondsPerHourOfMusic"] for k in keys]
    ax1.bar(x, fa_all, color=cols, alpha=0.92)
    for i, (f, m) in enumerate(zip(fa_all, miss_all)):
        ax1.text(x[i], f + 3.5, f"{f}\n({m:.0f} s/h)", ha="center", va="bottom", fontsize=7.9, fontweight="bold" if i == 4 else "normal")
    ax1.set_xticks(x); ax1.set_xticklabels(short, fontsize=7.8)
    ax1.set_ylim(0, max(fa_all) * 1.24)
    ax1.set_ylabel("False-Alarm Windows (of 413)")
    ax1.set_title("A. Test-All False Alarms (Missed s/h in parens)")

    # Panel B: Pass share (%) on test_all & val
    p_all = [100 * suite["models"][k]["splits"]["test_all"]["windows"]["passShare"] for k in keys]
    p_val = [100 * suite["models"][k]["splits"]["val"]["windows"]["passShare"] for k in keys]
    w = 0.36
    ax2.bar(x - w/2, p_val, w, color="#94a3b8", alpha=0.88, label="Val (18 clips)")
    ax2.bar(x + w/2, p_all, w, color="#059669", alpha=0.9, label="Test-All (26 clips)")
    for i in range(len(keys)):
        ax2.text(x[i] - w/2, p_val[i] + 0.8, f"{p_val[i]:.1f}", ha="center", va="bottom", fontsize=7.3)
        ax2.text(x[i] + w/2, p_all[i] + 0.8, f"{p_all[i]:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(short, fontsize=7.8)
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Windows Passed Unseparated (%)")
    ax2.set_title("B. Compute Savings (Higher = Faster)")
    ax2.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")

    # Panel C: Frame F1 across test_r2, test_r3_extra, test_all
    f_r2 = [suite["models"][k]["splits"]["test_r2"]["frames"]["f1"] for k in keys]
    f_r3 = [suite["models"][k]["splits"]["test_r3_extra"]["frames"]["f1"] for k in keys]
    f_ta = [suite["models"][k]["splits"]["test_all"]["frames"]["f1"] for k in keys]
    w3 = 0.26
    ax3.bar(x - w3, f_r2, w3, color="#2563eb", alpha=0.88, label="Frozen Test R2")
    ax3.bar(x, f_r3, w3, color="#ea580c", alpha=0.88, label="New Test R3 Extra")
    ax3.bar(x + w3, f_ta, w3, color="#059669", alpha=0.92, label="Combined Test-All")
    for i in range(len(keys)):
        ax3.text(x[i] + w3, f_ta[i] + 0.012, f"{f_ta[i]:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax3.set_xticks(x); ax3.set_xticklabels(short, fontsize=7.6)
    ax3.set_ylim(0, 1.08)
    ax3.set_ylabel("Frame F1 (threshold = 0.50)")
    ax3.set_title("C. Frame F1 Progression by Test Split")
    ax3.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True, facecolor="white")

    fig.suptitle("Round 1 -> Round 2 -> Round 3 + Broadband Noise + Model Soup Progression (thr=0.50)", fontsize=13.0, fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(OUT / "04_before_after_comparison.png"); plt.close(fig)


def c04_training_curves_r3():
    runs = ["exp_g_r3_aug", "exp_h_r3_bal50_remix", "exp_i_r3_d010_s7", "exp_j_r3_aug_lr1e4_s123", "exp_k_r3_noise_aug"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.4), sharex=True)
    ax_l, ax_f, ax_p, ax_fa = axes.ravel()
    for name in runs:
        lp = ROOT / "ml/runs" / name / "log.jsonl"
        if not lp.exists():
            continue
        ts, lm, es, ef, ep, efa = [], [], [], [], [], []
        for line in lp.read_text().splitlines():
            d = json.loads(line)
            if "music" in d:
                ts.append(d["step"]); lm.append(d["music"])
            if "eval" in d and "real" in d["eval"]:
                r = d["eval"]["real"]
                es.append(d["step"]); ef.append(r["frames"]["f1"])
                ep.append(100 * r["windows"]["passShare"]); efa.append(r["windows"]["falseAlarms"])
        col = PAL[name]; lbl = NAME[name]
        ax_l.plot(ts, lm, color=col, linewidth=1.6, alpha=0.88, label=lbl)
        ax_f.plot(es, ef, color=col, marker="o", markersize=3.2, linewidth=1.9, label=lbl)
        ax_p.plot(es, ep, color=col, marker="o", markersize=3.2, linewidth=1.9, label=lbl)
        ax_fa.plot(es, efa, color=col, marker="o", markersize=3.2, linewidth=1.9, label=lbl)
    ax_l.set_title("A. Train Music BCE Loss"); ax_l.set_ylabel("Loss")
    ax_f.set_title("B. R3 Validation Frame F1 (18 clips)"); ax_f.set_ylabel("F1"); ax_f.set_ylim(0.58, 0.90)
    ax_p.set_title("C. R3 Validation Pass Share (%)"); ax_p.set_ylabel("Pass Share (%)"); ax_p.set_xlabel("Training step")
    ax_fa.set_title("D. R3 Validation False-Alarm Windows"); ax_fa.set_ylabel("False alarms (of 293)"); ax_fa.set_xlabel("Training step")
    h, l = ax_f.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8.7, bbox_to_anchor=(0.5, 1.01), frameon=True, facecolor="white")
    fig.suptitle("Round 3 Training & Validation Dynamics (Apple M4 MPS)", fontsize=13.2, fontweight="bold", y=1.06)
    fig.tight_layout(); fig.savefig(OUT / "03_training_curves.png"); plt.close(fig)


def c05_threshold_r3(suite):
    show = ["base", "exp_d_low_distill", "exp_g_r3_aug", "exp_k_r3_noise_aug", "soup_r3_gk"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    for k in show:
        sw = suite["models"][k]["sweepTestAll"]
        ps = [100 * r["windows"]["passShare"] for r in sw]
        ms = [r["missedMusicSecondsPerHourOfMusic"] for r in sw]
        f1 = [r["frames"]["f1"] for r in sw]
        th = [r["threshold"] for r in sw]
        col = PAL[k]
        lw = 2.7 if k == "soup_r3_gk" else (2.0 if k == "base" else 1.55)
        ax1.plot(ps, ms, color=col, linewidth=lw, marker="o", markersize=3.4 if k == "soup_r3_gk" else 2.4, label=NAME[k])
        ax2.plot(th, f1, color=col, linewidth=lw, marker="o", markersize=3.4 if k == "soup_r3_gk" else 2.4, label=NAME[k])
        i5 = th.index(0.5)
        ax1.scatter([ps[i5]], [ms[i5]], color=col, s=55, edgecolor="white", linewidth=1.2, zorder=5)
        if k == "soup_r3_gk":
            offsets = {0.5: (-12, 10), 0.65: (6, -13), 0.75: (-10, 9)}
            for tm in (0.5, 0.65, 0.75):
                j = th.index(tm)
                ax1.annotate(f"t={tm}", (ps[j], ms[j]), xytext=offsets[tm], textcoords="offset points", fontsize=7.6, color=col, fontweight="bold")
    ax1.set_xlabel("Windows Passed Unseparated (%)  [higher = faster]")
    ax1.set_ylabel("Missed Music (sec / hour of music)  [lower = safer]")
    ax1.set_title("A. Safety vs. Efficiency Pareto Curve (Test-All, 26 clips)")
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    ax2.axvline(0.5, color="#94a3b8", linestyle=":", linewidth=1.3, label="Default t=0.5")
    ax2.set_xlabel("Music Decision Threshold")
    ax2.set_ylabel("Frame F1 on Combined Test-All")
    ax2.set_ylim(0.45, 0.85)
    ax2.set_title("B. Frame F1 Across Decision Thresholds (Test-All)")
    ax2.legend(loc="lower center", fontsize=8.0, frameon=True, facecolor="white")
    fig.suptitle("Operating-Point Sweep on All 26 Unseen Test Clips (White-Ring Dot = t=0.50)", fontsize=13.2, fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(OUT / "05_threshold_tradeoff.png"); plt.close(fig)


def c06_timelines_r3(suite):
    cases = [
        ("ON7V2XiQFrM_01406", "A. Recovered Quiet Bed — DW Arabic Doc [test_r2] (Base missed 3 windows / 856 s/h)"),
        ("3f3xpW5oe4o_00000", "B. Suppressed Voices-Only — Reverb Quran Recitation [test_r2] (0% music)"),
        ("PWq9oL_BIY0_00000", "C. Rain & Thunder Fixed by Noise Neg + Soup — [test_r3_extra] (0% music: Exp G 12 FA -> Soup G+K 0 FA)"),
        ("bwi8SZLFe2U_00000", "D. Human-Verified Gold Anchor — Finjan Arabic Podcast [test_r2, Dec 10 human label]"),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(12.6, 10.0), sharex=False)
    for ax, (cid, title) in zip(axes, cases):
        tl = suite["timelines"][cid]
        t = np.array(tl["t"])
        gt = np.array(tl["music_gt"])
        ax.fill_between(t, 0, gt, color="#fecaca", alpha=0.65, label="Ground truth music = 1")
        ax.plot(t, tl["models"]["base"], color=PAL["base"], linestyle="--", linewidth=1.5, label="Base FireRedVAD")
        if cid == "PWq9oL_BIY0_00000":
            ax.plot(t, tl["models"]["exp_g_r3_aug"], color=PAL["exp_g_r3_aug"], linewidth=1.4, alpha=0.85, label="Exp G (no rain neg)")
        ax.plot(t, tl["models"]["soup_r3_gk"], color=PAL["soup_r3_gk"], linewidth=2.0, label="Final Soup G+K")
        ax.axhline(0.5, color="#475569", linestyle=":", linewidth=1.0, alpha=0.8)
        ax.set_ylim(-0.04, 1.08); ax.set_xlim(t[0], t[-1]); ax.set_ylabel("P(music)")
        ax.set_title(title, loc="left", fontsize=10.1)
    axes[-1].set_xlabel("Time in clip (seconds)")
    h, l = axes[2].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=8.8, bbox_to_anchor=(0.5, 1.01), frameon=True, facecolor="white")
    fig.suptitle("Probability Timelines on Unseen Test Clips (0.5 s Bins)", fontsize=13.2, fontweight="bold", y=1.035)
    fig.tight_layout(); fig.savefig(OUT / "06_timeline_case_studies.png"); plt.close(fig)


def c07_noise_ablation(suite):
    """Zoom-in chart showing how --p-noise + Soup G+K crushed rain/ocean/ambience."""
    clips = [
        ("PWq9oL_BIY0_00000", "Rain & Thunder\n[test_r3_extra]"),
        ("RrDuIvP4-KY_00000", "Arabic Stand-Up\n[test_r3_extra]"),
        ("6HSVJ6FOveI_00000", "Kids A Cappella\n[test_r3_extra]"),
        ("3f3xpW5oe4o_00000", "Reverb Quran\n[test_r2]"),
        ("TGCa2kyHFpM_00000", "Echo Chapel Chant\n[test_r2]"),
        ("eKuM3DJNelY_00000", "Mosque Lecture\n[test_r2]"),
    ]
    models = ["base", "exp_d_low_distill", "exp_g_r3_aug", "exp_k_r3_noise_aug", "soup_r3_gk"]
    fig, ax = plt.subplots(figsize=(12.2, 4.7))
    x = np.arange(len(clips)); w = 0.16
    for j, m in enumerate(models):
        vals = [suite["models"][m]["perClipTestAll"][cid]["windows"]["falseAlarms"] for cid, _ in clips]
        ax.bar(x + (j - 2) * w, vals, w, color=PAL[m], alpha=0.92, label=NAME[m])
        for i, v in enumerate(vals):
            if m in ("base", "soup_r3_gk"):
                ax.text(x[i] + (j - 2) * w, v + 0.5, f"{v}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if m == "soup_r3_gk" else "normal")
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in clips], fontsize=8.8)
    ax.set_ylabel("False-Alarm Windows (lower = better)")
    ax.set_ylim(0, 34)
    ax.set_title("Per-Clip False-Alarm Reduction Across Every Major Failure Mode (Unseen Test Clips, t=0.50)", fontsize=12.0, fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=8.2, frameon=True, facecolor="white")
    fig.tight_layout(); fig.savefig(OUT / "07_hard_negative_breakdown.png"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    suite = json.loads((RES / "eval_suite_r3.json").read_text())
    c01_dataset(rows)
    # Keep 02_base_failure_analysis.png already verified cleanly!
    c04_training_curves_r3()
    c03_r3_progression(suite)
    c05_threshold_r3(suite)
    c06_timelines_r3(suite)
    c07_noise_ablation(suite)
    print("Generated updated Round 3 charts in", OUT)


if __name__ == "__main__":
    main()
