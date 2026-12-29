"""Canonical single-denominator evaluation suite for Music Gate v2.0.

Evaluates Base FireRedVAD AED, Music Gate v1.0, and Music Gate v2.0 (plus key v2 ablations)
on the exact canonical 11.8886 s window grid (`musicdet.evaluate.score`) across:
  - Frozen `test_all` (16 videos, 26 clips, 413 windows) for apples-to-apples comparison
  - Brand-new `test_r4_extra` (3 hard v2 channels, 44 windows)
  - Full `test_v2_all` (19 videos, 29 clips, 457 windows)
  - Human-verified 3-clip anchor
  - Category breakdown (speech, quiet background music, voices-only/Quran, music-heavy, rain/ambience, v2 hard)
  - Threshold sweep (`0.40..0.75`) at `min_run=25` (250 ms) and `min_run=30` (300 ms)
  - Speech/singing head drift (MAE vs Base), ONNX parity, SHA-256, and CPU xRT throughput
  - Bounded 1.5s boundary edge-guard simulation vs raw gating vs 1-window carry

Writes `docs/research/music-detection/results/eval_suite_v2.json`.
"""
import hashlib
import json
import pathlib
import time
import sys

import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ml"))

from musicdet import features
from musicdet.evaluate import WINDOW_SECONDS, has_run, score
from musicdet.labels import load_clips


def run_onnx(onnx_path: pathlib.Path, feats: dict[str, np.ndarray], clips_by_id: dict):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    preds, raw_all = {}, {}
    t0 = time.time()
    total_audio_s = 0.0
    for cid, feat in feats.items():
        c = clips_by_id[cid]
        raw = sess.run(None, {in_name: feat})[0][0]
        if raw.min() < -0.01 or raw.max() > 1.01:
            raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))
        n = min(len(raw), len(c.music))
        preds[cid] = (raw[:n, 2], c.music[:n], c.mask[:n])
        raw_all[cid] = raw[:n]
        total_audio_s += len(c.audio) / 16000.0
    dt = max(time.time() - t0, 1e-6)
    return preds, raw_all, round(total_audio_s / dt, 1)


def sim_guards(sub, thr: float, run: int, edge_s: float = 1.5):
    win_f = int(round(WINDOW_SECONDS * 100))
    edge_f = int(round(edge_s * 100))
    tot = raw_pass = edge_pass = carry_pass = raw_miss = edge_miss = 0
    for p, y, m in sub:
        nw = len(p) // win_f
        raw_hit, truth, edge_l, edge_r = [], [], [], []
        for i in range(nw):
            sl = slice(i * win_f, (i + 1) * win_f)
            if m[sl].mean() < 0.5:
                continue
            pw, yw, mw = p[sl], y[sl], m[sl]
            h = has_run(pw, thr, run)
            t_has = bool((yw[mw > 0.5] > 0.5).sum() >= run)
            raw_hit.append(h)
            truth.append(t_has)
            edge_l.append(h and has_run(pw[:edge_f], thr, min(run, 15)))
            edge_r.append(h and has_run(pw[-edge_f:], thr, min(run, 15)))
        for i in range(len(raw_hit)):
            tot += 1
            eh = raw_hit[i] or (i > 0 and edge_r[i - 1]) or (i + 1 < len(raw_hit) and edge_l[i + 1])
            ch = raw_hit[i] or (i > 0 and raw_hit[i - 1])
            if not raw_hit[i]:
                raw_pass += 1
            if not eh:
                edge_pass += 1
            if not ch:
                carry_pass += 1
            if truth[i] and not raw_hit[i]:
                raw_miss += 1
            if truth[i] and not eh:
                edge_miss += 1
    return {
        "windows": tot,
        "rawPassShare": round(raw_pass / tot, 4),
        "edgeGuardPassShare": round(edge_pass / tot, 4),
        "oneWinCarryPassShare": round(carry_pass / tot, 4),
        "rawMiss": raw_miss,
        "edgeGuardMiss": edge_miss,
    }


def main():
    data_dir = ROOT / "ml/data/labeling"
    sp = json.loads((data_dir / "split_r4.json").read_text())
    clips = load_clips(data_dir)
    mean, istd = features.read_cmvn(ROOT / ".models/music-detector/cmvn.ark")

    eval_vids = set(sp["val"]) | set(sp["test_v2_all"])
    eval_clips = [c for c in clips if c.id.rsplit("_", 1)[0] in eval_vids]
    clips_by_id = {c.id: c for c in eval_clips}
    feats = {c.id: ((features.fbank(c.audio) - mean) * istd).astype(np.float32)[None] for c in eval_clips}

    models = [
        ("base", ROOT / ".models/music-detector/fireredvad_aed.onnx"),
        ("v1.0", ROOT / "ml/runs/soup_r3_gk/fireredvad_aed.onnx"),
        ("v2_a_rir", ROOT / "ml/runs/v2_a_rir_noise/fireredvad_aed.onnx"),
        ("v2_d_bal", ROOT / "ml/runs/v2_d_balanced/fireredvad_aed.onnx"),
        ("v2_f_rec", ROOT / "ml/runs/v2_f_recall_first/fireredvad_aed.onnx"),
        ("v2_g_rec", ROOT / "ml/runs/v2_g_recall_max/fireredvad_aed.onnx"),
        ("v2.0", ROOT / "ml/runs/music_gate_v2/music_gate.onnx"),
    ]

    human_ids = {"bwi8SZLFe2U_00000", "bwi8SZLFe2U_14890", "OTLmyjsf2vw_00302"}
    cat_vids = {
        "speech_clean": {"6HSVJ6FOveI", "TGCa2kyHFpM", "dwxiiQB0hZ4", "eKuM3DJNelY"},
        "voices_quran": {"3f3xpW5oe4o", "F0U6y8SAhd4", "QuT_zygTcvA"},
        "rain_ambience": {"PWq9oL_BIY0"},
        "quiet_bg_music": {"EC2gRvG1RlI", "ON7V2XiQFrM", "T4DN0SMW1JE", "bwi8SZLFe2U", "qsO-rULEfrk"},
        "music_heavy": {"OTLmyjsf2vw", "RrDuIvP4-KY", "VtGGjIhTANM"},
        "v2_hard_r4": set(sp["test_r4_extra"]),
    }

    out = {"windowSeconds": WINDOW_SECONDS, "splits": {k: len(v) for k, v in sp.items()}, "models": {}}
    base_raw = None

    for name, op in models:
        preds, raw_all, xrt = run_onnx(op, feats, clips_by_id)
        if name == "base":
            base_raw = raw_all
        sp_mae = float(np.mean([
            np.abs(raw_all[cid][:, 0] - base_raw[cid][:, 0]).mean()
            for cid in preds if cid.rsplit("_", 1)[0] in set(sp["test_v2_all"])
        ]))
        sg_mae = float(np.mean([
            np.abs(raw_all[cid][:, 1] - base_raw[cid][:, 1]).mean()
            for cid in preds if cid.rsplit("_", 1)[0] in set(sp["test_v2_all"])
        ]))

        mres = {
            "sha256": hashlib.sha256(op.read_bytes()).hexdigest(),
            "sizeBytes": op.stat().st_size,
            "cpuSpeedXRT": xrt,
            "speechDriftMAE": round(sp_mae, 4),
            "singingDriftMAE": round(sg_mae, 4),
            "splits": {},
            "categories": {},
            "sweep_test_all": [],
            "guards_test_v2_all": {},
        }
        for sname in ("val", "test", "test_r3_extra", "test_all", "test_r4_extra", "test_v2_all"):
            vset = set(sp[sname])
            sub = [preds[cid] for cid in sorted(preds) if cid.rsplit("_", 1)[0] in vset]
            mres["splits"][sname] = {
                "0.50_250ms": score(sub, threshold=0.50, min_run=25),
                "0.50_300ms": score(sub, threshold=0.50, min_run=30),
                "0.60_300ms": score(sub, threshold=0.60, min_run=30),
                "0.65_250ms": score(sub, threshold=0.65, min_run=25),
                "0.65_300ms": score(sub, threshold=0.65, min_run=30),
            }
        h_sub = [preds[cid] for cid in sorted(human_ids) if cid in preds]
        mres["splits"]["human_anchor"] = {
            "0.50_250ms": score(h_sub, threshold=0.50, min_run=25),
            "0.65_300ms": score(h_sub, threshold=0.65, min_run=30),
        }
        for cname, vset in cat_vids.items():
            sub = [preds[cid] for cid in sorted(preds) if cid.rsplit("_", 1)[0] in vset]
            mres["categories"][cname] = {
                "0.50_250ms": score(sub, threshold=0.50, min_run=25),
                "0.65_300ms": score(sub, threshold=0.65, min_run=30),
            }
        sub_all = [preds[cid] for cid in sorted(preds) if cid.rsplit("_", 1)[0] in set(sp["test_all"])]
        for thr in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
            r25 = score(sub_all, threshold=thr, min_run=25)
            r30 = score(sub_all, threshold=thr, min_run=30)
            mres["sweep_test_all"].append({
                "threshold": thr,
                "m25": {"f1": r25["frames"]["f1"], "p": r25["frames"]["precision"], "r": r25["frames"]["recall"],
                        "miss": r25["windows"]["missed"], "fa": r25["windows"]["falseAlarms"],
                        "passShare": r25["windows"]["passShare"]},
                "m30": {"f1": r30["frames"]["f1"], "p": r30["frames"]["precision"], "r": r30["frames"]["recall"],
                        "miss": r30["windows"]["missed"], "fa": r30["windows"]["falseAlarms"],
                        "passShare": r30["windows"]["passShare"]},
            })
        sub_v2 = [preds[cid] for cid in sorted(preds) if cid.rsplit("_", 1)[0] in set(sp["test_v2_all"])]
        mres["guards_test_v2_all"] = {
            "0.50_250ms": sim_guards(sub_v2, 0.50, 25),
            "0.65_300ms": sim_guards(sub_v2, 0.65, 30),
        }
        out["models"][name] = mres
        a50 = mres["splits"]["test_all"]["0.50_250ms"]
        a65 = mres["splits"]["test_all"]["0.65_300ms"]
        v50 = mres["splits"]["test_v2_all"]["0.50_250ms"]
        print(f"{name:10s} | test_all 0.50: F1={a50['frames']['f1']:.4f} R={a50['frames']['recall']:.3f} miss={a50['windows']['missed']}/413 FA={a50['windows']['falseAlarms']:3d} pass={a50['windows']['passShare']*100:4.1f}% | "
              f"0.65: miss={a65['windows']['missed']}/413 FA={a65['windows']['falseAlarms']:3d} pass={a65['windows']['passShare']*100:4.1f}% | "
              f"test_v2 0.50: miss={v50['windows']['missed']}/457 | {xrt:.0f}x RT", flush=True)

    out_p = ROOT / "docs/research/music-detection/results/eval_suite_v2.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
