"""Full Round 3 evaluation suite comparing Base, Round 2 winners, Round 3 ablations, and Model Soups.

Evaluates on:
  - full (112 clips / 70 channels / 5.54 h)
  - val (18 clips)
  - test_r2 (FROZEN original 12 videos / 20 clips — apples-to-apples vs Round 2!)
  - test_r3_extra (4 brand-new unseen Round 3 hard channels / 6 clips)
  - test_all (16 videos / 26 clips) + test_all_ar / test_all_en
  - human_anchor (3 human/user-verified clips)
  - Threshold sweep (0.15..0.85 step 0.05) on val, test_r2, and test_all
  - min_run sweep (11, 25, 30, 50 frames) on test_all
  - Speech/singing head drift vs frozen base teacher on test_all
  - ONNX parity, file size, CPU throughput (x realtime)
  - 0.5s timelines for Round 2 & Round 3 case studies

Writes docs/research/music-detection/results/eval_suite_r3.json
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ml"))

from musicdet import features
from musicdet.evaluate import score
from musicdet.labels import load_clips
from musicdet.model import DetectModel, onnx_parity

HUMAN_ANCHOR = {"bwi8SZLFe2U_00000", "bwi8SZLFe2U_14890", "OTLmyjsf2vw_00302"}
CASE_STUDIES = [
    "ON7V2XiQFrM_01406", "3f3xpW5oe4o_00000", "bwi8SZLFe2U_00000",
    "6HSVJ6FOveI_00000", "RrDuIvP4-KY_00000", "PWq9oL_BIY0_00000", "VtGGjIhTANM_01295",
]
THRESHOLDS = [round(0.15 + 0.05 * i, 2) for i in range(15)]


def video_of(cid: str) -> str:
    return cid.rsplit("_", 1)[0]


def infer_onnx(onnx_path: pathlib.Path, mean, istd, clips):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out = {}
    audio_s = infer_s = 0.0
    for c in clips:
        feat = ((features.fbank(c.audio) - mean) * istd).astype(np.float32)[None]
        t0 = time.perf_counter()
        raw = sess.run(None, {in_name: feat})[0][0]
        infer_s += time.perf_counter() - t0
        if raw.min() < -0.01 or raw.max() > 1.01:
            raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))
        out[c.id] = raw
        audio_s += len(c.audio) / 16000.0
    return out, audio_s / max(infer_s, 1e-6)


def pack(cs, probs_by_id):
    items = []
    for c in cs:
        p = probs_by_id[c.id]
        n = min(len(p), len(c.music))
        items.append((p[:n, 2], c.music[:n], c.mask[:n]))
    return items


def eval_min_run(cs, probs_by_id, threshold: float, min_run: int, pad: int = 200):
    tp = fp = fn = 0
    wt = wm = wf = wp = 0
    miss_s = tot_s = 0.0
    win = 1200
    for c in cs:
        p = probs_by_id[c.id]
        n = min(len(p), len(c.music))
        pred = p[:n, 2] >= threshold
        truth = c.music[:n] > 0.5
        mask = c.mask[:n] > 0.5
        tp += int((pred & truth & mask).sum())
        fp += int((pred & ~truth & mask).sum())
        fn += int((~pred & truth & mask).sum())
        for s in range(0, n, win):
            e = min(n, s + win)
            if e - s < 200 or not mask[s:e].any():
                continue
            ps, pe = max(0, s - pad), min(n, e + pad)
            hit = False; run = 0
            for v in pred[ps:pe]:
                run = run + 1 if v else 0
                if run >= min_run:
                    hit = True; break
            ms = float((truth[s:e] & mask[s:e]).sum()) / 100.0
            has = ms >= 0.5
            wt += 1; tot_s += ms
            if not hit:
                wp += 1
                if has:
                    wm += 1; miss_s += ms
            elif not has:
                wf += 1
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "threshold": threshold, "minRunFrames": min_run,
        "frames": {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)},
        "windows": {"total": wt, "missed": wm, "falseAlarms": wf, "passed": wp, "passShare": round(wp / max(wt, 1), 4)},
        "missedMusicSecondsPerHourOfMusic": round(3600.0 * miss_s / max(tot_s, 1e-6), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "docs/research/music-detection/results/eval_suite_r3.json"))
    args = ap.parse_args()

    data_dir = ROOT / "ml/data/labeling"
    sp = json.loads((data_dir / "split_r3.json").read_text())
    clips = load_clips(data_dir)
    base_dir = ROOT / ".models/music-detector"
    mean, istd = features.read_cmvn(base_dir / "cmvn.ark")

    meta_map = {}
    for c in clips:
        l = json.loads((data_dir / "clips" / c.id / "labels.json").read_text())
        m = json.loads((data_dir / "clips" / c.id / "meta.json").read_text())
        meta_map[c.id] = {
            "language": l.get("language") or m.get("language") or "?",
            "genre": l.get("genre") or m.get("genre") or "?",
            "title": m.get("source", {}).get("title", ""),
        }

    val_c = [c for c in clips if video_of(c.id) in set(sp["val"])]
    tr2_c = [c for c in clips if video_of(c.id) in set(sp["test"])]
    tr3_c = [c for c in clips if video_of(c.id) in set(sp["test_r3_extra"])]
    tall_c = [c for c in clips if video_of(c.id) in set(sp["test_all"])]
    hum_c = [c for c in clips if c.id in HUMAN_ANCHOR]

    models = [("base", base_dir)] + [(pathlib.Path(r).name, pathlib.Path(r)) for r in args.runs]
    res = {"thresholds": THRESHOLDS, "models": {}, "timelines": {}}
    base_probs = None

    for name, mdir in models:
        op = mdir / "fireredvad_aed.onnx"
        probs, x_rt = infer_onnx(op, mean, istd, clips)
        if name == "base":
            base_probs = probs
        pt = DetectModel.from_onnx(op).eval()
        parity = float(onnx_parity(pt, op))
        sha = hashlib.sha256(op.read_bytes()).hexdigest()

        splits_out = {}
        for sn, cs in [
            ("full", clips),
            ("val", val_c),
            ("test_r2", tr2_c),
            ("test_r3_extra", tr3_c),
            ("test_all", tall_c),
            ("test_all_ar", [c for c in tall_c if meta_map[c.id]["language"] == "ar"]),
            ("test_all_en", [c for c in tall_c if meta_map[c.id]["language"] == "en"]),
            ("human_anchor", hum_c),
        ]:
            splits_out[sn] = score(pack(cs, probs), threshold=0.5)

        sw_val = [{"threshold": t, **score(pack(val_c, probs), threshold=t)} for t in THRESHOLDS]
        sw_r2 = [{"threshold": t, **score(pack(tr2_c, probs), threshold=t)} for t in THRESHOLDS]
        sw_all = [{"threshold": t, **score(pack(tall_c, probs), threshold=t)} for t in THRESHOLDS]
        sw_hum = [{"threshold": t, **score(pack(hum_c, probs), threshold=t)} for t in THRESHOLDS]

        mr_all = [eval_min_run(tall_c, probs, t, mr) for t in (0.5, 0.55, 0.6, 0.65, 0.7) for mr in (11, 25, 30, 50)]

        sp_mae = sg_mae = mu_mae = 0.0; nf = 0
        for c in tall_c:
            p, b = probs[c.id], base_probs[c.id]; n = min(len(p), len(b))
            sp_mae += float(np.abs(p[:n, 0] - b[:n, 0]).sum())
            sg_mae += float(np.abs(p[:n, 1] - b[:n, 1]).sum())
            mu_mae += float(np.abs(p[:n, 2] - b[:n, 2]).sum())
            nf += n
        drift = {"speech_mae": round(sp_mae / nf, 4), "singing_mae": round(sg_mae / nf, 4), "music_mae": round(mu_mae / nf, 4)}

        pc_all = {}
        for c in tall_c:
            r = score(pack([c], probs), threshold=0.5)
            pc_all[c.id] = {**meta_map[c.id], "p_mean": round(float(probs[c.id][:, 2].mean()), 4), **r}

        res["models"][name] = {
            "onnxSizeMB": round(op.stat().st_size / (1024 * 1024), 3),
            "onnxParity": parity, "sha256": sha, "cpuRealtimeX": round(x_rt, 1),
            "driftVsBaseOnTestAll": drift,
            "splits": splits_out,
            "sweepVal": sw_val, "sweepTestR2": sw_r2, "sweepTestAll": sw_all, "sweepHuman": sw_hum,
            "minRunTestAll": mr_all, "perClipTestAll": pc_all,
        }

        for cid in CASE_STUDIES:
            if cid not in probs: continue
            p = probs[cid][:, 2]; co = next(c for c in clips if c.id == cid)
            n = min(len(p), len(co.music)); step = 50
            ts = [round((k + step / 2) / 100.0, 2) for k in range(0, n - step + 1, step)]
            pv = [round(float(p[k:k + step].mean()), 4) for k in range(0, n - step + 1, step)]
            gt = [round(float(co.music[k:k + step].mean()), 3) for k in range(0, n - step + 1, step)]
            res["timelines"].setdefault(cid, {"t": ts, "music_gt": gt, "models": {}})["models"][name] = pv

        v, r2, r3, ta, h = splits_out["val"], splits_out["test_r2"], splits_out["test_r3_extra"], splits_out["test_all"], splits_out["human_anchor"]
        print(f"{name:24s} | VAL F1={v['frames']['f1']:.4f} m={v['windows']['missed']} FA={v['windows']['falseAlarms']:2d} | R2 F1={r2['frames']['f1']:.4f} m={r2['windows']['missed']} FA={r2['windows']['falseAlarms']:3d} p={100*r2['windows']['passShare']:4.1f}% | R3X F1={r3['frames']['f1']:.4f} m={r3['windows']['missed']} FA={r3['windows']['falseAlarms']:2d} | ALL F1={ta['frames']['f1']:.4f} m={ta['windows']['missed']} FA={ta['windows']['falseAlarms']:3d} p={100*ta['windows']['passShare']:4.1f}% | HUM F1={h['frames']['f1']:.4f} m={h['windows']['missed']} FA={h['windows']['falseAlarms']:2d}", flush=True)

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
