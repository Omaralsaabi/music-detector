"""Strictly held-out v2.0 stress benchmark mirroring Ibrahim's Musicless evaluation matrix.

Constructs deterministic synthetic stress cases EXCLUSIVELY from held-out `test_all` speech
and music spans (zero overlap with `train` or `val`), plus evaluates the 3 named Ibrahim
regression snippets in ml/data/regression/ (never trained on).

Stress conditions (11.89 s windows, scored at both 0.50/250ms and 0.65/300ms):
  1. Dry speech control (40 clips, AR + EN) -> False Alarm count
  2. Simulated room reverb on those 40 speech clips: RT60 = 0.4s, 0.8s, 1.2s (120 clips) -> FA count
  3. Full-clip background music under speech at -9, -18, -24, -30 dB (160 clips) -> Miss count
  4. Short 1.0s & 2.0s transition cues/riffs inside speech at -9, -18, -24 dB (240 clips) -> Miss count
  5. Named regression snippets: Gerald Undone riff #1 & #2 (want catch), Mike O'Brien trimmer (want bypass)

Usage:
    ml/.venv/bin/python docs/research/music-detection/v2_stress_bench.py \
        --models base:.models/music-detector v1:ml/runs/soup_r3_gk ...
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ml"))

from musicdet import features
from musicdet.evaluate import has_run
from musicdet.labels import load_clips
from musicdet.mixer import HOP, rms

SR = 16000
WIN_SEC = 11.89
WIN_SAMPLES = int(WIN_SEC * SR)


def synth_rir(rt60: float, rng: np.random.Generator, sr: int = SR, fc_hz: float = 2800.0) -> np.ndarray:
    """Realistic multi-tap early reflections + HF-damped diffuse late tail (calibrated DRR)."""
    n = int(min(1.8, max(0.3, rt60 * 1.35)) * sr)
    t = np.arange(n, dtype=np.float32) / sr
    rir = np.zeros(n, dtype=np.float32)
    rir[0] = 1.0
    for _ in range(int(rng.integers(6, 12))):
        delay = int(rng.uniform(0.005, 0.065) * sr)
        if delay < n:
            rir[delay] += float(rng.uniform(-0.45, 0.45) * np.exp(-3.0 * delay / (rt60 * sr)))
    tau = rt60 / 6.907755
    tail = rng.standard_normal(n).astype(np.float32) * np.exp(-t / max(tau, 1e-3))
    # Frequency-domain HF damping (rooms absorb highs faster than lows)
    spec = np.fft.rfft(tail)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec /= np.sqrt(1.0 + (freqs / fc_hz) ** 2)
    tail = np.fft.irfft(spec, n=n).astype(np.float32)
    tail[:int(0.015 * sr)] = 0.0
    # Calibrate diffuse tail L2 energy relative to direct path (DRR ~ -4 dB to +4 dB)
    target_tail_l2 = float(rng.uniform(0.7, 1.8))
    tail *= target_tail_l2 / max(float(np.sqrt(np.sum(tail ** 2))), 1e-6)
    rir += tail
    rir /= max(float(np.sqrt(np.sum(rir ** 2))), 1e-6)
    return rir


def convolve_rir(x: np.ndarray, rir: np.ndarray) -> np.ndarray:
    n_fft = 1 << int(np.ceil(np.log2(len(x) + len(rir) - 1)))
    y = np.fft.irfft(np.fft.rfft(x, n_fft) * np.fft.rfft(rir, n_fft), n_fft)[:len(x)].astype(np.float32)
    peak = float(np.abs(y).max())
    if peak > 0.98:
        y *= 0.98 / peak
    return y


def contiguous_spans(mask: np.ndarray, min_frames: int):
    padded = np.concatenate([[False], mask.astype(bool), [False]])
    diff = np.diff(padded.astype(np.int8))
    starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= min_frames]


def build_stress_set():
    data_dir = ROOT / "ml/data/labeling"
    sp = json.loads((data_dir / "split_r3.json").read_text())
    test_vids = set(sp["test_all"])
    clips = [c for c in load_clips(data_dir) if c.id.rsplit("_", 1)[0] in test_vids]
    min_f = int(WIN_SEC * 100) + 20

    # Collect clean dry speech spans (exclude mosque-reverb lecture eKuM3DJNelY and rain PWq9oL_BIY0)
    # and pure/music-dominant spans (base speech < 60/255 & music > 190/255) so SNR is genuinely calibrated!
    speech_spans, pure_music_spans = [], []
    for c in clips:
        valid = c.mask > 0.5
        if not c.id.startswith(("eKuM3DJNelY", "PWq9oL_BIY0")):
            for a, b in contiguous_spans(valid & (c.music < 0.5) & (c.singing < 0.5), min_f):
                speech_spans.append((c.id, c.audio, a, b))
        pred_p = data_dir / "clips" / c.id / "pred.json"
        if pred_p.exists():
            d = json.loads(pred_p.read_text())
            n = min(len(c.music), len(d["speech"]))
            pure = (valid[:n] & (c.music[:n] > 0.5) &
                    (np.array(d["speech"][:n]) < 60) & (np.array(d["music"][:n]) > 190))
            for a, b in contiguous_spans(pure, 220):  # >= 2.2s pure instrumental/music
                pure_music_spans.append((c.id, c.audio, a, b))

    def loop_to_len(seg: np.ndarray, target_n: int) -> np.ndarray:
        if len(seg) >= target_n:
            return seg[:target_n].copy()
        xf = min(int(0.08 * SR), len(seg) // 4)
        out = seg.copy()
        while len(out) < target_n:
            if xf > 0:
                fade = np.linspace(0.0, 1.0, xf, dtype=np.float32)
                tail = out[-xf:] * (1.0 - fade) + seg[:xf] * fade
                out = np.concatenate([out[:-xf], tail, seg[xf:]])
            else:
                out = np.concatenate([out, seg])
        return out[:target_n].astype(np.float32)

    rng = np.random.default_rng(20261224)
    n_base = 40
    dry_speech = []
    for _ in range(n_base):
        cid, audio, a, b = speech_spans[int(rng.integers(len(speech_spans)))]
        sf0 = int(rng.integers(a, max(a + 1, b - int(WIN_SEC * 100)))) * HOP
        x = audio[sf0:sf0 + WIN_SAMPLES].astype(np.float32, copy=True)
        # Normalize to -22 dBFS
        x = x / max(rms(x), 1e-5) * float(10 ** (-22.0 / 20.0))
        dry_speech.append(x)

    music_crops = []
    for _ in range(n_base):
        cid, audio, a, b = pure_music_spans[int(rng.integers(len(pure_music_spans)))]
        span_len_f = b - a
        if span_len_f > int(WIN_SEC * 100) + 10:
            sf0 = int(rng.integers(a, b - int(WIN_SEC * 100))) * HOP
            m = audio[sf0:sf0 + WIN_SAMPLES].astype(np.float32, copy=True)
        else:
            seg = audio[a * HOP:b * HOP].astype(np.float32, copy=True)
            m = loop_to_len(seg, WIN_SAMPLES)
        music_crops.append(m)

    cases = {"dry_speech": dry_speech}
    for rt60 in (0.4, 0.8, 1.2):
        cases[f"reverb_{rt60:.1f}s"] = [convolve_rir(x, synth_rir(rt60, rng)) for x in dry_speech]

    for snr_db in (-9, -18, -24, -30):
        arr = []
        for x, m in zip(dry_speech, music_crops):
            scale = rms(x) * float(10 ** (snr_db / 20.0)) / max(rms(m), 1e-5)
            mix = x + m * scale
            peak = float(np.abs(mix).max())
            if peak > 0.99: mix = mix * (0.99 / peak)
            arr.append(mix.astype(np.float32))
        cases[f"full_{snr_db}dB"] = arr

    for dur_s in (1.0, 2.0):
        c_n = int(dur_s * SR)
        onset = int(4.0 * SR)
        fade = int(0.05 * SR)
        env = np.ones(c_n, dtype=np.float32)
        env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        for snr_db in (-9, -18, -24):
            arr = []
            for x, m in zip(dry_speech, music_crops):
                seg = m[onset:onset + c_n] * env
                ref = rms(x[onset:onset + c_n])
                if ref < 1e-4: ref = rms(x)
                scale = ref * float(10 ** (snr_db / 20.0)) / max(rms(seg), 1e-5)
                mix = x.copy()
                mix[onset:onset + c_n] += seg * scale
                peak = float(np.abs(mix).max())
                if peak > 0.99: mix = mix * (0.99 / peak)
                arr.append(mix.astype(np.float32))
            cases[f"cue_{dur_s:.0f}s_{snr_db}dB"] = arr

    # Load named Ibrahim regression snippets if present (16 kHz mono via ffmpeg/librosa/sf)
    reg_dir = ROOT / "ml/data/regression"
    regressions = {}
    for name in ("gerald_riff1", "gerald_riff2", "mike_trimmer"):
        p = reg_dir / f"{name}.wav"
        if p.exists():
            a, sr = sf.read(str(p), dtype="float32")
            if a.ndim > 1: a = a.mean(axis=1)
            if sr != SR:
                # Linear/poly resample via numpy fft
                n_out = int(round(len(a) * SR / sr))
                a = np.interp(np.linspace(0, len(a) - 1, n_out), np.arange(len(a)), a).astype(np.float32)
            regressions[name] = a
    return cases, regressions


def max_sustained(probs: np.ndarray, run: int) -> float:
    """Highest threshold sustained for at least `run` consecutive frames."""
    if len(probs) < run:
        return 0.0
    # Sliding window minimum of length `run`, then max across positions
    from numpy.lib.stride_tricks import sliding_window_view
    return float(sliding_window_view(probs, run).min(axis=1).max())


def eval_model(onnx_path: pathlib.Path, mean, istd, cases, regressions):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def infer(audio):
        feat = ((features.fbank(audio) - mean) * istd).astype(np.float32)[None]
        raw = sess.run(None, {in_name: feat})[0][0]
        if raw.min() < -0.01 or raw.max() > 1.01:
            raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))
        return raw[:, 2]

    out = {"stress": {}, "regressions": {}}
    for cname, arr in cases.items():
        is_pos = cname.startswith(("full_", "cue_"))
        hits_50 = hits_65 = 0
        for x in arr:
            p = infer(x)
            if has_run(p, 0.50, 25): hits_50 += 1
            if has_run(p, 0.65, 30): hits_65 += 1
        n = len(arr)
        if is_pos:
            out["stress"][cname] = {"n": n, "miss_050_250": n - hits_50, "miss_065_300": n - hits_65}
        else:
            out["stress"][cname] = {"n": n, "fa_050_250": hits_50, "fa_065_300": hits_65}

    for rname, a in regressions.items():
        p = infer(a)
        out["regressions"][rname] = {
            "sustained_250ms": round(max_sustained(p, 25), 4),
            "sustained_300ms": round(max_sustained(p, 30), 4),
            "p_max": round(float(p.max()), 4),
            "hit_050_250": bool(has_run(p, 0.50, 25)),
            "hit_065_300": bool(has_run(p, 0.65, 30)),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name:dir pairs")
    ap.add_argument("--out", default=str(ROOT / "docs/research/music-detection/results/v2_stress.json"))
    args = ap.parse_args()

    mean, istd = features.read_cmvn(ROOT / ".models/music-detector/cmvn.ark")
    cases, regressions = build_stress_set()
    print(f"Built held-out stress set: { {k: len(v) for k, v in cases.items()} } | regressions={list(regressions.keys())}", flush=True)

    results = {}
    for spec in args.models:
        name, path = spec.split(":", 1)
        mdir = ROOT / path
        op = mdir / "fireredvad_aed.onnx"
        if not op.exists(): op = mdir / "music_gate.onnx"
        r = eval_model(op, mean, istd, cases, regressions)
        results[name] = r
        st = r["stress"]
        print(f"\n=== {name} ===")
        print(f"  NON-MUSIC FA (0.50/250ms | 0.65/300ms): dry={st['dry_speech']['fa_050_250']}|{st['dry_speech']['fa_065_300']}  "
              f"rir0.4={st['reverb_0.4s']['fa_050_250']}|{st['reverb_0.4s']['fa_065_300']}  "
              f"rir0.8={st['reverb_0.8s']['fa_050_250']}|{st['reverb_0.8s']['fa_065_300']}  "
              f"rir1.2={st['reverb_1.2s']['fa_050_250']}|{st['reverb_1.2s']['fa_065_300']}  (of 40)")
        print(f"  FULL MISS    (0.50/250ms | 0.65/300ms): -9={st['full_-9dB']['miss_050_250']}|{st['full_-9dB']['miss_065_300']}  "
              f"-18={st['full_-18dB']['miss_050_250']}|{st['full_-18dB']['miss_065_300']}  "
              f"-24={st['full_-24dB']['miss_050_250']}|{st['full_-24dB']['miss_065_300']}  "
              f"-30={st['full_-30dB']['miss_050_250']}|{st['full_-30dB']['miss_065_300']}  (of 40)")
        print(f"  2s CUE MISS  (0.50/250ms | 0.65/300ms): -9={st['cue_2s_-9dB']['miss_050_250']}|{st['cue_2s_-9dB']['miss_065_300']}  "
              f"-18={st['cue_2s_-18dB']['miss_050_250']}|{st['cue_2s_-18dB']['miss_065_300']}  "
              f"-24={st['cue_2s_-24dB']['miss_050_250']}|{st['cue_2s_-24dB']['miss_065_300']}  (of 40)")
        print(f"  1s CUE MISS  (0.50/250ms | 0.65/300ms): -9={st['cue_1s_-9dB']['miss_050_250']}|{st['cue_1s_-9dB']['miss_065_300']}  "
              f"-18={st['cue_1s_-18dB']['miss_050_250']}|{st['cue_1s_-18dB']['miss_065_300']}  "
              f"-24={st['cue_1s_-24dB']['miss_050_250']}|{st['cue_1s_-24dB']['miss_065_300']}  (of 40)")
        print("  REGRESSIONS:", r["regressions"])

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
