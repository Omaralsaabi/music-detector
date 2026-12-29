"""Fine-tunes FireRedVAD AED's music output on synthetic mixtures (and labelled clips, when there are some).

    python -m musicdet.train --speech data/banks/speech --music data/banks/music \\
        [--noise data/banks/noise] [--acappella data/banks/acappella] [--labels data/labeling] \\
        --out runs/first --steps 20000

- Starts from the released weights (read from the ONNX file, no pickle).
- Music: binary cross-entropy against the mixer's exact targets (or the labels), positives weighted
  up (`--pos-weight`), because a missed window lets music through and a false alarm only costs time.
- Speech and singing: distilled from the frozen original model, so those outputs don't drift;
  labelled singing-only stretches and synthetic a cappella also count as singing.
- Labelled clips are split by video (all excerpts of a video on the same side): `--val-share` of
  videos are held out for validation, the rest are mixed into training (`--p-real`).
- Writes <out>/log.jsonl, best.pt / last.pt (state dicts), and fireredvad_aed.onnx + cmvn.ark for the
  best checkpoint, checked against PyTorch.
"""
import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset

from . import features
from .bank import Bank
from .evaluate import score
from .labels import LabelledClip, frames_for, load_clips, random_crop
from .mixer import HOP, WIN, MixConfig, Mixer, envelope, frame_db, random_eq, rms
from .model import DetectModel, onnx_parity

SAMPLE_RATE = 16000
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / ".models" / "music-detector"


def video_of(clip_id: str) -> str:
    return clip_id.rsplit("_", 1)[0]


def is_validation(clip_id: str, share: float) -> bool:
    digest = hashlib.sha1(video_of(clip_id).encode()).digest()
    return digest[0] / 256 < share


def _contiguous_spans(mask: np.ndarray, min_frames: int) -> list[tuple[int, int]]:
    """Returns [(start_frame, end_frame)] contiguous True runs of length >= min_frames."""
    padded = np.concatenate([[False], mask.astype(bool), [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= min_frames]


def build_remix_pools(clips: list[LabelledClip], seconds: float,
                      labels_dir: Path | None = None) -> dict[str, list[tuple[np.ndarray, int, int]]]:
    """Collects music, pure-music, speech/ambience, and voices-only singing spans from train clips only."""
    min_frames = frames_for(int(seconds * SAMPLE_RATE)) + 10
    short_frames = frames_for(int(2.6 * SAMPLE_RATE)) + 10
    pools: dict[str, list[tuple[np.ndarray, int, int]]] = {
        "music": [], "pure_music_long": [], "pure_music_short": [], "speech": [], "singing": [],
    }
    for c in clips:
        valid = c.mask > 0.5
        for a, b in _contiguous_spans(valid & (c.music > 0.5), min_frames):
            pools["music"].append((c.audio, a, b))
        for a, b in _contiguous_spans(valid & (c.music < 0.5) & (c.singing < 0.5), min_frames):
            pools["speech"].append((c.audio, a, b))
        for a, b in _contiguous_spans(valid & (c.music < 0.5) & (c.singing > 0.5), min_frames):
            pools["singing"].append((c.audio, a, b))
        if labels_dir is not None:
            pred_p = labels_dir / "clips" / c.id / "pred.json"
            if pred_p.exists():
                d = json.loads(pred_p.read_text())
                n = min(len(c.music), len(d["speech"]))
                pure = (valid[:n] & (c.music[:n] > 0.5) &
                        (np.array(d["speech"][:n]) < 60) & (np.array(d["music"][:n]) > 190))
                for a, b in _contiguous_spans(pure, min_frames):
                    pools["pure_music_long"].append((c.audio, a, b))
                for a, b in _contiguous_spans(pure, short_frames):
                    pools["pure_music_short"].append((c.audio, a, b))
    if not pools["pure_music_long"]:
        pools["pure_music_long"] = pools["music"]
    if not pools["pure_music_short"]:
        pools["pure_music_short"] = pools["pure_music_long"]
    return pools


def synth_rir(rt60: float, rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Fast vectorized synthetic room impulse response with early reflections + HF-damped diffuse tail."""
    n = int(min(1.8, max(0.25, rt60 * 1.35)) * sr)
    t = np.arange(n, dtype=np.float32) / sr
    rir = np.zeros(n, dtype=np.float32)
    rir[0] = 1.0
    for _ in range(int(rng.integers(5, 13))):
        delay = int(rng.uniform(0.004, 0.065) * sr)
        if delay < n:
            rir[delay] += float(rng.uniform(-0.5, 0.5) * np.exp(-3.0 * delay / (rt60 * sr)))
    tau = rt60 / 6.907755
    tail = rng.standard_normal(n).astype(np.float32) * np.exp(-t / max(tau, 1e-3))
    fc_hz = float(rng.uniform(1600.0, 5200.0))
    spec = np.fft.rfft(tail)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec /= np.sqrt(1.0 + (freqs / fc_hz) ** 2)
    tail = np.fft.irfft(spec, n=n).astype(np.float32)
    tail[:int(rng.uniform(0.010, 0.025) * sr)] = 0.0
    target_tail_l2 = float(rng.uniform(0.45, 2.1))
    tail *= target_tail_l2 / max(float(np.sqrt(np.sum(tail ** 2))), 1e-6)
    rir += tail
    rir /= max(float(np.sqrt(np.sum(rir ** 2))), 1e-6)
    return rir


def apply_reverb(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Convolves waveform with a randomized synthetic room impulse response (RT60 0.25-1.35s)."""
    rt60 = float(np.exp(rng.uniform(np.log(0.25), np.log(1.35))))
    rir = synth_rir(rt60, rng)
    n_fft = 1 << int(np.ceil(np.log2(len(audio) + len(rir) - 1)))
    y = np.fft.irfft(np.fft.rfft(audio, n_fft) * np.fft.rfft(rir, n_fft), n_fft)[:len(audio)].astype(np.float32)
    # Match RMS closely to input to avoid unexpected level shifts
    in_r = max(rms(audio), 1e-5)
    y *= in_r / max(rms(y), 1e-5)
    peak = float(np.abs(y).max())
    if peak > 0.99:
        y *= 0.99 / peak
    return y


def _synth_motor_hum(n: int, rng: np.random.Generator) -> np.ndarray:
    """Synthetic mechanical motor / trimmer / fan / vacuum harmonic drone + airflow rattle (music=0)."""
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # Slowly wandering motor RPM (fundamental 55-260 Hz)
    f0_base = float(rng.uniform(55.0, 260.0))
    drift_hz = float(rng.uniform(0.15, 1.2))
    drift_depth = float(rng.uniform(0.02, 0.22))
    f_inst = f0_base * (1.0 + drift_depth * np.sin(2.0 * np.pi * drift_hz * t + rng.uniform(0, 2 * np.pi)))
    phase = 2.0 * np.pi * np.cumsum(f_inst) / SAMPLE_RATE
    x = np.zeros(n, dtype=np.float32)
    n_harm = int(rng.integers(5, 16))
    for k in range(1, n_harm + 1):
        amp = float(rng.uniform(0.4, 1.2)) / (k ** float(rng.uniform(0.6, 1.3)))
        x += (amp * np.sin(k * phase + rng.uniform(0, 2 * np.pi))).astype(np.float32)
    # Add broadband motor/airflow noise
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    spec /= np.maximum(freqs, 40.0) ** float(rng.uniform(0.2, 0.9))
    airflow = np.fft.irfft(spec, n=n).astype(np.float32)
    x = x / max(rms(x), 1e-6) + float(rng.uniform(0.25, 0.9)) * airflow / max(rms(airflow), 1e-6)
    # Optional throttle burst envelope (rev up / idle)
    if rng.random() < 0.45:
        env = np.full(n, float(rng.uniform(0.2, 0.5)), dtype=np.float32)
        b_len = int(rng.uniform(1.0, 4.5) * SAMPLE_RATE)
        b_start = int(rng.integers(0, max(1, n - b_len)))
        fade = int(0.15 * SAMPLE_RATE)
        ramp = np.ones(b_len, dtype=np.float32)
        if b_len > 2 * fade:
            ramp[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            ramp[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        env[b_start:b_start + b_len] = np.maximum(env[b_start:b_start + b_len], ramp)
        x *= env
    return x


def reverb_speech_negative(pools, seconds: float, rng: np.random.Generator):
    """Dedicated reverberant non-music hard negative (speech, singing, or speech+motor convolved with RIR)."""
    n = int(seconds * SAMPLE_RATE)
    frames = frames_for(n)
    use_singing = len(pools["singing"]) > 0 and rng.random() < 0.22
    x = _crop_span(pools["singing"] if use_singing else pools["speech"], seconds, rng)
    # 20% of the time overlay mechanical motor/hum or second overlapping voice before room reverb
    if rng.random() < 0.20:
        ref = max(rms(x), 0.02)
        if rng.random() < 0.65:
            extra = _synth_motor_hum(n, rng)
            extra *= ref * float(10 ** (rng.uniform(-18.0, 2.0) / 20.0)) / max(rms(extra), 1e-6)
        else:
            extra = _crop_span(pools["speech"], seconds, rng)
            extra *= ref * float(10 ** (rng.uniform(-14.0, 2.0) / 20.0)) / max(rms(extra), 1e-6)
        x = (x + extra).astype(np.float32)
    # Strong diverse room acoustics (RT60 0.28-1.50s)
    rt60 = float(np.exp(rng.uniform(np.log(0.28), np.log(1.50))))
    rir = synth_rir(rt60, rng)
    n_fft = 1 << int(np.ceil(np.log2(len(x) + len(rir) - 1)))
    y = np.fft.irfft(np.fft.rfft(x, n_fft) * np.fft.rfft(rir, n_fft), n_fft)[:n].astype(np.float32)
    if rng.random() < 0.6:
        y = random_eq(y, rng)
    y = y / max(rms(y), 1e-5) * float(10 ** (rng.uniform(-34.0, -14.0) / 20.0))
    peak = float(np.abs(y).max())
    if peak > 0.99:
        y *= 0.99 / peak
    sg_target = np.ones(frames, np.float32) if use_singing else np.zeros(frames, np.float32)
    return y, {"music": np.zeros(frames, np.float32), "speech": None,
               "singing": sg_target, "mask": np.ones(frames, np.float32)}


def short_cue_sample(pools, seconds: float, rng: np.random.Generator, p_reverb: float = 0.30):
    """Injects 1-2 short musical cues/transition riffs (0.6-2.6s) into real train speech/singing.

    50% standalone chapter-transition riffs (speech paused/ducked during the 0.6-2.2s riff, sharp attack);
    50% brief background cues underneath continuous speech (-22 to 0 dB, smooth or sharp fade).
    """
    n = int(seconds * SAMPLE_RATE)
    frames = frames_for(n)
    use_singing = len(pools["singing"]) > 0 and rng.random() < 0.12
    base = _crop_span(pools["singing"] if use_singing else pools["speech"], seconds, rng)
    if p_reverb > 0 and rng.random() < p_reverb:
        base = apply_reverb(base, rng)
    ref_global = max(rms(base), 0.02)

    music_stem = np.zeros(n, dtype=np.float32)
    base_duck = np.ones(n, dtype=np.float32)
    n_cues = 2 if rng.random() < 0.25 else 1
    for _ in range(n_cues):
        standalone = rng.random() < 0.50
        # Bias toward ultra-short 0.5-1.5s cues (60%) alongside 1.5-2.6s cues (40%)
        if rng.random() < 0.60:
            dur = float(rng.uniform(0.55, 1.45))
        else:
            dur = float(rng.uniform(1.45, 2.60))
        c_n = int(dur * SAMPLE_RATE)
        mu = _crop_span(pools["pure_music_short"], dur, rng, speed_perturb=(rng.random() < 0.55))
        if standalone:
            fi = int(rng.uniform(0.01, 0.04) * SAMPLE_RATE)
            fo = int(rng.uniform(0.02, 0.10) * SAMPLE_RATE)
        else:
            fi = int(rng.uniform(0.04, 0.22) * SAMPLE_RATE)
            fo = int(rng.uniform(0.06, 0.28) * SAMPLE_RATE)
        env = np.ones(c_n, dtype=np.float32)
        if fi > 1 and fi < c_n // 2:
            env[:fi] = np.linspace(0.0, 1.0, fi, dtype=np.float32)
        if fo > 1 and fo < c_n // 2:
            env[-fo:] = np.linspace(1.0, 0.0, fo, dtype=np.float32)
        mu = mu * env
        margin = int(0.25 * SAMPLE_RATE)
        onset = int(rng.integers(margin, max(margin + 1, n - c_n - margin)))
        if standalone:
            # Pause or heavily duck speech during the transition riff (like YouTube chapter stingers)
            duck_level = float(rng.choice([0.0, 0.0, 0.05, 0.15]))
            base_duck[onset:onset + c_n] = np.minimum(base_duck[onset:onset + c_n],
                                                      1.0 - (1.0 - duck_level) * env)
            snr_db = float(rng.uniform(-8.0, 8.0))
            mu *= ref_global * float(10 ** (snr_db / 20.0)) / max(rms(mu), 1e-6)
        else:
            local_ref = max(rms(base[onset:onset + c_n]), ref_global * 0.4)
            snr_db = float(rng.uniform(-24.0, 2.0))
            mu *= local_ref * float(10 ** (snr_db / 20.0)) / max(rms(mu), 1e-6)
        music_stem[onset:onset + c_n] += mu

    base = base * base_duck
    mix = base + music_stem
    if rng.random() < 0.5:
        eq_seed = int(rng.integers(1 << 31))
        base = random_eq(base, np.random.default_rng(eq_seed))
        music_stem = random_eq(music_stem, np.random.default_rng(eq_seed))
        mix = base + music_stem
    gain = float(10 ** (rng.uniform(-32.0, -14.0) / 20.0)) / max(rms(mix), 1e-6)
    peak = float(np.abs(mix).max()) * gain
    if peak > 0.99:
        gain *= 0.99 / peak
    mix = (mix * gain).astype(np.float32)
    music_stem = (music_stem * gain).astype(np.float32)

    mix_db = frame_db(mix, frames, 15)
    mu_db = frame_db(music_stem, frames, 10)
    mu_target = (mu_db > np.maximum(-68.0, mix_db - 35.0)).astype(np.float32)
    sg_target = np.ones(frames, np.float32) if use_singing else np.zeros(frames, np.float32)
    return mix, {"music": mu_target, "speech": None, "singing": sg_target, "mask": np.ones(frames, np.float32)}


def quiet_bed_sample(pools, seconds: float, rng: np.random.Generator, p_reverb: float = 0.25,
                     snr_min: float = -26.0, neg_share: float = 0.50):
    """Calibrated quiet background music (snr_min to -10 dB) paired with non-music hard negatives."""
    n = int(seconds * SAMPLE_RATE)
    frames = frames_for(n)
    use_singing = len(pools["singing"]) > 0 and rng.random() < 0.15
    base = _crop_span(pools["singing"] if use_singing else pools["speech"], seconds, rng)
    if p_reverb > 0 and rng.random() < p_reverb:
        base = apply_reverb(base, rng)
    ref = max(rms(base), 0.02)

    if rng.random() < neg_share:
        if rng.random() < 0.55:
            bed = _synth_motor_hum(n, rng)
        else:
            white = rng.standard_normal(n).astype(np.float32)
            spec = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
            spec /= np.maximum(freqs, 25.0) ** float(rng.uniform(0.5, 1.5))
            bed = np.fft.irfft(spec, n=n).astype(np.float32)
        bed *= ref * float(10 ** (rng.uniform(-26.0, -6.0) / 20.0)) / max(rms(bed), 1e-6)
        mix = (base + bed).astype(np.float32)
        gain = float(10 ** (rng.uniform(-32.0, -14.0) / 20.0)) / max(rms(mix), 1e-6)
        peak = float(np.abs(mix).max()) * gain
        if peak > 0.99:
            gain *= 0.99 / peak
        mix *= gain
        sg_target = np.ones(frames, np.float32) if use_singing else np.zeros(frames, np.float32)
        return mix, {"music": np.zeros(frames, np.float32), "speech": None,
                     "singing": sg_target, "mask": np.ones(frames, np.float32)}

    mu = _crop_span(pools["pure_music_long"], seconds, rng, speed_perturb=(rng.random() < 0.55))
    mu *= envelope(n, rng, rng.random() < 0.35)
    if not use_singing and rng.random() < 0.35:
        speaking = np.convolve(np.abs(base), np.ones(4000) / 4000, mode="same")
        mu *= 1.0 - float(rng.uniform(0.35, 0.70)) * (speaking > 0.3 * max(float(speaking.max()), 1e-6))
    snr_db = float(rng.uniform(snr_min, -10.0))
    mu *= ref * float(10 ** (snr_db / 20.0)) / max(rms(mu), 1e-6)
    mix = (base + mu).astype(np.float32)
    if rng.random() < 0.5:
        eq_seed = int(rng.integers(1 << 31))
        base = random_eq(base, np.random.default_rng(eq_seed))
        mu = random_eq(mu, np.random.default_rng(eq_seed))
        mix = (base + mu).astype(np.float32)
    gain = float(10 ** (rng.uniform(-32.0, -14.0) / 20.0)) / max(rms(mix), 1e-6)
    peak = float(np.abs(mix).max()) * gain
    if peak > 0.99:
        gain *= 0.99 / peak
    mix *= gain
    mu *= gain

    mix_db = frame_db(mix, frames, 40)
    mu_db = frame_db(mu, frames, 40)
    mu_target = (mu_db > np.maximum(-74.0, mix_db + min(-36.0, snr_min - 8.0))).astype(np.float32)
    sg_target = np.ones(frames, np.float32) if use_singing else np.zeros(frames, np.float32)
    return mix, {"music": mu_target, "speech": None, "singing": sg_target, "mask": np.ones(frames, np.float32)}


def _speed_perturb(x: np.ndarray, rng: np.random.Generator, lo: float = 0.88, hi: float = 1.14) -> np.ndarray:
    """Fast pitch+tempo perturbation via linear resampling, keeping exact output length."""
    rate = float(rng.uniform(lo, hi))
    n = len(x)
    idx = np.arange(n, dtype=np.float32) * rate
    idx = np.clip(idx, 0.0, n - 1.001)
    i0 = idx.astype(np.int32)
    frac = idx - i0
    return ((1.0 - frac) * x[i0] + frac * x[i0 + 1]).astype(np.float32)


def _crop_span(pool, seconds: float, rng: np.random.Generator, speed_perturb: bool = False) -> np.ndarray:
    n = int(seconds * SAMPLE_RATE)
    rate = float(rng.uniform(0.88, 1.14)) if speed_perturb else 1.0
    need_n = int(math.ceil(n * max(1.0, rate))) + 2
    need_frames = frames_for(need_n)
    audio, a, b = pool[rng.integers(len(pool))]
    if b - a <= need_frames:
        need_frames = frames_for(n)
        rate = 1.0
        need_n = n
    start_frame = int(rng.integers(a, max(a + 1, b - need_frames)))
    start = start_frame * HOP
    seg = audio[start:start + need_n].astype(np.float32, copy=True)
    if len(seg) < need_n:
        seg = np.pad(seg, (0, need_n - len(seg)))
    if rate != 1.0:
        idx = np.arange(n, dtype=np.float32) * rate
        idx = np.clip(idx, 0.0, len(seg) - 1.001)
        i0 = idx.astype(np.int32)
        frac = idx - i0
        return ((1.0 - frac) * seg[i0] + frac * seg[i0 + 1]).astype(np.float32)
    return seg[:n]


def remix_sample(pools, seconds: float, rng: np.random.Generator,
                 snr_range: tuple[float, float] = (-28.0, 4.0),
                 audible_db: float = -35.0, floor_dbfs: float = -62.0,
                 neg_share: float = 0.25):
    """Zero-disk in-memory cross-mix of train-split real spans with exact frame-level targets."""
    n = int(seconds * SAMPLE_RATE)
    frames = frames_for(n)
    has_speech = len(pools["speech"]) > 0
    has_music = len(pools["music"]) > 0
    has_singing = len(pools["singing"]) > 0

    mode = rng.random()
    # neg_share of remixes are hard non-music negatives (singing+speech, or speech+speech);
    # remaining (1 - neg_share) mix music over speech (75%) or music behind singing (25%).
    use_neg = (has_singing or has_speech) and (mode < neg_share or not has_music)
    stems = {}
    if has_speech:
        stems["speech"] = _crop_span(pools["speech"], seconds, rng)
    ref = rms(stems["speech"]) if "speech" in stems and rms(stems["speech"]) > 1e-4 else 0.05

    if use_neg:
        if has_singing and (not has_speech or rng.random() < 0.75):
            sg = _crop_span(pools["singing"], seconds, rng)
            sg *= envelope(n, rng, rng.random() < 0.5)
            sg_db = rng.uniform(-16.0, 8.0)
            stems["singing"] = sg * (ref * 10 ** (sg_db / 20.0) / max(rms(sg), 1e-6))
        elif has_speech:
            # Overlap two distinct speech/ambience spans (crowds, rain+talk, laughter+voice)
            sp2 = _crop_span(pools["speech"], seconds, rng)
            sp2 *= envelope(n, rng, rng.random() < 0.5)
            sp2_db = rng.uniform(-18.0, 4.0)
            stems["speech"] = stems["speech"] + sp2 * (ref * 10 ** (sp2_db / 20.0) / max(rms(sp2), 1e-6))
    elif has_music:
        if has_singing and rng.random() < 0.25:
            # Music behind singing (must still be labeled music=1!)
            stems.pop("speech", None)
            sg = _crop_span(pools["singing"], seconds, rng)
            stems["singing"] = sg
            ref = rms(sg) if rms(sg) > 1e-4 else 0.05
        mu = _crop_span(pools["music"], seconds, rng)
        mu *= envelope(n, rng, rng.random() < 0.5)
        if "speech" in stems and rng.random() < 0.35:
            speaking = np.convolve(np.abs(stems["speech"]), np.ones(4000) / 4000, mode="same")
            mu *= 1.0 - rng.uniform(0.4, 0.85) * (speaking > 0.3 * max(float(speaking.max()), 1e-6))
        mu_db = rng.uniform(*snr_range)
        stems["music"] = mu * (ref * 10 ** (mu_db / 20.0) / max(rms(mu), 1e-6))

    mix = np.sum(list(stems.values()), axis=0).astype(np.float32)
    if rng.random() < 0.6:
        eq_seed = int(rng.integers(1 << 31))
        stems = {k: random_eq(v, np.random.default_rng(eq_seed)) for k, v in stems.items()}
        mix = np.sum(list(stems.values()), axis=0).astype(np.float32)
    gain = 10 ** (rng.uniform(-34.0, -14.0) / 20.0) / max(rms(mix), 1e-6)
    peak = float(np.abs(mix).max()) * gain
    if peak > 0.99:
        gain *= 0.99 / peak
    mix *= gain
    stems = {k: v * gain for k, v in stems.items()}

    mix_db = frame_db(mix, frames, 50)
    def audible(name, smooth):
        if name not in stems:
            return np.zeros(frames, np.float32)
        level = frame_db(stems[name], frames, smooth)
        return (level > np.maximum(floor_dbfs, mix_db + audible_db)).astype(np.float32)

    return mix, {
        "music": audible("music", 50),
        "speech": None,
        "singing": audible("singing", 20),
        "mask": np.ones(frames, np.float32),
    }


def synth_ambience_negative(seconds: float, rng: np.random.Generator, speech_pool=None, p_reverb: float = 0.20):
    """Zero-disk broadband noise / rain / thunder / ocean / mechanical motor non-music negative."""
    n = int(seconds * SAMPLE_RATE)
    frames = frames_for(n)
    white = rng.standard_normal(n).astype(np.float32)
    # Random spectral slope: white, pink/brown, thunder/waves, or mechanical motor/appliance hum
    kind = rng.random()
    if kind < 0.15:
        x = white  # white hiss / heavy rain spray
    elif kind < 0.45:
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
        alpha = rng.uniform(0.5, 1.4)
        spec /= np.maximum(freqs, 20.0) ** alpha
        x = np.fft.irfft(spec, n=n).astype(np.float32)
    elif kind < 0.72:
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
        alpha = rng.uniform(0.8, 1.8)
        spec /= np.maximum(freqs, 15.0) ** alpha
        x = np.fft.irfft(spec, n=n).astype(np.float32)
        env_hz = rng.uniform(0.08, 0.45)
        t = np.linspace(0.0, seconds, n, dtype=np.float32)
        mod = 0.55 + 0.45 * np.sin(2.0 * np.pi * env_hz * t + rng.uniform(0, 2 * np.pi))
        x *= mod.astype(np.float32)
    else:
        # Mechanical motor / trimmer / vacuum / hairdryer / cabin hum
        x = _synth_motor_hum(n, rng)
    x = x / max(rms(x), 1e-6) * float(10 ** (rng.uniform(-40.0, -14.0) / 20.0))
    # 40% of the time, overlay real speech on top of the noise/motor bed (still music=0!)
    if speech_pool and rng.random() < 0.40:
        sp = _crop_span(speech_pool, seconds, rng)
        sp = sp / max(rms(sp), 1e-6) * float(10 ** (rng.uniform(-28.0, -16.0) / 20.0))
        x = x + sp
    if p_reverb > 0 and rng.random() < p_reverb:
        x = apply_reverb(x, rng)
    peak = float(np.abs(x).max())
    if peak > 0.99:
        x *= 0.99 / peak
    zeros = np.zeros(frames, np.float32)
    return x, {"music": zeros, "speech": None, "singing": zeros.copy(), "mask": np.ones(frames, np.float32)}


def augment_real(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Label-preserving gain jitter and gentle random EQ tilt."""
    x = audio.astype(np.float32, copy=True)
    if rng.random() < 0.7:
        x = random_eq(x, rng)
    gain_db = rng.uniform(-10.0, 6.0)
    x *= float(10 ** (gain_db / 20.0))
    peak = float(np.abs(x).max())
    if peak > 0.99:
        x *= 0.99 / peak
    return x


class Examples(IterableDataset):
    def __init__(self, args, real_clips, seed):
        super().__init__()
        self.args, self.real, self.seed = args, real_clips, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0) * 7919)
        a = self.args
        mixer = None
        if not a.real_only:
            mixer = Mixer(Bank(a.speech) if a.speech else None, Bank(a.music),
                          Bank(a.noise) if a.noise else None, Bank(a.acappella) if a.acappella else None,
                          MixConfig(seconds=a.seconds))
        need_pools = (a.p_remix > 0 or a.p_noise > 0 or a.p_short_cue > 0 or a.p_quiet_bed > 0 or a.p_reverb_neg > 0)
        labels_dir = Path(a.labels) if a.labels else None
        pools = build_remix_pools(self.real, a.seconds, labels_dir) if (self.real and need_pools) else None
        # Optional balanced clip sampling by video category/class
        mean, istd = features.read_cmvn(Path(a.base) / "cmvn.ark")
        while True:
            example = None
            u = rng.random()
            cut1 = a.p_noise
            cut2 = cut1 + a.p_reverb_neg
            cut3 = cut2 + a.p_remix
            cut4 = cut3 + a.p_short_cue
            cut5 = cut4 + a.p_quiet_bed
            if a.p_noise > 0 and u < cut1:
                example = synth_ambience_negative(a.seconds, rng, pools["speech"] if pools else None,
                                                  p_reverb=min(0.25, a.p_reverb))
            elif pools and pools["speech"] and a.p_reverb_neg > 0 and u < cut2:
                example = reverb_speech_negative(pools, a.seconds, rng)
            elif pools and a.p_remix > 0 and u < cut3:
                example = remix_sample(pools, a.seconds, rng,
                                       snr_range=(a.remix_snr_min, a.remix_snr_max),
                                       neg_share=a.remix_neg_share)
            elif pools and pools["speech"] and a.p_short_cue > 0 and u < cut4:
                example = short_cue_sample(pools, a.seconds, rng, p_reverb=a.p_reverb)
            elif pools and pools["speech"] and a.p_quiet_bed > 0 and u < cut5:
                example = quiet_bed_sample(pools, a.seconds, rng, p_reverb=a.p_reverb,
                                           snr_min=a.quiet_snr_min, neg_share=a.quiet_neg_share)
            elif self.real and (a.real_only or rng.random() < a.p_real):
                for _ in range(10):
                    example = random_crop(self.real[rng.integers(len(self.real))], a.seconds, rng)
                    if example is not None:
                        break
                if example is not None:
                    wav, targets = example
                    # Apply synthetic room reverb to dry non-music crops (p_reverb) and to music crops (0.5*p_reverb)
                    if a.p_reverb > 0:
                        is_music_crop = float(targets["music"].mean()) > 0.05
                        pr = (0.5 * a.p_reverb) if is_music_crop else a.p_reverb
                        if rng.random() < pr:
                            wav = apply_reverb(wav, rng)
                    if a.p_aug > 0 and rng.random() < a.p_aug:
                        wav = augment_real(wav, rng)
                    example = (wav, targets)
            if example is None:
                if mixer is None:
                    continue
                example = mixer.sample(rng)
            audio, t = example
            feat = (features.fbank(audio) - mean) * istd
            frames = min(len(feat), len(t["music"]))
            feat = feat[:frames].astype(np.float32)
            if a.spec_aug and rng.random() < 0.50:
                # Mild SpecAugment on normalized fbank (1-2 narrow freq masks + 1 short time mask)
                for _ in range(int(rng.integers(1, 3))):
                    fw = int(rng.integers(2, 9))
                    f0 = int(rng.integers(0, max(1, feat.shape[1] - fw)))
                    feat[:, f0:f0 + fw] = 0.0
                if frames > 30:
                    tw = int(rng.integers(4, 14))
                    t0 = int(rng.integers(0, frames - tw))
                    feat[t0:t0 + tw, :] = 0.0
            singing = t["singing"][:frames]
            yield (torch.from_numpy(feat),
                   torch.from_numpy(t["music"][:frames].astype(np.float32)),
                   torch.from_numpy(singing.astype(np.float32)),
                   torch.from_numpy(t["mask"][:frames].astype(np.float32)))


def collate(batch):
    frames = min(item[0].shape[0] for item in batch)
    return [torch.stack([item[i][:frames] for item in batch]) for i in range(4)]


def validation_set(args, count=192):
    rng = np.random.default_rng(12345)
    mixer = Mixer(Bank(args.speech) if args.speech else None, Bank(args.music),
                  Bank(args.noise) if args.noise else None, Bank(args.acappella) if args.acappella else None,
                  MixConfig(seconds=args.seconds))
    return [mixer.sample(rng) for _ in range(count)]


@torch.no_grad()
def evaluate(model, device, mean, istd, synthetic, real_val):
    model.eval()
    out = {}
    if synthetic:
        results = []
        for audio, t in synthetic:
            feat = torch.from_numpy(((features.fbank(audio) - mean) * istd).astype(np.float32))[None].to(device)
            probs = torch.sigmoid(model(feat))[0, :, 2].cpu().numpy()
            n = min(len(probs), len(t["music"]))
            results.append((probs[:n], t["music"][:n], t["mask"][:n]))
        out["synthetic"] = score(results)["frames"]
    if real_val:
        results = []
        for clip in real_val:
            feat = torch.from_numpy(((features.fbank(clip.audio) - mean) * istd).astype(np.float32))[None].to(device)
            probs = torch.sigmoid(model(feat))[0, :, 2].cpu().numpy()
            n = min(len(probs), len(clip.music))
            results.append((probs[:n], clip.music[:n], clip.mask[:n]))
        out["real"] = score(results)
    model.train()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speech"), p.add_argument("--music")
    p.add_argument("--noise"), p.add_argument("--acappella")
    p.add_argument("--labels", help="the labeller's data folder (clips marked done)")
    p.add_argument("--split", help="optional JSON manifest {train: [...], val: [...], test: [...]} of video IDs")
    p.add_argument("--real-only", action="store_true", help="train solely on labelled clips (+ optional remix/aug)")
    p.add_argument("--val-share", type=float, default=0.25)
    p.add_argument("--p-real", type=float, default=0.3)
    p.add_argument("--p-remix", type=float, default=0.0, help="share of examples built by in-memory cross-mixing")
    p.add_argument("--remix-snr-min", type=float, default=-28.0)
    p.add_argument("--remix-snr-max", type=float, default=4.0)
    p.add_argument("--remix-neg-share", type=float, default=0.25,
                   help="fraction of remixes that are non-music hard negatives (singing/ambience)")
    p.add_argument("--p-aug", type=float, default=0.0, help="share of real crops given gain+EQ augmentation")
    p.add_argument("--p-noise", type=float, default=0.0,
                   help="share of batches drawn from synthetic broadband noise/rain/ocean/motor negatives")
    p.add_argument("--p-reverb", type=float, default=0.0,
                   help="probability of convolving real/synthetic crops with a random synthetic RIR (RT60 0.25-1.35s)")
    p.add_argument("--p-reverb-neg", type=float, default=0.0,
                   help="share of batches drawn from dedicated reverberant non-music hard negatives")
    p.add_argument("--p-short-cue", type=float, default=0.0,
                   help="share of batches built by injecting 0.6-2.6s music cues/riffs into train speech")
    p.add_argument("--p-quiet-bed", type=float, default=0.0,
                   help="share of batches built with calibrated quiet music beds + quiet hard negatives")
    p.add_argument("--quiet-snr-min", type=float, default=-26.0,
                   help="minimum music-to-speech SNR (dB) for quiet_bed_sample")
    p.add_argument("--quiet-neg-share", type=float, default=0.50,
                   help="hard-negative fraction inside quiet_bed_sample")
    p.add_argument("--select-by", choices=["missed_then_recall", "missed_then_f1", "f1", "f1_pure", "f1_pass", "balanced"],
                   default="missed_then_recall")
    p.add_argument("--base", default=str(BASE))
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--pos-weight", type=float, default=2.0)
    p.add_argument("--distill", type=float, default=0.5)
    p.add_argument("--focal-gamma", type=float, default=0.0,
                   help="focal loss exponent on music BCE (0=standard BCE, 1.5-2.0 focuses hard cues & hard FAs)")
    p.add_argument("--peak-loss", type=float, default=0.0,
                   help="weight of differentiable 250ms sustained-peak window loss matching inference triggering")
    p.add_argument("--peak-pos-weight", type=float, default=2.0,
                   help="positive class weight inside the 250ms sustained-peak window loss")
    p.add_argument("--peak-run", type=int, default=25,
                   help="consecutive frames for sustained-peak loss (25 = 250 ms)")
    p.add_argument("--spec-aug", action="store_true",
                   help="enable mild SpecAugment (freq/time masking) on training fbank features")
    p.add_argument("--ema", type=float, default=0.0,
                   help="optional EMA decay (e.g. 0.995) for smoother, better-calibrated checkpoints")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if not args.real_only and not args.music:
        p.error("--music is required unless --real-only is set")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    device = torch.device(args.device if args.device != "auto" else
                          "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    base = Path(args.base)
    model = DetectModel.from_onnx(base / "fireredvad_aed.onnx").to(device).train()
    teacher = DetectModel.from_onnx(base / "fireredvad_aed.onnx").to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    mean, istd = features.read_cmvn(base / "cmvn.ark")

    clips = load_clips(Path(args.labels)) if args.labels else []
    if args.split:
        sp = json.loads(Path(args.split).read_text())
        train_vids, val_vids, test_vids = set(sp["train"]), set(sp["val"]), set(sp.get("test", []))
        real_train = [c for c in clips if video_of(c.id) in train_vids]
        real_val = [c for c in clips if video_of(c.id) in val_vids]
        real_test = [c for c in clips if video_of(c.id) in test_vids]
    else:
        real_val = [c for c in clips if is_validation(c.id, args.val_share)]
        real_train = [c for c in clips if not is_validation(c.id, args.val_share)]
        real_test = []
    synthetic_val = [] if args.real_only else validation_set(args)
    print(f"device={device} real_only={args.real_only} labelled clips: {len(real_train)} train, "
          f"{len(real_val)} val, {len(real_test)} test (untouched)")
    if args.p_remix > 0 or args.p_short_cue > 0 or args.p_quiet_bed > 0:
        pools = build_remix_pools(real_train, args.seconds, Path(args.labels) if args.labels else None)
        print(f"remix pools (train only): music={len(pools['music'])}, "
              f"pure_long={len(pools['pure_music_long'])}, pure_short={len(pools['pure_music_short'])}, "
              f"speech={len(pools['speech'])}, singing={len(pools['singing'])}")

    loader = DataLoader(Examples(args, real_train, args.seed), batch_size=args.batch, collate_fn=collate,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s + 1) / args.warmup) *
                                                 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    pos_weight = torch.tensor(args.pos_weight, device=device)
    peak_pos_weight = torch.tensor(args.peak_pos_weight, device=device)
    ema_model = None
    if args.ema > 0:
        ema_model = DetectModel.from_onnx(base / "fireredvad_aed.onnx").to(device).eval()
        ema_model.load_state_dict(model.state_dict())
        for param in ema_model.parameters():
            param.requires_grad_(False)
    log = (out / "log.jsonl").open("w")
    baseline = evaluate(model, device, mean, istd, synthetic_val, real_val)
    log.write(json.dumps({"step": 0, "eval": baseline}) + "\n")
    log.flush()
    print("step 0", json.dumps(baseline))

    def selection_key(result):
        if "real" not in result:
            return result["synthetic"]["recall"] * result["synthetic"]["precision"]
        f = result["real"]["frames"]
        w = result["real"]["windows"]
        if args.select_by == "missed_then_f1":
            return -w["missed"] * 1000 + f["f1"] * 100 + w["passShare"] * 10
        if args.select_by == "f1_pure":
            return f["f1"] * 100
        if args.select_by == "f1_pass":
            return f["f1"] * 100 + w["passShare"] * 20 - w["missed"] * 1.5
        if args.select_by == "f1":
            return f["f1"] * 100 - w["missed"] * 5
        if args.select_by == "balanced":
            # Strong penalty for missed music (>1s/h), reward F1 and passShare
            return f["f1"] * 100 + w["passShare"] * 25 - w["missed"] * 12 - w["falseAlarms"] * 0.5
        return -w["missed"] * 1000 + f["recall"] * 100 + f["precision"]

    best, best_key = 0, selection_key(baseline)
    torch.save(model.state_dict(), out / "best.pt")
    started = time.time()
    for step, (feat, music, singing, mask) in enumerate(loader, start=1):
        feat, music, singing, mask = (x.to(device) for x in (feat, music, singing, mask))
        logits = model(feat)
        logits_m = logits[..., 2]
        if args.focal_gamma > 0:
            bce_raw = F.binary_cross_entropy_with_logits(logits_m, music, reduction="none")
            prob_m = torch.sigmoid(logits_m)
            pt = torch.where(music > 0.5, prob_m, 1.0 - prob_m)
            w_cls = torch.where(music > 0.5, pos_weight, torch.ones_like(pos_weight))
            focal = w_cls * ((1.0 - pt).clamp(min=1e-4) ** args.focal_gamma) * bce_raw
            music_loss = (focal * mask).sum() / mask.sum().clamp(min=1)
        else:
            music_loss = (F.binary_cross_entropy_with_logits(logits_m, music, pos_weight=pos_weight,
                                                             reduction="none") * mask).sum() / mask.sum().clamp(min=1)

        peak_loss = torch.tensor(0.0, device=device)
        if args.peak_loss > 0 and logits_m.shape[1] >= args.peak_run:
            # Differentiable sustained-run window peak loss (exact match to 250ms inference rule!)
            # Mask out unsure frames so they never create fake peaks
            lm_clean = torch.where(mask > 0.5, logits_m, torch.full_like(logits_m, -12.0))
            k = args.peak_run
            min_run = -F.max_pool1d(-lm_clean.unsqueeze(1), kernel_size=k, stride=1).squeeze(1)
            avg_run = F.avg_pool1d(lm_clean.unsqueeze(1), kernel_size=k, stride=1).squeeze(1)
            sustained = 0.65 * min_run + 0.35 * avg_run
            # Combine global max + top-10 mean so multiple FA spikes in a negative crop are all suppressed
            top_k = min(10, sustained.shape[1])
            top_vals = torch.topk(sustained, k=top_k, dim=-1).values
            crop_peak = 0.65 * top_vals[:, 0] + 0.35 * top_vals.mean(dim=-1)
            # Crop target: 1 iff >= 80% of a 250ms run is labelled music
            y_run = F.avg_pool1d((music * mask).unsqueeze(1), kernel_size=k, stride=1).squeeze(1)
            y_crop = (y_run.max(dim=-1).values >= 0.80).float()
            valid_crop = (mask.mean(dim=-1) > 0.5).float()
            peak_bce = F.binary_cross_entropy_with_logits(crop_peak, y_crop, pos_weight=peak_pos_weight,
                                                          reduction="none")
            peak_loss = (peak_bce * valid_crop).sum() / valid_crop.sum().clamp(min=1)

        if args.distill > 0:
            with torch.no_grad():
                taught = torch.sigmoid(teacher(feat))
            singing_target = torch.maximum(taught[..., 1], singing)
            keep_loss = (F.binary_cross_entropy_with_logits(logits[..., 0], taught[..., 0]) +
                         F.binary_cross_entropy_with_logits(logits[..., 1], singing_target))
        else:
            keep_loss = torch.tensor(0.0, device=device)

        loss = music_loss + args.peak_loss * peak_loss + args.distill * keep_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        schedule.step()
        if ema_model is not None:
            d_ema = min(args.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d_ema).add_(pm, alpha=1.0 - d_ema)
        if step % 25 == 0 or step == 1:
            line = {"step": step, "loss": round(loss.item(), 4), "music": round(music_loss.item(), 4),
                    "peak": round(peak_loss.item(), 4), "keep": round(keep_loss.item(), 4),
                    "lr": schedule.get_last_lr()[0], "seconds": round(time.time() - started)}
            log.write(json.dumps(line) + "\n")
            log.flush()
            print(line, flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            eval_m = ema_model if ema_model is not None else model
            result = evaluate(eval_m, device, mean, istd, synthetic_val, real_val)
            log.write(json.dumps({"step": step, "eval": result}) + "\n")
            log.flush()
            print(f"step {step}", json.dumps(result), flush=True)
            key = selection_key(result)
            torch.save(eval_m.state_dict(), out / "last.pt")
            if key > best_key:
                best, best_key = step, key
                torch.save(eval_m.state_dict(), out / "best.pt")
        if step >= args.steps:
            break

    log.close()
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    model = model.cpu().eval()
    model.export_onnx(out / "fireredvad_aed.onnx")
    shutil.copy(base / "cmvn.ark", out / "cmvn.ark")
    parity = onnx_parity(model, out / "fireredvad_aed.onnx")
    final_eval = evaluate(model.to(device), device, mean, istd, synthetic_val, real_val)
    summary = {"bestStep": best, "selectBy": args.select_by, "onnxParity": parity,
               "sha256": hashlib.sha256((out / "fireredvad_aed.onnx").read_bytes()).hexdigest(),
               "valAtBest": final_eval.get("real")}
    if real_test:
        test_eval = evaluate(model.to(device), device, mean, istd, [], real_test)
        summary["testAtBest"] = test_eval.get("real")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
