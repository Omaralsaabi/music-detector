"""Runs FireRedVAD's AED ONNX model (speech / singing / music, 100 frames per second) on a 16 kHz mono
16-bit WAV and summarises it per 10 s segment of the test track, plus per second, plus timings.

Front-end copied from fireredvad/core/audio_feat.py: Kaldi fbank (80 mel bins, 25 ms / 10 ms,
dither 0, snip_edges) on int16-scaled samples, then CMVN from cmvn.ark (Kaldi binary double matrix).

Usage: firered_aed.py MODEL.onnx CMVN.ark TRACK16k.wav [--per-second]
"""
import struct
import sys
import time
import wave

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort

model_path, cmvn_path, wav_path = sys.argv[1:4]
EVENTS = ["speech", "singing", "music"]
SEGMENTS = ["speech_en", "en+music-12dB", "en+music-24dB", "music_only", "speech_ar", "ar+music-30dB",
            "near_silence", "quiet_music-20dB"]


def read_cmvn(path):
    raw = open(path, "rb").read()
    assert raw[:5] == b"\0BDM ", "expected a Kaldi binary double matrix"
    rows = struct.unpack("<i", raw[6:10])[0]
    cols = struct.unpack("<i", raw[11:15])[0]
    stats = np.frombuffer(raw[15:15 + rows * cols * 8], dtype="<f8").reshape(rows, cols)
    dim = cols - 1
    count = stats[0, dim]
    mean = stats[0, :dim] / count
    var = np.maximum(stats[1, :dim] / count - mean * mean, 1e-20)
    return mean, 1 / np.sqrt(var)


def fbank(samples):
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000
    opts.frame_opts.frame_length_ms = 25
    opts.frame_opts.frame_shift_ms = 10
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = True
    opts.mel_opts.num_bins = 80
    opts.mel_opts.debug_mel = False
    online = knf.OnlineFbank(opts)
    online.accept_waveform(16000, samples.tolist())
    return np.vstack([online.get_frame(i) for i in range(online.num_frames_ready)])


with wave.open(wav_path) as w:
    assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
    samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
duration = len(samples) / 16000

mean, istd = read_cmvn(cmvn_path)
options = ort.SessionOptions()
options.intra_op_num_threads = 1
session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
print("inputs:", [(i.name, i.shape) for i in session.get_inputs()],
      "outputs:", [(o.name, o.shape) for o in session.get_outputs()])

t0 = time.perf_counter()
feat = fbank(samples)
t1 = time.perf_counter()
feat = ((feat - mean) * istd).astype(np.float32)[None]
probs = session.run(None, {"feat": feat})[0][0]  # (T, 3)
t2 = time.perf_counter()
for _ in range(4):
    session.run(None, {"feat": feat})
t3 = time.perf_counter()
model_s = (t3 - t2) / 4
print(f"audio={duration:.1f}s frames={len(probs)} fbank={1000 * (t1 - t0):.0f} ms (python wrapper) "
      f"model={1000 * model_s:.1f} ms -> model {duration / model_s:.0f}x realtime, 1 thread")

if "--per-second" in sys.argv:
    print("t(s)  speech singing music  (max over the second)")
    for s in range(int(duration)):
        p = probs[s * 100:(s + 1) * 100].max(axis=0)
        print(f"{s:3d}   {p[0]:.2f}   {p[1]:.2f}   {p[2]:.2f}")

if duration >= 80:
    print("segment             music: min  mean   p10   max   frac>=0.5 | singing mean | speech mean")
    for i, name in enumerate(SEGMENTS):
        p = probs[i * 1000 + 50:(i + 1) * 1000 - 50]  # skip 0.5 s at each edge
        m = p[:, 2]
        print(f"{name:18s} {m.min():10.2f} {m.mean():5.2f} {np.percentile(m, 10):5.2f} {m.max():5.2f} "
              f"{(m >= 0.5).mean():9.2f}   | {p[:, 1].mean():12.2f} | {p[:, 0].mean():11.2f}")
    # 1 s smoothed (moving average) music, per segment min/max: what a 1 s decision would see.
    kernel = np.ones(100) / 100
    smooth = np.convolve(probs[:, 2], kernel, mode="same")
    print("1 s moving average of music:")
    for i, name in enumerate(SEGMENTS):
        sm = smooth[i * 1000 + 100:(i + 1) * 1000 - 100]
        print(f"  {name:18s} min={sm.min():.2f} max={sm.max():.2f}")
np.save(wav_path.replace(".wav", "_aed_probs.npy"), probs)
