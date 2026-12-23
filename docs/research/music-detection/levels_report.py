"""Per segment of the level-sweep track: what the separator removes, and how AED and Apple's classifier score it.

Usage: levels_report.py LEVELS.wav VOICES.f32 AED_PROBS.npy APPLE.txt
Steady state = 5 s to 30 s of each 30 s segment (skips the music onset).
"""
import sys
import wave

import numpy as np

R = 44100
names = [f"{lang} {lvl}" for lang in ("en", "ar")
         for lvl in ("speech only", "-6 dB", "-12 dB", "-18 dB", "-24 dB", "-30 dB", "-36 dB")]
with wave.open(sys.argv[1]) as w:
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64).reshape(-1, 2) / 32768
v = np.fromfile(sys.argv[2], np.float32).astype(np.float64).reshape(-1, 2)
n = min(len(x), len(v))
x, v = x[:n], v[:n]
p = np.load(sys.argv[3])
apple = [line.split() for line in open(sys.argv[4]).read().splitlines()[2:]]
db = lambda a: 10 * np.log10(np.mean(a ** 2) + 1e-20)

print("segment          removed  | AED music, 5-30 s: frames>=0.5  mean  | AED 0.3 s run in 12 s window | Apple 3 s: min  mean")
for i, name in enumerate(names):
    a, b = i * 30 + 5, i * 30 + 30
    removed = db((x - v)[a * R:b * R]) - db(x[a * R:b * R])
    m = p[a * 100:b * 100, 2]
    # Two separator-sized windows (11.89 s) inside the steady state: 6-17.9 s and 18-29.9 s.
    hits = []
    for start in (i * 30 + 6, i * 30 + 18):
        w_ = (p[int(start * 100):int((start + 11.89) * 100), 2] >= 0.5).astype(float)
        hits.append(bool((np.convolve(w_, np.ones(30), mode="valid") >= 30).any()))
    scores = [max(float(r[1]), float(r[2]), float(r[4])) for r in apple if a <= int(r[0]) and int(r[0]) + 3 <= b]
    print(f"{name:15s} {removed:6.1f} dB | {(m >= 0.5).mean():24.0%} {m.mean():5.2f}  | "
          f"{' '.join('yes' if h else 'no ' for h in hits):>28s} | {min(scores):12.2f} {np.mean(scores):5.2f}")
