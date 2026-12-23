"""Per-segment: how much the separator removes (input - voices) relative to the input."""
import sys, wave
import numpy as np
R = 44100
with wave.open(sys.argv[1]) as w:
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64).reshape(-1, 2) / 32768
v = np.fromfile(sys.argv[2], np.float32).astype(np.float64).reshape(-1, 2)
n = min(len(x), len(v)); x, v = x[:n], v[:n]
d = x - v
names = ["speech_en", "en+music-12dB", "en+music-24dB", "music_only", "speech_ar", "ar+music-30dB", "near_silence", "quiet_music-20dB"]
db = lambda a: 10 * np.log10(np.mean(a ** 2) + 1e-20)
print("segment             input dBFS  removed dBFS  removed vs input   per-second removed-vs-input (dB)")
for i, name in enumerate(names):
    s = slice(i * 10 * R + R // 2, (i + 1) * 10 * R - R // 2)  # skip window-edge half seconds
    per = [db(d[k * R:(k + 1) * R]) - db(x[k * R:(k + 1) * R]) for k in range(i * 10 + 1, i * 10 + 9)]
    print(f"{name:18s} {db(x[s]):10.1f} {db(d[s]):13.1f} {db(d[s]) - db(x[s]):15.1f}      " + " ".join(f"{p:6.1f}" for p in per))
