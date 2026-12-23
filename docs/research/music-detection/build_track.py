"""Builds a labelled 80 s test track from synthetic speech and the separation fixture clip.

Each 10 s segment has a known truth: whether music is present and how loud it is relative to speech.
Usage: build_track.py EN.wav AR.wav MUSIC.wav OUT.wav
"""
import sys
import wave

import numpy as np

RATE = 44100
SEG = 10 * RATE


def read(path):
    with wave.open(path) as w:
        assert w.getframerate() == RATE and w.getnchannels() == 2
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return data.reshape(-1, 2)


def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


en, ar, music = read(sys.argv[1]), read(sys.argv[2]), read(sys.argv[3])
speech_level = rms(en[:SEG])


def music_at(start_s, db_rel_speech):
    m = music[start_s * RATE:start_s * RATE + SEG]
    return m * (speech_level * 10 ** (db_rel_speech / 20) / rms(m))


rng = np.random.default_rng(0)
segments = [
    ("speech_en", en[0:SEG], None),
    ("speech_en+music-12dB", en[SEG:2 * SEG] + music_at(0, -12), -12),
    ("speech_en+music-24dB", en[2 * SEG:3 * SEG] + music_at(10, -24), -24),
    ("music_only", music_at(0, 0), 0),
    ("speech_ar", ar[0:SEG] * (speech_level / rms(ar[0:SEG])), None),
    ("speech_ar+music-30dB", ar[SEG:2 * SEG] * (speech_level / rms(ar[SEG:2 * SEG])) + music_at(20, -30), -30),
    ("near_silence", rng.normal(0, 1e-4, (SEG, 2)).astype(np.float32), None),
    ("quiet_music_only-20dB", music_at(20, -20), -20),
]
track = np.concatenate([s[1] for s in segments])
peak = np.abs(track).max()
if peak > 0.99:
    track *= 0.99 / peak
with wave.open(sys.argv[4], "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(RATE)
    w.writeframes((track * 32767).astype(np.int16).tobytes())
for i, (name, _, db) in enumerate(segments):
    print(f"{i * 10:3d}-{i * 10 + 10:3d}s  {name:24s} music={'no' if db is None else f'yes ({db} dB vs speech)'}")
