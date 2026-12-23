"""Builds a level-sweep track: 30 s segments of the same speech with steady background music at a set
level relative to the speech (or none), first English, then Arabic. Music starts with the segment.

Usage: build_levels.py EN.wav AR.wav MUSIC.wav OUT.wav   (all 44.1 kHz stereo 16-bit)
Prints the segment table; LEVELS gives the order.
"""
import sys
import wave

import numpy as np

RATE = 44100
SEG = 30 * RATE
LEVELS = [None, -6, -12, -18, -24, -30, -36]


def read(path):
    with wave.open(path) as w:
        assert w.getframerate() == RATE and w.getnchannels() == 2
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return data.reshape(-1, 2)


def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


en, ar, music = read(sys.argv[1]), read(sys.argv[2]), read(sys.argv[3])
music = music[:SEG]
parts, rows = [], []
for language, speech in (("en", en[:SEG]), ("ar", ar[:SEG])):
    speech = speech * (0.1 / rms(speech))  # both languages at the same level
    for level in LEVELS:
        mix = speech.copy()
        if level is not None:
            mix += music * (rms(speech) * 10 ** (level / 20) / rms(music))
        parts.append(mix)
        rows.append(f"{language} {'speech only' if level is None else f'music {level} dB'}")
track = np.concatenate(parts)
track *= 0.99 / max(0.99, np.abs(track).max())
with wave.open(sys.argv[4], "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(RATE)
    w.writeframes((track * 32767).astype(np.int16).tobytes())
for i, row in enumerate(rows):
    print(f"{i * 30:4d}-{i * 30 + 30:4d}s  {row}")
