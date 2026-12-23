"""Runs the detector's ONNX model: features in, speech / singing / music probabilities out.

Long inputs run in chunks of 30 s with 2 s of features on each side (the model reaches 1.6 s either
way), which gives the same output as one run over the whole input, as the app does.
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort

from . import features as F

CONTEXT = 200
CHUNK = 3000


class Detector:
    def __init__(self, model_dir: Path, threads: int = 1):
        model_dir = Path(model_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_dir / "fireredvad_aed.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.mean, self.istd = F.read_cmvn(model_dir / "cmvn.ark")

    def normalise(self, fbank: np.ndarray) -> np.ndarray:
        return ((fbank - self.mean) * self.istd).astype(np.float32)

    def run_features(self, normalised: np.ndarray) -> np.ndarray:
        """Probabilities (frames x 3) for normalised features (frames x 80), chunked with context."""
        frames = normalised.shape[0]
        out = np.zeros((frames, 3), np.float32)
        start = 0
        while start < frames:
            end = min(frames, start + CHUNK)
            lo, hi = max(0, start - CONTEXT), min(frames, end + CONTEXT)
            probs = self.session.run(None, {"feat": normalised[None, lo:hi]})[0][0]
            out[start:end] = probs[start - lo:end - lo]
            start = end
        return out

    def run(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(raw fbank, probabilities) for 16 kHz mono samples in ±1."""
        raw = F.fbank(samples)
        return raw, self.run_features(self.normalise(raw))


def segments(music: np.ndarray, threshold: float = 0.5, minimum_run: int = 30, merge_gap: int = 50):
    """Music segments as (start, end) frame indices: MusicGate.segments in the app."""
    runs, start = [], None
    for i, value in enumerate(music):
        if value >= threshold:
            if start is None:
                start = i
        elif start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(music)])
    merged = []
    for run in runs:
        if merged and run[0] - merged[-1][1] < merge_gap:
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    return [(a, b) for a, b in merged if b - a >= minimum_run]
