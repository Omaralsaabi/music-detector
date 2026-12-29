"""Scores a detector the way the app uses it.

- Frame level: music precision, recall and F1 at 0.5, over frames the labels cover.
- Window level (what decides compute and leaks): the separator's 11.9 s windows. A window truly has
  music when the labels hold at least 0.3 s of music inside it; the app separates it when the
  detector finds a 0.3 s run within it or 2 s either side (MusicGate). A miss lets music through.

    python -m musicdet.evaluate --model ../.models/music-detector --labels data/labeling
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import aed
from .labels import load_clips

WINDOW_SECONDS = 512 * 1024 / 44100
PAD_FRAMES = 200
MIN_RUN = 30


def has_run(values: np.ndarray, threshold: float = 0.5, run: int = MIN_RUN) -> bool:
    above = (values >= threshold).astype(np.int32)
    if len(above) < run:
        return False
    return bool((np.convolve(above, np.ones(run, np.int32), mode="valid") >= run).any())


def score(clips_probs, threshold: float = 0.5, min_run: int = MIN_RUN) -> dict:
    """clips_probs: [(music_probs, music_target, mask)] per clip."""
    tp = fp = fn = 0
    windows = misses = false_alarms = passes = 0
    missed_seconds = music_seconds = 0.0
    for probs, target, mask in clips_probs:
        valid = mask > 0
        predicted = probs >= threshold
        truth = target > 0.5
        tp += int((predicted & truth & valid).sum())
        fp += int((predicted & ~truth & valid).sum())
        fn += int((~predicted & truth & valid).sum())
        frames = len(probs)
        per_window = WINDOW_SECONDS * 100
        k = 0
        while k * per_window < frames:
            a, b = int(k * per_window), min(frames, int((k + 1) * per_window))
            k += 1
            if b - a < 100:
                continue
            labelled = valid[a:b].mean() > 0.5
            if not labelled:
                continue
            windows += 1
            really = has_run(np.where(valid[a:b], target[a:b], 0), 0.5, MIN_RUN)
            separated = has_run(probs[max(0, a - PAD_FRAMES):min(frames, b + PAD_FRAMES)], threshold, min_run)
            music_seconds += float((truth[a:b] & valid[a:b]).sum()) / 100
            if not separated:
                passes += 1
                if really:
                    misses += 1
                    missed_seconds += float((truth[a:b] & valid[a:b]).sum()) / 100
            elif not really:
                false_alarms += 1
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "frames": {"precision": round(precision, 4), "recall": round(recall, 4),
                   "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 4)},
        "windows": {"total": windows, "missed": misses, "falseAlarms": false_alarms, "passed": passes,
                    "passShare": round(passes / max(windows, 1), 4)},
        "missedMusicSecondsPerHourOfMusic": round(3600 * missed_seconds / max(music_seconds, 1e-9), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="folder with fireredvad_aed.onnx and cmvn.ark")
    parser.add_argument("--labels", required=True, help="the labeller's data folder")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    detector = aed.Detector(Path(args.model))
    clips = load_clips(Path(args.labels))
    if not clips:
        raise SystemExit("no clips marked done in " + args.labels)
    results = []
    for clip in clips:
        _, probs = detector.run(clip.audio)
        n = min(len(probs), len(clip.music))
        results.append((probs[:n, 2], clip.music[:n], clip.mask[:n]))
    report = {"clips": len(clips), "hours": round(sum(len(c.audio) for c in clips) / 16000 / 3600, 2),
              **score(results, args.threshold)}
    by_language = {}
    for clip, result in zip(clips, results):
        by_language.setdefault(clip.language or "?", []).append(result)
    report["byLanguage"] = {k: score(v, args.threshold) for k, v in by_language.items()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
