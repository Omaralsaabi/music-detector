"""The labeller's clips as training and test data: audio plus per-frame targets.

- music regions -> music 1; singing-only regions -> music 0, singing 1;
- unsure regions, and seconds the annotator never listened to, are masked out of the loss and metrics;
- only clips marked done are used.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import FRAMES_PER_SECOND
from .features import load_audio

HOP, WIN = 160, 400


@dataclass
class LabelledClip:
    id: str
    language: str
    genre: str
    audio: np.ndarray            # 16 kHz mono in ±1
    music: np.ndarray            # per frame
    singing: np.ndarray
    mask: np.ndarray


def frames_for(samples: int) -> int:
    return 0 if samples < WIN else 1 + (samples - WIN) // HOP


def load_clips(folder: Path, statuses=("done",)) -> list[LabelledClip]:
    clips = []
    for meta_path in sorted(Path(folder).glob("clips/*/meta.json")):
        labels_path = meta_path.parent / "labels.json"
        if not labels_path.exists():
            continue
        labels = json.loads(labels_path.read_text())
        if labels.get("status") not in statuses:
            continue
        meta = json.loads(meta_path.read_text())
        audio = load_audio(meta_path.parent / "audio.m4a")
        frames = frames_for(len(audio))
        centre = (np.arange(frames) * HOP + WIN / 2) / 16000  # frame centre, seconds
        music = np.zeros(frames, np.float32)
        singing = np.zeros(frames, np.float32)
        mask = np.ones(frames, np.float32)
        for region in labels.get("regions", []):
            inside = (centre >= region["start"]) & (centre < region["end"])
            if region["label"] == "music":
                music[inside] = 1
            elif region["label"] == "singing":
                singing[inside] = 1
            else:
                mask[inside] = 0
        listened = labels.get("listened") or []
        if listened:
            heard = np.array([bool(listened[int(t)]) if int(t) < len(listened) else False for t in centre])
            mask[~heard] = 0
        clips.append(LabelledClip(meta["id"], labels.get("language") or meta.get("language", ""),
                                  labels.get("genre") or meta.get("genre", ""), audio, music, singing, mask))
    return clips


def random_crop(clip: LabelledClip, seconds: float, rng: np.random.Generator):
    """A crop of a labelled clip, in the mixer's format."""
    n = int(seconds * 16000)
    frames = frames_for(n)
    if len(clip.audio) <= n:
        return None
    start_frame = rng.integers(0, frames_for(len(clip.audio)) - frames)
    start = start_frame * HOP
    sl = slice(start_frame, start_frame + frames)
    return clip.audio[start:start + n], {"music": clip.music[sl], "speech": None, "singing": clip.singing[sl],
                                          "mask": clip.mask[sl]}


assert FRAMES_PER_SECOND == 16000 // HOP
