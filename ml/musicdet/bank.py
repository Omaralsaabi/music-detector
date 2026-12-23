"""Audio banks: a folder of audio files decoded once to 16 kHz mono int16, in one memory-mapped file.

    python -m musicdet.bank SOURCE_DIR OUT   # writes OUT.s16 and OUT.json

Mixing then takes random crops without decoding anything.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import SAMPLE_RATE
from .features import load_audio

EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".webm", ".aac", ".aiff", ".aif"}


def build(source: Path, out: Path, min_seconds: float = 1.0, log=print):
    source, out = Path(source), Path(out)
    files = sorted(p for p in source.rglob("*") if p.suffix.lower() in EXTENSIONS)
    index, offset = [], 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".s16"), "wb") as data:
        for n, path in enumerate(files):
            try:
                samples = load_audio(path)
            except Exception as error:
                log(f"skip {path}: {error}")
                continue
            if len(samples) < min_seconds * SAMPLE_RATE:
                continue
            pcm = np.clip(np.round(samples * 32767), -32768, 32767).astype("<i2")
            data.write(pcm.tobytes())
            index.append({"file": str(path.relative_to(source)), "offset": offset, "length": len(pcm)})
            offset += len(pcm)
            if n % 100 == 0:
                log(f"{n + 1}/{len(files)} files, {offset / SAMPLE_RATE / 3600:.2f} h")
    out.with_suffix(".json").write_text(json.dumps({"sampleRate": SAMPLE_RATE, "files": index}, indent=0))
    log(f"{out}: {len(index)} files, {offset / SAMPLE_RATE / 3600:.2f} h")


class Bank:
    def __init__(self, path: Path):
        path = Path(path)
        self.index = json.loads(path.with_suffix(".json").read_text())["files"]
        self.data = np.memmap(path.with_suffix(".s16"), dtype="<i2", mode="r")
        lengths = np.array([f["length"] for f in self.index], dtype=np.float64)
        self.weights = lengths / lengths.sum()
        self.seconds = lengths.sum() / SAMPLE_RATE

    def crop(self, seconds: float, rng: np.random.Generator) -> np.ndarray:
        """`seconds` of audio in ±1 from a random file (longer files more often); short files loop."""
        n = int(seconds * SAMPLE_RATE)
        entry = self.index[rng.choice(len(self.index), p=self.weights)]
        clip = self.data[entry["offset"]:entry["offset"] + entry["length"]]
        if len(clip) >= n:
            start = rng.integers(0, len(clip) - n + 1)
            return clip[start:start + n].astype(np.float32) / 32768
        reps = int(np.ceil(n / len(clip)))
        return np.tile(clip, reps)[:n].astype(np.float32) / 32768


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("out")
    parser.add_argument("--min-seconds", type=float, default=1.0)
    args = parser.parse_args()
    build(Path(args.source), Path(args.out), args.min_seconds)


if __name__ == "__main__":
    main()
