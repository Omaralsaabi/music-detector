"""Adds clips to a labelling folder: YouTube videos (through yt-dlp) or local files, cut into excerpts.

Each clip is a folder under <data>/clips/<clip id>/:
- audio.m4a   the excerpt, AAC 128 kb/s, for listening;
- meta.json   where it comes from, language, genre;
- spec.u8     its 80-band fbank as bytes (frames x 80, 100 frames per second), for the spectrogram;
- pred.json   the current model's speech / singing / music per frame, 0-255;
- labels.json written by the labeller.

Command line: python -m labeler.clips [--data DIR] [--minutes 5] [--excerpts 2] [--language ar]
              [--genre lecture] SOURCE...   (YouTube URL or id, or a file path)
"""
import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from musicdet import aed
from musicdet import features as F

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "ml" / "data" / "labeling"
DEFAULT_MODEL = ROOT / ".models" / "music-detector"
YOUTUBE_ID = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})|^([A-Za-z0-9_-]{11})$")
GENRES = ["lecture", "podcast", "news", "vlog", "cooking", "kids", "gaming", "documentary", "nasheed",
          "recitation", "sport", "music-video", "film", "other"]


def youtube_id(source: str) -> str | None:
    match = YOUTUBE_ID.search(source.strip())
    return (match.group(1) or match.group(2)) if match else None


def excerpt_starts(duration: float, clip: float, count: int) -> list[float]:
    """Excerpt starts spread over the whole video, the first at 0 and the last ending at the end."""
    if duration <= clip * 1.5 or count <= 1:
        return [0.0]
    return [round(i * (duration - clip) / (count - 1), 1) for i in range(count)]


def add_sources(sources, data=DEFAULT_DATA, minutes=5.0, excerpts=2, language="", genre="",
                model_dir=DEFAULT_MODEL, log=print) -> list[str]:
    data = Path(data)
    (data / "cache").mkdir(parents=True, exist_ok=True)
    detector = aed.Detector(model_dir)
    model_sha = hashlib.sha256((Path(model_dir) / "fireredvad_aed.onnx").read_bytes()).hexdigest()
    added = []
    for source in sources:
        source = source.strip()
        if not source:
            continue
        try:
            video = youtube_id(source)
            if video and not Path(source).exists():
                info, file = _download(video, data / "cache", log)
                origin = {"kind": "youtube", "videoId": video, "url": f"https://www.youtube.com/watch?v={video}",
                          "title": info.get("title", ""), "channel": info.get("channel", ""),
                          "videoDuration": info.get("duration")}
                duration = float(info.get("duration") or _probe_duration(file))
                stem = video
            else:
                file = Path(source).expanduser()
                duration = _probe_duration(file)
                origin = {"kind": "file", "file": file.name, "title": file.stem, "videoDuration": duration}
                stem = re.sub(r"[^A-Za-z0-9_-]", "_", file.stem)[:40]
            clip_seconds = minutes * 60
            for start in excerpt_starts(duration, clip_seconds, excerpts):
                length = min(clip_seconds, duration - start) if duration > clip_seconds * 1.5 else duration
                clip_id = f"{stem}_{int(start):05d}"
                folder = data / "clips" / clip_id
                if (folder / "meta.json").exists():
                    log(f"{clip_id}: already there")
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                log(f"{clip_id}: cutting {length:.0f} s from {start:.0f} s")
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start}", "-t", f"{length}",
                                "-i", str(file), "-vn", "-ac", "2", "-c:a", "aac", "-b:a", "128k",
                                str(folder / "audio.m4a")], check=True)
                samples = F.load_audio(folder / "audio.m4a")
                raw, probs = detector.run(samples)
                _write_spec(folder / "spec.u8", raw)
                (folder / "pred.json").write_text(json.dumps({
                    "fps": 100, "model": model_sha,
                    **{name: np.round(probs[:, i] * 255).astype(int).tolist()
                       for i, name in enumerate(("speech", "singing", "music"))}}))
                meta = {"id": clip_id, "source": {**origin, "start": start, "duration": round(len(samples) / 16000, 3)},
                        "language": language, "genre": genre, "frames": int(raw.shape[0]),
                        "added": time.strftime("%Y-%m-%dT%H:%M:%S")}
                (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
                music_share = float((probs[:, 2] >= 0.5).mean()) if len(probs) else 0
                log(f"{clip_id}: ready (model hears music in {music_share:.0%})")
                added.append(clip_id)
        except subprocess.CalledProcessError as error:
            stderr = error.stderr or ""  # str from text=True runs, bytes from the others
            if isinstance(stderr, bytes):
                stderr = stderr.decode(errors="replace")
            log(f"{source}: failed: {stderr.strip()[-300:] or error}")
        except Exception as error:  # one bad source must not stop the rest
            log(f"{source}: failed: {error}")
    return added


def _download(video: str, cache: Path, log) -> tuple[dict, Path]:
    existing = [p for p in cache.glob(f"{video}.*") if p.suffix not in (".json", ".part")]
    info_path = cache / f"{video}.json"
    if existing and info_path.exists():
        return json.loads(info_path.read_text()), existing[0]
    log(f"{video}: downloading audio with yt-dlp")
    result = subprocess.run(["yt-dlp", "--no-playlist", "--no-progress", "-q", "-f", "bestaudio/best",
                             "-o", str(cache / f"{video}.%(ext)s"), "--print-json", "--no-simulate",
                             f"https://www.youtube.com/watch?v={video}"],
                            check=True, capture_output=True, text=True)
    info = json.loads(result.stdout.strip().splitlines()[-1])
    keep = {k: info.get(k) for k in ("id", "title", "channel", "duration", "language", "upload_date")}
    info_path.write_text(json.dumps(keep, ensure_ascii=False))
    files = [p for p in cache.glob(f"{video}.*") if p.suffix not in (".json", ".part")]
    if not files:
        raise RuntimeError("yt-dlp wrote no audio file")
    return keep, files[0]


def _probe_duration(file: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(file)],
                         check=True, capture_output=True, text=True).stdout
    return float(out.strip())


def _write_spec(path: Path, raw: np.ndarray):
    if raw.size == 0:
        path.write_bytes(b"")
        return
    low, high = np.percentile(raw, 2), np.percentile(raw, 99.8)
    scaled = np.clip((raw - low) / max(high - low, 1e-6), 0, 1)
    path.write_bytes((scaled * 255).astype(np.uint8).tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--minutes", type=float, default=5)
    parser.add_argument("--excerpts", type=int, default=2)
    parser.add_argument("--language", default="")
    parser.add_argument("--genre", default="", choices=[""] + GENRES)
    args = parser.parse_args()
    add_sources(args.sources, args.data, args.minutes, args.excerpts, args.language, args.genre, args.model)


if __name__ == "__main__":
    main()
