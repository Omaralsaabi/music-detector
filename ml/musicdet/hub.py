"""Publishes the model and the labels to the Hugging Face Hub (needs `hf auth login` first).

    python -m musicdet.hub model  --run runs/first  --repo OmarAlsaabi/musicless-music-detector [--public]
    python -m musicdet.hub labels --data data/labeling --repo OmarAlsaabi/musicless-music-labels [--public] [--with-audio]

Repos are created private unless --public is given. The labels dataset carries video ids, excerpt
times and regions, not audio: the audio belongs to the videos' owners. --with-audio adds the excerpts
(only for a private repo you keep to yourself).
"""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

LICENSE_APACHE = Path(__file__).resolve().parents[2] / "licenses" / "LICENSE-FireRedVAD.txt"


def model_card(run: Path, repo: str) -> str:
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    args = json.loads((run / "args.json").read_text()) if (run / "args.json").exists() else {}
    evals = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines() if '"eval"' in line] \
        if (run / "log.jsonl").exists() else []
    best = next((e for e in evals if e["step"] == summary.get("bestStep")), evals[-1] if evals else None)
    base = evals[0] if evals else None
    sha = hashlib.sha256((run / "fireredvad_aed.onnx").read_bytes()).hexdigest()
    return f"""---
license: apache-2.0
base_model: FireRedTeam/FireRedVAD
tags: [audio, music-detection, speech-music, onnx, on-device]
---

# Musicless music detector

Where music is in a soundtrack, every 10 ms, small enough to run on a phone or in a browser. It tells the
[Musicless](https://musicless.ieasybooks.com) apps where to run music removal, so stretches without music
stay untouched and cost nothing.

Fine-tuned from FireRedVAD's audio event detector (AED), whose music output misses some background
music under speech. Same network and interface, so it is a drop-in replacement.

## Use

- **Input** `feat`: float32 `[batch, time, 80]`, normalised 80-band Kaldi fbank of 16 kHz mono audio:
  kaldi-native-fbank defaults with 25 ms frames every 10 ms, `snip_edges`, dither 0, on int16-scaled samples,
  then global CMVN from `cmvn.ark` (Kaldi binary double matrix of accumulated stats).
- **Output** `probs`: float32 `[batch, time, 3]`, sigmoid probabilities of speech, singing and music per frame.
- **Reach**: each output depends on 1.52 s before and 1.6 s after its frame; chunks with 2 s of context
  on each side give the same output as one run over the whole file.
- **Decision in the apps**: a stretch has music when the music probability stays at or above 0.5 for 0.3 s;
  windows are padded 2 s on each side before skipping separation.

Reference implementations: Python (`ml/musicdet`), Swift (`KaldiFbank.swift`, `MusicDetector.swift`), with
golden fixtures in the Musicless iOS repository.

## Training

Base: FireRedVAD AED (Apache-2.0, FireRedTeam/FireRedVAD commit c30ec49e). Fine-tuned for
{best["step"] if best else "?"} steps (batch {args.get("batch", "?")}, {args.get("seconds", "?")} s examples)
on synthetic mixtures of speech, music, noise and a cappella singing at music levels from -42 to +10 dB
relative to speech{", plus labelled YouTube excerpts" if args.get("labels") else ""}. Speech and singing outputs
were distilled from the original model.

| | Base model | This model |
|---|---|---|
{_rows(base, best)}

## Files

| File | SHA-256 |
|---|---|
| fireredvad_aed.onnx | `{sha}` |
| cmvn.ark | `{hashlib.sha256((run / "cmvn.ark").read_bytes()).hexdigest()}` |

## Licence

Apache-2.0, as the base model. FireRedVAD is copyright 2026 Xiaohongshu; see NOTICE.
"""


def _rows(base, best) -> str:
    def get(entry, *path):
        value = entry.get("eval") if entry else None
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        return "—" if value is None else value
    rows = [("Synthetic music recall", ("synthetic", "recall")), ("Synthetic music precision", ("synthetic", "precision")),
            ("Labelled music recall", ("real", "frames", "recall")), ("Labelled music precision", ("real", "frames", "precision")),
            ("Labelled windows missed", ("real", "windows", "missed")), ("Labelled windows skipped", ("real", "windows", "passShare"))]
    return "\n".join(f"| {name} | {get(base, *path)} | {get(best, *path)} |" for name, path in rows)


def publish_model(run: Path, repo: str, public: bool):
    from huggingface_hub import HfApi
    api = HfApi()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for name in ("fireredvad_aed.onnx", "cmvn.ark", "summary.json", "args.json", "log.jsonl"):
            if (run / name).exists():
                shutil.copy(run / name, folder / name)
        (folder / "README.md").write_text(model_card(run, repo))
        shutil.copy(LICENSE_APACHE, folder / "LICENSE")
        (folder / "NOTICE").write_text("Musicless music detector\nFine-tuned from FireRedVAD's AED, copyright 2026 "
                                       "Xiaohongshu, Apache License 2.0 (FireRedTeam/FireRedVAD commit "
                                       "c30ec49e8cc69642b0ee65362eba11b9d11c6e54). Modified: weights fine-tuned.\n")
        api.create_repo(repo, repo_type="model", private=not public, exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(folder),
                          commit_message=f"Model from {run.name}")
    print(f"https://huggingface.co/{repo}")


def publish_labels(data: Path, repo: str, public: bool, with_audio: bool):
    from huggingface_hub import HfApi
    rows, hours = [], 0.0
    for meta_path in sorted(data.glob("clips/*/meta.json")):
        labels_path = meta_path.parent / "labels.json"
        if not labels_path.exists():
            continue
        labels, meta = json.loads(labels_path.read_text()), json.loads(meta_path.read_text())
        if labels.get("status") != "done":
            continue
        source = meta["source"]
        rows.append({"clip": meta["id"], "source": source.get("kind"), "videoId": source.get("videoId"),
                     "title": source.get("title"), "start": source.get("start"), "duration": source.get("duration"),
                     "language": labels.get("language") or meta.get("language"), "genre": labels.get("genre") or meta.get("genre"),
                     "regions": labels.get("regions", []), "annotator": labels.get("annotator"),
                     "coverage": labels.get("coverage"), "notes": labels.get("notes", ""), "updated": labels.get("updated"),
                     **({"audio": f"audio/{meta['id']}.m4a"} if with_audio else {})})
        hours += (source.get("duration") or 0) / 3600
    if not rows:
        raise SystemExit("no clips marked done")
    api = HfApi()
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        with (folder / "labels.jsonl").open("w") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        if with_audio:
            (folder / "audio").mkdir()
            for row in rows:
                shutil.copy(data / "clips" / row["clip"] / "audio.m4a", folder / row["audio"])
        languages = sorted({r["language"] or "?" for r in rows})
        (folder / "README.md").write_text(f"""---
license: cc-by-4.0
task_categories: [audio-classification]
tags: [music-detection, speech-music]
---

# Musicless music labels

Where music is audible in {len(rows)} excerpts of YouTube videos ({hours:.1f} h), marked by ear with the
Musicless labeller. Languages: {", ".join(languages)}.

Each line of `labels.jsonl` is one excerpt: `videoId`, `start` and `duration` in seconds, and `regions`
(`start`, `end` relative to the excerpt, `label`):
- `music`: any instrument, beat or percussion, at any loudness, including quiet background music;
- `singing`: voices singing or reciting with no instruments;
- `unsure`: the annotator could not tell (left out of training and scoring).
Everything else is not music. `coverage` is the share of the excerpt the annotator listened to.

{"The excerpts' audio is in `audio/`." if with_audio else "Audio is not included: it belongs to the videos' owners. Fetch it by video id and time."}
The labels are CC BY 4.0.
""")
        api.create_repo(repo, repo_type="dataset", private=not public, exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(folder),
                          commit_message=f"{len(rows)} labelled excerpts")
    print(f"https://huggingface.co/datasets/{repo}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    m = sub.add_parser("model")
    m.add_argument("--run", required=True)
    m.add_argument("--repo", required=True)
    m.add_argument("--public", action="store_true")
    m.add_argument("--card-only", action="store_true", help="print the model card, upload nothing")
    l = sub.add_parser("labels")
    l.add_argument("--data", required=True)
    l.add_argument("--repo", required=True)
    l.add_argument("--public", action="store_true")
    l.add_argument("--with-audio", action="store_true")
    args = parser.parse_args()
    if args.what == "model":
        if args.card_only:
            print(model_card(Path(args.run), args.repo))
        else:
            publish_model(Path(args.run), args.repo, args.public)
    else:
        publish_labels(Path(args.data), args.repo, args.public, args.with_audio)


if __name__ == "__main__":
    main()
