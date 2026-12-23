"""Fine-tunes FireRedVAD AED's music output on synthetic mixtures (and labelled clips, when there are some).

    python -m musicdet.train --speech data/banks/speech --music data/banks/music \\
        [--noise data/banks/noise] [--acappella data/banks/acappella] [--labels data/labeling] \\
        --out runs/first --steps 20000

- Starts from the released weights (read from the ONNX file, no pickle).
- Music: binary cross-entropy against the mixer's exact targets (or the labels), positives weighted
  up (`--pos-weight`), because a missed window lets music through and a false alarm only costs time.
- Speech and singing: distilled from the frozen original model, so those outputs don't drift;
  labelled singing-only stretches and synthetic a cappella also count as singing.
- Labelled clips are split by video (all excerpts of a video on the same side): `--val-share` of
  videos are held out for validation, the rest are mixed into training (`--p-real`).
- Writes <out>/log.jsonl, best.pt / last.pt (state dicts), and fireredvad_aed.onnx + cmvn.ark for the
  best checkpoint, checked against PyTorch.
"""
import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset

from . import features
from .bank import Bank
from .evaluate import score
from .labels import LabelledClip, frames_for, load_clips, random_crop
from .mixer import HOP, WIN, MixConfig, Mixer, envelope, frame_db, random_eq, rms
from .model import DetectModel, onnx_parity

SAMPLE_RATE = 16000
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / ".models" / "music-detector"


def video_of(clip_id: str) -> str:
    return clip_id.rsplit("_", 1)[0]


def is_validation(clip_id: str, share: float) -> bool:
    digest = hashlib.sha1(video_of(clip_id).encode()).digest()
    return digest[0] / 256 < share


def _contiguous_spans(mask: np.ndarray, min_frames: int) -> list[tuple[int, int]]:
    """Returns [(start_frame, end_frame)] contiguous True runs of length >= min_frames."""
    padded = np.concatenate([[False], mask.astype(bool), [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= min_frames]


def build_remix_pools(clips: list[LabelledClip], seconds: float) -> dict[str, list[tuple[np.ndarray, int, int]]]:
    """Collects pure music, pure speech/ambience, and pure voices-only singing spans from train clips only."""
    min_frames = frames_for(int(seconds * SAMPLE_RATE)) + 10
    pools: dict[str, list[tuple[np.ndarray, int, int]]] = {"music": [], "speech": [], "singing": []}
    for c in clips:
        valid = c.mask > 0.5
        for a, b in _contiguous_spans(valid & (c.music > 0.5), min_frames):
            pools["music"].append((c.audio, a, b))
        for a, b in _contiguous_spans(valid & (c.music < 0.5) & (c.singing < 0.5), min_frames):
            pools["speech"].append((c.audio, a, b))
        for a, b in _contiguous_spans(valid & (c.music < 0.5) & (c.singing > 0.5), min_frames):
            pools["singing"].append((c.audio, a, b))
    return pools


def _crop_span(pool, seconds: float, rng: np.random.Generator) -> np.ndarray:
    n = int(seconds * SAMPLE_RATE)
    need_frames = frames_for(n)
    audio, a, b = pool[rng.integers(len(pool))]
    start_frame = int(rng.integers(a, max(a + 1, b - need_frames)))
    start = start_frame * HOP
    return audio[start:start + n].astype(np.float32, copy=True)


def remix_sample(pools, seconds: float, rng: np.random.Generator,
                 snr_range: tuple[float, float] = (-28.0, 4.0),
                 audible_db: float = -35.0, floor_dbfs: float = -62.0,
                 neg_share: float = 0.25):
    """Zero-disk in-memory cross-mix of train-split real spans with exact frame-level targets."""
    n = int(seconds * SAMPLE_RATE)
    frames = frames_for(n)
    has_speech = len(pools["speech"]) > 0
    has_music = len(pools["music"]) > 0
    has_singing = len(pools["singing"]) > 0

    mode = rng.random()
    # neg_share of remixes are hard non-music negatives (singing+speech, or speech+speech);
    # remaining (1 - neg_share) mix music over speech (75%) or music behind singing (25%).
    use_neg = (has_singing or has_speech) and (mode < neg_share or not has_music)
    stems = {}
    if has_speech:
        stems["speech"] = _crop_span(pools["speech"], seconds, rng)
    ref = rms(stems["speech"]) if "speech" in stems and rms(stems["speech"]) > 1e-4 else 0.05

    if use_neg:
        if has_singing and (not has_speech or rng.random() < 0.75):
            sg = _crop_span(pools["singing"], seconds, rng)
            sg *= envelope(n, rng, rng.random() < 0.5)
            sg_db = rng.uniform(-16.0, 8.0)
            stems["singing"] = sg * (ref * 10 ** (sg_db / 20.0) / max(rms(sg), 1e-6))
        elif has_speech:
            # Overlap two distinct speech/ambience spans (crowds, rain+talk, laughter+voice)
            sp2 = _crop_span(pools["speech"], seconds, rng)
            sp2 *= envelope(n, rng, rng.random() < 0.5)
            sp2_db = rng.uniform(-18.0, 4.0)
            stems["speech"] = stems["speech"] + sp2 * (ref * 10 ** (sp2_db / 20.0) / max(rms(sp2), 1e-6))
    elif has_music:
        if has_singing and rng.random() < 0.25:
            # Music behind singing (must still be labeled music=1!)
            stems.pop("speech", None)
            sg = _crop_span(pools["singing"], seconds, rng)
            stems["singing"] = sg
            ref = rms(sg) if rms(sg) > 1e-4 else 0.05
        mu = _crop_span(pools["music"], seconds, rng)
        mu *= envelope(n, rng, rng.random() < 0.5)
        if "speech" in stems and rng.random() < 0.35:
            speaking = np.convolve(np.abs(stems["speech"]), np.ones(4000) / 4000, mode="same")
            mu *= 1.0 - rng.uniform(0.4, 0.85) * (speaking > 0.3 * max(float(speaking.max()), 1e-6))
        mu_db = rng.uniform(*snr_range)
        stems["music"] = mu * (ref * 10 ** (mu_db / 20.0) / max(rms(mu), 1e-6))

    mix = np.sum(list(stems.values()), axis=0).astype(np.float32)
    if rng.random() < 0.6:
        eq_seed = int(rng.integers(1 << 31))
        stems = {k: random_eq(v, np.random.default_rng(eq_seed)) for k, v in stems.items()}
        mix = np.sum(list(stems.values()), axis=0).astype(np.float32)
    gain = 10 ** (rng.uniform(-34.0, -14.0) / 20.0) / max(rms(mix), 1e-6)
    peak = float(np.abs(mix).max()) * gain
    if peak > 0.99:
        gain *= 0.99 / peak
    mix *= gain
    stems = {k: v * gain for k, v in stems.items()}

    mix_db = frame_db(mix, frames, 50)
    def audible(name, smooth):
        if name not in stems:
            return np.zeros(frames, np.float32)
        level = frame_db(stems[name], frames, smooth)
        return (level > np.maximum(floor_dbfs, mix_db + audible_db)).astype(np.float32)

    return mix, {
        "music": audible("music", 50),
        "speech": None,
        "singing": audible("singing", 20),
        "mask": np.ones(frames, np.float32),
    }


def synth_ambience_negative(seconds: float, rng: np.random.Generator, speech_pool=None):
    """Zero-disk broadband noise / rain / thunder / ocean / room-tone non-music negative."""
    n = int(seconds * SAMPLE_RATE)
    frames = frames_for(n)
    white = rng.standard_normal(n).astype(np.float32)
    # Random spectral slope: white (0), pink (~1/f), brown (~1/f^2), or band-limited wind/hiss
    kind = rng.random()
    if kind < 0.2:
        x = white  # white hiss / heavy rain spray
    elif kind < 0.6:
        # Pink/brown via frequency-domain shaping
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
        alpha = rng.uniform(0.5, 1.4)
        spec /= np.maximum(freqs, 20.0) ** alpha
        x = np.fft.irfft(spec, n=n).astype(np.float32)
    else:
        # Modulated lowpass noise (thunder rumble, ocean waves, steady wind)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
        alpha = rng.uniform(0.8, 1.8)
        spec /= np.maximum(freqs, 15.0) ** alpha
        x = np.fft.irfft(spec, n=n).astype(np.float32)
        env_hz = rng.uniform(0.08, 0.45)
        t = np.linspace(0.0, seconds, n, dtype=np.float32)
        mod = 0.55 + 0.45 * np.sin(2.0 * np.pi * env_hz * t + rng.uniform(0, 2 * np.pi))
        x *= mod.astype(np.float32)
    x = x / max(rms(x), 1e-6) * float(10 ** (rng.uniform(-42.0, -14.0) / 20.0))
    # 35% of the time, overlay real speech on top of the rain/noise bed (still music=0!)
    if speech_pool and rng.random() < 0.35:
        sp = _crop_span(speech_pool, seconds, rng)
        sp = sp / max(rms(sp), 1e-6) * float(10 ** (rng.uniform(-28.0, -16.0) / 20.0))
        x = x + sp
    peak = float(np.abs(x).max())
    if peak > 0.99:
        x *= 0.99 / peak
    zeros = np.zeros(frames, np.float32)
    return x, {"music": zeros, "speech": None, "singing": zeros.copy(), "mask": np.ones(frames, np.float32)}


def augment_real(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Label-preserving gain jitter and gentle random EQ tilt."""
    x = audio.astype(np.float32, copy=True)
    if rng.random() < 0.7:
        x = random_eq(x, rng)
    gain_db = rng.uniform(-10.0, 6.0)
    x *= float(10 ** (gain_db / 20.0))
    peak = float(np.abs(x).max())
    if peak > 0.99:
        x *= 0.99 / peak
    return x


class Examples(IterableDataset):
    def __init__(self, args, real_clips, seed):
        super().__init__()
        self.args, self.real, self.seed = args, real_clips, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0) * 7919)
        a = self.args
        mixer = None
        if not a.real_only:
            mixer = Mixer(Bank(a.speech) if a.speech else None, Bank(a.music),
                          Bank(a.noise) if a.noise else None, Bank(a.acappella) if a.acappella else None,
                          MixConfig(seconds=a.seconds))
        pools = build_remix_pools(self.real, a.seconds) if (self.real and (a.p_remix > 0 or a.p_noise > 0)) else None
        # Optional balanced clip sampling by video category/class
        mean, istd = features.read_cmvn(Path(a.base) / "cmvn.ark")
        while True:
            example = None
            u = rng.random()
            if a.p_noise > 0 and u < a.p_noise:
                example = synth_ambience_negative(a.seconds, rng, pools["speech"] if pools else None)
            elif pools and a.p_remix > 0 and u < a.p_noise + a.p_remix:
                example = remix_sample(pools, a.seconds, rng,
                                       snr_range=(a.remix_snr_min, a.remix_snr_max),
                                       neg_share=a.remix_neg_share)
            elif self.real and (a.real_only or rng.random() < a.p_real):
                for _ in range(10):
                    example = random_crop(self.real[rng.integers(len(self.real))], a.seconds, rng)
                    if example is not None:
                        break
                if example is not None and a.p_aug > 0 and rng.random() < a.p_aug:
                    example = (augment_real(example[0], rng), example[1])
            if example is None:
                if mixer is None:
                    continue
                example = mixer.sample(rng)
            audio, t = example
            feat = (features.fbank(audio) - mean) * istd
            frames = min(len(feat), len(t["music"]))
            singing = t["singing"][:frames]
            yield (torch.from_numpy(feat[:frames].astype(np.float32)),
                   torch.from_numpy(t["music"][:frames].astype(np.float32)),
                   torch.from_numpy(singing.astype(np.float32)),
                   torch.from_numpy(t["mask"][:frames].astype(np.float32)))


def collate(batch):
    frames = min(item[0].shape[0] for item in batch)
    return [torch.stack([item[i][:frames] for item in batch]) for i in range(4)]


def validation_set(args, count=192):
    rng = np.random.default_rng(12345)
    mixer = Mixer(Bank(args.speech) if args.speech else None, Bank(args.music),
                  Bank(args.noise) if args.noise else None, Bank(args.acappella) if args.acappella else None,
                  MixConfig(seconds=args.seconds))
    return [mixer.sample(rng) for _ in range(count)]


@torch.no_grad()
def evaluate(model, device, mean, istd, synthetic, real_val):
    model.eval()
    out = {}
    if synthetic:
        results = []
        for audio, t in synthetic:
            feat = torch.from_numpy(((features.fbank(audio) - mean) * istd).astype(np.float32))[None].to(device)
            probs = torch.sigmoid(model(feat))[0, :, 2].cpu().numpy()
            n = min(len(probs), len(t["music"]))
            results.append((probs[:n], t["music"][:n], t["mask"][:n]))
        out["synthetic"] = score(results)["frames"]
    if real_val:
        results = []
        for clip in real_val:
            feat = torch.from_numpy(((features.fbank(clip.audio) - mean) * istd).astype(np.float32))[None].to(device)
            probs = torch.sigmoid(model(feat))[0, :, 2].cpu().numpy()
            n = min(len(probs), len(clip.music))
            results.append((probs[:n], clip.music[:n], clip.mask[:n]))
        out["real"] = score(results)
    model.train()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speech"), p.add_argument("--music")
    p.add_argument("--noise"), p.add_argument("--acappella")
    p.add_argument("--labels", help="the labeller's data folder (clips marked done)")
    p.add_argument("--split", help="optional JSON manifest {train: [...], val: [...], test: [...]} of video IDs")
    p.add_argument("--real-only", action="store_true", help="train solely on labelled clips (+ optional remix/aug)")
    p.add_argument("--val-share", type=float, default=0.25)
    p.add_argument("--p-real", type=float, default=0.3)
    p.add_argument("--p-remix", type=float, default=0.0, help="share of examples built by in-memory cross-mixing")
    p.add_argument("--remix-snr-min", type=float, default=-28.0)
    p.add_argument("--remix-snr-max", type=float, default=4.0)
    p.add_argument("--remix-neg-share", type=float, default=0.25,
                   help="fraction of remixes that are non-music hard negatives (singing/ambience)")
    p.add_argument("--p-aug", type=float, default=0.0, help="share of real crops given gain+EQ augmentation")
    p.add_argument("--p-noise", type=float, default=0.0,
                   help="share of batches drawn from synthetic broadband noise/rain/ocean/wind negatives")
    p.add_argument("--select-by", choices=["missed_then_recall", "missed_then_f1", "f1", "f1_pure", "f1_pass", "balanced"],
                   default="missed_then_recall")
    p.add_argument("--base", default=str(BASE))
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--pos-weight", type=float, default=2.0)
    p.add_argument("--distill", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if not args.real_only and not args.music:
        p.error("--music is required unless --real-only is set")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    device = torch.device(args.device if args.device != "auto" else
                          "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    base = Path(args.base)
    model = DetectModel.from_onnx(base / "fireredvad_aed.onnx").to(device).train()
    teacher = DetectModel.from_onnx(base / "fireredvad_aed.onnx").to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    mean, istd = features.read_cmvn(base / "cmvn.ark")

    clips = load_clips(Path(args.labels)) if args.labels else []
    if args.split:
        sp = json.loads(Path(args.split).read_text())
        train_vids, val_vids, test_vids = set(sp["train"]), set(sp["val"]), set(sp.get("test", []))
        real_train = [c for c in clips if video_of(c.id) in train_vids]
        real_val = [c for c in clips if video_of(c.id) in val_vids]
        real_test = [c for c in clips if video_of(c.id) in test_vids]
    else:
        real_val = [c for c in clips if is_validation(c.id, args.val_share)]
        real_train = [c for c in clips if not is_validation(c.id, args.val_share)]
        real_test = []
    synthetic_val = [] if args.real_only else validation_set(args)
    print(f"device={device} real_only={args.real_only} labelled clips: {len(real_train)} train, "
          f"{len(real_val)} val, {len(real_test)} test (untouched)")
    if args.p_remix > 0:
        pools = build_remix_pools(real_train, args.seconds)
        print(f"remix pools (train only): music={len(pools['music'])}, "
              f"speech={len(pools['speech'])}, singing={len(pools['singing'])}")

    loader = DataLoader(Examples(args, real_train, args.seed), batch_size=args.batch, collate_fn=collate,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s + 1) / args.warmup) *
                                                 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    pos_weight = torch.tensor(args.pos_weight, device=device)
    log = (out / "log.jsonl").open("w")
    baseline = evaluate(model, device, mean, istd, synthetic_val, real_val)
    log.write(json.dumps({"step": 0, "eval": baseline}) + "\n")
    log.flush()
    print("step 0", json.dumps(baseline))

    def selection_key(result):
        if "real" not in result:
            return result["synthetic"]["recall"] * result["synthetic"]["precision"]
        f = result["real"]["frames"]
        w = result["real"]["windows"]
        if args.select_by == "missed_then_f1":
            return -w["missed"] * 1000 + f["f1"] * 100 + w["passShare"] * 10
        if args.select_by == "f1_pure":
            return f["f1"] * 100
        if args.select_by == "f1_pass":
            return f["f1"] * 100 + w["passShare"] * 20 - w["missed"] * 1.5
        if args.select_by == "f1":
            return f["f1"] * 100 - w["missed"] * 5
        if args.select_by == "balanced":
            # Strong penalty for missed music (>1s/h), reward F1 and passShare
            return f["f1"] * 100 + w["passShare"] * 25 - w["missed"] * 12 - w["falseAlarms"] * 0.5
        return -w["missed"] * 1000 + f["recall"] * 100 + f["precision"]

    best, best_key = 0, selection_key(baseline)
    torch.save(model.state_dict(), out / "best.pt")
    started = time.time()
    for step, (feat, music, singing, mask) in enumerate(loader, start=1):
        feat, music, singing, mask = (x.to(device) for x in (feat, music, singing, mask))
        logits = model(feat)
        with torch.no_grad():
            taught = torch.sigmoid(teacher(feat))
        music_loss = (F.binary_cross_entropy_with_logits(logits[..., 2], music, pos_weight=pos_weight,
                                                         reduction="none") * mask).sum() / mask.sum().clamp(min=1)
        singing_target = torch.maximum(taught[..., 1], singing)
        # On singing-only frames, teacher may leak music; don't disturb singing target upward beyond max
        keep_loss = (F.binary_cross_entropy_with_logits(logits[..., 0], taught[..., 0]) +
                     F.binary_cross_entropy_with_logits(logits[..., 1], singing_target))
        loss = music_loss + args.distill * keep_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        schedule.step()
        if step % 25 == 0 or step == 1:
            line = {"step": step, "loss": round(loss.item(), 4), "music": round(music_loss.item(), 4),
                    "keep": round(keep_loss.item(), 4), "lr": schedule.get_last_lr()[0],
                    "seconds": round(time.time() - started)}
            log.write(json.dumps(line) + "\n")
            log.flush()
            print(line, flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            result = evaluate(model, device, mean, istd, synthetic_val, real_val)
            log.write(json.dumps({"step": step, "eval": result}) + "\n")
            log.flush()
            print(f"step {step}", json.dumps(result), flush=True)
            key = selection_key(result)
            torch.save(model.state_dict(), out / "last.pt")
            if key > best_key:
                best, best_key = step, key
                torch.save(model.state_dict(), out / "best.pt")
        if step >= args.steps:
            break

    log.close()
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    model = model.cpu().eval()
    model.export_onnx(out / "fireredvad_aed.onnx")
    shutil.copy(base / "cmvn.ark", out / "cmvn.ark")
    parity = onnx_parity(model, out / "fireredvad_aed.onnx")
    final_eval = evaluate(model.to(device), device, mean, istd, synthetic_val, real_val)
    summary = {"bestStep": best, "selectBy": args.select_by, "onnxParity": parity,
               "sha256": hashlib.sha256((out / "fireredvad_aed.onnx").read_bytes()).hexdigest(),
               "valAtBest": final_eval.get("real")}
    if real_test:
        test_eval = evaluate(model.to(device), device, mean, istd, [], real_test)
        summary["testAtBest"] = test_eval.get("real")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
