---
license: apache-2.0
base_model: FireRedTeam/FireRedVAD
language:
  - ar
  - en
pipeline_tag: audio-classification
tags:
  - audio
  - music-detection
  - speech-music
  - vad
  - aed
  - onnx
  - on-device
  - arabic
  - english
  - fireredvad
---

# Music Gate (Arabic & English Music Detector)

**Music Gate** is a frame-level (10 ms) **music detector** designed to run fast on-device (phones, desktop, browser). It gates audio windows containing music so downstream apps only run source separation where music is actually present, leaving pure speech, recitation, adhan, a cappella nasheed, and natural ambience untouched.

Fine-tuned from **FireRedVAD AED** (`FireRedTeam/FireRedVAD`, Apache-2.0, commit `c30ec49e`). Same DFSMN architecture, input/output tensors, and `cmvn.ark` stats — a **drop-in 2.29 MB ONNX replacement** running at **~2,377× real time** on Apple M4 CPU.

**`v1.0`** is a **50/50 weight average (Model Soup)** of two Round 3 fine-tunes (`exp_g_r3_aug` + `exp_k_r3_noise_aug`):
- **`exp_g_r3_aug`**: real-only Round 3 training with EQ/gain augmentation (`p_aug=0.5`, `pos_weight=1.0`, `distill=0.15`, `lr=8e-5`, step 350).
- **`exp_k_r3_noise_aug`**: identical recipe plus zero-disk synthetic broadband noise/rain/ocean/wind negatives (`p_noise=0.12`, step 400).

---

## Performance Summary (26 Unseen Test Clips, 16 Unique AR/EN Channels)

Evaluated with `evaluate.py` (12 s windows, 2 s padding, 110 ms default trigger run unless noted):

| Model | `test_all` Missed (s/h) | `test_all` FA (of 413) | `test_all` Pass% | `test_all` Frame F1 | `test_r3_extra` FA (of 74) | Frozen `test_r2` FA (of 339) |
|---|---:|---:|---:|---:|---:|---:|
| Base FireRedVAD AED | `8` (`172.16 s/h`) | `158` | `23.0%` | `0.5451` | `33` | `125` |
| Round 2 Winner (`exp_d_low_distill`) | **`0` (`0.00 s/h`)** | `128` | `28.3%` | `0.7707` | `46` | `82` |
| Round 3 Aug (`exp_g_r3_aug`) | **`0` (`0.00 s/h`)** | `105` | `33.9%` | **`0.7804`** | `40` | **`65`** |
| Round 3 + Noise Neg (`exp_k_r3_noise_aug`) | **`0` (`0.00 s/h`)** | `102` | `34.6%` | `0.7761` | `31` | `71` |
| **`v1.0` (`threshold=0.50`)** | **`0` (`0.00 s/h`)** | **`99`** (−37.3%) | **`35.4%`** | **`0.7798`** | **`28`** | `71` |
| **`v1.0` (`threshold=0.65, min_run=30`)** | **`0` (`0.00 s/h`)** | **`74`** (−53.2%) | **`40.8%`** | `0.7715`* | — | — |

*\*Frame F1 at `t=0.65` (10 ms frame score); `min_run=30` (300 ms) controls window triggering.*

### Language Breakdown (`test_all`, `threshold=0.50`)
- **Arabic (`224` windows):** F1 `0.5831 →` **`0.8291`** (+24.6 pts), missed `3 (150.24 s/h) →` **`0 (0.00 s/h)`**, FA `86 →` **`43`** (−50.0%), passShare `25.4% →` **`43.3%`**.
- **English (`189` windows):** F1 `0.5082 →` **`0.7358`** (+22.8 pts), missed `5 (192.51 s/h) →` **`0 (0.00 s/h)`**, FA `72 →` **`56`** (−22.2%), passShare `20.1% →` **`25.9%`**.

### Human-Verified Anchor Check (3 clips untouched in `test_r2`)
On `bwi8SZLFe2U_00000`, `bwi8SZLFe2U_14890`, and `OTLmyjsf2vw_00302`:
- `t=0.50`: **0 missed**, Precision `0.9645`, Recall `0.8094`, F1 `0.8801`, FA `6`, passShare `48.5%`
- `t=0.65`: **0 missed**, Precision **`0.9784`**, Recall `0.7666`, F1 `0.8597`, FA `4`, passShare **`51.5%`**

*(Base FireRedVAD on those 3 clips: 0 missed, P=`0.9911`, R=`0.8156`, F1=`0.8948`, FA=`0`, passShare=`57.4%`.)*

### Standout Failure-Mode Improvements (`test_all`, `t=0.50`)
- **Quiet background music recovered:** DW Arabic doc `ON7V2XiQFrM_01406` (`3 → 0` missed, `p_mean: 0.32 → 0.73`), gaming score `T4DN0SMW1JE_01158` (`2 → 0` missed, F1 `0.53 → 0.91`), Johnny Harris explainer `qsO-rULEfrk_00000` (`2 → 0` missed).
- **Reverberant voices & speech suppressed:** Quran recitation `3f3xpW5oe4o` (`29 → 3` FA, `p_mean: 0.67 → 0.03`), echo chapel chant `TGCa2kyHFpM` (`16 → 3` FA, `p_mean: 0.47 → 0.05`), mosque-reverb lecture `eKuM3DJNelY_00000` (`11 → 2` FA), Arabic stand-up `RrDuIvP4-KY_00000` (`6 → 2` FA).
- **Broadband ambience fixed (zero test leakage):** rain & thunder `PWq9oL_BIY0` (`12 FA` in `exp_g` → **`0 FA`** in `v1.0`, `p_mean: 0.19 → 0.02`), ocean waves `Ee6FlEDhaMM` (`2 → 0` FA in `val`).

![Round 1 to Round 3 Progression](charts/04_before_after_comparison.png)
![Hard-Negative False-Alarm Reduction](charts/07_hard_negative_breakdown.png)
![Operating-Point Sweep](charts/05_threshold_tradeoff.png)
![Probability Timelines](charts/06_timeline_case_studies.png)

---

## Interface & Usage

- **Input `feat`**: `float32 [batch, time, 80]` — normalized 80-band Kaldi fbank from 16 kHz mono audio (`kaldi-native-fbank` defaults: 25 ms frame / 10 ms shift, `snip_edges=True`, `dither=0`, int16-scaled samples `audio * 32768.0`), normalized with global stats from `cmvn.ark` (`(fbank - mean) * istd`).
- **Output `probs`**: `float32 [batch, time, 3]` — sigmoid probabilities `[speech, singing, music]` per 10 ms frame.
- **Temporal context**: each output frame depends on `1.52 s` past and `1.60 s` future; chunking with `2 s` overlap/padding matches full-file inference.
- **Recommended operating point**: `threshold = 0.65`, `min_run = 30` frames (`300 ms`), padded `2 s` on each side (achieves **`0.00 s/h` missed**, **`74` FA**, **`40.8%` passShare** on `test_all`). Use `threshold = 0.50`, `min_run = 25` (`250 ms`) if you prefer maximum safety margin.

### Minimal Python Example (ONNX Runtime)

```python
import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf

# 1. Load 16 kHz mono audio and extract int16-scaled Kaldi fbank
audio, sr = sf.read("clip.wav", dtype="float32")
assert sr == 16000
opts = knf.FbankOptions()
opts.frame_opts.dither = 0.0
opts.mel_opts.num_bins = 80
fb = knf.OnlineFbank(opts)
fb.accept_waveform(16000, audio * 32768.0)
fb.input_finished()
feat = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])

# 2. Apply global CMVN from cmvn.ark (see ml/musicdet/features.py:read_cmvn)
# feat = (feat - mean) * istd

# 3. Run ONNX Runtime
sess = ort.InferenceSession("music_gate.onnx", providers=["CPUExecutionProvider"])
probs = sess.run(None, {"feat": feat[None].astype(np.float32)})[0][0]
music_prob = probs[:, 2]  # shape: [time], every 10 ms
```

---

## Training Data & Procedure

- **Dataset**: 112 excerpts from **70 unique YouTube channels** (34 Arabic / 36 English, **5.54 hours**): `music` 37.3%, `singing` (voices only, zero instruments/duff) 27.2%, speech/ambience/SFX 35.5%, `unsure` 0.0%.
  - **Strict video-level split**: `train` (42 videos / 68 clips), `val` (12 videos / 18 clips), frozen `test_r2` (12 videos / 20 clips), unseen `test_r3_extra` (4 videos / 6 clips).
- **Labeling policy**:
  - `music`: *any* instrument, beat, synth, drum, or percussion (including duff/daf) at *any* loudness — including singing/nasheed/recitation accompanied by instruments.
  - `singing`: strictly voices only (Quran recitation, adhan, takbir, a cappella nasheed, choir, chanting, humming).
  - Unmarked: speech, laughter, applause, crowds, rain, ocean, wind, birds, cafe chatter, ASMR, SFX, silence.
- **Optimization**: AdamW, `batch=32`, `8.0 s` crops, `pos_weight=1.0`, frozen base-teacher distillation `distill=0.15` (preserving speech & singing heads: `speech_mae=0.0545`, `singing_mae=0.0989` on `test_all`), cosine LR decay, random EQ tilt + gain jitter (`-10..+6 dB`), plus synthetic colored/modulated broadband noise negatives (`p_noise=0.12` in `exp_k`).
- **Model averaging**: 50/50 floating-point weight average of `exp_g_r3_aug` (step 350) and `exp_k_r3_noise_aug` (step 400); internal run ID: `soup_r3_gk`.
- **ONNX verification**: max `|PyTorch − ONNX|` parity = **`6.11e-7`**; CPU throughput = **`2,377× RT`**.

---

## Limitations & Intended Use

- **Label provenance**: 109 of 112 training/eval clips were annotated via a multi-signal AI-assisted pipeline (direct timestamped audio listening + +18/+20 dB Spleeter 2-stem residuals + FireRedVAD + offline macOS SoundAnalysis). Only 3 clips (`bwi8SZLFe2U_00000`, `bwi8SZLFe2U_14890`, `OTLmyjsf2vw_00302`) are human/user-verified; additional human spot-checks on vocal-beatbox clips (`IxwdZLtMf7I`, `dwxiiQB0hZ4`, `ojRj2JK5oCI`) and kids choirs (`6HSVJ6FOveI`) are recommended before wide production release.
- **Remaining false alarms**: rhythmic vocal beatbox (`dwxiiQB0hZ4`) and bright children's choirs (`6HSVJ6FOveI`) can still emit brief `≥0.5` spikes even though average probabilities dropped substantially.
- **Language scope**: evaluated on Arabic and English audio only; performance on other languages and singing traditions has not been measured yet.

---

## Files & Checksums

| File | Size | SHA-256 |
|---|---:|---|
| `music_gate.onnx` | 2.40 MB | `37e201dba9f926e43cfb6ab7cf9042f8afef72fbe8c2de430ec684c92747832a` |
| `cmvn.ark` | 1.3 KB | `c87f6f13edf0f0ec7535ddfc9cc3387d9268cb234b70182d566c5e2edf3ca473` |
| `config.json` | ~5 KB | Metadata, parent run configs & metrics |

*(If using this file as a drop-in inside an app expecting `fireredvad_aed.onnx`, simply rename `music_gate.onnx` when bundling.)*

## License & Attribution

Licensed under **Apache-2.0**, matching the base model. FireRedVAD is copyright 2026 Xiaohongshu (`FireRedTeam/FireRedVAD`, commit `c30ec49e8cc69642b0ee65362eba11b9d11c6e54`). See `NOTICE` and `LICENSE`.
