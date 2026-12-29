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

Fine-tuned from **FireRedVAD AED** (`FireRedTeam/FireRedVAD`, Apache-2.0, commit `c30ec49e`). Same DFSMN architecture, input/output tensors, and `cmvn.ark` stats — a **drop-in 2.40 MB ONNX replacement** running at **~2,437× real time** on Apple M4 CPU.

**`v3.0` (Recall-First, `L_peak` + `distill = 0.0`)** is a **2-way Model Soup (`0.65 v3-B + 0.35 v3-C`)** trained on an **88-channel, 6.29-hour** real-world AR/EN dataset with a differentiable **250 ms sustained-peak window loss (`L_peak`)**, **focal frame loss (`gamma = 1.5–2.0`)**, **SpecAugment**, **waveform pitch/tempo perturbation**, **EMA (`0.992`)**, and **zero teacher distillation (`distill = 0.0`)** — dedicating 100% of the 588K DFSMN backbone to music detection (`probs[:, 2]`).

---

## Performance Summary

### 1. Independent 91-Video / 5,908-Window Musicless Benchmark (Zero Training Overlap)

| Model & Operating Point | Total Bypass (of 5,908) | + Bounded `1.5 s` Edge Guard | `both_low` Speech Bypass (of 2,689) | `both_high` Recall (of 2,181) | Music Captions (of 844) | Gerald `1.1 s` Riffs (of 2) | Mike O'Brien Trimmer Skips (of 85) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base FireRedVAD (`0.65 / 300 ms`) | `49.85%` | `47.48%` | `95.6%` | `99.68%` | `97.75%` | `0 / 2` | — |
| Music Gate `v1.0` (`0.65 / 300 ms`) | `39.23%` | `36.19%` | `78.8%` | `99.86%` | `98.34%` | `0 / 2` | `47 / 85` (`55.3%`) |
| Music Gate `v2.0` (`0.65 / 300 ms`) | `40.35%` | `37.73%` | `82.4%` | `99.86%` | `98.34%` | `1 / 2` | `75 / 85` (`88.2%`) |
| **`v3.0` (`0.65 / 300 ms` — Balanced)** | **`41.57%`** | **`38.57%`** | **`83.7%`** | `99.82%` | `97.87%` | **`1 / 2`** | **`81 / 85` (`95.3%`)** |
| Music Gate `v1.0` (`0.50 / 250 ms`) | `34.60%` | `31.50%` | `70.6%` | `99.91%` | `98.70%` | `1 / 2` | — |
| Music Gate `v2.0` (`0.50 / 250 ms`) | `34.21%` | `31.47%` | `71.1%` | **`100.00%`** | `98.70%` | **`2 / 2`** | `63 / 85` (`74.1%`) |
| **`v3.0` (`0.50 / 250 ms` — Recall-First)** | `29.13%` | `25.98%` | `60.9%` | **`100.00%`** | **`99.05%`** | **`2 / 2`** | `68 / 85` (`80.0%`) |

### 2. Held-Out 400-Clip Stress Suite & Canonical Test Set (`test_v2_all`, 457 windows)

| Benchmark (`0.50 / 250 ms` \| `0.65 / 300 ms`) | Base FireRedVAD | Music Gate `v1.0` | Music Gate `v2.0` | **Music Gate `v3.0`** |
|---|---:|---:|---:|---:|
| **400-Clip Overall Stress Recall** | `55.8% \| 48.8%` | `64.0% \| 57.5%` | `79.5% \| 67.0%` | **`86.0% \| 71.0%`** |
| Full Quiet Beds (`-9..-30 dB`, of 160) | `68.8% \| 64.4%` | `78.1% \| 74.4%` | `86.9% \| 78.8%` | **`90.0% \| 79.4%`** |
| 2 s Short Cues (`-9..-24 dB`, of 120) | `50.8% \| 43.3%` | `60.8% \| 52.5%` | `80.0% \| 66.7%` | **`87.5% \| 64.2%`** |
| 1 s Short Cues (`-9..-24 dB`, of 120) | `43.3% \| 33.3%` | `48.3% \| 40.0%` | `69.2% \| 51.7%` | **`79.2% \| 57.5%`** |
| Room Reverb `RT60 = 0.8 s / 1.2 s` FA (`0.65`) | `28% / 48%` | `15% / 15%` | `18% / 18%` | **`15% / 18%`** |
| Unseen `1.1 s` Brass Riff #1 / #2 (`250 ms`) | `0.64 / 0.68` | `0.39 / 0.52` | `0.80 / 0.80` | **`0.89 / 0.81`** (`0.88 / 0.68` at 300 ms) |
| Unseen 2-Stroke Trimmer (`250 \| 300 ms`) | `0.81 \| 0.79` (FA) | `0.65 \| 0.61` (FA@0.5) | `0.38 \| 0.38` | **`0.46 \| 0.45` (bypass both)** |
| **`test_v2_all` (457 win) Missed** | `9 \| 11` | `0 \| 1` | `0 \| 1` | **`0 \| 2`** (`40.7%` pass at `0.65`) |
| **Human-Verified Anchor (3 clips) R / F1 (`0.50`)** | `0.816 / 0.895` | `0.809 / 0.880` | `0.900 / 0.928` | **`0.889 / 0.918` (`0` miss, `FA=3` at `0.65`)** |
| **Rain & Thunder FA (`PWq9oL_BIY0`)** | `0 \| 0` | `0 \| 0` | `0 \| 0` | **`0 \| 0`** |

![Held-Out 400-Clip Stress Benchmark](docs/research/music-detection/charts/08_v2_stress_recall.png)
![Room Reverb and Real-World Regressions](docs/research/music-detection/charts/09_v2_reverb_and_regressions.png)
![Independent 91-Video Musicless Benchmark](docs/research/music-detection/charts/11_ibrahim_91vid_benchmark.png)

---

## Interface & Usage

- **Input `feat`**: `float32 [batch, time, 80]` — normalized 80-band Kaldi fbank from 16 kHz mono audio (`kaldi-native-fbank` defaults: 25 ms frame / 10 ms shift, `snip_edges=True`, `dither=0`, int16-scaled samples `audio * 32768.0`), normalized with global stats from `cmvn.ark` (`(fbank - mean) * istd`).
- **Output `probs`**: `float32 [batch, time, 3]` — read `probs[:, 2]` for per-10 ms **music** probability. *(Note: in `v3.0`, `distill = 0.0` specializes the backbone purely for `probs[:, 2]`; channels `0` and `1` are unused. Use `v2.0` if you also need distilled speech/singing heads.)*
- **Recommended operating points (`v3.0`)**:
  - **Recall-First:** `threshold = 0.50`, `min_run = 25` frames (`250 ms`), `2 s` padding (`100.0%` `both_high` and `99.05%` music-caption recall on 91 unseen videos, `86.0%` stress recall, `0 / 457` misses on `test_v2_all`).
  - **Balanced:** `threshold = 0.65`, `min_run = 30` frames (`300 ms`), `2 s` padding (`41.57%` total bypass and `83.7%` speech bypass on 91 unseen videos, flat `15–18%` reverb FA, `95.3%` bypass on the trimmer/review video).
- **Transition-guard recommendation:** Replace unbounded `carry` logic with a **bounded `1.5 s` edge guard** (extend separation to a single adjacent window only when music stays above threshold inside the first/last `1.5 s` of a triggered window, never chaining). Preserves **`38.57%`** bypass at `0.65 / 300 ms` across 91 videos (vs. `5.31%` with legacy carry).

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

## Files & Checksums (`v3.0`)

| File | Size | SHA-256 |
|---|---:|---|
| `music_gate.onnx` (`v3.0`) | 2.40 MB | `04ca3b0fa19ec91cf679637fb1284b4f73e2065f2fb0df80ec0cf64ad12ae24e` |
| `cmvn.ark` | 1.3 KB | `c87f6f13edf0f0ec7535ddfc9cc3387d9268cb234b70182d566c5e2edf3ca473` |
| `config.json` | ~0.7 KB | Operating points, feature config & checksum |

*(Drop-in replacement for `fireredvad_aed.onnx`.)*

## License & Attribution

Licensed under **Apache-2.0**, matching the base model. FireRedVAD is copyright 2026 Xiaohongshu (`FireRedTeam/FireRedVAD`, commit `c30ec49e8cc69642b0ee65362eba11b9d11c6e54`). See `NOTICE` and `LICENSE`.
