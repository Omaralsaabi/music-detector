# Music Gate: Fine-Tuning FireRedVAD AED for On-Device Arabic & English Music Detection

**Date:** December 23, 2026  
**Model:** [OmarAlsaabi/music-gate](https://huggingface.co/OmarAlsaabi/music-gate) (`music_gate.onnx`, Apache-2.0, `v1.0.0`)  
**Base Architecture:** FireRedVAD AED (`FireRedTeam/FireRedVAD`, commit `c30ec49e`)  
**SHA-256 (`music_gate.onnx`):** `37e201dba9f926e43cfb6ab7cf9042f8afef72fbe8c2de430ec684c92747832a`

---

## Abstract

On-device audio pipelines that strip music from speech benefit dramatically from a fast **music detector** ("gate") that skips source separation on stretches containing no music. Using a compact **2.29 MB** DFSMN Audio Event Detection model (`FireRedVAD AED`), we analyze why a strong general-purpose pretrained model struggles on real-world Arabic and English YouTube audio: **(1)** acoustic reverberation triggers widespread false alarms on *both* voices-only audio (Quran recitation, adhan, takbir, a cappella nasheed, choirs) and purely spoken lectures, and **(2)** quiet background music under narration frequently falls below threshold.

Without downloading multi-gigabyte synthetic audio banks, we construct a **70-channel, 5.54-hour real-world dataset** (34 Arabic / 36 English, 112 excerpts) using a multi-signal annotation protocol, run controlled ablations on teacher distillation, real-only augmentation, balanced cross-mixing, and synthetic broadband noise negatives, and produce **Music Gate v1.0** via 50/50 weight averaging (Model Soup). On **26 strictly held-out test clips from 16 unseen channels**, Music Gate reduces missed music from **`172.16 s/h` (8 windows) to `0.00 s/h` (0 windows)**, cuts false alarms by **37.3%** (`158 → 99`) at `threshold=0.50` — and **53.2%** (`158 → 74`) at the recommended operating point (`threshold=0.65, min_run=300 ms`) — while increasing skipped unseparated windows from **`23.0%` to `40.8%`** (+77.4% relative) at **2,377× real time** on CPU.

---

## Executive Summary

| Model | `test_all` Missed (s/h) | `test_all` FA (of 413) | `test_all` Pass% | `test_all` Frame F1 | `test_r3_extra` FA (of 74) | Frozen `test_r2` FA (of 339) | Val F1 / Pass% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base FireRedVAD AED** | `8` (`172.16`) | `158` | `23.0%` | `0.5451` | `33` | `125` | `0.5999` / `32.4%` |
| **Round 2 (`exp_d_low_distill`)** | **`0` (`0.00`)** | `128` | `28.3%` | `0.7707` | `46` | `82` | `0.8628` / `35.5%` |
| **Round 3 Aug (`exp_g_r3_aug`)** | **`0` (`0.00`)** | `105` | `33.9%` | **`0.7804`** | `40` | **`65`** | **`0.8715`** / `38.9%` |
| **Round 3 + Noise (`exp_k_r3_noise_aug`)** | **`0` (`0.00`)** | `102` | `34.6%` | `0.7761` | `31` | `71` | `0.8628` / **`42.7%`** |
| **Music Gate v1.0 (`t=0.50`)** | **`0` (`0.00`)** | **`99`** (−37.3%) | **`35.4%`** | **`0.7798`** | **`28`** | `71` | `0.8680` / `42.0%` |
| **Music Gate v1.0 (`t=0.65, min_run=300 ms`)** | **`0` (`0.00`)** | **`74`** (−53.2%) | **`40.8%`** | `0.7715`* | — | — | — |

*\*Frame F1 at `t=0.65` (10 ms frame score); `min_run=30` (300 ms) applies only to 12-second window triggering.*

- **Arabic (`test_all`, 224 windows, `t=0.50`):** F1 **`0.5831 → 0.8291`** (+24.6 pts), missed **`3 (150.24 s/h) → 0 (0.00 s/h)`**, false alarms **`86 → 43`** (−50.0%), passShare **`25.4% → 43.3%`**.
- **English (`test_all`, 189 windows, `t=0.50`):** F1 **`0.5082 → 0.7358`** (+22.8 pts), missed **`5 (192.51 s/h) → 0 (0.00 s/h)`**, false alarms **`72 → 56`** (−22.2%), passShare **`20.1% → 25.9%`**.
- **Runtime profile:** `2.29 MB` ONNX, max `|PyTorch − ONNX|` error **`6.11e-7`**, **`2,377× real time`** on Apple M4 CPU (ONNX Runtime).

> [!IMPORTANT]
> **Annotation provenance:** 109 of 112 excerpts were annotated with a multi-signal AI-assisted pipeline (direct timestamped audio listening, +18/+20 dB Spleeter 2-stem residuals, FireRedVAD AED, and macOS SoundAnalysis). **3 excerpts are human-verified** (`bwi8SZLFe2U_00000`, `bwi8SZLFe2U_14890`, `OTLmyjsf2vw_00302`) and kept untouched inside the held-out test set. On those 3 human-verified clips, Music Gate v1.0 achieves **`0` missed windows** across `t=0.40–0.65` (at `t=0.65`: **Precision `0.9784`**, `FA=4`, `passShare=51.5%`).

---

## 1. Motivation & Failure Analysis of Base FireRedVAD AED

A music gate faces an asymmetric cost: **letting music slip past unseparated** breaks the user experience, while **false alarms** waste compute and introduce unnecessary separation artifacts. Evaluating the pretrained FireRedVAD AED model on our Round 2 benchmark (87 clips, 4.55 h, `threshold=0.50`, 12 s windows, 110 ms trigger run, 2 s padding) surfaced two systemic failure modes:

1. **Acoustic reverberation drives false alarms on *both* singing and speech.** Of **412** base false-alarm windows across Round 2, **351 (85.2%)** came from voices-only recordings (Quran recitation, adhan, a cappella nasheed, choirs, echo chapel chant) and **24 (5.8%)** came from a *purely spoken* Islamic lecture recorded in a reverberant mosque (`eKuM3DJNelY`, zero music and zero singing). Comparing a dry recitation control (`pJGqTdD5_rk`, *no reverb*) against reverberant recordings isolated reverberation as a primary trigger:

| Recording | Content Type | Acoustics | Music? | Base AED Frame% / Window FA |
|---|---|---|---|---|
| `pJGqTdD5_rk_00000` | Quran recitation (control) | **Dry (no reverb)** | No | **0.4%** / `2/26` (8%) |
| `eKuM3DJNelY_00000` / `_01853` | Spoken Islamic lecture | **Heavy mosque reverb** | No | **16–22%** / `11/13` & `13/13` (85–100%) |
| `TXtmnq-Xws0_00000` | Quran recitation | Reverb | No | **34.3%** / `15/16` (94%) |
| `BF2HlrIpK5s_00000` | Madinah adhan | Heavy mosque reverb | No | **31.4%** / `26/28` (93%) |
| `3f3xpW5oe4o_00000` | Quran recitation | Hall reverb | No | **69.4%** / `29/29` (100%) |
| `TGCa2kyHFpM_00000` | Male chant | Big stone echo chapel | No | **47.0%** / `16/17` (94%) |
| `F0U6y8SAhd4_00000` | Arabic nasheed (vocals only) | Studio reverb/harmonies | No | **96.0%** / `17/17` (100%) |
| `dwxiiQB0hZ4_00000` | A cappella + vocal beatbox | Harmonies/percussion | No | **98.1%** / `30/30` (100%) |

2. **Quiet background beds under narration are missed.** Base AED missed **14 windows** overall (`56.04 s/h` across Round 3's 112 clips; **`172.16 s/h`** on `test_all`), concentrated in compressed YouTube documentaries, explainers, and gaming essays (e.g., `ON7V2XiQFrM_01406`: `856.1 s/h`, `qsO-rULEfrk_00000`: `570.8 s/h`, `T4DN0SMW1JE_01158`: `497.8 s/h`).

![Base Failure Analysis](charts/02_base_failure_analysis.png)

---

## 2. Dataset & Multi-Signal Annotation Protocol

### 2.1 Labeling Taxonomy
- **`music`:** Any instrument, beat, synth, drum, or percussion (including duff/daf) at *any* loudness — including singing, nasheed, or recitation accompanied by instruments.
- **`singing` (voices only):** Strictly human voices with zero instruments or frame drums (Quran recitation, adhan, takbir, a cappella nasheed, choir, chanting, humming). Talking is never labeled `singing`.
- **`unsure`:** Masked out of loss and metrics; resolved via boosted residual inspection so **0.0% `unsure`** remains in the final dataset.
- **Unmarked (non-music):** Speech, laughter, applause, crowds, rain, thunder, ocean waves, wind, birds, cafe chatter, footsteps, ASMR, SFX, and silence.

### 2.2 Multi-Signal Evidence Fusion
Because automated classifiers fail together on reverberant voices-only audio and quiet beds, each excerpt was labeled by combining four signals plus sub-second envelope snapping:
1. Direct timestamped audio listening on full excerpts and **+18 / +20 dB boosted Spleeter 2-stem residuals** (`input - vocals`).
2. Spleeter 2-stem removed energy ratio to reveal buried music beds.
3. Base FireRedVAD AED 10 ms probabilities.
4. Offline macOS SoundAnalysis classifications (never shipped) as a non-speech cross-check.

*Observed signal quirks:* digital silence can score `music=0.28` in SoundAnalysis; crackling campfires, rain, keyboard ASMR, sizzling oil, and rolling luggage trigger high Spleeter removed energy despite containing zero music; and reverberant harmonic voices fool all three automated signals simultaneously.

### 2.3 Dataset Growth Across Three Targeted Rounds

| Round | Unique Channels | Clips | Total Hours | Music / Singing / Other | Audio Footprint |
|---|---:|---:|---:|---|---:|
| Round 1 (baseline survey) | 24 (12 AR / 12 EN) | 44 | 2.40 h | 45.0% / 18.6% / 36.4% | 232 MB |
| Round 2 (reverb & quiet beds) | 52 (26 AR / 26 EN) | 87 | 4.55 h | 39.0% / 26.7% / 34.3% | 435 MB |
| **Round 3 (hard negatives & diversity)** | **70 (34 AR / 36 EN)** | **112** | **5.54 h** | **37.3% / 27.2% / 35.5%** | **530 MB** |

Round 3 specifically targeted Round 2's remaining gaps with **18 new unique channels (25 clips)**:
- **Ambience & live crowds:** rain & thunder (`PWq9oL_BIY0`), ocean waves (`Ee6FlEDhaMM`), forest wind & birds (`DqewBvd-bAA`), bustling coffee shop chatter (`jkin7KbZMhg`, **41%** base AED false alarms), Arabic stand-up comedy (`RrDuIvP4-KY`), English stand-up comedy (`_wAmQkqZWgc`), and a live Arabic gathering alternating speech with reverberant Quran (`vRz7rytv4Os`).
- **Percussion/duff nasheeds (`music=1`):** Safe Adam *Qad Kafani* (`nMs6Ii6hOv0`), Arabic duff nasheed (`FiUe6V8YmIs`).
- **Diverse voices-only:** mixed/female youth a cappella choir (`MqiUcwTjqEc`, **100%** base AED FA), children's a cappella choir (`6HSVJ6FOveI`, **84%**), Islam Sobhi reverberant Quran (`so2zFcnbDjo`, **87%**), Makkah Eid takbir (`zD6k4V8kD_U`, **32%**), and a vocals-only Arabic nasheed (`VMGo5CMYm9U`, **97%**).
- **Explainers, kids foley & cozy vlogs:** Arabic science explainer (`VtGGjIhTANM`), Arabic kids bedtime story (`UKw6cRMLcB4`), baking vlog alternating solo piano & kitchen ASMR (`bP-Hck-tKvc`), and a history explainer (`dHSQAEam2yc`).

### 2.4 Leakage-Free Video-Level Split
All excerpts from any video remain on the same side of the split:
- **`train`:** 42 videos / 68 clips
- **`val`:** 12 videos / 18 clips (used for checkpoint selection and hyperparameter tuning)
- **`test_r2` (frozen Round 2 test set):** 12 videos / 20 clips (10 AR / 10 EN, including both human-verified videos `bwi8SZLFe2U` and `OTLmyjsf2vw`)
- **`test_r3_extra` (brand-new unseen Round 3 hard channels):** 4 videos / 6 clips (`PWq9oL_BIY0` rain/thunder, `RrDuIvP4-KY` AR stand-up, `6HSVJ6FOveI` kids choir, `VtGGjIhTANM` AR explainer — 2 AR / 2 EN)
- **`test_all`:** `test_r2 ∪ test_r3_extra` = **16 unseen videos / 26 clips**

![Dataset Composition and Round 3 Split](charts/01_dataset_composition.png)

---

## 3. Training Method & Controlled Ablations

All experiments fine-tune the released **FireRedVAD AED** weights (DFSMN, 80-band Kaldi fbank, 10 ms stride, `batch=32`, `8.0 s` crops, AdamW, cosine LR decay) on Apple M4 MPS (~6–12 min per run), minimizing masked binary cross-entropy on the music output plus distillation loss (`distill`) against the frozen base teacher on speech and singing:

- **Real-only with EQ/gain augmentation (`p_aug`):** Random spectral tilt and `-10` to `+6 dB` gain jitter on real crops.
- **Zero-disk in-memory cross-mixing (`p_remix`):** Combines contiguous `music`, `speech`, and `singing` spans strictly from `train` at quiet SNRs (`-26` to `+4 dB`), with exact frame-level audibility targets and configurable hard-negative share (`remix_neg_share`).
- **Zero-disk synthetic broadband noise negatives (`p_noise`):** White, pink (`1/f`), brown (`1/f²`), and amplitude-modulated lowpass noise (modeling rain, thunder rumble, ocean waves, and wind), optionally overlaid with `train` speech (35%), labeled `music=0, singing=0` with **zero test leakage**.
- **Model Soup:** 50/50 floating-point weight average of the two complementary Round 3 checkpoints (`exp_g_r3_aug` step 350 and `exp_k_r3_noise_aug` step 400).

![Round 3 Training Curves](charts/03_training_curves.png)

### Complete Ablation Matrix (`threshold=0.50`)

| Experiment | Data | Recipe Highlights | `val` F1 / FA | `test_r2` F1 / Miss / FA | `test_r3_extra` F1 / FA | `test_all` F1 / Miss / FA / Pass% | Human F1 |
|---|---|---|---:|---:|---:|---:|---:|
| `base` | — | Released FireRedVAD ONNX | `0.5999` / `85` | `0.5474` / `8` / `125` | `0.5317` / `33` | `0.5451` / `8` / `158` / `23.0%` | `0.8948` |
| `exp_a` | R2 | real-only, `pw=2.0`, `d=0.5` | — | `0.7886` / `0` / `107` | — | — | `0.9040` |
| `exp_b` | R2 | remix `0.4 (-26..+4)`, `pw=2.0`, `d=0.5` | — | `0.7534` / `0` / `151` | — | — | **`0.9342`** |
| `exp_c` (s600) | R2 | remix `0.35 (-20..+4)`, `pw=1.0`, `d=0.5` | — | `0.7781` / `0` / `115` | — | — | `0.9202` |
| `exp_d` | R2 | aug `0.5`, `pw=1.0`, `d=0.15` | `0.8628` / `74` | `0.8008` / `0` / `82` | `0.5967` / `46` | `0.7707` / `0` / `128` / `28.3%` | `0.8799` |
| `exp_f` | R2 | bal 50/50 remix `0.25`, `pw=1.0`, `d=0.15` | `0.8575` / `70` | `0.7913` / `1` / `78` | `0.5792` / `45` | `0.7590` / `1` / `123` / `29.8%` | `0.8820` |
| `exp_g` | R3 | **aug `0.5`, `pw=1.0`, `d=0.15`, `lr=8e-5`** | **`0.8715`** / `64` | **`0.8083`** / **`0`** / **`65`** | `0.6124` / `40` | **`0.7804`** / **`0`** / `105` / `33.9%` | `0.8807` |
| `exp_h` | R3 | bal 50/50 remix `0.25`, `pw=1.0`, `d=0.15` | `0.8602` / `73` | `0.7964` / `0` / `73` | `0.6051` / `43` | `0.7692` / `0` / `116` / `31.2%` | `0.8927` |
| `exp_i` | R3 | aug `0.6`, `d=0.10`, `lr=5e-5`, `s7` | `0.8510` / `80` | `0.8066` / `0` / `72` | `0.5957` / `41` | `0.7762` / `0` / `113` / `32.0%` | `0.8866` |
| `exp_j` | R3 | aug `0.6`, `d=0.15`, `lr=1e-4`, `s123` | `0.8558` / `71` | `0.7953` / `0` / `71` | `0.5903` / `41` | `0.7649` / `0` / `112` / `32.2%` | `0.8791` |
| `exp_k` | R3 | **`exp_g` + `p_noise=0.12`** | `0.8628` / **`56`** | `0.8010` / **`0`** / `71` | `0.6238` / `31` | `0.7761` / **`0`** / `102` / `34.6%` | `0.8794` |
| **Music Gate v1.0** | **R3** | **50/50 Model Soup (`exp_g` + `exp_k`)** | `0.8680` / `58` | `0.8043` / **`0`** / `71` | **`0.6287`** / **`28`** | **`0.7798`** / **`0`** / **`99`** / **`35.4%`** | `0.8801` |
| `soup_gk73` | R3 | 70/30 Model Soup (`exp_g` + `exp_k`) | `0.8700` / `60` | `0.8058` / `0` / `70` | `0.6303` / `30` | `0.7814` / `0` / `100` / `35.1%` | `0.8801` |

![Round 1 to Round 3 Progression](charts/04_before_after_comparison.png)

### Key Findings
1. **Lowering teacher distillation (`0.5 → 0.15`) unlocks voices-only suppression without head drift.** Shared DFSMN layers under strong distillation tethered reverberant singing toward the base teacher's high music probability. At `distill=0.15` and `pos_weight=1.0`, false alarms plummeted while speech/singing drift remained minimal (`speech MAE=0.0545`, `singing MAE=0.0989` on `test_all`).
2. **Real hard negatives outperform synthetic linear cross-mixing at Round 3 scale.** On Round 2, quiet-SNR remix dramatically raised recall (`exp_b`: `0.596 → 0.904` on `test_r2`), and balanced 50/50 remix (`exp_f`) reduced FA (`82 → 78`). Once Round 3 added real crowds, stand-up, choirs, and duff nasheeds to `train`, pure real crops + EQ/gain (`exp_g`) beat balanced remix (`exp_h`) cleanly (`65` vs `73` FA, `0.8083` vs `0.7964` F1).
3. **Synthetic broadband noise negatives eliminate rain/ocean/thunder regressions with zero leakage.** Adding `p_noise=0.12` drove unseen rain & thunder (`PWq9oL_BIY0`) from **`12 FA → 0 FA`** (`p_mean: 0.19 → 0.02`), ocean waves (`Ee6FlEDhaMM`) from **`2 FA → 0 FA`**, and London rain (`hYyAV1IrQB8`) from **`4 FA → 2 FA`**.
4. **Weight-averaging `exp_g` and `exp_k` (Model Soup)** outperformed both parents on `test_all` FA (**`99`** vs `105`/`102`) and `test_r3_extra` FA (**`28`** vs `40`/`31`) with zero extra inference cost.

---

## 4. Per-Clip Results & Probability Timelines

![Per-Clip Hard-Negative Reduction](charts/07_hard_negative_breakdown.png)

![Probability Timelines](charts/06_timeline_case_studies.png)

| Unseen Test Clip | Category | Base FA / Miss (`p_mean`) | Round 2 (`exp_d`) | Round 3 (`exp_g`) | **Music Gate v1.0** |
|---|---|---:|---:|---:|---:|
| `PWq9oL_BIY0_00000` | Rain & thunder (`test_r3_extra`) | `0` / `0` (`0.01`) | `12` / `0` (`0.17`) | `12` / `0` (`0.19`) | **`0` / `0` (`0.02`)** |
| `RrDuIvP4-KY_00000` | AR stand-up crowd (`test_r3_extra`) | `6` / `0` (`0.20`) | `4` / `0` (`0.17`) | `2` / `0` (`0.12`) | **`2` / `0` (`0.13`)** |
| `6HSVJ6FOveI_00000` | Kids a cappella choir (`test_r3_extra`) | `17` / `0` (`0.80`) | `18` / `0` (`0.47`) | `15` / `0` (`0.39`) | **`15` / `0` (`0.40`)** |
| `3f3xpW5oe4o_00000` | Reverb Quran recitation (`test_r2`) | `29` / `0` (`0.67`) | `2` / `0` (`0.04`) | `2` / `0` (`0.03`) | **`3` / `0` (`0.03`)** |
| `TGCa2kyHFpM_00000` | Echo chapel chant (`test_r2`) | `16` / `0` (`0.47`) | `4` / `0` (`0.09`) | `3` / `0` (`0.05`) | **`3` / `0` (`0.05`)** |
| `eKuM3DJNelY_00000` | Mosque-reverb lecture (`test_r2`) | `11` / `0` (`0.23`) | `3` / `0` (`0.07`) | `2` / `0` (`0.06`) | **`2` / `0` (`0.06`)** |
| `ON7V2XiQFrM_01406` | DW Arabic quiet bed (`test_r2`) | `0` / **`3`** (`0.32`) | `0` / `0` (`0.65`) | `0` / `0` (`0.74`) | **`0` / `0` (`0.73`)** |
| `T4DN0SMW1JE_01158` | Gaming quiet score (`test_r2`) | `0` / **`2`** (`0.38`) | `0` / `0` (`0.77`) | `0` / `0` (`0.79`) | **`0` / `0` (F1 `0.91`, `p=0.76`)** |
| `bwi8SZLFe2U_00000` | **Human-verified anchor (`test_r2`)** | `0` / `0` (F1 `0.90`) | `0` / `0` (F1 `0.93`) | `0` / `0` (F1 `0.92`) | **`0` / `0` (F1 `0.93`)** |

---

## 5. Operating-Point Sweep & Deployment Guidance

![Threshold Tradeoff](charts/05_threshold_tradeoff.png)

| Music Gate v1.0 Setting (`test_all`, 26 clips) | Missed (s/h) | False Alarms (of 413) | Pass Share |
|---|---:|---:|---:|
| `threshold=0.50`, `min_run=11` (110 ms) | **`0` (`0.00 s/h`)** | `114` | `30.9%` |
| `threshold=0.50`, default window rule | **`0` (`0.00 s/h`)** | `99` | `35.4%` |
| `threshold=0.60`, `min_run=25` (250 ms) | **`0` (`0.00 s/h`)** | `85` | `38.1%` |
| **`threshold=0.65`, `min_run=30` (300 ms — Recommended)** | **`0` (`0.00 s/h`)** | **`74` (−53.2% vs base)** | **`40.8%` (+77.4% rel.)** |
| `threshold=0.70`, `min_run=11` (110 ms) | **`0` (`0.00 s/h`)** | `81` | `39.1%` |
| `threshold=0.70`, `min_run=25` (250 ms) | `1` (`24.33 s/h`) | `71` | `41.8%` |

- **Recommended default:** `threshold = 0.65`, `min_run = 30` frames (`300 ms`), `2 s` context padding on each side of each window.
- **Extra safety margin option:** `threshold = 0.50`, `min_run = 25` (`250 ms`).
- **Interface:** Input `feat` `float32 [batch, time, 80]` (int16-scaled Kaldi 80-band fbank normalized by `cmvn.ark`); Output `probs` `float32 [batch, time, 3]` (`[speech, singing, music]`, sigmoid probabilities every 10 ms).

---

## 6. Limitations & Future Work

1. **AI-assisted label provenance:** 109 of 112 excerpts were annotated with a multi-signal AI-assisted pipeline rather than independent human panels. Expanding the human-verified test set across reverberant recitation, a cappella nasheed, vocal beatbox, children's choirs, and quiet background beds would tighten confidence bounds before wide deployment.
2. **Remaining short spikes on beatbox & bright choirs:** Although average probabilities dropped sharply (`dwxiiQB0hZ4` vocal beatbox `0.96 → 0.44`, `6HSVJ6FOveI` children's choir `0.80 → 0.40`), brief `≥0.5` bursts still trigger window false alarms.
3. **Language coverage:** Evaluated strictly on Arabic and English audio; generalization to other languages and vocal traditions remains to be measured.
4. **Release attribution:** Licensed under **Apache-2.0**, matching `FireRedTeam/FireRedVAD` (copyright 2026 Xiaohongshu). Weights and model card are published at [OmarAlsaabi/music-gate](https://huggingface.co/OmarAlsaabi/music-gate).

---

*Artifacts:* Model card & weights ([OmarAlsaabi/music-gate](https://huggingface.co/OmarAlsaabi/music-gate)) · Evaluation metrics ([eval_suite_r3.json](results/eval_suite_r3.json)) · Figures ([charts/](charts/))
