# Music Gate: Fine-Tuning FireRedVAD AED for On-Device Arabic & English Music Detection

**Date:** December 28, 2026  
**Model:** [OmarAlsaabi/music-gate](https://huggingface.co/OmarAlsaabi/music-gate) (`music_gate.onnx`, Apache-2.0, `v3.0.0`)  
**Base Architecture:** FireRedVAD AED (`FireRedTeam/FireRedVAD`, commit `c30ec49e`)  
**SHA-256 (`music_gate.onnx` v3.0):** `04ca3b0fa19ec91cf679637fb1284b4f73e2065f2fb0df80ec0cf64ad12ae24e`  
**SHA-256 (`music_gate.onnx` v2.0):** `d2904c335884d999c4a415327a51158201f597dea0596c8486034cc8fae2610d`  
**SHA-256 (`music_gate.onnx` v1.0):** `37e201dba9f926e43cfb6ab7cf9042f8afef72fbe8c2de430ec684c92747832a`

---

## Abstract

On-device audio pipelines that strip music from speech benefit dramatically from a fast **music detector** ("gate") that skips source separation on stretches containing no music. Using a compact **2.40 MB** DFSMN Audio Event Detection model (`FireRedVAD AED`), we analyze why a pretrained general-purpose detector struggles on real-world Arabic and English YouTube audio: **(1)** acoustic reverberation triggers false alarms on voices-only recordings (Quran recitation, adhan, a cappella nasheed, choirs) and reverberant speech, **(2)** quiet background music under narration falls below threshold, and **(3)** short `1–2 s` musical transition cues and harmonic mechanical motors challenge fine-tuned gates.

Across four dataset rounds (**88 unique channels, 130 excerpts, 6.29 hours**) and three modeling generations — culminating in **Music Gate v3.0** with a differentiable **250 ms sustained-peak window loss (`L_peak`)**, **focal frame loss**, **SpecAugment + waveform pitch/tempo perturbation**, **EMA**, and **full music specialization (`distill = 0.0`)** — we push short-cue and quiet-bed recall sharply upward *without* sacrificing real-world bypass:
- **Held-out 400-clip stress suite (`-9` to `-30 dB` beds + `1–2 s` cues, `0.50 / 250 ms`):** overall stress recall climbs **`55.8%` (Base) → `64.0%` (v1.0) → `79.5%` (v2.0) → `86.0%` (`344/400`) in v3.0** (`90.0%` on quiet beds down to `-30 dB`, `87.5%` on `2 s` cues, `79.2%` on `1 s` cues).
- **Independent 91-video / 5,908-window Musicless benchmark (zero training overlap):** at `0.50 / 250 ms`, v3.0 achieves **`100.00%` (`2,181 / 2,181`)** recall on `both_high` windows, **`99.05%` (`836 / 844`)** on music-captioned windows (all-time high), and catches **both** `1.10 s` Gerald Undone transition riffs cleanly (`0.878 / 0.751` vs. `0.531 / 0.247` in v1.0). At `0.65 / 300 ms`, v3.0 simultaneously **beats both v1.0 and v2.0 on bypass** (**`41.57%`** total bypass, **`83.7%`** `both_low` speech bypass, **`81 / 85`** on Mike O'Brien's trimmer/review video vs. `47 / 85` in v1.0) at **`2,437×` real time** on CPU.

---

## Executive Summary

| Model & Operating Point | `test_v2_all` Missed (of 457) | 400-Clip Stress Recall (`0.50` \| `0.65`) | 91-Vid Bypass (`0.65`) | 91-Vid `both_low` Bypass (`0.65`) | 91-Vid `both_high` (`0.50`) | 91-Vid Captions (`0.50`) | Gerald Riffs (`250 ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base FireRedVAD** | `9` (`0.50`) / `11` (`0.65`) | `55.8%` \| `48.8%` | `49.85%` | `95.6%` | `99.91%` | `98.22%` | `0.63 / 0.30` |
| **Music Gate v1.0** | **`0`** (`0.50`) / `1` (`0.65`) | `64.0%` \| `57.5%` | `39.23%` | `78.8%` | `99.91%` | `98.70%` | `0.53 / 0.25` |
| **Music Gate v2.0** | **`0`** (`0.50`) / `1` (`0.65`) | `79.5%` \| `67.0%` | `40.35%` | `82.4%` | **`100.00%`** | `98.70%` | `0.77 / 0.61` |
| **Music Gate v3.0** | **`0`** (`0.50`) / `2` (`0.65`) | **`86.0%` \| `71.0%`** | **`41.57%`** | **`83.7%`** | **`100.00%`** | **`99.05%`** | **`0.88 / 0.75`** |

- **Runtime profile:** Identical `2.40 MB` FP32 ONNX graph (`music_gate.onnx`), max `|PyTorch − ONNX|` error **`1.28e-6`**, **`2,437× real time`** on Apple M4 CPU (ONNX Runtime). Note: `v3.0` sets `distill = 0.0` to dedicate 100% of the 588K DFSMN backbone to the music head (`probs[:, 2]`); applications requiring untouched speech/singing heads can use `v2.0` (`distill = 0.15`).

> [!IMPORTANT]
> **Annotation provenance:** 127 of 130 excerpts across Rounds 1–4 were annotated with a multi-signal AI-assisted pipeline (direct timestamped audio listening, +14/+20 dB Spleeter 2-stem residuals, FireRedVAD AED, and offline macOS SoundAnalysis). **3 excerpts are human-verified** (`bwi8SZLFe2U_00000`, `bwi8SZLFe2U_14890`, `OTLmyjsf2vw_00302`) and kept strictly untouched inside `test_all`. On those 3 human-verified clips, Music Gate v2.0 achieves **`0` missed windows** at both `0.50 / 250 ms` (**Recall `0.8998`, Precision `0.9574`, F1 `0.9277`**) and `0.65 / 300 ms` (`FA = 4`, `passShare = 51.5%`).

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

## 5. Music Gate v2.0: Recall-First Upgrade for Short Cues, Quiet Beds & Robustness

Independent real-world benchmarking of Music Gate v1.0 across 91 YouTube videos (19 h 17 m, 5,908 sections) plus controlled synthetic stress tests confirmed strong bypass gains (`37.3%` skipped at `0.65 / 300 ms`, `100%` pass rate on 80 Quran recitation sections, and `100%` recall on 47 same-scene A/B music pairs), while exposing four concrete edge cases:
1. **Short musical transition cues (`1–2 s`):** Because v1.0 trained exclusively on real 8 s crops dominated by long sustained music beds, fine-tuning suppressed brief `1.1 s` transition riffs (e.g., standalone brass stingers) and missed a large fraction of `2 s` cues at `-18 dB`.
2. **Ultra-quiet background beds (`-24 dB` to `-30 dB`):** Sustained background beds buried `-24` to `-30 dB` below speech still slipped through at meaningful rates.
3. **Everyday room reverberation & harmonic motors:** Real-world reverberant rooms (`RT60 ≈ 0.8 s`) and harmonic 2-stroke engines (string trimmers, leaf blowers) still triggered elevated false alarms.
4. **Window-boundary transition chaining:** Unbounded `carry` rules in downstream pipelines collapsed bypass from `37.3%` down to `5.3%`.

### 5.1 Round 4 Dataset Expansion & Zero-Disk v2.0 Augmentations

We expanded the dataset with **18 brand-new unique YouTube channels (18 excerpts, 45 min)** — verified to have **zero overlap** with the 91-video external benchmark — bringing the full corpus to **88 unique channels / 130 clips (6.29 h)**:
- **Reverberant everyday speech & acoustics (6 channels, AR + EN):** empty studio apartment vlog, apartment office tour, church room-mic worship band (positive reverberant music), Cairo University accounting lecture hall, Iraqi university lecture hall, and Al-Aqsa Mosque Friday prayer (heavy architectural reverb + unaccompanied Quran recitation).
- **Short musical transitions & quiet beds (5 channels, AR + EN):** tech reviews and camera explainers with rapid multi-track cuts, static SFX gaps, pure instrumental interludes, and `-26 dB` dark synth beds.
- **Mechanical motors & appliances (7 channels, AR + EN):** 2-stroke string trimmer, backpack leaf blowers (`96 s` continuous screaming engine), generator decibel test with real `2.3–6.0 s` chapter cues, hair dryer & kitchen blender reviews, and Arabic vacuum motor repair.

To keep historical comparisons apples-to-apples, **`test_all` (16 videos / 26 clips / 413 windows) remained 100% frozen**; 12 Round 4 channels were added to `train` (54 videos), 3 to `val` (15 videos), and 3 brand-new hard channels (Cairo lecture hall, generator short-cue test, 2-stroke leaf blower) formed `test_r4_extra` (`test_v2_all = 19 videos / 29 clips / 457 windows`).

In `train.py`, we added four zero-disk in-memory augmentations drawing stems strictly from `train` spans (filtering `pure_music` spans via `pred.speech < 60/255 & pred.music > 190/255` so SNR is genuinely calibrated):
1. **Short-cue / chapter-riff injection (`--p-short-cue`):** Injects 1–2 short cues (`0.6–2.6 s`) into real speech/singing — 50% standalone chapter riffs (speech paused/ducked during the `0.6–2.2 s` stinger with crisp `10–40 ms` attacks) and 50% brief cues underneath continuous speech (`-22` to `+2 dB`), supervised with crisp `100 ms` frame-level audibility masks.
2. **Calibrated quiet-bed cross-mixing (`--p-quiet-bed`):** Mixes full-length pure music down to **`-30 dB`** under speech (with optional speech ducking), paired with quiet non-music hard negatives (colored noise and harmonic motor drones) so the gate does not equate arbitrary low-level energy with music.
3. **Dedicated synthetic RIR reverberant hard negatives (`--p-reverb-neg`):** Convolves `train` speech, singing, and speech+motor crops with vectorized multi-tap early reflections + HF-damped late tails (`RT60 = 0.28–1.50 s`), while also applying RIR (`--p-reverb`) to music crops so reverb never becomes a shortcut for `music=0`.
4. **Harmonic motor & broadband ambience negatives (`--p-noise`):** Extends colored noise negatives with drifting sawtooth-like motor/trimmer/appliance harmonics (`f0 = 55–260 Hz` + airflow noise).

### 5.2 Controlled v2.0 Ablations & Recall-First Model Soup

| Run | Recipe Highlights (Round 4 `split_r4`) | `test_all` (`0.50/250ms`) R / F1 / Miss / FA | `test_all` (`0.65/300ms`) Miss / FA / Pass% | `test_v2_all` (`0.50`) Miss / FA | Human Anchor R / F1 |
|---|---|---:|---:|---:|---:|
| `base` | Pretrained FireRedVAD AED | `0.631` / `0.5451` / `8` / `163` | `10` / `146` / `26.4%` | `9` / `175` | `0.816` / `0.8948` |
| `v1.0` | Round 3 50/50 Model Soup | `0.787` / **`0.7798`** / **`0`** / `101` | `1` / `78` / `40.7%` | **`0`** / `113` | `0.809` / `0.8801` |
| `v2-A` | R4 + RIR `0.30` + noise/motor `0.12`, `pw=1.0` | `0.813` / `0.7809` / **`0`** / `110` | **`0`** / `82` / `39.5%` | **`0`** / `121` | `0.839` / `0.8967` |
| `v2-D` | + standalone riffs `0.22`, quiet `-26 dB`, `reverb_neg 0.14`, `pw=1.0` | `0.772` / `0.7673` / **`0`** / **`93`** | `3` / **`60`** / **`45.5%`** | `1` / **`103`** | `0.819` / `0.8888` |
| `v2-F` | Recall-first: riffs `0.28`, quiet `-30 dB` (`0.22`), `pw=1.50`, `missed_then_f1` | `0.829` / `0.7393` / **`0`** / `145` | `1` / `97` / `36.1%` | **`0`** / `156` | `0.902` / `0.9301` |
| `v2-G` | Max-recall: riffs `0.30`, quiet `-30 dB` (`0.22`), `pw=1.80`, `missed_then_f1` | **`0.854`** / `0.7295` / **`0`** / `165` | **`0`** / `119` / `30.5%` | **`0`** / `178` | **`0.925` / `0.9367`** |
| **Music Gate v2.0** | **3-Way Model Soup (`0.15 v2-D + 0.45 v2-F + 0.40 v2-G`)** | **`0.832`** / `0.7418` / **`0`** / `149` | **`0`** / `97` / `35.8%` | **`0`** / `160` | **`0.900` / `0.9277`** |

### 5.3 Held-Out Stress Matrix & Unseen Real-World Regressions

We constructed a deterministic held-out stress suite (`v2_stress_bench.py`) exclusively from unseen `test_all` dry speech and pure-music spans (zero overlap with `train`/`val`), plus three unseen real-world edge-case snippets (two `1.10 s` brass transition riffs and one screaming 2-stroke gas string trimmer):

![Quiet-Bed and Short-Cue Stress Recall](charts/08_v2_stress_recall.png)

![Room Reverb Robustness and Real-World Regressions](charts/09_v2_reverb_and_regressions.png)

| Stress Condition (40 unseen clips each, `0.50 / 250 ms` \| `0.65 / 300 ms`) | Base FireRedVAD | Music Gate v1.0 | **Music Gate v2.0** | v2.0 vs. v1.0 |
|---|---:|---:|---:|---:|
| **Full Quiet Bed `-9 dB`** (misses) | `3 \| 3` | `2 \| 4` | **`2 \| 3`** | `-25%` at 0.65 |
| **Full Quiet Bed `-18 dB`** (misses) | `8 \| 9` | `5 \| 7` | **`4 \| 6`** | `-20%` / `-14%` |
| **Full Quiet Bed `-24 dB`** (misses) | `16 \| 20` | `12 \| 13` | **`6 \| 9`** | **`-50%` / `-31%`** |
| **Full Quiet Bed `-30 dB`** (misses) | `23 \| 25` | `16 \| 17` | **`9 \| 16`** | **`-44%`** at 0.50 |
| **2 s Short Cue `-9 dB`** (misses) | `11 \| 15` | `5 \| 11` | **`3 \| 6`** | **`-40%` / `-45%`** |
| **2 s Short Cue `-18 dB`** (misses) | `20 \| 23` | `20 \| 22` | **`9 \| 14`** | **`-55%` / `-36%`** |
| **2 s Short Cue `-24 dB`** (misses) | `28 \| 30` | `22 \| 24` | **`12 \| 20`** | **`-45%` / `-17%`** |
| **1 s Short Cue `-9 dB`** (misses) | `15 \| 19` | `15 \| 19` | **`9 \| 15`** | **`-40%` / `-21%`** |
| **1 s Short Cue `-18 dB`** (misses) | `24 \| 29` | `21 \| 26` | **`13 \| 20`** | **`-38%` / `-23%`** |
| **1 s Short Cue `-24 dB`** (misses) | `29 \| 32` | `26 \| 27` | **`15 \| 23`** | **`-42%` / `-15%`** |
| **Room Reverb `RT60 = 0.8 s`** (FA at `0.65 / 300 ms`) | `11 / 40` (`28%`) | `6 / 40` (`15%`) | **`7 / 40` (`18%`)** | Flat vs. dry (`6 → 7`) |
| **Room Reverb `RT60 = 1.2 s`** (FA at `0.65 / 300 ms`) | `19 / 40` (`48%`) | `6 / 40` (`15%`) | **`7 / 40` (`18%`)** | Flat vs. dry (`6 → 7`) |
| **Unseen `1.1 s` Brass Riff #1** (`250 ms` / `300 ms`) | `0.64` / `0.56` (miss 0.65) | `0.39` / `0.31` (miss both) | **`0.80` / `0.78` (catch both)** | **`+0.47`** sustained |
| **Unseen `1.1 s` Brass Riff #2** (`250 ms` / `300 ms`) | `0.68` / `0.61` (miss 0.65) | `0.52` / `0.42` (miss 0.65) | **`0.80` / `0.70` (catch both)** | **`+0.28`** sustained |
| **Unseen 2-Stroke String Trimmer** (`250 ms` / `300 ms`) | `0.81` / `0.79` (FA both) | `0.65` / `0.61` (FA 0.50) | **`0.38` / `0.38` (bypass both)** | **`-0.27`** FA suppressed |

### 5.4 Music Gate v3.0: Sustained-Peak Loss (`L_peak`), Focal Loss & Full Backbone Specialization (`distill = 0.0`)

Error analysis on `v2.0` revealed why frame-level BCE with `distill = 0.15` still hit a ceiling on ultra-short (`1 s`) cues and `-24/-30 dB` beds: **(1)** standard frame-level BCE dilutes a `1 s` cue to `12.5%` of an `8 s` crop and a `250 ms` false-alarm spike to `3.7%`, whereas inference triggers on the **250 ms sustained peak**, and **(2)** preserving unused speech/singing teacher logits consumed shared capacity inside the 8-layer 588K DFSMN backbone.

**Music Gate v3.0** (`0.65 v3-B + 0.35 v3-C` Model Soup, both trained with `distill = 0.0`, `EMA = 0.992`, `SpecAugment`, waveform pitch/tempo perturbation `0.88×–1.14×`, `focal_gamma = 1.5–2.0`, and differentiable 250 ms sustained-peak window loss `L_peak = 0.60–0.70`) breaks that tradeoff on both recall *and* real-world bypass:

| Stress / Real-World Metric (`0.50 / 250 ms` \| `0.65 / 300 ms`) | Base | v1.0 | v2.0 | **Music Gate v3.0** |
|---|---:|---:|---:|---:|
| **400-Clip Stress Recall** (overall) | `55.8% \| 48.8%` | `64.0% \| 57.5%` | `79.5% \| 67.0%` | **`86.0% \| 71.0%`** |
| **Full Quiet Beds (`-9..-30 dB`, of 160)** | `68.8% \| 64.4%` | `78.1% \| 74.4%` | `86.9% \| 78.8%` | **`90.0% \| 79.4%`** |
| **2 s Short Cues (`-9..-24 dB`, of 120)** | `50.8% \| 43.3%` | `60.8% \| 52.5%` | `80.0% \| 66.7%` | **`87.5% \| 64.2%`** |
| **1 s Short Cues (`-9..-24 dB`, of 120)** | `43.3% \| 33.3%` | `48.3% \| 40.0%` | `69.2% \| 51.7%` | **`79.2% \| 57.5%`** |
| **Room Reverb `RT60 = 0.8 s / 1.2 s` FA (`0.65`)** | `28% / 48%` | `15% / 15%` | `18% / 18%` | **`15% / 18%`** |
| **Unseen `1.1 s` Brass Riff #1 / #2 (`300 ms`)** | `0.56 / 0.61` | `0.31 / 0.42` | `0.78 / 0.70` | **`0.88 / 0.68`** (`0.89 / 0.81` at 250 ms) |
| **Unseen 2-Stroke String Trimmer (`300 ms`)** | `0.79` (FA) | `0.61` (FA@0.5) | `0.38` (bypass) | **`0.45` (bypass both)** |

### 5.5 Independent 91-Video / 5,908-Window Musicless Benchmark (Zero Training Overlap)

Evaluating all models apples-to-apples across the 91 public YouTube videos (19 h 17 m, 5,908 exact `11.84 s` windows: 31 reviews, 31 vlogs, 29 tutorials) from Musicless's independent benchmark confirms that **v3.0 improves both recall and real-world bypass simultaneously**:

![Independent 91-Video Musicless Benchmark](charts/11_ibrahim_91vid_benchmark.png)

| Model & Operating Point (91 Videos / 5,908 Windows) | Total Bypass | + `1.5 s` Edge Guard | `both_low` Speech Bypass (of 2,689) | `both_high` Recall (of 2,181) | Music Captions (of 844) | Gerald Riffs (of 2) | Mike O'Brien Skips (of 85) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base (`0.65 / 300 ms`)** | `49.85%` | `47.48%` | `95.6%` | `99.68%` | `97.75%` | `0 / 2` | — |
| **v1.0 (`0.65 / 300 ms`)** | `39.23%` | `36.19%` | `78.8%` | `99.86%` | `98.34%` | `0 / 2` | `47 / 85` (`55.3%`) |
| **v2.0 (`0.65 / 300 ms`)** | `40.35%` | `37.73%` | `82.4%` | `99.86%` | `98.34%` | `1 / 2` | `75 / 85` (`88.2%`) |
| **v3.0 (`0.65 / 300 ms` — Balanced)** | **`41.57%`** | **`38.57%`** | **`83.7%`** | `99.82%` | `97.87%` | **`1 / 2`** | **`81 / 85` (`95.3%`)** |
| **v1.0 (`0.50 / 250 ms`)** | `34.60%` | `31.50%` | `70.6%` | `99.91%` | `98.70%` | `1 / 2` | — |
| **v2.0 (`0.50 / 250 ms`)** | `34.21%` | `31.47%` | `71.1%` | **`100.00%`** | `98.70%` | **`2 / 2`** | `63 / 85` (`74.1%`) |
| **v3.0 (`0.50 / 250 ms` — Recall-First)** | `29.13%` | `25.98%` | `60.9%` | **`100.00%`** | **`99.05%`** | **`2 / 2`** | `68 / 85` (`80.0%`) |

---

## 6. Operating-Point Sweep, Transition Guards & Deployment Guidance

![Operating-Point Sweep and Bounded Edge Guard](charts/10_v2_operating_curve_and_guards.png)

| Setting (`test_all`, 413 canonical 11.89 s windows) | Missed (s/h) | False Alarms (of 413) | Pass Share |
|---|---:|---:|---:|
| Base FireRedVAD (`0.50`, `250 ms`) | `8` (`172.16 s/h`) | `163` | `21.8%` |
| Music Gate v1.0 (`0.50`, `250 ms`) | `0` (`0.00 s/h`) | `101` | `34.9%` |
| Music Gate v1.0 (`0.65`, `300 ms`) | `1` (`24.10 s/h`) | `78` | `40.7%` |
| **Music Gate v2.0 (`0.50`, `250 ms` — Recall-First)** | **`0` (`0.00 s/h`)** | `149` | `23.2%` |
| **Music Gate v2.0 (`0.65`, `300 ms` — Balanced)** | **`0` (`0.00 s/h`)** | **`97`** | **`35.8%`** |

- **Recommended Recall-First operating point (`v2.0`):** `threshold = 0.50`, `min_run = 25` frames (`250 ms`), `2 s` context padding — achieves **`0 / 457` misses (`0.00 s/h`)** across `test_v2_all`, **`0.900` recall** on human-verified clips, and cuts short-cue and quiet-bed misses by 40%–55% over v1.0.
- **Recommended Balanced operating point (`v2.0`):** `threshold = 0.65`, `min_run = 30` frames (`300 ms`) — achieves **`0 / 413` misses** on `test_all` (`35.8%` bypass, fewer FA than v1.0 at `0.50`), catches both unseen `1.1 s` brass riffs (`0.78 / 0.70`), bypasses the 2-stroke trimmer (`0.38`), and holds room-reverb FA flat (`15% → 18%` across `RT60 = 0.4–1.2 s`).
- **Bounded `1.5 s` edge-guard recommendation (replaces unbounded `carry`):** Rather than unconditionally carrying separation into subsequent windows (which chains across long speech segments), downstream apps should extend processing to an adjacent window *only* when sustained music probability exceeds threshold within the first or last `1.5 s` of a triggered window — never chaining beyond one neighbor. On `test_v2_all`, this bounded edge guard eliminates boundary misses at a total bypass cost of only **`2.6–3.2` percentage points** (`41.3% → 38.8%` at `0.65 / 300 ms`; `30.6% → 27.4%` at `0.50 / 250 ms`).
- **Interface:** Input `feat` `float32 [batch, time, 80]` (int16-scaled Kaldi 80-band fbank normalized by `cmvn.ark`); Output `probs` `float32 [batch, time, 3]` (`[speech, singing, music]`, sigmoid probabilities every 10 ms).

---

## 7. Limitations & Future Work

1. **AI-assisted label provenance:** 127 of 130 excerpts were annotated with a multi-signal AI-assisted pipeline rather than independent human panels. Expanding the human-verified test set across reverberant recitation, a cappella nasheed, vocal beatbox, children's choirs, short transition cues, and quiet background beds would tighten confidence bounds further.
2. **Recall-vs.-precision tradeoff on rhythmic vocals:** Because v2.0 explicitly prioritizes recall over precision, rhythmic vocal beatbox (`dwxiiQB0hZ4`) and bright children's choirs (`6HSVJ6FOveI`) still emit brief spikes at `t = 0.50`; using `0.65 / 300 ms` (or v1.0 when maximum bypass on long-form speech is preferred) recovers most of that margin.
3. **Language coverage:** Evaluated strictly on Arabic and English audio; generalization to other languages and vocal traditions remains to be measured.
4. **Release attribution:** Licensed under **Apache-2.0**, matching `FireRedTeam/FireRedVAD` (copyright 2026 Xiaohongshu). Weights and model card are published at [OmarAlsaabi/music-gate](https://huggingface.co/OmarAlsaabi/music-gate).

---

*Artifacts:* Model card & weights ([OmarAlsaabi/music-gate](https://huggingface.co/OmarAlsaabi/music-gate)) · Evaluation metrics ([eval_suite_v3.json](results/eval_suite_v3.json), [v3_stress_final.json](results/v3_stress_final.json)) · Figures ([charts/](charts/))
