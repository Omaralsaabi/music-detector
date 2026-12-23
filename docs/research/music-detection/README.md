# Music detection before separation: research and plan

December 2026. Goal: find where a soundtrack has music, so the Separator runs only there. That saves
compute and keeps music-free audio untouched. The detector must run on the device and cost little next
to separation. **It will also be used by the Android app and the web extensions,** so it has to be one
portable model, not a platform API.

**Status, 2026-12-10:** the untouched FireRedVAD AED runs in the iOS app behind `--music-check`
(`MusicDetector.swift`, `KaldiFbank.swift`, golden fixtures in `Fixtures/music`). Labelling, fine-tuning,
evaluation and Hugging Face publishing are in [`ml/`](../../../ml/README.md).

## Summary

1. **FireRedVAD AED is the base to build on.** It came out in March 2026 and outputs speech, singing and
   music probabilities every 10 ms. The ONNX file is 2.4 MB with 589k parameters, and code and weights
   are Apache-2.0. ONNX runs on iOS (we already ship ONNX Runtime), on Android, and on the web.
   - Speed: 1,200–1,400× real time on one Mac CPU thread, about 6–7% of the separation models' time.
   - Accuracy: it flagged no speech-only window. Only 1–2% of speech-only frames crossed 0.5, and never
     for 0.3 s in a row. It caught every separator-sized window of steady background music down to −30 dB
     under speech.
2. **It isn't safe to ship as-is.** With speech on top, it missed the loudest, densest passage of our test song,
   even at about −7 dB relative to the speech, where the separator clearly removes music. It caught that
   passage when it played on its own. Our only music sample is one 30 s song, so we don't yet know how
   often this happens.
3. **The plan: fine-tune FireRedVAD AED rather than train from scratch.** Keep its architecture and
   export, and fine-tune it on speech mixed over many kinds of music at every level. Labels follow what our separator actually
   removes. First, build a human-labelled Arabic and English test set to measure progress.
4. **Apple's built-in classifier is dropped,** because Android and the web can't use it. It was measured below as a
   reference point.

Licensing: Musicless is MIT and non-commercial, so MIT, Apache-2.0 and CC BY-NC models and data are all
usable. "Research-only" licences are not usable, because shipping in a free app is still not research.
GPL code doesn't mix well with App Store distribution, so keep it out.

## What the detector has to do

- **Errors are not symmetric.** Missed music means music plays to a user who asked for none: the worst
  failure for this app. A false alarm only costs the saving on that window. So tune for recall, and pad
  every detection.
- **Detect what the separator would remove, not "music" in general.** Spleeter 2-stem keeps vocals and
  removes everything else. So:
  - a cappella singing, recitation and the adhan are kept anyway, so we don't need to separate them;
  - instruments, beats, synths, duff and other percussion are removed, so they count as music;
  - room tone, ambience, laughter, applause and sound effects are *not* music. Spleeter would wrongly
    remove them, so passing them through is the quality win. A "speech vs non-speech" detector would
    throw that win away.
- **Timescale.** The Separator works on 512-frame windows (11.9 s at 44.1 kHz), and each `Job` already
  carries a `passThrough` flag that `ModelRuntime.separate` short-circuits on. Deciding once per window
  is cheap to wire in. A resolution of about 1 s is enough; anything finer only helps if we split windows.
- **Budget.** Both Spleeter models together run at 86× real time on one Mac CPU thread. The detector
  should cost a few percent of that, at most.
- **Portable.** It has to be one ONNX model with a fully specified front-end and golden test vectors,
  so that iOS, Android and the web get the same answers. It must run on the CPU, so it keeps working in
  the background on iOS.

## Measurements

These were run on the Mac, so the iPhone numbers still need measuring. The scripts are in this folder. Speech is macOS
TTS (Samantha in English, Majed in Arabic). Music is `.fixtures/separation/clip.wav`, our only music sample, so
every music result below is about one song.

### Level sweep

Source: `build_levels.py` and `levels_report.py`. Each 30 s segment is the same speech, with the song
underneath at a fixed level relative to the speech. The numbers are taken from 5 s to 30 s of each
segment, after the music has come in.

| Segment | Separator removed, relative to input | AED: frames with music ≥ 0.5 | AED: two 11.9 s windows, any 0.3 s run ≥ 0.5 | Apple, 3 s windows: min / mean |
|---|---|---|---|---|
| English speech only | −27.8 dB | 2% | no, no | 0.04 / 0.08 |
| English, music −6 dB | −7.5 dB | 78% | yes, yes | 0.28 / 0.48 |
| English, music −12 dB | −13.0 dB | 64% | yes, yes | 0.20 / 0.39 |
| English, music −18 dB | −18.8 dB | 59% | yes, yes | 0.17 / 0.30 |
| English, music −24 dB | −23.5 dB | 45% | yes, yes | 0.12 / 0.20 |
| English, music −30 dB | −25.8 dB | 19% | yes, yes | 0.08 / 0.16 |
| English, music −36 dB | −26.4 dB | 11% | yes, no | 0.06 / 0.13 |
| Arabic speech only | −41.8 dB | 1% | no, no | 0.07 / 0.13 |
| Arabic, music −6 dB | −7.9 dB | 93% | yes, yes | 0.22 / 0.49 |
| Arabic, music −12 dB | −14.1 dB | 75% | yes, yes | 0.13 / 0.40 |
| Arabic, music −18 dB | −21.2 dB | 64% | yes, yes | 0.10 / 0.30 |
| Arabic, music −24 dB | −29.4 dB | 41% | yes, yes | 0.08 / 0.22 |
| Arabic, music −30 dB | −37.8 dB | 23% | yes, yes | 0.06 / 0.17 |
| Arabic, music −36 dB | −44.3 dB | 10% | yes, yes | 0.06 / 0.15 |

### AED's blind spot

The frames AED misses are not spread at random; they cluster in the song. Below, 1.0 means every frame in that
second scored music ≥ 0.5. Seconds 12–19 of the song are missed even at −12 dB:

```
song second   0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17  18  19  20  21  22  23  24  25  26  27  28  29
en −12 dB   1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 0.5 0.0 0.0 0.0 0.2 0.0 0.0 0.0 0.8 1.0 1.0 1.0 1.0 1.0 1.0 0.3 0.3 1.0 1.0
en −24 dB   1.0 0.8 0.9 1.0 1.0 1.0 1.0 1.0 1.0 0.9 1.0 0.4 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0 1.0 1.0 0.5 0.8 0.1 0.0 0.0 0.0 0.6
```

- Seconds 12–17 are the song's loudest passage: about −9 to −11 dBFS, almost all accompaniment, about
  5 dB above the song's average.
- On its own, without speech, AED scores that passage at 0.98–1.00 music.
- So under "speech at −12 dB" it is really music at about −7 dB relative to the speech, and AED still calls it
  speech. The likely cause: it treats speech over dense music as speech in noise. Fine-tuning is meant to fix exactly this.

### First test track

Source: `build_track.py`. It has 10 s segments: speech, speech plus music at −12, −24 or −30 dB, music
alone, near-silence, and quiet music alone.

- **AED** flagged no speech-only or silent frames: mean music score 0.00–0.02.
- **Music** at −12 dB under speech, music alone, and quiet music alone (−36 dBFS) were caught in 98–100% of frames.
- **At −24 and −30 dB,** AED fired only for 1–2 s where the music came in. In those 10 s segments
  that was the song's 10–20 s and 20–30 s, which include the passage it misses.
- **Apple's classifier** needed 3 s windows. With 1 s windows, speech-only seconds scored up to 0.30 and
  background music couldn't be told apart. It also scored near-silence 0.17–0.40 "music".

### Cost

Mac, one CPU thread:

| What | Speed | Relative to separation |
|---|---|---|
| Spleeter, both models, one 512-frame window (`time_spleeter.py`) | 138 ms per 11.9 s, 86× real time | 100% |
| FireRedVAD AED model (`firered_aed.py`) | 58 ms per 80 s, 1,200–1,400× real time | about 6–7% |
| Apple classifier, 3 s windows | 1.39 s of CPU per 640 s, about 460× real time | about 19% |

The Kaldi filterbank in AED's front-end ran at 56 ms per 80 s through a slow Python wrapper. A native one
should take a few milliseconds.

### On the iPhone

iPhone 13 mini, Release build, ONNX Runtime CPU. `--music-check --music-seconds 240 --music-teacher` on
the four presets: 15.3 min of audio, 73 full windows.

| What | Per 11.9 s window | Speed | Relative to separation |
|---|---|---|---|
| Separation, both voice models and DSP (median) | 366 ms (337–649) | 32× real time | 100% |
| Music detector: Swift fbank, CMVN and AED | 28 ms | 390–450× real time | about 7.7% |

**Decisions on the presets:**
- Big Buck Bunny (orchestral score), The Egg (narration over music) and the Rick Astley song: every
  window separated.
- Sintel: 4 of 21 windows passed, at 1:47–2:35.

**The Sintel windows.** The separator removes −4 to −10 dB of those windows, so the teacher flagged them
as possible misses. Apple's classifier, as a second opinion, hears no music there. It scores music at
0.03–0.25, and its top labels are whispering, wind, fire crackle, rain, crow caws and doors. It does
score the score that ends just before (1:35–1:44) at 0.70–0.81 music, and the detector separated that
window. So these four are almost certainly ambience the separator would have stripped: the quality case
for passing audio through. A listen during labelling will confirm it.

### The separator itself

- On TTS speech it changed only −28 to −31 dB (English) and −42 to −51 dB (Arabic) of the signal,
  so it is gentle on clean speech.
- It removed a near-silent noise floor completely. On real recordings it will also remove room tone,
  ambience and effects; that is where skipping pays off in quality. This part is reasoning, not yet measured.
- Very quiet music sinks below the separator's own artifacts. In English, removal levels off at about −26 dB once
  the music drops below −24 dB. So a detector doesn't need to be more sensitive than about −30 dB under
  speech.

## Existing models

| Model | Output | Size | Licence | Evidence | Fit |
|---|---|---|---|---|---|
| [FireRedVAD AED](https://github.com/FireRedTeam/FireRedVAD) (Mar 2026) | speech / singing / music every 10 ms | DFSMN, 589k params, 2.4 MB ONNX, 16 kHz | Apache-2.0 (code and weights) | measured above: strong, with a blind spot under speech | **Base to fine-tune** |
| [PretrainedSED](https://github.com/fschmid56/PretrainedSED) `frame_mn06` / `frame_mn10` | frame-level AudioSet-Strong, 447 classes | 1.62M / 3.83M params | MIT | none published; "Music" class not confirmed | alternative base |
| [EfficientAT](https://github.com/fschmid56/EfficientAT) mn04 / mn05 / mn10 | clip-level AudioSet, 527 classes | 0.98M / 1.43M / 4.88M params; 0.11 / 0.16 / 0.54 GMACs per 10 s | MIT | AudioSet mAP 43.2 / 44.3 / 47.1 | alternative base |
| YAMNet | 521 classes per 0.96 s patch | 3.7M params, about 4 MB (1 MB int8) | Apache-2.0 | music F1 90.3 overall, 83.8 on OpenBMAT* | fallback |
| PANNs CNN14 | 527 classes | about 80M params | MIT | music F1 91.3, OpenBMAT 85.6* | offline teacher only |
| CED-tiny | 527 classes, 16 kHz | 5.5M params | GPL-3.0 code | AudioSet mAP 48.1 | GPL: keep out |
| [inaVAMOS](https://github.com/ina-foss/inaVAMOS) (2026) | speech / music / speech+music every 20 ms | about 80 MB, music2vec SSL | **Research-only** | best published: F1 92.9, OpenBMAT 89.9* | can't ship |
| inaSpeechSegmenter | speech / music / noise | small CNN | MIT | labels speech over music as speech: OpenBMAT F1 45.4* | unsuitable |
| Essentia voice/instrumental | clip-level | MusiCNN | CC BY-NC-SA 4.0 | none | weak fit |
| Apple SoundAnalysis `version1` | 303 labels per window | built into iOS | system | measured above | iOS only: dropped |

\* Music F1 per frame, no collar, from the inaVAMOS README. inaVAMOS trained on these datasets'
training splits, so its own numbers are in-domain.

### FireRedVAD AED, as tested

- **Source:** `pretrained_models/onnx_models/fireredvad_aed.onnx` and `cmvn.ark`, from
  github.com/FireRedTeam/FireRedVAD at commit `c30ec49e` (2026-05-06).
  - ONNX SHA-256: `4ec27ccd86b16c38aec043215d5d2e528c07eb3b7bad8f14d636633166cff137`, 2,390,544 bytes.
  - cmvn.ark SHA-256: `c87f6f13edf0f0ec7535ddfc9cc3387d9268cb234b70182d566c5e2edf3ca473`.
- **Input:** `feat` `[batch, time, 80]`. **Output:** `probs` `[batch, time, 3]`, already passed through a sigmoid. The three
  columns are speech, singing, music, at 100 frames per second.
- **Front-end** (`fireredvad/core/audio_feat.py`):
  - 16 kHz mono samples at int16 scale, not ±1;
  - Kaldi fbank defaults (kaldi-native-fbank): 80 mel bins, 25 ms frames with a 10 ms hop, dither 0, `snip_edges`;
  - then global CMVN from `cmvn.ark`, a Kaldi binary double matrix of 2×81 accumulated stats.
- **Upstream post-processing defaults:** music threshold 0.5, a 5-frame smoothing window, events of at least 20 frames.
- **Streaming:** the AED is non-streaming (DFSMN with look-ahead). Run it on chunks with context: in the app, each
  separator window plus a second or two on each side.

## Cross-platform design

- **One model file and one spec,** shared by all three apps. The spec covers the model, front-end,
  thresholds, smoothing and padding rules, plus golden vectors: a few WAV files with their expected
  frame probabilities and decisions. Each platform's test suite checks against them, the same way
  `Dsp` is checked against frozen fixtures here.
- **Put the front-end inside the model** when we re-export after fine-tuning: raw 16 kHz PCM in,
  probabilities out. Then the only per-platform code is decoding and resampling to 16 kHz mono. If
  ONNX Runtime Web or Mobile lacks an op we need (STFT/DFT), ship the front-end as a small reference
  implementation per platform instead, with golden fixtures.
- **Runtimes:** ONNX Runtime on iOS (already in the app) and Android, and ONNX Runtime Web (WASM) in
  the extensions. At 2.4 MB, the model is small enough to ship inside each app instead of
  downloading it.

## How a detector fits into this app

1. Run the detector on decoded PCM as it reaches `Separator.enqueue`: downmix, resample to 16 kHz,
   score. Decoding already runs up to 2 windows ahead, so the detector can look ahead for free.
2. At `submit`, set the job's `passThrough` to true only when the window, padded 2–3 s on each side,
   has no music and isn't merely quiet. Otherwise separate. The existing 2048-sample crossfade joins
   separated and passed-through windows. Spleeter's output is close to its input where there's no
   music, so the joins should be inaudible.
3. Stay safe: if the detector hasn't covered a window yet (right after a seek), or it fails, separate.
   Keep a setting for "always remove" next to the smart mode.
4. Savings only come from windows that are music-free from end to end. A later step could split windows at music
   edges, using the ramp sizes 64, 128 and 256 frames.
5. **Option that needs no training:** run the accompaniment model first. If its estimate is negligible,
   the mask is about 1 anyway, so pass the window through and skip the vocals model. This saves about 50% on
   music-free windows, and it matches what the separator would do exactly. It's a good baseline, and it is also the
   teacher for the labels below.

## Fine-tuning plan

**Target.** FireRedVAD AED's architecture: 589k parameters, 80-band fbank, 100 frames per second. Keep the
three outputs, so it stays a drop-in. The music output is retrained to mean "music the separator would
remove". Front-end inside the ONNX graph if the runtimes allow it. Cost stays at about 6–7% of separation
or less. If needed, try a 20 ms hop or a smaller hidden size.

**Labels.** Positive: instruments, beats, synths, percussion (duff included), accompaniment at any
level the separator removes. Negative: speech, a cappella singing, recitation, the adhan, humming,
ambience, noise, laughter, applause, effects, silence.

**Data.**

1. **Synthetic mixtures with exact labels**, for most of the training. Mix them on the fly:
   - speech: Common Voice (CC0, Arabic and English), MASC (Arabic from YouTube, CC BY 4.0), LibriTTS (CC BY 4.0);
   - music: FMA (CC licences), MTG-Jamendo, MUSAN music. Many genres, and dense, loud,
     compressed music in particular, which is the blind spot;
   - non-music sounds: FSD50K (CC), MUSAN noise, DEMAND;
   - a cappella negatives: vocal stems from MUSDB18 or MoisesDB (non-commercial).

   Vary the music level from −40 to +10 dB relative to speech. Add ducking curves and fades, and let
   music start and stop mid-clip. Add room impulse responses. Re-encode to AAC/Opus at YouTube
   bitrates, and randomize loudness and EQ.
2. **Real YouTube audio with teacher labels.** Record it with the app (`--record-media`) and keep it
   private. Take two teachers: Spleeter's removed energy per frame, and a large frame-level tagger such as PANNs or
   PretrainedSED BEATs, offline. Label a frame where they agree, and skip or review it where they don't.
   Spleeter alone would also flag ambience, so it can't be the only teacher.
3. **A human-labelled test set**, the first deliverable, needed whichever model we pick. 5–10 h of real videos,
   half Arabic, across genres: lessons and lectures, podcasts, news, vlogs, cooking, kids, gaming, documentaries,
   nasheeds with and without duff, recitation, sport. Two annotators mark "music audible" at 0.5 s
   resolution in Audacity. External checks: AVASpeech-SMAD, and OpenBMAT (access on request,
   non-profit only).

**Training.**
- Start from the released AED weights, and keep a slice of speech-only and singing data so the other two
  outputs don't drift.
- Use a frame-weighted BCE that weights music positives up.
- Post-process with hysteresis thresholds, smoothing and padding.
- The model is tiny, so a run takes hours on Apple Silicon (MPS) or one GPU.
- Compare against the untouched AED and against the accompaniment-first baseline.

**Ship criteria.**

- On the test set, at most 1 s of missed music per hour of audible music, after padding.
- The output's residual music matches always-separate: compare the accompaniment energy of both outputs
  over the test set.
- English and Arabic perform the same.
- iOS, Android and the web give the same decisions on the golden vectors.
- On the iPhone, the detector costs ≤ 7% of separation time, in a Release build.
- Report the share of windows skipped on a realistic mix of videos. That share is the saving.

**Order of work.**

1. Test set and evaluation harness.
2. The untouched AED in the iOS app behind a debug flag, to measure savings and cost on the iPhone and
   get a baseline on the test set.
3. Synthetic mixer.
4. Teacher labelling.
5. Fine-tuning.
6. ONNX export with the front-end inside, golden vectors, the spec.
7. Integration and device benchmark. The Android and web teams use the same model file and spec.

## Reproducing the measurements

```sh
# from this folder; needs uv, and the models in .models and the clip in .fixtures
say -v Samantha -o en.aiff "<about 45 s of English text>"; afconvert -f WAVE -d LEI16@44100 -c 2 en.aiff en.wav
say -v Majed -o ar.aiff "<about 40 s of Arabic text>";     afconvert -f WAVE -d LEI16@44100 -c 2 ar.aiff ar.wav
uv run --no-project --with numpy python -I build_levels.py en.wav ar.wav ../../../.fixtures/separation/clip.wav levels.wav
afconvert -f WAVE -d LEI16@16000 -c 1 levels.wav levels16k.wav

# FireRedVAD AED (fireredvad_aed.onnx and cmvn.ark from the commit above, in their own folder)
uv run --no-project --with numpy --with onnxruntime --with kaldi-native-fbank python -I firered_aed.py <dir>/fireredvad_aed.onnx <dir>/cmvn.ark levels16k.wav
# Separator and Apple's classifier, then the table
uv run --no-project --with numpy --with onnxruntime python -I ../../../tools/reference_two_models.py ../../../.models levels.wav levels_voices.f32
swiftc -O -o apple_classify apple_classify.swift && ./apple_classify levels.wav 3 0.5 > levels_apple.txt
uv run --no-project --with numpy python -I levels_report.py levels.wav levels_voices.f32 levels16k_aed_probs.npy levels_apple.txt

uv run --no-project --with numpy --with onnxruntime python -I time_spleeter.py ../../../.models
# The first track: build_track.py, then firered_aed.py, apple_classify and oracle.py on it
```

## Sources

- [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD), [model card](https://huggingface.co/FireRedTeam/FireRedVAD), [tech report](https://arxiv.org/pdf/2603.10420)
- [inaVAMOS](https://github.com/ina-foss/inaVAMOS) (licence and benchmark table), [inaSpeechSegmenter](https://github.com/ina-foss/inaSpeechSegmenter)
- [EfficientAT](https://github.com/fschmid56/EfficientAT) and [paper](https://arxiv.org/abs/2211.04772), [PretrainedSED](https://github.com/fschmid56/PretrainedSED)
- [CED](https://github.com/RicherMans/CED), [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet), [Essentia models](https://essentia.upf.edu/models.html)
- Apple: [SNClassifierIdentifier](https://developer.apple.com/documentation/soundanalysis/snclassifieridentifier),
  [SNClassifySoundRequest](https://developer.apple.com/documentation/soundanalysis/snclassifysoundrequest)
- Datasets: [AVASpeech-SMAD](https://arxiv.org/abs/2111.01320), [TVSM](https://zenodo.org/record/7025971),
  [OpenBMAT](https://www.upf.edu/web/mtg/openbmat), [MUSAN](https://arxiv.org/pdf/1510.08484)
