# Music detector: labelling, fine-tuning, publishing

The music detector tells Musicless where music is, every 10 ms, so music removal runs only there. It is
FireRedVAD's audio event detector (AED, Apache-2.0, 589k parameters, 2.4 MB ONNX), fine-tuned here. The iOS
app, the Android app and the web extensions all use the same model file and the same front-end spec.

Background and measurements: [docs/research/music-detection](../docs/research/music-detection/README.md).

```
ml/
  musicdet/   front-end, inference, mixer, training, evaluation, export, Hugging Face publishing
  labeler/    the labelling web app
  data/       labelling clips, audio banks (gitignored)
  runs/       training runs (gitignored)
```

Everything runs with [uv](https://docs.astral.sh/uv/) from this folder. The base model comes from
`../tools/fetch_music_detector.sh`, which `../bootstrap.sh` runs. ffmpeg and yt-dlp must be on the
PATH (`brew install ffmpeg yt-dlp`).

## 1. Label

```sh
cd ml
uv run python -m labeler.server        # open http://localhost:8765
```

1. **Add videos.** Paste YouTube links. Each video is downloaded once and cut into excerpts (5 min by
   default, two per video) spread from its start to its end, so intros and outros are included. The
   current model's guesses are computed for every excerpt.
2. **Mark music.** Listen, and press **M** when music starts and **M** again when it stops. You can also
   drag on the marks lane. **N** marks a nasheed, recitation or song with no instruments, **U** marks
   unsure. Talking (lessons, podcasts, news) is never marked: a clip that is all talking is done with no
   marks. The **boost** buttons make quiet background music audible. **Use model's guesses** pre-fills
   marks for you to correct.
3. **Done · next clip** (Enter). Clips with no music at all are just as valuable: mark them done with no
   marks.

The Guide button explains what counts as music. Labels save on every change to
`data/labeling/clips/<clip>/labels.json`. The page also records which seconds you actually heard, and
training ignores the rest.

**First round: 24 videos × 2 excerpts (about 4 h of audio)**, half Arabic, one video per channel:

| Videos | Kind | Why |
|---|---|---|
| 8 | speech with no music: lessons, podcasts, news, Q&A | where the savings are, and where false alarms show |
| 8 | speech over background music: vlogs, documentaries, cooking, travel, kids, gaming | the base model's blind spot |
| 4 | voices only: a cappella nasheed, recitation, adhan | singing without instruments must not count as music |
| 4 | music-heavy or mixed: nasheed with duff or instruments, ads, sport, film | loud music, abrupt starts and stops |

After that round the base model gets scored on it, and a second round brings the total to about 40–50
videos (8 h) if needed. Spread beats length: more videos with fewer minutes each teach more. Include plenty of speech **without** music
(lessons, podcasts, news) and speech **over quiet** music (vlogs, documentaries, intros). Those are
where the base model fails and where the savings are.

## 2. Build audio banks for synthetic mixing

Most training examples are synthetic: speech, music, noise and a cappella singing mixed at random
levels, so the labels are exact. A bank is a folder of audio decoded once:

```sh
uv run python -m musicdet.bank /path/to/speech-files    data/banks/speech
uv run python -m musicdet.bank /path/to/music-files     data/banks/music
uv run python -m musicdet.bank /path/to/noise-files     data/banks/noise       # optional
uv run python -m musicdet.bank /path/to/acappella-files data/banks/acappella   # optional
```

Candidate sources. Check each licence page before downloading; sizes are approximate.

| Bank | Source | Licence | Why |
|---|---|---|---|
| speech | Common Voice, Arabic and English (Mozilla) | CC0 | many speakers, both languages |
| speech | MASC, Massive Arabic Speech Corpus (about 1,000 h from YouTube) | CC BY 4.0 | Arabic in YouTube conditions |
| speech | LibriSpeech train-clean-100 (about 6 GB) | CC BY 4.0 | clean English |
| music | FMA small (8,000 × 30 s, about 7 GB) | CC (per track) | many genres |
| music | MUSAN music (MUSAN is about 11 GB in all) | CC (per file) | also brings speech and noise |
| music | MTG-Jamendo | CC (per track) | more genres, loud, dense mixes |
| noise | MUSAN noise, FSD50K without its music classes, DEMAND | CC BY / CC BY-SA | non-music sounds must stay negative |
| a cappella | vocal stems of MUSDB18 or MoisesDB; a cappella nasheed and recitation you collect | non-commercial / check | singing alone is not music for the separator |

Dense, loud, compressed music under speech is the base model's blind spot, so make sure the music bank
has plenty of it (pop, rock, electronic, film scores), not only soft acoustic tracks.

## 3. Train

```sh
uv run --extra train python -m musicdet.train \
  --speech data/banks/speech --music data/banks/music --noise data/banks/noise --acappella data/banks/acappella \
  --labels data/labeling --out runs/first --steps 20000
```

- It starts from the released weights, read from the ONNX file.
- It trains on the Apple GPU (MPS) or CUDA when available. A 100-step smoke run took about 17 s on a Mac.
- With `--labels`, a quarter of the labelled videos (by video, never by excerpt) are held out for
  validation and the rest are mixed into training (`--p-real 0.3`).
- The best checkpoint has the fewest missed validation windows, then the highest recall.
- Output: `runs/first/fireredvad_aed.onnx` and `cmvn.ark` (a drop-in for `.models/music-detector`),
  `log.jsonl`, `summary.json`, `best.pt`.

## 4. Evaluate

```sh
uv run python -m musicdet.evaluate --model ../.models/music-detector --labels data/labeling   # the base model
uv run python -m musicdet.evaluate --model runs/first                --labels data/labeling   # yours
```

- **Frame level:** music precision, recall and F1.
- **Window level:** the app's 11.9 s windows with its padding rule. *missed* windows let music through;
  *passShare* is the share of windows that skip separation, which is the saving.
- **missedMusicSecondsPerHourOfMusic:** the leak, in seconds per hour of music. The target is under 1.
- Results are also broken down by language.

On the iPhone, `--music-check <id> [--music-teacher]` runs a model inside the app; see the main
CLAUDE.md.

## 5. Publish to Hugging Face

```sh
hf auth login                                   # once, in your own terminal
uv run --extra hub python -m musicdet.hub model  --run runs/first --repo OmarAlsaabi/musicless-music-detector
uv run --extra hub python -m musicdet.hub labels --data data/labeling --repo OmarAlsaabi/musicless-music-labels
```

Repos are created **private**; add `--public` when you are ready.

- **Model repo:** the ONNX file, `cmvn.ark`, a generated model card (interface, front-end spec,
  metrics before and after), the Apache-2.0 LICENSE and a NOTICE.
- **Labels dataset:** video ids, excerpt times and regions in `labels.jsonl`. No audio, because it
  belongs to the videos' owners. `--with-audio` adds the excerpts; keep such a repo private.

## For the Android and web teams

- **Model:** `fireredvad_aed.onnx` takes `feat` `[batch, time, 80]` and returns `probs`
  `[batch, time, 3]` (speech, singing, music). It runs in ONNX Runtime Mobile and ONNX Runtime Web.
- **Front-end:** 16 kHz mono with channels averaged, then Kaldi fbank on int16-scaled samples:
  - 25 ms frames every 10 ms, `snip_edges`, no dither;
  - DC removal, pre-emphasis 0.97, Povey window, 512-point FFT, power spectrum;
  - 80 mel bins from 20 Hz to 8 kHz, `log(max(energy, FLT_EPSILON))`;
  - then CMVN from `cmvn.ark`.

  Reference implementations: `musicdet/features.py` and the Swift `KaldiFbank.swift`.
- **Golden fixtures** (`Packages/MusiclessCore/Tests/MusiclessCoreTests/Fixtures/music`): an input
  signal, its fbank and the model's probabilities. Port the front-end, then match `fbank.f32`
  (max error ≤ 5e-3, mean ≤ 1e-4) and `probs.f32` (≤ 2e-3).
- **Chunking:** each output frame depends on 1.52 s before it and 1.6 s after. Chunks with 2 s of
  context on each side are exact.
- **Decision:** music where the probability is ≥ 0.5 for at least 0.3 s, gaps under 0.5 s joined.
  Skip separation only for a window with no music within it or 2 s either side.
