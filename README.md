# SilentLips

## What it does

SilentLips reads lips in a video file without using the audio. It prints the five most likely
transcripts from a pretrained visual speech model, best first.

## Setup

You need macOS or Linux, [uv](https://docs.astral.sh/uv/), curl and shasum. Then run:

```
./setup.sh
```

This downloads about 2.3 GB: the lipflow source at a pinned commit into `third_party/`, the
Auto-AVSR LRS3 checkpoint and the MediaPipe face landmarker into `models/`, and a Python 3.12
environment with the packages in `requirements.txt` into `.venv/`. Each download is checked against a SHA-256 checksum. Running it again skips finished steps.

## Usage

```
.venv/bin/python -m src.lipread VIDEO [--beam N] [--device cpu|mps|cuda]
.venv/bin/python -m src.crop VIDEO --debug sheet.png     # check the mouth crops
.venv/bin/python -m pytest                               # run the tests
```

- `--beam` sets the beam width, from 5 to 40. The default is 12.
- `--device` sets where the visual encoder runs. The default is cpu. Use mps on Apple Silicon for speed.

Output is uppercase with no punctuation. Use one speaker facing the camera, with the whole face
in frame. Clips of 2 to 20 seconds work best, because the whole video is decoded as one sentence.

To measure word error rate over a set of labelled clips:

```
.venv/bin/python -m src.evaluate MANIFEST.csv --split test --out results/NAME.json
```

The manifest is a CSV with the columns `clip_path, text, speaker, session, mode, split`. Case,
punctuation and British or American spelling do not count as errors.

To record your own test clips, hold right Option while you mouth each sentence shown:

```
.venv/bin/python -m src.record --speaker NAME
```

On macOS, allow your terminal under Camera and Input Monitoring in System Settings > Privacy &
Security, then reopen it. Clips go to `data/mine/`, which git ignores. Running it again carries on
where you stopped.

## How it works

- Frames are resampled to 25 fps, the rate the model was trained on.
- MediaPipe Face Landmarker finds the eyes, nose and mouth in each frame.
- Each frame is aligned to a reference face and cropped to a 96x96 grayscale patch around the mouth.
- The Auto-AVSR conformer encoder turns the patches into features.
- Beam search over the decoder and CTC scores, with no language model, returns the top 5 texts.

## Results

Word error rate (WER) is wrong, missing and extra words divided by the words actually said. Lower
is better.

| Model | Test set | WER |
| --- | --- | --- |
| Auto-AVSR, pretrained | TaL80 silent, 11 unseen speakers, 187 clips | 84.1% |

Source: `results/baseline_tal_test.json`, which holds every reference and prediction.

TaL80 films only the mouth, from a camera fixed to a headset, so clips are scaled to a fixed size
instead of being aligned to the face. That size was chosen on 10 separate dev speakers. The
download command is at the top of `src/datasets/tal.py`. To reproduce the number:

```
.venv/bin/python -m src.datasets.tal
.venv/bin/python -m src.evaluate data/tal/manifest.csv --mode silent --device mps --out results/baseline_tal_test.json
```

## Credits

- Model: [Auto-AVSR](https://github.com/mpc001/auto_avsr) by Ma et al., LRS3 visual-only checkpoint
  from the [mpc001/auto_avsr](https://huggingface.co/spaces/mpc001/auto_avsr) Hugging Face space.
  The code is Apache 2.0. The authors state the checkpoints are for non-commercial use.
- Preprocessing and decoder: [lipflow](https://github.com/amywork777/lipflow) by Amy Zhou, MIT
  licence, which includes parts of [ESPnet](https://github.com/espnet/espnet).
- Pinned versions, model URLs and checksums: [opensilence](https://github.com/efekurucay/opensilence).
- Face tracking: [MediaPipe](https://github.com/google-ai-edge/mediapipe) by Google.
- Silent speech data: [TaL corpus](https://ultrasuite.github.io/data/tal_corpus/) by Ribeiro et al.,
  University of Edinburgh, CC BY-NC 4.0.
