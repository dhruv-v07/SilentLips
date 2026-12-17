# SilentLips

## What it does

silentlips.py reads lips in a video file without using the audio. It prints the five most likely
transcripts from a pretrained visual speech model, best first.

## Setup

You need macOS or Linux, [uv](https://docs.astral.sh/uv/), curl and shasum. Then run:

```
./setup.sh
```

This downloads about 2.3 GB into `runtime/`: the lipflow source at a pinned commit, the Auto-AVSR
LRS3 checkpoint, the MediaPipe face landmarker and a Python 3.12 environment with pinned
packages. Each download is checked against a SHA-256 checksum. Running it again skips finished steps.

## Usage

```
runtime/.venv/bin/python silentlips.py VIDEO [--beam N] [--device cpu|mps|cuda]
```

- `--beam` sets the beam width, from 5 to 40. The default is 12.
- `--device` sets where the visual encoder runs. The default is cpu. Use mps on Apple Silicon for speed.

Output is uppercase with no punctuation. Use one speaker facing the camera, with the whole face
in frame. Clips of 2 to 20 seconds work best, because the whole video is decoded as one sentence.

## How it works

- Frames are resampled to 25 fps, the rate the model was trained on.
- MediaPipe Face Landmarker finds the eyes, nose and mouth in each frame.
- Each frame is aligned to a reference face and cropped to a 96x96 grayscale patch around the mouth.
- The Auto-AVSR conformer encoder turns the patches into features.
- Beam search over the decoder and CTC scores, with no language model, returns the top 5 texts.

## Results

To be filled in.

## Credits

- Model: [Auto-AVSR](https://github.com/mpc001/auto_avsr) by Ma et al., LRS3 visual-only checkpoint
  from the [mpc001/auto_avsr](https://huggingface.co/spaces/mpc001/auto_avsr) Hugging Face space.
  The code is Apache 2.0. The authors state the checkpoints are for non-commercial use.
- Preprocessing and decoder: [lipflow](https://github.com/amywork777/lipflow) by Amy Zhou, MIT
  licence, which includes parts of [ESPnet](https://github.com/espnet/espnet).
- Pinned versions, model URLs and checksums: [opensilence](https://github.com/efekurucay/opensilence).
- Face tracking: [MediaPipe](https://github.com/google-ai-edge/mediapipe) by Google.
