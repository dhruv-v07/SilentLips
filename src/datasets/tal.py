"""TaL80 corpus -> cached mouth crops and data/tal/manifest.csv.

TaL (Ribeiro et al., SLT 2021), University of Edinburgh, CC BY-NC 4.0:
https://ultrasuite.github.io/data/tal_corpus/. TaL80 is 81 speakers, one session each, with
lip video, ultrasound and audio. Download with rsync, no registration; videos and prompts only:
    rsync -rt --include='*/' --include='*.txt' --include='*sil.mp4' --exclude='*' \\
        ultrasuite-rsync.inf.ed.ac.uk::tal-corpus/TaL80/core/01fi/ data/tal/raw/TaL80/core/01fi/

Expected layout under --root (the TaL80 folder):
    <root>/core/01fi/029_xsil.mp4   lip video, 320x240 at about 60 fps
    <root>/core/01fi/029_xsil.txt   prompt on line 1, recording date and time on line 2

The id ends in the prompt type. Kept: sil and xsil (silent), aud and xaud (audible read speech).
The x types are shared: every speaker reads the same 8 xsil sentences, so they are in all splits.
Dropped: swa (swallow, prompt "[swallow]"), cal (calibration sentences, read at the start, the
break and the end), spo (spontaneous speech, up to 60 s, with fillers like [uh]).

The camera is fixed to the ultrasound headset and films only the mouth, so MediaPipe never finds
a face and crop_frames cannot be used. Each frame is scaled so the mouth is about as wide as in
Auto-AVSR's crops and padded to 96x96 instead. Nothing recentres the mouth, which sits up to about
12 px high for some speakers. The sync unit's white square shows for about 4 video frames, 0.2 to
0.6 s in, above and left of the mouth.

Splits are by whole speaker: a seeded shuffle of every speaker folder under the root, 60/10/11
train/dev/test for all 81, scaled down for fewer. --speakers only picks whom to process.
"""
import argparse
import csv
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np

from src import ROOT
from src.crop import FPS, resample, video_frames

OUT = ROOT / "data" / "tal"
COLUMNS = ("clip_path", "text", "speaker", "session", "mode", "split")
TAGS = {"sil": "silent", "xsil": "silent", "aud": "voiced", "xaud": "voiced"}
FULL_SPLIT = {"train": 60, "dev": 10, "test": 11}
# Scale from TaL frames to crop pixels. TaL mouths are 150-210 px wide, Auto-AVSR's about 45 px.
# Picked on the dev speakers only, by word error rate of the pretrained model over all 170 clips:
# 0.22 84.2%, 0.26 80.7%, 0.30 79.6%, 0.35 80.0%, 0.40 84.3%.
SCALE = 0.30
SIZE = 96


def read_prompt(path):
    """Prompt text of a TaL .txt file: the first line. The second is the recording time."""
    return Path(path).read_text(encoding="utf-8").splitlines()[0].strip()


def prompt_type(utterance):
    """'029_xsil' -> 'xsil'."""
    return utterance.split("_", 1)[1]


def find_speakers(root):
    return sorted(p.name for p in (root / "core").iterdir() if p.is_dir())


def split_counts(n):
    """(train, dev, test) speaker counts: 60/10/11 scaled to n, at least one dev and test from 3."""
    total = sum(FULL_SPLIT.values())
    dev, test = round(n * FULL_SPLIT["dev"] / total), round(n * FULL_SPLIT["test"] / total)
    if n >= 3:
        dev, test = max(dev, 1), max(test, 1)
    return n - dev - test, dev, test


def assign_splits(speakers):
    """{speaker: split} from a seeded shuffle of the sorted speakers."""
    order = sorted(speakers)
    random.Random("tal").shuffle(order)
    train, dev, _ = split_counts(len(order))
    return {s: "train" if i < train else "dev" if i < train + dev else "test" for i, s in enumerate(order)}


def find_utterances(speaker_dir, modes):
    """Sorted (utterance, mode) pairs with a lip video, for the given modes."""
    found = []
    for video in sorted(speaker_dir.glob("*.mp4")):
        mode = TAGS.get(prompt_type(video.stem))
        if mode in modes:
            found.append((video.stem, mode))
    return found


def crop_lips(timed_frames):
    """(T, 96, 96) uint8 crops at 25 fps from (seconds, BGR frame) pairs of a mouth-only video.

    Raises ValueError for clips under half a second, like crop_frames.
    """
    crops = []
    for _, frame in resample(timed_frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        h, w = small.shape
        top, left = max(SIZE - h, 0) // 2, max(SIZE - w, 0) // 2
        padded = cv2.copyMakeBorder(small, top, max(SIZE - h - top, 0), left, max(SIZE - w - left, 0),
                                    cv2.BORDER_REPLICATE)
        y, x = (padded.shape[0] - SIZE) // 2, (padded.shape[1] - SIZE) // 2
        crops.append(padded[y:y + SIZE, x:x + SIZE])
    if len(crops) < FPS // 2:
        raise ValueError(f"clip too short: {len(crops)} frames at {FPS} fps, need at least {FPS // 2}")
    return np.stack(crops)


def is_cached(path):
    """Whether path holds complete crops made at the current SCALE."""
    try:
        with np.load(path) as cached:
            return "scale" in cached and cached["scale"] == SCALE
    except (FileNotFoundError, EOFError, zipfile.BadZipFile):  # the last two: an interrupted write
        return False


def process_speaker(root, speaker, split, modes, limit=None):
    """Manifest rows for one speaker, cropping videos that are not cached yet.

    Returns (rows, failures) where failures are (video, reason) pairs.
    """
    rows, failures = [], []
    for utterance, mode in find_utterances(root / "core" / speaker, modes)[:limit]:
        video = root / "core" / speaker / f"{utterance}.mp4"
        out = OUT / "crops" / speaker / f"{utterance}.npz"
        try:
            text = read_prompt(video.with_suffix(".txt"))
            if not is_cached(out):
                crops = crop_lips(video_frames(video))
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out, rois=crops, scale=SCALE)
        except (OSError, ValueError, IndexError) as exc:
            print(f"failed {video}: {exc!r}", flush=True)
            failures.append((video, str(exc)))
            continue
        rows.append({
            "clip_path": str(out.relative_to(ROOT)),
            "text": text,
            "speaker": speaker,
            "session": "",
            "mode": mode,
            "split": split,
        })
    return rows, failures


def write_manifest(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=OUT / "raw" / "TaL80", help="TaL80 folder (default data/tal/raw/TaL80)")
    parser.add_argument("--speakers", nargs="+", help="speakers to process, e.g. 01fi 02fe (default all)")
    parser.add_argument("--mode", choices=("silent", "voiced", "both"), default="silent")
    parser.add_argument("--limit", type=int, help="process at most this many videos per speaker")
    args = parser.parse_args()
    if not (args.root / "core").is_dir():
        parser.exit(2, f"tal: no core folder in {args.root}\n")
    splits = assign_splits(find_speakers(args.root))
    speakers = args.speakers or sorted(splits)
    unknown = set(speakers) - set(splits)
    if unknown:
        parser.exit(2, f"tal: no speaker folder for {', '.join(sorted(unknown))} in {args.root / 'core'}\n")
    modes = {"silent", "voiced"} if args.mode == "both" else {args.mode}

    rows, failures = [], []
    for speaker in speakers:
        speaker_rows, speaker_failures = process_speaker(args.root, speaker, splits[speaker], modes, args.limit)
        rows += speaker_rows
        failures += speaker_failures
        print(f"{speaker} ({splits[speaker]}): {len(speaker_rows)} clips, {len(speaker_failures)} failed", flush=True)
    manifest = OUT / "manifest.csv"
    write_manifest(rows, manifest)
    counts = {split: sum(r["split"] == split for r in rows) for split in FULL_SPLIT}
    print(f"wrote {manifest}: {len(rows)} clips {counts}, {len(failures)} failed")


if __name__ == "__main__":
    main()
