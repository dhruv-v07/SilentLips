"""Video -> 96x96 grayscale mouth crops at 25 fps, using Lipflow's preprocessing."""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from src import MODELS
from lipflow.face import FaceTracker, mouth_rois

FPS = 25  # the rate Auto-AVSR was trained on (lipflow.vsr.MODEL_FPS)
MAX_SIDE = 640  # opensilence shrinks frames before tracking: faster, and MediaPipe is no less accurate


def resample(timed_frames):
    """Turn (seconds, frame) pairs into (seconds, frame) on a steady 25 fps grid.

    Picks the first frame at or after each grid point, like lipflow's LipReader.resample,
    so a slow video repeats frames and a fast one skips them.
    """
    tick, start = 0, None
    for t, frame in timed_frames:
        if start is None:
            start = t
        # Compare in frame units with a small tolerance: a frame exactly on a grid point
        # (every frame of a 25 fps video) must count as on it despite float rounding.
        while tick <= (t - start) * FPS + 1e-6:
            yield tick / FPS, frame
            tick += 1


def video_frames(path):
    """(seconds, BGR frame) for each frame in a video file."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video {path}")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"{path} has no usable frame rate")
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield index / fps, frame
            index += 1
    finally:
        capture.release()


def crop_frames(timed_frames, tracker=None):
    """Mouth crops from (seconds, BGR frame) pairs.

    Returns (crops, info): crops is a (T, 96, 96) uint8 array at 25 fps. info has the frame
    count, how many frames had a face, and the mouth opening per frame (None without a face).
    Frames without a face get anchors interpolated from their neighbours.
    Raises ValueError when no face is found or the clip is under half a second.
    """
    own_tracker = tracker is None
    tracker = tracker or FaceTracker(str(MODELS / "face_landmarker.task"))
    grays, anchors, openings = [], [], []
    last = None
    try:
        for t, frame in resample(timed_frames):
            if frame is not last:  # a repeated frame reuses its detection
                last = frame
                h, w = frame.shape[:2]
                if max(h, w) > MAX_SIDE:
                    s = MAX_SIDE / max(h, w)
                    frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                face = tracker.detect(frame, round(t * 1000))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                anchor = None if face is None else face.anchors
                opening = None if face is None else face.mouth_open
            grays.append(gray)
            anchors.append(anchor)
            openings.append(opening)
    finally:
        if own_tracker:
            tracker.close()

    found = sum(a is not None for a in anchors)
    if len(grays) < FPS // 2:
        raise ValueError(f"clip too short: {len(grays)} frames at {FPS} fps, need at least {FPS // 2}")
    if found == 0:
        raise ValueError("no face found in the video")
    crops = mouth_rois(grays, anchors)
    return np.ascontiguousarray(crops), {"frames": len(crops), "face_frames": found, "mouth_open": openings}


def crop_video(path):
    """Mouth crops for a video file. See crop_frames."""
    return crop_frames(video_frames(path))


def load_crops(path):
    """Crops for a manifest entry: an .npz with a `rois` array, or a video file to crop."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as cached:
            return cached["rois"]
    return crop_video(path)[0]


def contact_sheet(crops, columns=10):
    """All crops tiled into one image, left to right, top to bottom."""
    rows = math.ceil(len(crops) / columns)
    sheet = np.zeros((rows * crops.shape[1], columns * crops.shape[2]), dtype=np.uint8)
    for i, crop in enumerate(crops):
        r, c = divmod(i, columns)
        sheet[r * crop.shape[0]:(r + 1) * crop.shape[0], c * crop.shape[1]:(c + 1) * crop.shape[1]] = crop
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--debug", type=Path, metavar="PNG", help="save a contact sheet of the crops")
    parser.add_argument("--out", type=Path, metavar="NPZ", help="save the crops as rois in an .npz file")
    args = parser.parse_args()
    try:
        crops, info = crop_video(args.video)
    except ValueError as exc:
        parser.exit(2, f"crop: {exc}\n")
    print(f"{info['frames']} frames at {FPS} fps, face in {info['face_frames']}")
    if args.debug:
        cv2.imwrite(str(args.debug), contact_sheet(crops))
    if args.out:
        np.savez_compressed(args.out, rois=crops)


if __name__ == "__main__":
    main()
