"""Read lips from a video file: print the top 5 beam-search transcripts."""
import argparse
import math
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parent / "runtime" / "engine"
FPS = 25  # lipflow.vsr.MODEL_FPS
MAX_SIDE = 640  # opensilence downsizes frames before tracking; MediaPipe is faster and no less accurate


def frames_at_25fps(cv2, path):
    """Yield (timestamp_ms, frame) on a steady 25 fps grid; same picks as LipReader.resample."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("video has no usable frame rate")
    try:
        index = tick = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            t = index / fps
            index += 1
            # Emit the first source frame at or after each grid point (repeats it if the source is < 25 fps).
            # tick * (1 / FPS) is numpy.arange's arithmetic, so ties land on the same frame as resample().
            while tick * (1 / FPS) <= t:
                yield round(tick * 1000 / FPS), frame
                tick += 1
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--beam", type=int, default=12, help="beam size, 5-40 (default 12)")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu", help="encoder device")
    args = parser.parse_args()
    if not 5 <= args.beam <= 40:
        parser.error("--beam must be 5-40")
    if not (ENGINE / "models" / "vsr" / "model.pth").is_file():
        parser.exit(2, "silentlips: run ./setup.sh first\n")

    sys.path.insert(0, str(ENGINE))
    import cv2
    import numpy as np
    from lipflow.face import FaceTracker, mouth_rois
    from lipflow.vsr import LipReader

    grays, anchors = [], []
    tracker = FaceTracker()
    try:
        last = None
        for ts, frame in frames_at_25fps(cv2, args.video):
            if frame is not last:  # a repeated low-fps frame reuses its detection
                last = frame
                h, w = frame.shape[:2]
                if max(h, w) > MAX_SIDE:
                    s = MAX_SIDE / max(h, w)
                    frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                face = tracker.detect(frame, ts)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                anchor = None if face is None else face.anchors
            grays.append(gray)
            anchors.append(anchor)
    except ValueError as exc:
        parser.exit(2, f"silentlips: {exc}\n")
    finally:
        tracker.close()

    found = sum(a is not None for a in anchors)
    print(f"{len(grays)} frames at {FPS} fps, face in {found}", file=sys.stderr)
    rois = mouth_rois(grays, anchors)  # (T, 96, 96) uint8, aligned to the mean face
    if rois is None or len(rois) < FPS // 2:
        parser.exit(2, "silentlips: no face found, or video under half a second\n")

    reader = LipReader(device=args.device, beam_size=args.beam, use_lm=False, personal=False)
    # beam_search drops duplicate texts, so ask for the whole beam and keep the first 5.
    guesses = reader.beam_search(reader.encode(np.ascontiguousarray(rois)), nbest=args.beam)[:5]
    for rank, text in enumerate(guesses, 1):
        print(f"{rank}. {text}")


if __name__ == "__main__":
    main()
