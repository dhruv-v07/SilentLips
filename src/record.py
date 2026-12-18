"""Record your own test clips: show a prompt, hold a key while you mouth it, save an .mp4 and a manifest row.

Keys in the preview window: r redoes the last take, n skips the prompt, q quits.
Run it again to carry on: sentences this speaker already has in this mode are left out.
"""
import argparse
import csv
import datetime
import os
import sys
import threading
import time
from pathlib import Path

import cv2

from src import ROOT
from src.crop import FPS, MAX_SIDE, resample

PROMPTS = Path(__file__).with_name("prompts.txt")
OUT = ROOT / "data" / "mine"
FIELDS = ["clip_path", "text", "speaker", "session", "mode", "split"]
DEFAULT_KEY = "alt_r" if sys.platform == "darwin" else "ctrl_r"  # right Option on macOS, right Ctrl elsewhere
WINDOW = "record"
CAMERA_TIMEOUT = 10  # seconds without a frame before giving up


def read_prompts(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def open_camera(index):
    """Webcam `index` asking for 1280x720 at 30 fps, as lipflow.camera.open_capture does."""
    capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION) if sys.platform == "darwin" else cv2.VideoCapture(index)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    capture.set(cv2.CAP_PROP_FPS, 30)
    if not capture.isOpened():
        raise RuntimeError(f"cannot open camera {index}: allow this terminal in "
                           "System Settings > Privacy & Security > Camera, and close other apps using it")
    return capture


def shrink(frame):
    """Scale a frame down to MAX_SIDE the way crop_frames does, so a take holds 640 px frames, not 720p."""
    h, w = frame.shape[:2]
    if max(h, w) <= MAX_SIDE:
        return frame
    s = MAX_SIDE / max(h, w)
    return cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def key_listener(name, on_press, on_release):
    """A running pynput listener that calls on_press/on_release for the key named `name` (e.g. alt_r).

    Held keys may repeat on_press, so the callbacks must not mind being called twice.
    Raises RuntimeError if macOS will not let this process see the keyboard: pynput only logs that.
    """
    from pynput import keyboard
    if sys.platform == "darwin":
        import HIServices
        import Quartz
        if not (Quartz.CGPreflightListenEventAccess() or HIServices.AXIsProcessTrusted()):
            Quartz.CGRequestListenEventAccess()  # adds this terminal to the list in System Settings
            raise RuntimeError("cannot see the keyboard: allow this terminal in System Settings > "
                               "Privacy & Security > Input Monitoring, then quit and reopen it")
    key = getattr(keyboard.Key, name)
    # pynput stops listening when a callback returns False, so these must return None for other keys.
    listener = keyboard.Listener(on_press=lambda k: on_press() if k == key else None,
                                 on_release=lambda k: on_release() if k == key else None)
    listener.start()
    return listener


def key_name(name):
    """argparse type for a pynput key name."""
    from pynput import keyboard
    if not hasattr(keyboard.Key, name):
        raise argparse.ArgumentTypeError(f"unknown key {name!r}, e.g. alt_r, ctrl_r, cmd_r, shift_r, f13")
    return name


def write_clip(path, timed_frames):
    """Save (seconds, frame) pairs as a 25 fps .mp4 and return the number of frames written.

    crop.video_frames times frame i as i / (the container's fps), but webcams deliver frames
    unevenly and often slower than they claim. So frames are first resampled onto the 25 fps grid
    exactly as crop_frames would resample them live: frame i of the file then really was captured
    at about i / 25 s, and crop_video sees the same frames the live app would have used.
    """
    writer, count = None, 0
    for _, frame in resample(timed_frames):
        if writer is None:
            h, w = frame.shape[:2]
            path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
            if not writer.isOpened():
                raise OSError(f"cannot write {path}")
        writer.write(frame)
        count += 1
    if writer is not None:
        writer.release()
    return count


def read_rows(manifest):
    """The manifest's rows, or [] if there is no manifest yet."""
    if not manifest.exists():
        return []
    with open(manifest, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(manifest, rows):
    """Replace the manifest in one step, so an interrupted write leaves the old one whole."""
    manifest.parent.mkdir(parents=True, exist_ok=True)
    partial = manifest.with_suffix(".tmp")
    with open(partial, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial, manifest)


def append_row(manifest, row):
    write_rows(manifest, read_rows(manifest) + [row])


def drop_last_row(manifest):
    """Remove the manifest's last row and return it."""
    rows = read_rows(manifest)
    write_rows(manifest, rows[:-1])
    return rows[-1]


def save_take(take, text, speaker, mode, out=OUT):
    """Write the clip under out/clips and its row to out/manifest.csv; return the row.

    clip_path is relative to the repo root, as evaluate.py expects, when `out` is inside it.
    """
    now = datetime.datetime.now()
    path = out / "clips" / f"{speaker}-{now:%Y%m%d-%H%M%S-%f}.mp4"
    write_clip(path, take)
    row = {"clip_path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
           "text": text, "speaker": speaker, "session": now.date().isoformat(), "mode": mode, "split": "test"}
    append_row(out / "manifest.csv", row)
    return row


def show(frame, prompt, status, recording):
    view = cv2.flip(frame, 1)  # mirrored like a mirror; clips are saved unflipped
    cv2.rectangle(view, (0, 0), (view.shape[1], 60), (0, 0, 0), -1)
    cv2.putText(view, prompt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(view, status, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    if recording:
        cv2.circle(view, (view.shape[1] - 20, 30), 10, (0, 0, 255), -1)
    cv2.imshow(WINDOW, view)


def run(args):
    recorded = {row["text"] for row in read_rows(OUT / "manifest.csv")
                if (row["speaker"], row["mode"]) == (args.speaker, args.mode)}
    everything = read_prompts(args.prompts)
    prompts = [text for text in everything if text not in recorded]
    if len(prompts) < len(everything):
        print(f"{len(everything) - len(prompts)} of {len(everything)} sentences already recorded, {len(prompts)} to go")
    if not prompts:
        return
    held = threading.Event()
    listener = key_listener(args.key, held.set, held.clear)
    capture = open_camera(args.camera)
    i, take, last = 0, [], None  # last: (prompt index, row) of the latest saved take
    status = f"hold {args.key} and mouth the sentence | click this window, then r redo last, n next, q quit"
    last_frame = time.monotonic()
    try:
        while True:  # past the last prompt too, so the last take can be redone
            ok, frame = capture.read()
            t = time.monotonic()
            if not ok:
                if t - last_frame > CAMERA_TIMEOUT:
                    raise RuntimeError(f"camera {args.camera} sent no frames for {CAMERA_TIMEOUT} s: saved takes "
                                       "are safe, check the camera and run this again to carry on")
                time.sleep(0.01)
                continue
            last_frame = t
            frame = shrink(frame)
            recording = held.is_set() and i < len(prompts)
            if recording:
                if not take or t > take[-1][0]:
                    take.append((t, frame))
            elif take:
                if take[-1][0] - take[0][0] < 0.5:
                    print("too short, not saved: hold the key for the whole sentence")
                else:
                    last = (i, save_take(take, prompts[i], args.speaker, args.mode, OUT))
                    print(f"{i + 1}/{len(prompts)} saved {last[1]['clip_path']}")
                    i += 1
                take = []
            prompt = f"{i + 1}/{len(prompts)}  {prompts[i]}" if i < len(prompts) else "All done: q to quit"
            show(frame, prompt, status, recording)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if take:  # n or r now would save this take under another sentence
                continue
            if key == ord("n") and i < len(prompts):
                i += 1
            if key == ord("r") and last is not None:
                row = drop_last_row(OUT / "manifest.csv")
                (ROOT / row["clip_path"]).unlink(missing_ok=True)
                print(f"removed {row['clip_path']}, record it again")
                i, last = last[0], None
    finally:
        capture.release()
        listener.stop()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speaker", required=True, help="who is recording, for the manifest")
    parser.add_argument("--mode", choices=("silent", "voiced"), default="silent")
    parser.add_argument("--prompts", type=Path, default=PROMPTS, help="text file, one sentence per line")
    parser.add_argument("--key", type=key_name, default=DEFAULT_KEY, help=f"pynput key to hold (default {DEFAULT_KEY})")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    args = parser.parse_args()
    try:
        run(args)
    except RuntimeError as exc:
        parser.exit(2, f"record: {exc}\n")


if __name__ == "__main__":
    main()
