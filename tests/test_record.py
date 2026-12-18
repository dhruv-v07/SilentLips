import argparse
import csv
import datetime
import sys
import types

import cv2
import numpy as np
import pytest

from src import crop, record


def jittery_frames(seconds=2, fps=30):
    """Frames at an uneven ~30 fps; frame i has a white bar at x = 4i, which survives mp4 compression."""
    rng = np.random.default_rng(0)
    t = 100.0  # monotonic clocks do not start at zero
    for i in range(int(seconds * fps)):
        t += 1 / fps + rng.uniform(-0.008, 0.008)
        frame = np.zeros((240, 320, 3), np.uint8)
        frame[:, 4 * i:4 * i + 4] = 255
        yield t, frame


def index(frame):
    return int(frame[120, :, 0].argmax()) // 4


def test_clip_keeps_real_timing(tmp_path):
    frames = list(jittery_frames())
    path = tmp_path / "take.mp4"
    count = record.write_clip(path, frames)
    expected = [index(f) for _, f in crop.resample(frames)]
    read = [index(f) for _, f in crop.video_frames(path)]
    assert cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FPS) == 25
    assert count == len(read) == 50
    assert read == expected  # file frame i is the webcam frame captured at about i / 25 s


def test_manifest_rows_and_redo(tmp_path):
    take = list(jittery_frames(seconds=1))
    first = record.save_take(take, "Good morning, how are you?", "me", "silent", out=tmp_path)
    second = record.save_take(take[:20], "See you, next week.", "me", "voiced", out=tmp_path)
    manifest = tmp_path / "manifest.csv"
    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows == [first, second]
    assert list(rows[0]) == ["clip_path", "text", "speaker", "session", "mode", "split"]
    assert rows[1]["text"] == "See you, next week."
    assert rows[0]["session"] == datetime.date.today().isoformat()
    assert rows[0]["mode"] == "silent" and rows[0]["split"] == "test"
    assert (tmp_path / "clips").exists()

    assert record.drop_last_row(manifest) == second
    with open(manifest, newline="") as f:
        assert list(csv.DictReader(f)) == [first]


def test_default_prompts():
    prompts = record.read_prompts(record.PROMPTS)
    assert len(prompts) == len(set(prompts)) == 30
    for text in prompts:  # fits beside the recording dot on a 640 px frame; OpenCV's font is ASCII only
        assert text.isascii()
        assert 10 + cv2.getTextSize(f"30/30  {text}", cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0] < 610


def test_interrupted_manifest_writes(tmp_path):
    manifest = tmp_path / "manifest.csv"
    row = dict(zip(record.FIELDS, ["c.mp4", "three", "me", "2026-01-01", "silent", "test"]))
    manifest.write_text("")  # created but never filled
    record.append_row(manifest, row)
    assert record.read_rows(manifest) == [row]
    manifest.write_text(manifest.read_text() + "b.mp4,tw")  # cut off mid-row
    record.append_row(manifest, row)
    assert record.read_rows(manifest)[0] == record.read_rows(manifest)[2] == row

    before = manifest.read_text()
    with pytest.raises(ValueError):
        record.write_rows(manifest, [row, {"not a column": 1}])  # fails halfway through
    assert manifest.read_text() == before


def test_other_keys_do_not_stop_the_listener(monkeypatch):
    from pynput import keyboard
    monkeypatch.setattr(keyboard.Listener, "start", lambda self: None)
    if sys.platform == "darwin":
        import Quartz
        monkeypatch.setattr(Quartz, "CGPreflightListenEventAccess", lambda: True)
    calls = []
    listener = record.key_listener("alt_r", lambda: calls.append("press"), lambda: calls.append("release"))
    for key in (keyboard.KeyCode.from_char("n"), keyboard.Key.alt_l, keyboard.Key.alt_r):
        listener.on_press(key, False)  # pynput's wrapper raises StopException if the callback returns False
        listener.on_release(key, False)
    assert calls == ["press", "release"]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS permission")
def test_missing_input_monitoring_is_an_error(monkeypatch):
    import HIServices
    import Quartz
    asked = []
    monkeypatch.setattr(Quartz, "CGPreflightListenEventAccess", lambda: False)
    monkeypatch.setattr(Quartz, "CGRequestListenEventAccess", lambda: asked.append(True))
    monkeypatch.setattr(HIServices, "AXIsProcessTrusted", lambda: False)
    with pytest.raises(RuntimeError, match="Input Monitoring"):
        record.key_listener("alt_r", None, None)
    assert asked


@pytest.fixture
def session(tmp_path, monkeypatch):
    """Runs record.run() on steps of (key held, key typed in the window), one per 25 fps camera frame.

    A held of None is a failed read. Returns the sentences in the manifest afterwards.
    """
    (tmp_path / "prompts.txt").write_text("one\ntwo\nthree\n")

    def play(steps, mode="silent"):
        now, hold, typed = [0.0], {}, [None]
        steps = iter(steps)

        def read():
            now[0] += 1 / 25
            held, typed[0] = next(steps)
            if held is None:
                return False, None
            hold["press" if held else "release"]()
            return True, np.zeros((360, 640, 3), np.uint8)

        def listener(name, on_press, on_release):
            hold.update(press=on_press, release=on_release)
            return types.SimpleNamespace(stop=lambda: None)

        monkeypatch.setattr(record, "OUT", tmp_path)
        monkeypatch.setattr(record, "ROOT", tmp_path)
        monkeypatch.setattr(record, "key_listener", listener)
        monkeypatch.setattr(record, "open_camera", lambda i: types.SimpleNamespace(read=read, release=lambda: None))
        monkeypatch.setattr(record, "time", types.SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: None))
        monkeypatch.setattr(cv2, "imshow", lambda *a: None)
        monkeypatch.setattr(cv2, "waitKey", lambda ms: ord(typed[0]) if typed[0] else -1)
        monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
        record.run(argparse.Namespace(prompts=tmp_path / "prompts.txt", key="alt_r", camera=0, speaker="me", mode=mode))
        rows = record.read_rows(tmp_path / "manifest.csv")
        clips = {f"clips/{p.name}" for p in (tmp_path / "clips").glob("*")}
        assert {row["clip_path"] for row in rows} == clips  # every row has its clip, no clip is left over
        return [row["text"] for row in rows]

    return play


TAKE = [(True, None)] * 20 + [(False, None)]


def typed(keys):
    return [(False, key) for key in keys]


@pytest.mark.parametrize("steps, saved", [
    (TAKE * 3 + typed("r") + TAKE + typed("q"), ["one", "two", "three"]),  # redo the last prompt
    (TAKE * 3 + typed("r") + typed("q"), ["one", "two"]),
    (TAKE * 4 + typed("nq"), ["one", "two", "three"]),  # nothing is recorded past the last prompt
    (TAKE + typed("nr") + TAKE * 2 + typed("q"), ["one", "two"]),  # redo after a skip goes back to the take
    (TAKE * 2 + typed("rr") + TAKE + typed("q"), ["one", "two"]),  # a second r does not eat another take
    (TAKE[:10] + [(True, "n"), (True, "r")] + TAKE + typed("q"), ["one"]),  # n and r wait for the take to end
    (TAKE + TAKE[:10] + [(True, "q")], ["one"]),  # quit mid-take
    (TAKE[:5] + [(False, None)] + TAKE + typed("q"), ["one"]),  # too short, then again
])
def test_session_keys(session, steps, saved):
    assert session(steps) == saved


def test_session_resumes(session):
    assert session(TAKE + typed("q")) == ["one"]
    assert session(TAKE * 2 + typed("q")) == ["one", "two", "three"]
    assert session([]) == ["one", "two", "three"]  # nothing left: returns without reading the camera
    assert session(TAKE + typed("q"), mode="voiced") == ["one", "two", "three", "one"]


def test_dead_camera_ends_the_session(session, tmp_path):
    with pytest.raises(RuntimeError, match="no frames"):
        session(TAKE + [(None, None)] * 1000)
    assert [row["text"] for row in record.read_rows(tmp_path / "manifest.csv")] == ["one"]
    # a short gap is not an error
    assert session([(None, None)] * 50 + TAKE + typed("q")) == ["one", "two"]
