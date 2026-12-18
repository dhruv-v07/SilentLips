import csv

import numpy as np
import pytest

from src.datasets import tal


def speakers(n):
    return [f"{i:02d}f{'eisno'[i % 5]}" for i in range(1, n + 1)]


def test_no_speaker_in_more_than_one_split(tmp_path, monkeypatch):
    monkeypatch.setattr(tal, "ROOT", tmp_path)
    monkeypatch.setattr(tal, "OUT", tmp_path / "out")
    monkeypatch.setattr(tal, "video_frames", lambda path: ((i / 60, np.zeros((240, 320, 3), np.uint8)) for i in range(60)))
    for speaker in speakers(6):
        make_speaker(tmp_path / "raw", speaker, ["029_xsil", "037_sil", "050_aud"])
    monkeypatch.setattr("sys.argv", ["tal", "--root", str(tmp_path / "raw"), "--mode", "both"])
    tal.main()

    with open(tmp_path / "out" / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18
    by_split = {s: {r["speaker"] for r in rows if r["split"] == s} for s in ("train", "dev", "test")}
    assert all(by_split.values())
    assert not (by_split["train"] & by_split["dev"] or by_split["train"] & by_split["test"]
                or by_split["dev"] & by_split["test"])


def test_split_is_deterministic():
    assert tal.assign_splits(speakers(81)) == tal.assign_splits(list(reversed(speakers(81))))


@pytest.mark.parametrize("n, counts", [(81, (60, 10, 11)), (1, (1, 0, 0)), (2, (2, 0, 0)), (3, (1, 1, 1)),
                                       (10, (8, 1, 1)), (20, (15, 2, 3))])
def test_split_counts(n, counts):
    assert tal.split_counts(n) == counts
    splits = list(tal.assign_splits(speakers(n)).values())
    assert tuple(splits.count(s) for s in ("train", "dev", "test")) == counts


def test_read_prompt_and_type(tmp_path):
    path = tmp_path / "029_xsil.txt"
    path.write_bytes(b"When sunlight strikes raindrops in the air.\r\n30/10/2019 15:23:01\r\n")
    assert tal.read_prompt(path) == "When sunlight strikes raindrops in the air."
    assert tal.prompt_type("029_xsil") == "xsil"


def make_speaker(root, speaker, ids):
    folder = root / "core" / speaker
    folder.mkdir(parents=True)
    for utterance in ids:
        (folder / f"{utterance}.txt").write_text(f"Prompt {utterance}.\n01/01/2020 10:00:00\n")
        (folder / f"{utterance}.mp4").touch()
    return folder


def test_find_utterances_keeps_read_speech_only(tmp_path):
    folder = make_speaker(tmp_path, "01fi", ["001_swa", "002_cal", "004_xaud", "028_spo", "029_xsil",
                                             "038_sil", "050_aud"])
    (folder / "039_sil.txt").write_text("No video.\n01/01/2020 10:00:00\n")  # prompt without video
    assert tal.find_utterances(folder, {"silent"}) == [("029_xsil", "silent"), ("038_sil", "silent")]
    assert tal.find_utterances(folder, {"silent", "voiced"}) == [
        ("004_xaud", "voiced"), ("029_xsil", "silent"), ("038_sil", "silent"), ("050_aud", "voiced")]


def test_crop_lips_shape_and_rate():
    frames = ((i / 60, np.full((240, 320, 3), i % 255, np.uint8)) for i in range(120))  # 2 s at 60 fps
    crops = tal.crop_lips(frames)
    assert crops.shape == (50, 96, 96) and crops.dtype == np.uint8
    with pytest.raises(ValueError, match="too short"):
        tal.crop_lips((i / 60, np.zeros((240, 320, 3), np.uint8)) for i in range(10))


def test_process_speaker_caches_and_logs_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(tal, "ROOT", tmp_path)
    monkeypatch.setattr(tal, "OUT", tmp_path / "out")
    monkeypatch.setattr(tal, "video_frames", lambda path: ((i / 60, np.zeros((240, 320, 3), np.uint8)) for i in range(60)))
    folder = make_speaker(tmp_path / "raw", "01fi", ["029_xsil", "037_sil", "038_sil"])
    (folder / "037_sil.txt").write_text("")  # an empty prompt file is a logged failure

    rows, failures = tal.process_speaker(tmp_path / "raw", "01fi", "dev", {"silent"})
    assert len(rows) == 2 and len(failures) == 1
    assert rows[0] == {"clip_path": "out/crops/01fi/029_xsil.npz", "text": "Prompt 029_xsil.",
                       "speaker": "01fi", "session": "", "mode": "silent", "split": "dev"}
    with np.load(tmp_path / rows[0]["clip_path"]) as cached:
        assert cached["rois"].shape == (25, 96, 96)

    monkeypatch.setattr(tal, "video_frames", lambda path: pytest.fail("cached clip was cropped again"))
    assert tal.process_speaker(tmp_path / "raw", "01fi", "dev", {"silent"}, limit=1)[0] == rows[:1]

    remade = []
    monkeypatch.setattr(tal, "video_frames", lambda path: remade.append(path.stem) or (
        (i / 60, np.zeros((240, 320, 3), np.uint8)) for i in range(60)))
    (tmp_path / rows[0]["clip_path"]).write_bytes(b"PK\x03\x04 cut off")  # an interrupted write is cropped again
    tal.process_speaker(tmp_path / "raw", "01fi", "dev", {"silent"})
    assert remade == ["029_xsil"]
    monkeypatch.setattr(tal, "SCALE", tal.SCALE / 2)  # so are crops made at another scale
    tal.process_speaker(tmp_path / "raw", "01fi", "dev", {"silent"})
    assert remade == ["029_xsil", "029_xsil", "038_sil"]

    tal.write_manifest(rows, tmp_path / "manifest.csv")
    with open(tmp_path / "manifest.csv", newline="") as f:
        assert list(csv.DictReader(f)) == rows
