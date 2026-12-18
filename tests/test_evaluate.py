import json
from types import SimpleNamespace

import numpy as np
import pytest

from src import evaluate


@pytest.mark.parametrize("reference, prediction, expected", [
    ("the cat sat", "the cat sat", 0),
    ("the cat sat", "the dog sat", 1 / 3),  # one substitution
    ("the cat sat", "the cat sat down", 1 / 3),  # one insertion
    ("the cat sat", "the sat", 1 / 3),  # one deletion
    ("hi", "oh hi there you", 3),  # three insertions over one word
    ("the cat sat", "", 1),  # nothing predicted
])
def test_wer_counts(reference, prediction, expected):
    assert evaluate.wer([reference], [prediction]) == pytest.approx(expected)


def test_normalize():
    assert evaluate.normalize("Hello, everybody.") == "hello everybody"
    assert evaluate.normalize("  America's 'veterans' -- OK ") == "america's veterans ok"
    assert evaluate.normalize("Don\u2019t") == "don't"


def test_normalize_british_prompt_matches_american_prediction():
    prompt = "Neighbour's grey, mouldy colours; honour our four hours of defence and odour."
    prediction = "NEIGHBOR'S GRAY MOLDY COLORS HONOR OUR FOUR HOURS OF DEFENSE AND ODOR"
    assert evaluate.normalize(prompt) == evaluate.normalize(prediction) == prediction.lower()


def test_wer_is_corpus_level_not_mean_of_clips():
    # 1 error in 1 word, 0 errors in 3 words: corpus 1/4, a mean of clips would give 1/2
    assert evaluate.wer(["yes", "the cat sat"], ["no", "the cat sat"]) == pytest.approx(0.25)


def test_score_per_speaker():
    items = [
        {"speaker": "a", "reference": "one two", "prediction": "one"},
        {"speaker": "a", "reference": "three four", "prediction": "three four"},
        {"speaker": "b", "reference": "five", "prediction": "six seven"},
    ]
    overall, per_speaker = evaluate.score(items)
    assert per_speaker == {"a": pytest.approx(1 / 4), "b": pytest.approx(2)}
    assert overall == pytest.approx(3 / 5)


class FakeReader:
    """Stands in for LipReader: guesses depend on the clip length."""
    beam = SimpleNamespace(beam_size=12)

    def encode(self, crops):
        return len(crops)

    def beam_search(self, frames, nbest):
        return ["THE CAT SAT", "THE CAT SAT DOWN"] if frames == 30 else ["A DOG"]


def fake_load_crops(path):
    if path.name == "blank.mp4":
        raise ValueError("no face found in the video")
    return np.zeros((30, 96, 96), np.uint8)


def test_failed_clip_is_recorded_and_counted_as_deletions(monkeypatch):
    monkeypatch.setattr(evaluate, "load_crops", fake_load_crops)
    rows = [
        {"clip_path": "data/x/good.npz", "text": "The cat sat.", "speaker": "s1"},
        {"clip_path": "data/x/blank.mp4", "text": "Four words go here", "speaker": "s1"},
    ]
    items = [evaluate.run_clip(FakeReader(), row) for row in rows]
    assert items[0]["prediction"] == "the cat sat"
    assert items[0]["guesses"] == ["the cat sat", "the cat sat down"]
    assert "error" not in items[0]
    assert items[1] == {
        "clip_path": "data/x/blank.mp4", "speaker": "s1", "reference": "four words go here",
        "error": "no face found in the video", "prediction": "", "guesses": [], "seconds": items[1]["seconds"],
    }
    overall, per_speaker = evaluate.score(items)
    assert overall == pytest.approx(4 / 7)
    results = {"clips": 2, "wer": overall, "per_speaker": per_speaker, "items": items}
    assert "data/x/blank.mp4: no face found" in evaluate.summary(results)


def test_read_manifest_filters_split_and_mode(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text(
        "clip_path,text,speaker,session,mode,split\n"
        "a.npz,a,s,1,silent,test\n"
        "b.npz,b,s,1,voiced,test\n"
        "c.npz,c,s,1,silent,train\n"
    )
    assert [r["clip_path"] for r in evaluate.read_manifest(path, "test")] == ["a.npz", "b.npz"]
    assert [r["clip_path"] for r in evaluate.read_manifest(path, "test", "silent")] == ["a.npz"]


def run_main(monkeypatch, tmp_path, clips):
    """Run main on an absolute manifest path inside a fake repo root; returns the results file's text."""
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setattr(evaluate, "load_reader", lambda device, beam: FakeReader())
    manifest = tmp_path / "m.csv"
    manifest.write_text("clip_path,text,speaker,session,mode,split\n"
                        + "".join(f"{clip},The cat sat.,s,1,silent,test\n" for clip in clips))
    monkeypatch.setattr("sys.argv", ["evaluate", str(manifest)])
    evaluate.main()
    return (tmp_path / "results" / "m_test.json").read_text()


def test_bad_clips_do_not_lose_the_run_or_leak_paths(monkeypatch, tmp_path):
    np.savez(tmp_path / "good.npz", rois=np.zeros((30, 96, 96), np.uint8))
    (tmp_path / "truncated.npz").write_bytes((tmp_path / "good.npz").read_bytes()[:1000])
    (tmp_path / "empty.npz").touch()
    np.savez(tmp_path / "no_rois.npz", x=1)
    (tmp_path / "junk.mp4").write_bytes(b"junk")
    text = run_main(monkeypatch, tmp_path, ["truncated.npz", "empty.npz", "no_rois.npz", "junk.mp4", "good.npz"])
    results = json.loads(text)
    assert ["error" in item for item in results["items"]] == [True] * 4 + [False]
    assert results["wer"] == pytest.approx(4 / 5)
    assert results["manifest"] == "m.csv"
    assert str(tmp_path) not in text


def test_missing_clip_stops_before_the_run(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, tmp_path, ["gone.npz"])
    assert exit_info.value.code == 2
    assert "1 of 1 clips are missing, first gone.npz" in capsys.readouterr().err
