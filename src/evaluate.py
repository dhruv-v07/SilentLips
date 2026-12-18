"""Word error rate of the lip reader over a manifest of clips."""
import argparse
import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import jiwer

from src import ROOT
from src.crop import load_crops
from src.lipread import load_reader, top_guesses


# British spellings in the TaL prompts. The model writes American: COLOR is one of its units, COLOUR is not.
AMERICAN = {"colour": "color", "honour": "honor", "odour": "odor", "neighbour": "neighbor",
            "defence": "defense", "mould": "mold", "grey": "gray"}


def normalize(text):
    """Lowercase, keep letters, digits and in-word apostrophes, collapse spaces, American spelling."""
    text = re.sub(r"[^a-z0-9']+", " ", text.lower().replace("\u2019", "'"))
    for british, american in AMERICAN.items():
        text = text.replace(british, american)
    return " ".join(word.strip("'") for word in text.split() if word.strip("'"))


def wer(references, predictions):
    """Corpus-level WER of normalised texts: total errors over total reference words."""
    return jiwer.process_words(list(references), list(predictions)).wer


def read_manifest(path, split, mode=None):
    with open(path, newline="") as f:
        return [row for row in csv.DictReader(f) if row["split"] == split and mode in (None, row["mode"])]


def run_clip(reader, row):
    """One results item. A clip that fails gets an empty prediction and an `error`."""
    item = {"clip_path": row["clip_path"], "speaker": row["speaker"], "reference": normalize(row["text"])}
    start = time.perf_counter()
    try:
        guesses = [normalize(text) for text in top_guesses(reader, load_crops(ROOT / row["clip_path"]))]
    except Exception as exc:  # whatever is wrong with one clip must not lose the rest of the run
        guesses, item["error"] = [], str(exc)
    item.update(prediction=guesses[0] if guesses else "", guesses=guesses, seconds=round(time.perf_counter() - start, 2))
    return item


def score(items):
    """Overall and per-speaker corpus-level WER of results items."""
    by_speaker = defaultdict(list)
    for item in items:
        by_speaker[item["speaker"]].append(item)
    per_speaker = {
        speaker: wer((i["reference"] for i in group), (i["prediction"] for i in group))
        for speaker, group in sorted(by_speaker.items())
    }
    return wer((i["reference"] for i in items), (i["prediction"] for i in items)), per_speaker


def summary(results):
    lines = [f"clips: {results['clips']}", f"WER: {results['wer']:.1%}"]
    lines += [f"  {speaker}: {value:.1%}" for speaker, value in results["per_speaker"].items()]
    failed = [item for item in results["items"] if "error" in item]
    if failed:
        lines.append(f"failed ({len(failed)}, counted as full deletions):")
        lines += [f"  {item['clip_path']}: {item['error']}" for item in failed]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="test")
    parser.add_argument("--mode", choices=("silent", "voiced"), help="only clips of this mode")
    parser.add_argument("--out", type=Path, help="results JSON (default results/<manifest stem>_<split>.json)")
    parser.add_argument("--beam", type=int, default=12, help="beam size, 5-40 (default 12)")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu", help="encoder device")
    args = parser.parse_args()
    if not 5 <= args.beam <= 40:
        parser.error("--beam must be 5-40")
    rows = read_manifest(args.manifest, args.split, args.mode)
    if not rows:
        parser.exit(2, f"evaluate: no {args.split} clips in {args.manifest}\n")
    missing = [row["clip_path"] for row in rows if not (ROOT / row["clip_path"]).is_file()]
    if missing:
        parser.exit(2, f"evaluate: {len(missing)} of {len(rows)} clips are missing, first {missing[0]}\n")
    out = args.out or ROOT / "results" / f"{args.manifest.stem}_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    reader = load_reader(args.device, args.beam)
    items = []
    for row in rows:
        items.append(run_clip(reader, row))
        print(f"{row['clip_path']}: {items[-1]['prediction'] or items[-1].get('error')}", flush=True)
    overall, per_speaker = score(items)
    results = {
        "manifest": str(args.manifest),
        "split": args.split,
        "settings": {"beam": args.beam, "device": args.device, "mode": args.mode},
        "wer": overall,
        "per_speaker": per_speaker,
        "clips": len(items),
        "items": items,
    }
    # Results are committed: keep this machine's paths out of the manifest, clip paths and error messages.
    text = json.dumps(results, indent=2).replace(f"{ROOT}/", "").replace(str(Path.home()), "~")
    out.write_text(text + "\n")
    print(summary(results))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
