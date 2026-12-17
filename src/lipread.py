"""Read lips from a video file: print the top 5 beam-search guesses and the inference time."""
import argparse
import time
from pathlib import Path

from src.crop import crop_video
from lipflow.vsr import LipReader


def load_reader(device="cpu", beam=12):
    """Pretrained Auto-AVSR LRS3 visual model with Lipflow's decoder, no language model."""
    return LipReader(device=device, beam_size=beam, use_lm=False, personal=False)


def top_guesses(reader, crops, n=5):
    """Up to n distinct transcripts, best first.

    beam_search drops repeated texts, so this asks for the whole beam and keeps the first n.
    """
    return reader.beam_search(reader.encode(crops), nbest=reader.beam.beam_size)[:n]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--beam", type=int, default=12, help="beam size, 5-40 (default 12)")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu", help="encoder device")
    args = parser.parse_args()
    if not 5 <= args.beam <= 40:
        parser.error("--beam must be 5-40")
    try:
        crops, info = crop_video(args.video)
    except ValueError as exc:
        parser.exit(2, f"lipread: {exc}\n")
    print(f"{info['frames']} frames at 25 fps, face in {info['face_frames']}")

    reader = load_reader(args.device, args.beam)
    start = time.perf_counter()
    guesses = top_guesses(reader, crops)
    print(f"inference: {time.perf_counter() - start:.2f} s")
    for rank, text in enumerate(guesses, 1):
        print(f"{rank}. {text}")


if __name__ == "__main__":
    main()
