import math
from fractions import Fraction

import cv2
import numpy as np
import pytest

from src import crop


@pytest.mark.parametrize("fps", ["12", "15", "24", "25", "29.97", "30", "50", "59.94", "60"])
def test_resample_picks_first_frame_at_or_after_each_grid_point(fps):
    exact = Fraction(fps)  # exact frame rate, to work out the right answer without rounding
    count = int(exact * 3)
    picked = [frame for _, frame in crop.resample((i / float(exact), i) for i in range(count))]
    last = Fraction(count - 1) / exact
    # grid point k is at k/25 s; the first frame at or after it is ceil(k * fps / 25)
    expected = [math.ceil(Fraction(k, 25) * exact) for k in range(int(last * 25) + 1)]
    assert picked == expected


class FixedFace:
    """Stands in for MediaPipe: the same face in every frame."""
    anchors = np.array([[120, 100], [200, 100], [160, 150], [160, 190]], dtype=np.float32)
    mouth_open = 0.1

    def detect(self, frame, ts_ms):
        return self


def test_crops_are_96x96_uint8_at_25fps():
    frames = ((i / 30, np.full((240, 320, 3), i % 255, np.uint8)) for i in range(60))  # 2 s at 30 fps
    crops, info = crop.crop_frames(frames, tracker=FixedFace())
    assert crops.dtype == np.uint8
    assert crops.shape == (50, 96, 96)
    assert info["face_frames"] == 50


def test_blank_video_raises_clear_error(tmp_path):
    path = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    for _ in range(25):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()
    with pytest.raises(ValueError, match="no face"):
        crop.crop_video(path)


def test_too_short_raises():
    frames = ((i / 25, np.zeros((240, 320, 3), np.uint8)) for i in range(5))
    with pytest.raises(ValueError, match="too short"):
        crop.crop_frames(frames, tracker=FixedFace())
