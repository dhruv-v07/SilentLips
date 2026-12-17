"""Check that SilentLips' streaming 25 fps picks match lipflow's LipReader.resample.
Run: runtime/.venv/bin/python test_silentlips.py"""
import sys
from types import SimpleNamespace

import silentlips

sys.path.insert(0, str(silentlips.ENGINE))
from lipflow.vsr import LipReader  # noqa: E402


def fake_cv2(fps, count):
    class Capture:
        index = 0
        isOpened = staticmethod(lambda: True)
        get = staticmethod(lambda prop: fps)
        release = staticmethod(lambda: None)

        def read(self):
            self.index += 1
            return (self.index <= count), self.index - 1  # the "frame" is its index

    return SimpleNamespace(VideoCapture=lambda path: Capture(), CAP_PROP_FPS=0)


for fps in (12, 15, 24, 25, 29.97, 30, 50, 59.94, 60):
    count = int(fps * 3)
    picked = [frame for _, frame in silentlips.frames_at_25fps(fake_cv2(fps, count), "x")]
    expected = LipReader.resample([i / fps for i in range(count)], count)
    assert picked == expected, (fps, picked[:10], expected[:10])
print("ok")
