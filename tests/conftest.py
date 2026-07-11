import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ff.intent import SceneContext  # noqa: E402


class FakeTrack:
    """Minimal stand-in exposing the Tracker track interface."""

    def __init__(self, id, label, pos, vel, accel=0.0):
        self.id = id
        self.label = label
        self.pos = np.array(pos, float)
        self.vel = np.array(vel, float)
        self._accel = accel
        w, h = (44, 22) if label == "vehicle" else (10, 24)
        self.box = (pos[0] - w / 2, pos[1] - h / 2, w, h)
        self.hits = 5
        self.history = []

    @property
    def speed(self):
        return float(np.hypot(*self.vel))

    def accel(self, window_s=0.25):
        return self._accel


SCENE = {
    "road_polygon": [[0, 200], [640, 200], [640, 280], [0, 280]],
    "crossing_zone": [[400, 200], [450, 200], [450, 280], [400, 280]],
    "stop_line": [[380, 200], [380, 280]],
    "approach_dir": [1, 0],
    "light_roi": [560, 30, 26, 26],
    "px_per_m": 10.0,
}


@pytest.fixture
def scene():
    return SceneContext.from_dict(SCENE)


@pytest.fixture
def fake_track():
    return FakeTrack
