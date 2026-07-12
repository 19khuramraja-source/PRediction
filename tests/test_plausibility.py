"""T7b — plausibility gate: teleporting tracks must not raise
speed-derived alerts."""
from types import SimpleNamespace

import numpy as np

from ff.core import EventBus
from ff.detect import Detection
from ff.modules.traffic import SpeedFlow
from ff.track import Tracker, speed_plausible

DT = 1 / 30.0


def _det(x, y=240):
    return Detection((x - 22, y - 11, 44, 22), "vehicle")


def test_teleporting_track_is_implausible():
    tk = Tracker(dt=DT)
    tracks = []
    for i in range(30):
        tracks = tk.step([_det(100 + 3.0 * i)])
    assert speed_plausible(tracks[0], px_per_m=10.0)
    # blob fade-out teleports the centroid 45 px in one frame
    # (within the association gate) — the speed history spikes
    x = 100 + 3.0 * 29
    for i in range(4):
        tracks = tk.step([_det(x + 45 + 3.0 * i)])
    assert not speed_plausible(tracks[0], px_per_m=10.0)


def test_steady_track_stays_plausible_through_hard_braking():
    tk = Tracker(dt=DT)
    x, v = 100.0, 5.0                 # 150 px/s = 15 m/s
    tracks = []
    for _ in range(30):
        x += v
        tracks = tk.step([_det(x)])
    for _ in range(20):               # brake ~ -6 m/s^2 (2 px/f^2 /30)
        v = max(0.0, v - 0.067)
        x += v
        tracks = tk.step([_det(x)])
    assert speed_plausible(tracks[0], px_per_m=10.0)


def _ctx(scene, tracks):
    return SimpleNamespace(frame=np.zeros((480, 640, 3), np.uint8),
                           n=0, t=2.0, tracks=tracks, scene=scene,
                           extras={})


def test_speeding_alert_gated_by_plausibility(scene, fake_track):
    bus = EventBus()
    plugin = SpeedFlow({"speed_limit_ms": 13.4}, bus)
    tr = fake_track(1, "vehicle", (300, 257), (160, 0))  # 16 m/s
    # history encodes a physically impossible jump: 9 -> 50 m/s in
    # one 33 ms step (~1240 m/s^2)
    p = np.array([300.0, 257.0])
    tr.history = [(1.90, p, 90.0), (1.93, p, 90.0), (1.97, p, 500.0)]
    plugin.process(_ctx(scene, [tr]))
    assert not [e for e in bus.history
                if e["topic"] == "traffic.speeding"]
    # the same speed with a steady history alerts normally
    tr.history = [(1.90, p, 158.0), (1.93, p, 159.0),
                  (1.97, p, 160.0)]
    plugin.process(_ctx(scene, [tr]))
    assert [e for e in bus.history if e["topic"] == "traffic.speeding"]
