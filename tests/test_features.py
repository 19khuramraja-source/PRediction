"""T5 — shared feature extractor: exact values, stable order."""
import numpy as np

from ff.features import FEATURES, NO_LINE, extract


def test_feature_vector_hand_computed(scene, fake_track):
    scene.light = "red"
    tr = fake_track(1, "vehicle", (300, 240), (90, 0))
    f = extract(tr, scene)
    assert len(f) == len(FEATURES)
    named = dict(zip(FEATURES, f))
    assert named["speed_ms"] == 9.0
    assert named["accel_ms2"] == 0.0
    # 40 px to the nearest road edge (y = 200/280), inside => +4.0 m
    assert abs(named["dist_to_kerb_m"] - 4.0) < 1e-6
    assert abs(named["dist_to_stop_line_m"] - 8.0) < 1e-6
    assert named["heading_to_road_deg"] == 0.0
    assert named["dwell_s"] == 0.0
    assert named["signal_red"] == 1.0


def test_no_stop_line_and_heading(scene, fake_track):
    scene.stop_line = None
    scene.light = "green"
    ped = fake_track(2, "person", (425, 320), (0, -15))
    named = dict(zip(FEATURES, extract(ped, scene)))
    assert named["dist_to_stop_line_m"] == NO_LINE
    assert abs(named["heading_to_road_deg"] - 90.0) < 1e-6
    assert named["signal_red"] == 0.0


def test_dwell_from_history(scene, fake_track):
    tr = fake_track(3, "vehicle", (300, 240), (0, 0))
    # moving until t=1.0, then still for 0.6 s (speeds in px/s)
    tr.history = [(0.8, np.array([298, 240]), 60.0),
                  (1.0, np.array([300, 240]), 40.0),
                  (1.2, np.array([300, 240]), 2.0),
                  (1.6, np.array([300, 240]), 1.0)]
    named = dict(zip(FEATURES, extract(tr, scene)))
    assert abs(named["dwell_s"] - 0.6) < 1e-6
