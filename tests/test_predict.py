import numpy as np

from ff.intent import pedestrian_intent, vehicle_intent
from ff.predict import predict_track


def test_vehicle_hypotheses_shapes_and_probs(scene, fake_track):
    scene.light = "red"
    tr = fake_track(1, "vehicle", (300, 240), (90, 0))
    hyps = predict_track(tr, vehicle_intent(tr, scene), scene,
                         horizon=3.0, dt=0.1)
    assert {h.label for h in hyps} == {"proceed", "stop", "run_red"}
    assert abs(sum(h.prob for h in hyps) - 1.0) < 1e-6
    for h in hyps:
        assert h.points.shape == (30, 2)
        assert h.sigma.shape == (30,)
        assert np.all(np.diff(h.times) > 0)
        assert np.all(np.diff(h.sigma) >= 0)  # uncertainty grows


def test_stop_hypothesis_halts_before_line(scene, fake_track):
    scene.light = "red"
    tr = fake_track(1, "vehicle", (300, 240), (60, 0))
    hyps = predict_track(tr, {"stop": 1.0}, scene, horizon=3.0, dt=0.1)
    stop = hyps[0]
    # v^2/2d with v=6 m/s, d=8 m stops exactly at the line (380 px)
    assert stop.points[-1][0] <= 382
    final_step = np.linalg.norm(stop.points[-1] - stop.points[-5])
    assert final_step < 2  # effectively at rest


def test_pedestrian_cross_heads_into_road(scene, fake_track):
    tr = fake_track(3, "person", (425, 320), (0, -15))
    hyps = predict_track(tr, pedestrian_intent(tr, scene), scene,
                         horizon=3.0, dt=0.1)
    cross = next(h for h in hyps if h.label == "cross")
    assert any(scene.in_road(p) for p in cross.points)
