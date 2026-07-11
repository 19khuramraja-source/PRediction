"""T4 — interaction-aware pedestrian rollout.

The "cross" hypothesis must enter the road later when a predicted
vehicle is bearing down on the crossing point than in the no-vehicle
baseline, because the rollout pauses (yields) whenever a vehicle is
predicted within ped_yield_radius_m of the pedestrian's next step.
"""
import numpy as np

from ff.predict import predict_track


def _entry_time(scene, hyp):
    for pt, t in zip(hyp.points, hyp.times):
        if scene.in_road(pt):
            return float(t)
    return float("inf")


def test_cross_enters_road_later_with_vehicle_bearing_down(
        scene, fake_track):
    ped = fake_track(2, "person", (425, 300), (0, -15))
    intent = {"cross": 1.0}
    base = predict_track(ped, intent, scene)[0]

    # vehicle on the same rollout grid, reaching the pedestrian's
    # crossing x at t = 1.0 s (120 px/s along the lane at y=257)
    veh_x = 305.0 + 120.0 * base.times
    scene.vehicle_paths = [np.column_stack(
        [veh_x, np.full(len(base.times), 257.0)])]
    try:
        yielded = predict_track(ped, intent, scene)[0]
    finally:
        scene.vehicle_paths = None

    t_base = _entry_time(scene, base)
    t_yield = _entry_time(scene, yielded)
    assert np.isfinite(t_base)
    assert t_yield >= t_base + 0.2, \
        f"no yield delay: baseline {t_base}s vs {t_yield}s"
    # the yielding pedestrian has made less progress overall
    assert yielded.points[-1][1] > base.points[-1][1]


def test_signature_and_baseline_unchanged_without_vehicles(
        scene, fake_track):
    ped = fake_track(2, "person", (425, 300), (0, -15))
    hyps = predict_track(ped, {"cross": 1.0}, scene,
                         horizon=3.0, dt=0.1)
    assert len(hyps) == 1
    pts = hyps[0].points
    # plain constant-speed kinematic path when no vehicle paths exist
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert np.allclose(steps, steps[0])
