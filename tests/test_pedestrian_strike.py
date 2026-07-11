"""T1 — pedestrian-strike countdown, hand-computed physics.

Geometry (px_per_m = 10): vehicle drives +x along y=240; pedestrian
walks up (-y) at x=120, i.e. straight across the vehicle's path.
"""
from ff.predict import predict_track
from ff.risk import pedestrian_strike_events


def _strike(scene, veh, ped):
    preds = [
        (veh, {"run_red": 1.0},
         predict_track(veh, {"run_red": 1.0}, scene)),
        (ped, {"cross": 1.0},
         predict_track(ped, {"cross": 1.0}, scene)),
    ]
    return pedestrian_strike_events(preds, scene)


def test_tti_matches_hand_computed_value(scene, fake_track):
    # vehicle: 12 m/s, reaches the conflict point (120, 240) at
    # t = 120 px / 120 px/s = 1.0 s exactly. d = 12.0 m, so the
    # required decel is v^2/2d = 12^2 / 24 = 6.0 m/s^2.
    veh = fake_track(1, "vehicle", (0, 240), (120, 0))
    # pedestrian: 1.5 m/s up from (120, 270), on the path at t = 2.0 s
    ped = fake_track(2, "person", (120, 270), (0, -15))
    events = _strike(scene, veh, ped)
    assert len(events) == 1
    e = events[0]
    assert e["type"] == "collision_predicted"
    assert e["subtype"] == "pedestrian_strike"
    assert e["ids"] == [1, 2]
    assert abs(e["tti_s"] - 1.0) <= 0.2
    # confidence = 1.0 x 1.0 x deficit, deficit = (6-3)/(7.5-3) = 2/3
    assert abs(e["confidence"] - 0.67) <= 0.03
    assert e["severity"] == "high"  # 3.0 < 6.0 m/s^2 <= 7.5
    text = " ".join(e["rationale"])
    assert "'cross'" in text          # names the pedestrian hypothesis
    assert "6.0 m/s^2" in text        # shows the braking arithmetic
    assert "v^2/2d" in text


def test_comfortable_stop_raises_no_alarm(scene, fake_track):
    # same geometry at 6 m/s: a_req = 6^2/24 = 1.5 m/s^2 < comfort,
    # so the braking-margin deficit (and confidence) is zero
    veh = fake_track(1, "vehicle", (0, 240), (60, 0))
    ped = fake_track(2, "person", (120, 270), (0, -15))
    assert _strike(scene, veh, ped) == []


def test_beyond_max_braking_is_critical(scene, fake_track):
    # 15 m/s, 12 m out: a_req = 15^2/24 = 9.4 m/s^2 > 7.5 max
    veh = fake_track(1, "vehicle", (0, 240), (150, 0))
    ped = fake_track(2, "person", (120, 255), (0, -15))
    events = _strike(scene, veh, ped)
    assert len(events) == 1
    assert events[0]["severity"] == "critical"
    assert abs(events[0]["confidence"] - 1.0) <= 0.01
