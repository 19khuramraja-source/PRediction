from ff.predict import predict_track
from ff.risk import interaction_events, red_light_events


def _preds(scene, tracks_intents):
    return [(t, i, predict_track(t, i, scene)) for t, i in
            tracks_intents]


def test_red_light_event_fires_with_rationale(scene, fake_track):
    scene.light = "red"
    tr = fake_track(1, "vehicle", (300, 240), (90, 0), accel=0.0)
    events = red_light_events(
        _preds(scene, [(tr, {"run_red": 0.8, "stop": 0.1,
                             "proceed": 0.1})]), scene)
    assert len(events) == 1
    e = events[0]
    assert e["type"] == "red_light_run"
    assert e["ids"] == [1]
    assert e["severity"] == "high"
    assert e["rationale"] and all(isinstance(r, str)
                                  for r in e["rationale"])
    # 8 m at 9 m/s
    assert abs(e["tti_s"] - 0.9) < 0.2


def test_red_light_suppressed_when_braking_hard(scene, fake_track):
    scene.light = "red"
    tr = fake_track(2, "vehicle", (300, 240), (60, 0), accel=-60.0)
    events = red_light_events(
        _preds(scene, [(tr, {"run_red": 0.5, "stop": 0.4,
                             "proceed": 0.1})]), scene)
    assert events == []


def test_interaction_collision_predicted(scene, fake_track):
    scene.light = "red"
    veh = fake_track(1, "vehicle", (300, 240), (90, 0))
    ped = fake_track(3, "person", (425, 265), (0, -15))
    preds = _preds(scene, [
        (veh, {"run_red": 0.9, "proceed": 0.05, "stop": 0.05}),
        (ped, {"cross": 0.9, "wait": 0.05, "walk_away": 0.05})])
    events = interaction_events(preds, scene)
    assert len(events) == 1
    e = events[0]
    assert e["type"] == "collision_predicted"
    assert set(e["ids"]) == {1, 3}
    assert 0 < e["risk"] <= 1
    assert e["tti_s"] > 0
    assert e["severity"] in ("medium", "high", "critical")
    assert e["rationale"]
