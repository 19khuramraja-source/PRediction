from ff.intent import pedestrian_intent, vehicle_intent


def test_vehicle_intent_flags_runner(scene, fake_track):
    scene.light = "red"
    # 8 m from the line at 9 m/s, no braking observed
    tr = fake_track(1, "vehicle", (300, 240), (90, 0), accel=0.0)
    p = vehicle_intent(tr, scene)
    assert set(p) >= {"proceed", "stop", "run_red"}
    assert abs(sum(p.values()) - 1.0) < 1e-6
    assert max(p, key=p.get) == "run_red"
    assert p["run_red"] >= 0.4


def test_vehicle_intent_flags_stopper(scene, fake_track):
    scene.light = "red"
    # braking hard (-6 m/s^2) 8 m from the line
    tr = fake_track(2, "vehicle", (300, 240), (60, 0), accel=-60.0)
    p = vehicle_intent(tr, scene)
    assert max(p, key=p.get) == "stop"


def test_pedestrian_intent_cross_when_walking_toward_road(
        scene, fake_track):
    # below the road, walking up toward it at 1.5 m/s
    tr = fake_track(3, "person", (425, 320), (0, -15))
    p = pedestrian_intent(tr, scene)
    assert set(p) >= {"cross", "wait", "walk_away"}
    assert max(p, key=p.get) == "cross"
