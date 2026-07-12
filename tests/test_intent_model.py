"""T5 — self-labelling, training plumbing, and model-backed intent
with heuristic fallback."""
import numpy as np
import pytest

from ff.intent import pedestrian_intent, vehicle_intent
from train_intent import build_datasets, parse_records, train_one


def _rows(track, label, seq):
    """seq: (t, in_road, past_line, features)"""
    return [{"topic": "core.track_state", "t": t, "track": track,
             "label": label, "in_road": ir, "past_line": pl,
             "features": f} for t, ir, pl, f in seq]


def test_self_labelling_pedestrian_window():
    f = [0.0] * 7
    rows = _rows(1, "person", [
        (0.0, False, False, f),   # enters at 2.5 -> outside 2.0 window
        (1.0, False, False, f),   # within 3s? 1.5s ahead -> yes
        (2.5, True, False, f),    # in road: not labelled
        (3.0, True, False, f),
    ])
    groups = {("run.jsonl", 1): rows}
    x, y, keys = build_datasets(groups, n_within_s=2.0)["pedestrian"]
    assert y == [0, 1]            # only the two pre-entry frames
    assert len(x) == len(keys) == 2


def test_self_labelling_vehicle_outcome():
    f = [0.0] * 7
    crosser = _rows(1, "vehicle", [(0.0, True, False, f),
                                   (1.0, True, False, f),
                                   (2.0, True, True, f)])
    stopper = _rows(2, "vehicle", [(0.0, True, False, f),
                                   (1.0, True, False, f),
                                   (2.0, True, False, f)])
    groups = {("a", 1): crosser, ("a", 2): stopper}
    x, y, _ = build_datasets(groups)["vehicle"]
    assert sorted(y) == [0, 0, 0, 1, 1]  # pre-line frames only


def test_parse_records_filters_and_orders(tmp_path):
    p = tmp_path / "run.jsonl"
    p.write_text(
        '{"topic":"traffic.queue","t":1.0}\n'
        '{"topic":"core.track_state","t":2.0,"track":1,"label":"person",'
        '"in_road":false,"past_line":false,"features":[0,0,0,0,0,0,0]}\n'
        '{"topic":"core.track_state","t":1.0,"track":1,"label":"person",'
        '"in_road":false,"past_line":false,"features":[0,0,0,0,0,0,0]}\n')
    groups = parse_records([str(p)])
    rows = groups[(str(p), 1)]
    assert [r["t"] for r in rows] == [1.0, 2.0]


def test_trained_model_drives_intent_with_fallback(scene, fake_track):
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    x, y, keys = [], [], []
    # separable toy set: feature[0] (speed toward road) drives entry
    for track in range(24):
        positive = track % 2 == 0
        for _ in range(6):
            f = rng.normal(0, 0.1, 7)
            f[0] = 1.5 if positive else 0.05
            x.append(list(f))
            y.append(1 if positive else 0)
            keys.append(("run", track))
    model, card = train_one(x, y, keys)
    assert model is not None
    assert card["auc_train"] > 0.9

    scene.intent_model = {"pedestrian": model, "vehicle": None,
                          "features": [], "n_within_s": 3.0}
    walker = fake_track(1, "person", (425, 320), (0, -15))   # 1.5 m/s
    stander = fake_track(2, "person", (425, 320), (0, -0.5))
    p_walk = pedestrian_intent(walker, scene)
    p_stand = pedestrian_intent(stander, scene)
    assert p_walk["cross"] > p_stand["cross"]

    # vehicle model absent -> heuristic path unchanged
    scene.light = "red"
    veh = fake_track(3, "vehicle", (300, 240), (90, 0))
    with_model = vehicle_intent(veh, scene)
    scene.intent_model = None
    assert vehicle_intent(veh, scene) == with_model
