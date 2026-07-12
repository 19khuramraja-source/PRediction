"""T7 — eval harness metric math, exact values."""
import importlib

import numpy as np

ev = importlib.import_module("eval")


def _sample(track_id, t0, speed_px=10.0, n=10):
    times = np.arange(1, n + 1) * 0.1
    points = np.column_stack([100 + speed_px * times,
                              np.full(n, 240.0)])
    return {"id": track_id, "t0": t0, "times": times, "points": points}


def _trajectory(speed_px=10.0, t_end=3.0):
    return [(t, np.array([100 + speed_px * t, 240.0]))
            for t in np.arange(0, t_end, 0.1)]


def test_ade_fde_zero_for_perfect_prediction(scene):
    samples = [_sample(1, t0=0.0)]
    trajectories = {1: _trajectory()}
    ade, fde, n = ev.ade_fde(samples, trajectories, scene)
    assert n == 1
    assert abs(ade) < 1e-9
    assert abs(fde) < 1e-9


def test_ade_fde_constant_offset(scene):
    s = _sample(1, t0=0.0)
    s["points"][:, 1] += 10.0  # 10 px = 1.0 m lateral error everywhere
    ade, fde, n = ev.ade_fde([s], {1: _trajectory()}, scene)
    assert abs(ade - 1.0) < 1e-9
    assert abs(fde - 1.0) < 1e-9


def test_ade_fde_skips_uncovered_futures(scene):
    # trajectory ends at t=0.3: fewer than min_steps covered
    ade, fde, n = ev.ade_fde(
        [_sample(1, t0=0.0)], {1: _trajectory(t_end=0.3)}, scene)
    assert n == 0 and ade is None


def test_event_metrics_recall_lead_and_precision():
    events = [
        {"t": 3.0, "type": "collision_predicted",
         "subtype": "secondary_strike", "ids": [1, 2],
         "severity": "high"},
        {"t": 3.5, "type": "collision_predicted",
         "subtype": "secondary_strike", "ids": [1, 2],
         "severity": "critical"},
        # unrelated alert family fires with no matching incident
        {"t": 1.0, "type": "red_light_run", "ids": [9],
         "severity": "high"},
    ]
    labels = {"incidents": [
        {"t": 5.0, "type": "collision_predicted",
         "subtype": "secondary_strike"}]}
    m = ev.event_metrics(events, labels)
    assert m["recall"] == 1.0
    assert m["leads"] == [2.0]            # 5.0 - first match at 3.0
    assert m["precision"] == 0.5          # 1 of 2 alert groups matched
    assert m["n_alert_groups"] == 2


def test_event_metrics_generic_subtype_matches_pinned_label():
    events = [{"t": 4.0, "type": "collision_predicted", "ids": [1, 2],
               "severity": "medium"}]      # no subtype on the event
    labels = {"incidents": [
        {"t": 5.0, "type": "collision_predicted",
         "subtype": "pedestrian_strike"}]}
    m = ev.event_metrics(events, labels)
    assert m["recall"] == 1.0
    # but a mismatching subtype must NOT match
    events[0]["subtype"] = "secondary_strike"
    m = ev.event_metrics(events, labels)
    assert m["recall"] == 0.0


def test_eth_ucy_adapter_constant_walker(tmp_path):
    # 4-col [frame id x y]: 1.0 m/s along x -> the "cross" rollout
    # walks at max(v, 1.4) m/s, giving a known linear divergence
    rows = [f"{f} 1 {f * 0.4:.2f} 0.0" for f in range(30)]
    path = tmp_path / "ucy.txt"
    path.write_text("\n".join(rows))
    ade, fde, n = ev.eth_ucy_ade_fde(str(path))
    assert n >= 1
    # 0.4 m/s speed floor error * mean(t)=2.6s of 12 steps @0.4s
    assert abs(ade - 0.4 * 2.6) < 0.05
    assert abs(fde - 0.4 * 4.8) < 0.05
