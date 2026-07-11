"""T2 — vehicle-vehicle secondary strike, exact braking margins.

Geometry (px_per_m = 10, lane axis +x): a stopped target and a
follower closing at 10 m/s. Bumper gap = centre gap - 4.4 m vehicle
length, so a target centred 24.4 m ahead leaves exactly a 20.0 m gap:
a_req = 10^2 / (2*20) = 2.5 m/s^2 and tti = 2.0 s.
"""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from ff.risk import secondary_strike_events

ROOT = Path(__file__).resolve().parents[1]


def _events(scene, tracks, extras=None):
    preds = [(t, {}, []) for t in tracks]
    if extras is None:
        return secondary_strike_events(preds, scene)
    ctx = SimpleNamespace(scene=scene, extras=extras)
    return secondary_strike_events(preds, ctx)


def test_braking_margin_exact_values(scene, fake_track):
    follower = fake_track(1, "vehicle", (100, 257), (100, 0))
    target = fake_track(2, "vehicle", (344, 257), (0, 0))
    events = _events(scene, [follower, target])
    assert len(events) == 1
    e = events[0]
    assert e["subtype"] == "secondary_strike"
    assert e["ids"] == [1, 2]
    assert e["tti_s"] == 2.0                    # 20.0 m / 10 m/s
    assert "2.5 m/s^2" in " ".join(e["rationale"])
    assert e["severity"] == "medium"            # 2.5 < 3.0 comfort


def test_severity_escalates_high_then_critical(scene, fake_track):
    # gap 12.5 m -> a_req = 100/25 = 4.0 (> comfort) -> high
    follower = fake_track(1, "vehicle", (100, 257), (100, 0))
    high = _events(scene, [follower,
                           fake_track(2, "vehicle", (269, 257), (0, 0))])
    assert high[0]["severity"] == "high"
    # gap 5.0 m -> a_req = 100/10 = 10.0 (> max) -> critical
    crit = _events(scene, [follower,
                           fake_track(2, "vehicle", (194, 257), (0, 0))])
    assert crit[0]["severity"] == "critical"
    assert "10.0 m/s^2" in " ".join(crit[0]["rationale"])


def test_lane_change_and_offset_suppress(scene, fake_track):
    target = fake_track(2, "vehicle", (344, 257), (0, 0))
    # lateral velocity 0.6 m/s > 0.5 -> lane change under way
    changing = fake_track(1, "vehicle", (100, 257), (100, 6))
    assert _events(scene, [changing, target]) == []
    # lateral offset 1.9 m > 1.8 half lane width -> different lane
    follower = fake_track(1, "vehicle", (100, 257), (100, 0))
    other_lane = fake_track(2, "vehicle", (344, 276), (0, 0))
    assert _events(scene, [follower, other_lane]) == []


def test_braking_follower_suppressed(scene, fake_track):
    # follower already braking at 3 m/s^2 >= required 2.5 m/s^2
    follower = fake_track(1, "vehicle", (100, 257), (100, 0),
                          accel=-30.0)
    target = fake_track(2, "vehicle", (344, 257), (0, 0))
    assert _events(scene, [follower, target]) == []


def test_targets_consumed_from_ctx_extras(scene, fake_track):
    # the plugin-published extras take precedence over track state
    follower = fake_track(1, "vehicle", (100, 257), (100, 0))
    extras = {"stopped_vehicles": [
        {"id": 7, "pos": (344, 257), "along_ms": 0.0}]}
    events = _events(scene, [follower], extras=extras)
    assert len(events) == 1
    assert events[0]["ids"] == [1, 7]
    assert events[0]["tti_s"] == 2.0


def test_clip_alert_leads_scripted_impact_by_2s(tmp_path):
    """Acceptance: on the synthetic clip the alert fires >= 2 s before
    the scripted impact (time parsed from the generator's output)."""
    gen = subprocess.run([sys.executable, "make_secondary_clip.py"],
                         cwd=ROOT, check=True, capture_output=True,
                         text=True)
    impact_t = float(
        gen.stdout.split("impact at t=")[1].split("s")[0])
    ev_path = tmp_path / "events.jsonl"
    subprocess.run(
        [sys.executable, "run.py",
         "--config", "configs/traffic_junction.yaml",
         "--video", "secondary_clip.mp4",
         "--out", str(tmp_path / "out.mp4"),
         "--events", str(ev_path)],
        cwd=ROOT, check=True, capture_output=True)
    strikes = [json.loads(line) for line in ev_path.open()
               if '"secondary_strike"' in line]
    assert strikes, "no secondary_strike emitted on the demo clip"
    first = min(e["t"] for e in strikes)
    assert impact_t - first >= 2.0, \
        f"alert at {first:.2f}s, impact {impact_t:.2f}s"
    assert any(e["severity"] == "critical" for e in strikes)
    assert all(e["rationale"] for e in strikes)
