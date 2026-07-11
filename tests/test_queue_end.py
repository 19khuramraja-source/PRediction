"""T3 — queue-end impact, exact values from ctx.extras.

Geometry (px_per_m = 10, lane axis +x): queue tail centred 24.4 m
ahead of the approaching vehicle leaves a 20.0 m bumper gap at
10 m/s: tti = 2.0 s, a_req = 10^2/(2*20) = 2.5 m/s^2.
"""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from ff.risk import queue_end_events

ROOT = Path(__file__).resolve().parents[1]


def _events(scene, tracks, queue):
    preds = [(t, {}, []) for t in tracks]
    extras = {} if queue is None else {"queue": queue}
    return queue_end_events(
        preds, SimpleNamespace(scene=scene, extras=extras))


def _queue(tail=(344, 257)):
    return {"tail": tail, "tail_id": 8, "ids": [7, 8],
            "length_m": 12.0, "count": 2}


def test_tti_and_required_decel_exact(scene, fake_track):
    approaching = fake_track(1, "vehicle", (100, 257), (100, 0))
    events = _events(scene, [approaching], _queue())
    assert len(events) == 1
    e = events[0]
    assert e["subtype"] == "queue_end_impact"
    assert e["ids"] == [1, 8]
    assert e["tti_s"] == 2.0
    assert "2.5 m/s^2" in " ".join(e["rationale"])
    assert e["severity"] == "medium"


def test_severity_critical_close_to_tail(scene, fake_track):
    # 5.0 m gap at 10 m/s: a_req = 10.0 m/s^2 > 7.5 max
    approaching = fake_track(1, "vehicle", (100, 257), (100, 0))
    events = _events(scene, [approaching], _queue(tail=(194, 257)))
    assert events[0]["severity"] == "critical"
    assert events[0]["tti_s"] == 0.5


def test_queue_members_and_braking_excluded(scene, fake_track):
    # a vehicle already in the queue is not an approacher
    member = fake_track(7, "vehicle", (100, 257), (100, 0))
    assert _events(scene, [member], _queue()) == []
    # observed braking >= required decel suppresses the alert
    braking = fake_track(1, "vehicle", (100, 257), (100, 0),
                         accel=-30.0)
    assert _events(scene, [braking], _queue()) == []


def test_no_queue_no_events(scene, fake_track):
    approaching = fake_track(1, "vehicle", (100, 257), (100, 0))
    assert _events(scene, [approaching], None) == []


def test_clip_alert_precedes_scripted_harsh_brake(tmp_path):
    """Acceptance: on the synthetic queue clip the alert fires before
    the scripted harsh-brake moment (parsed from generator output)."""
    gen = subprocess.run([sys.executable, "make_queue_clip.py"],
                         cwd=ROOT, check=True, capture_output=True,
                         text=True)
    brake_t = float(
        gen.stdout.split("harsh brake at t=")[1].split("s")[0])
    ev_path = tmp_path / "events.jsonl"
    subprocess.run(
        [sys.executable, "run.py",
         "--config", "configs/traffic_junction.yaml",
         "--video", "queue_clip.mp4",
         "--out", str(tmp_path / "out.mp4"),
         "--events", str(ev_path)],
        cwd=ROOT, check=True, capture_output=True)
    hits = [json.loads(line) for line in ev_path.open()
            if '"queue_end_impact"' in line]
    assert hits, "no queue_end_impact emitted on the demo clip"
    first = min(e["t"] for e in hits)
    assert first < brake_t, \
        f"alert at {first:.2f}s, harsh brake at {brake_t:.2f}s"
    assert all(e["rationale"] for e in hits)
