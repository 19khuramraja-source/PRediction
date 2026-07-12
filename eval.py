"""Offline eval harness (T7).

  python eval.py                    # demo clips, bundled labels
  python eval.py --clip x.mp4 --labels eval_labels/x.json
  python eval.py --eth-ucy path/to/annotations.txt   # ADE/FDE only

Prints one metrics table: rollout ADE/FDE (metres) against the
observed futures, plus event precision / recall / median lead time
against a labels JSON per clip:

  {"incidents": [{"t": 5.76, "type": "collision_predicted",
                  "subtype": "secondary_strike"}]}

Runs on the existing demo clips with zero downloads (clips are
regenerated from the make_*.py scripts when missing).
"""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

import ff.modules.rail     # noqa: F401
import ff.modules.traffic  # noqa: F401
from ff.core import Config, EventBus
from ff.intent import SceneContext
from ff.pipeline import Pipeline
from ff.predict import predict_track

ROOT = Path(__file__).resolve().parent
SCORED_TYPES = ("collision_predicted", "red_light_run")
DEMO = [("test_clip.mp4", "make_test_video.py"),
        ("secondary_clip.mp4", "make_secondary_clip.py"),
        ("queue_clip.mp4", "make_queue_clip.py")]


# -- pipeline capture ---------------------------------------------------
def run_clip(config_path, video, sample_every=5):
    """Run the pipeline once; capture trajectories, rollout samples
    and events."""
    bus = EventBus()
    pipe = Pipeline(Config.load(config_path), bus)
    trajectories, samples = {}, []

    def on_frame(ctx):
        for tr in ctx.tracks:
            trajectories.setdefault(tr.id, []).append((ctx.t, tr.pos))
        if ctx.n % sample_every:
            return
        for tr, _intent, hyps in ctx.extras.get("predictions", []):
            best = max(hyps, key=lambda h: h.prob, default=None)
            if best is not None:
                samples.append({"id": tr.id, "t0": ctx.t,
                                "times": best.times.copy(),
                                "points": best.points.copy()})

    pipe.run_video(video, on_frame=on_frame)
    return trajectories, samples, bus.history, pipe.scene


# -- metrics ------------------------------------------------------------
def ade_fde(samples, trajectories, scene, min_steps=5):
    """Mean ADE/FDE (metres) of sampled rollouts vs what the track
    actually did. Samples whose future is mostly unobserved are
    skipped."""
    ades, fdes = [], []
    for s in samples:
        traj = trajectories.get(s["id"])
        if not traj or len(traj) < 2:
            continue
        ts = np.array([t for t, _ in traj])
        xs = np.array([p[0] for _, p in traj])
        ys = np.array([p[1] for _, p in traj])
        future_t = s["t0"] + s["times"]
        covered = future_t <= ts[-1]
        if covered.sum() < min_steps:
            continue
        ax = np.interp(future_t[covered], ts, xs)
        ay = np.interp(future_t[covered], ts, ys)
        pred = s["points"][covered]
        dists = [scene.dist_m(p, a)
                 for p, a in zip(pred, np.column_stack([ax, ay]))]
        ades.append(float(np.mean(dists)))
        fdes.append(float(dists[-1]))
    if not ades:
        return None, None, 0
    return (float(np.mean(ades)), float(np.mean(fdes)), len(ades))


def event_metrics(events, labels, window_s=10.0, slack_s=0.5):
    """Precision / recall / lead times of safety-critical alerts
    against labelled incidents."""
    incidents = labels.get("incidents", [])
    alerts = [e for e in events
              if e.get("severity") and e.get("type") in SCORED_TYPES]
    groups = {}
    for e in alerts:
        ids = tuple(sorted(e.get("ids", [e.get("track", 0)])))
        groups.setdefault(
            (e["type"], e.get("subtype"), ids), []).append(e)

    def matches(e, gt):
        if e["type"] != gt["type"]:
            return False
        want = gt.get("subtype")
        if want and e.get("subtype") not in (None, want):
            return False
        return gt["t"] - window_s <= e["t"] <= gt["t"] + slack_s

    leads, hit_gt, hit_groups = [], 0, set()
    for gt in incidents:
        first = None
        for key, evts in groups.items():
            for e in evts:
                if matches(e, gt):
                    hit_groups.add(key)
                    if first is None or e["t"] < first:
                        first = e["t"]
        if first is not None:
            hit_gt += 1
            leads.append(gt["t"] - first)
    recall = hit_gt / len(incidents) if incidents else None
    precision = len(hit_groups) / len(groups) if groups else None
    return {"precision": precision, "recall": recall, "leads": leads,
            "n_alert_groups": len(groups),
            "n_incidents": len(incidents)}


# -- ETH/UCY adapter (optional flag; ADE/FDE of the raw predictor) ------
class _Stub:
    label = "person"

    def __init__(self, pos, vel):
        self.id = 0
        self.pos = np.asarray(pos, float)
        self.vel = np.asarray(vel, float)
        self.speed = float(np.linalg.norm(vel))
        self.history = []

    def accel(self):
        return 0.0


def eth_ucy_ade_fde(path, obs=8, horizon_steps=12, dt=0.4):
    """ADE/FDE of pedestrian rollouts on an ETH/UCY-style annotation
    file (whitespace columns; 4-col [frame id x y] or 8-col obsmat)."""
    data = np.loadtxt(path)
    cols = (0, 1, 2, 4) if data.shape[1] >= 8 else (0, 1, 2, 3)
    scene = SceneContext.from_dict({"px_per_m": 1.0})
    ades, fdes = [], []
    for pid in np.unique(data[:, cols[1]]):
        rows = data[data[:, cols[1]] == pid]
        rows = rows[np.argsort(rows[:, cols[0]])]
        pts = rows[:, [cols[2], cols[3]]]
        for s in range(0, len(pts) - obs - horizon_steps + 1, obs):
            hist = pts[s:s + obs]
            fut = pts[s + obs:s + obs + horizon_steps]
            vel = (hist[-1] - hist[-2]) / dt
            stub = _Stub(hist[-1], vel)
            hyp = predict_track(stub, {"cross": 1.0}, scene,
                                horizon=horizon_steps * dt, dt=dt)[0]
            n = min(len(hyp.points), len(fut))
            d = np.linalg.norm(hyp.points[:n] - fut[:n], axis=1)
            ades.append(float(d.mean()))
            fdes.append(float(d[-1]))
    return ((float(np.mean(ades)), float(np.mean(fdes)), len(ades))
            if ades else (None, None, 0))


# -- CLI ----------------------------------------------------------------
def _fmt(v, spec=".2f"):
    return "  n/a" if v is None else format(v, spec)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/traffic_junction.yaml")
    ap.add_argument("--clip", action="append", default=None)
    ap.add_argument("--labels", action="append", default=None)
    ap.add_argument("--eth-ucy", default=None,
                    help="ETH/UCY annotation file: ADE/FDE only")
    args = ap.parse_args(argv)

    if args.eth_ucy:
        ade, fde, n = eth_ucy_ade_fde(args.eth_ucy)
        print(f"ETH/UCY {args.eth_ucy}: ADE {_fmt(ade)} m, "
              f"FDE {_fmt(fde)} m over {n} windows")
        return

    if args.clip:
        clips = args.clip
        labels = args.labels or []
    else:
        clips = []
        for clip, maker in DEMO:
            if not (ROOT / clip).exists():
                subprocess.run([sys.executable, maker], cwd=ROOT,
                               check=True, capture_output=True)
            clips.append(clip)
        labels = [f"eval_labels/{Path(c).stem}.json" for c in clips]

    all_leads = []
    print(f"{'clip':<20} {'ADE(m)':>7} {'FDE(m)':>7} {'n':>4} "
          f"{'prec':>5} {'recall':>6} {'lead(s)':>7}")
    for i, clip in enumerate(clips):
        trajectories, samples, events, scene = run_clip(
            args.config, clip)
        ade, fde, n = ade_fde(samples, trajectories, scene)
        lab_path = labels[i] if i < len(labels) else None
        if lab_path and Path(lab_path).exists():
            with open(lab_path) as f:
                em = event_metrics(events, json.load(f))
        else:
            em = {"precision": None, "recall": None, "leads": []}
        all_leads += em["leads"]
        lead = (statistics.median(em["leads"])
                if em["leads"] else None)
        print(f"{Path(clip).name:<20} {_fmt(ade):>7} {_fmt(fde):>7} "
              f"{n:>4} {_fmt(em['precision']):>5} "
              f"{_fmt(em['recall']):>6} {_fmt(lead):>7}")
    if all_leads:
        print(f"\nmedian lead time over all matched incidents: "
              f"{statistics.median(all_leads):.2f} s")


if __name__ == "__main__":
    main()
