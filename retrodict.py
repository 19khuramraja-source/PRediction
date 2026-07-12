"""Retrospective accident validation runner (T15).

Per clip: run the pipeline (default: YOLO at conf 0.25 / imgsz 1280;
geometry-free unless a site --config is given) and record the FIRST
collision_predicted / red_light_run alert BEFORE the annotated
accident onset. Negative (non-accident) clips record whether any
alert fired at all.

  python retrodict.py --no-geometry --out results/retrodict.json
  python retrodict.py --detector motion --cadp-root data/cadp ...

Then aggregate with report.py. Datasets are read from LOCAL folders
only — see docs/DATASETS.md for layout, sources and licences.
"""
import argparse
import json
import time
from pathlib import Path

import yaml

import ff.modules.traffic  # noqa: F401 — register plugins
from ff.core import Config, EventBus
from ff.datasets import cadp_clips, tudat_clips
from ff.pipeline import Pipeline

ALERT_TYPES = ("collision_predicted", "red_light_run")


def clip_config(args, scene) -> dict:
    det_opts = {}
    if args.detector == "yolo":
        det_opts = {"conf": args.conf, "imgsz": args.imgsz}
        if args.model:
            det_opts["model_path"] = args.model
    return {
        "detector": args.detector,
        "detector_options": det_opts,
        "detect_stride": args.stride,
        "scene": scene,
        "modules": [
            {"name": "traffic.stopped_vehicle", "options": {}},
            {"name": "traffic.queue", "options": {}},
            {"name": "traffic.conflict_prediction",
             "options": {"horizon_s": args.horizon,
                         "pedestrian_strike": True,
                         "secondary_strike": True,
                         "queue_end": True}},
        ],
    }


def run_one(clip, cfg) -> dict:
    bus = EventBus()
    pipe = Pipeline(Config(dict(cfg)), bus)
    pipe.run_video(clip.path)
    alerts = [e for e in bus.history
              if e.get("severity") and e.get("type") in ALERT_TYPES]
    rec = {"clip": Path(clip.path).name, "source": clip.source,
           "positive": clip.positive, "onset_s": clip.onset_s,
           "n_alerts": len(alerts),
           "fps_processing": round(pipe.fps_processing, 1)}
    if clip.positive:
        pre = [e for e in alerts
               if clip.onset_s is None or e["t"] < clip.onset_s]
        first = min(pre, key=lambda e: e["t"], default=None)
        if clip.onset_s is None:
            # no annotated onset: cannot score lead time
            rec["predicted"] = None
            rec["note"] = "no annotated onset"
        else:
            rec["predicted"] = first is not None
        if first is not None:
            rec["first_alert_t"] = first["t"]
            rec["subtype"] = first.get("subtype")
            rec["confidence"] = first.get("confidence",
                                          first.get("risk"))
            if clip.onset_s is not None:
                rec["lead_time_s"] = round(
                    clip.onset_s - first["t"], 2)
    else:
        rec["false_alert"] = bool(alerts)
        if alerts:
            rec["first_alert_t"] = min(e["t"] for e in alerts)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadp-root", default="data/cadp")
    ap.add_argument("--tudat-root", default="data/tudat")
    ap.add_argument("--sources", default="cadp,tudat-real,tudat-sim")
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--out", default="results/retrodict.json")
    ap.add_argument("--detector", default="yolo",
                    choices=["yolo", "motion"])
    ap.add_argument("--model", default=None, help="YOLO weights path")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--horizon", type=float, default=3.0)
    ap.add_argument("--config", default=None,
                    help="site YAML for scene geometry")
    ap.add_argument("--no-geometry", action="store_true",
                    help="skip stop-line/signal logic; trajectory "
                         "physics only")
    args = ap.parse_args(argv)

    scene = {}
    if args.config and not args.no_geometry:
        with open(args.config) as f:
            scene = yaml.safe_load(f).get("scene", {}) or {}

    wanted = set(args.sources.split(","))
    clips = [c for c in cadp_clips(args.cadp_root) + tudat_clips(
        args.tudat_root) if c.source in wanted]
    if args.max_clips:
        clips = clips[:args.max_clips]
    if not clips:
        raise SystemExit(
            "no clips found — populate data/ (docs/DATASETS.md) or "
            "pass --cadp-root/--tudat-root")

    cfg = clip_config(args, scene)
    results, t0 = [], time.time()
    for i, clip in enumerate(clips):
        try:
            rec = run_one(clip, cfg)
        except Exception as exc:  # keep the batch going
            rec = {"clip": Path(clip.path).name, "source": clip.source,
                   "positive": clip.positive, "error": str(exc)}
        results.append(rec)
        status = ("predicted" if rec.get("predicted")
                  else "false-alert" if rec.get("false_alert")
                  else rec.get("error", "-"))
        print(f"[{i + 1}/{len(clips)}] {rec['clip']} "
              f"({rec['source']}): {status} "
              f"lead={rec.get('lead_time_s', '-')}s")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": time.strftime("%F %T"),
               "params": {k: v for k, v in vars(args).items()},
               "elapsed_s": round(time.time() - t0, 1),
               "clips": results}
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n{len(results)} clips -> {out}; aggregate with "
          f"'python report.py --results {out}'")


if __name__ == "__main__":
    main()
