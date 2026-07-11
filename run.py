"""FutureFrame v0.2 CLI.

  python run.py --config configs/traffic_junction.yaml --video test_clip.mp4
"""
import argparse
import json

import cv2

import ff.modules.traffic  # noqa: F401
import ff.modules.rail     # noqa: F401
from ff.core import Config, EventBus, JsonlSink
from ff.pipeline import Pipeline
from ff.viz import draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="annotated.mp4")
    ap.add_argument("--events", default="events.jsonl")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    bus = EventBus()
    bus.subscribe("*", JsonlSink(args.events))
    printed = set()

    def console(evt):
        key = (evt["topic"], evt.get("track"), evt.get("type"),
               evt.get("subtype"), tuple(evt.get("ids", ())))
        if evt.get("severity") in ("medium", "high", "critical") \
                and key not in printed:
            printed.add(key)
            r = "; ".join(evt.get("rationale", []))
            print(f"[{evt.get('t', 0):6.2f}s] {evt['topic']} "
                  f"sev={evt.get('severity')} :: {r}")
    bus.subscribe("*", console)

    pipe = Pipeline(cfg, bus)
    writer = None

    def on_frame(ctx):
        nonlocal writer
        if writer is None:
            h, w = ctx.frame.shape[:2]
            writer = cv2.VideoWriter(args.out,
                                     cv2.VideoWriter_fourcc(*"mp4v"),
                                     30, (w, h))
        preds = ctx.extras.get("predictions",
                               [(t, {}, []) for t in ctx.tracks])
        recent = [e for e in bus.history[-4:] if e.get("severity")]
        writer.write(draw(ctx.frame, preds, recent, pipe.scene))

    pipe.run_video(args.video, on_frame=on_frame)
    if writer:
        writer.release()
    print(f"\nprocessing: {pipe.fps_processing:.1f} fps | "
          f"events: {len(bus.history)} -> {args.events}")


if __name__ == "__main__":
    main()
