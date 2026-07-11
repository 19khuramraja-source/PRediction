"""FutureFrame v0.1 — predictive motion pipeline.

Usage:
  python main.py --video input.mp4 --scene scene.json --out annotated.mp4 \
      --detector yolo --horizon 3.0

Emits an annotated video plus events.jsonl (one risk event per line,
timestamped, with rationale) — the same event schema the Phase 10 API
would serve."""
import argparse
import json
import time

import cv2

from ff.detect import YoloDetector, MotionDetector
from ff.track import Tracker
from ff.intent import SceneContext, vehicle_intent, pedestrian_intent
from ff.predict import predict_track
from ff.risk import interaction_events, red_light_events
from ff.viz import draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--scene", required=True, help="scene context JSON")
    ap.add_argument("--out", default="annotated.mp4")
    ap.add_argument("--events", default="events.jsonl")
    ap.add_argument("--detector", choices=["yolo", "motion"], default="yolo")
    ap.add_argument("--horizon", type=float, default=3.0)
    ap.add_argument("--stride", type=int, default=1,
                    help="run detector every N frames (tracker coasts between)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dt = 1.0 / fps

    detector = YoloDetector() if args.detector == "yolo" else MotionDetector()
    tracker = Tracker(dt=dt)
    ctx = SceneContext.from_json(args.scene)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (w, h))
    ev_file = open(args.events, "w")

    n, t0, seen = 0, time.time(), set()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ctx.update_light(frame)
        dets = detector(frame) if n % args.stride == 0 else []
        tracks = tracker.step(dets) if dets or n % args.stride == 0 \
            else [t for t in tracker.tracks if t.hits >= tracker.min_hits]

        predictions = []
        for t in tracks:
            intent = vehicle_intent(t, ctx) if t.label == "vehicle" \
                else pedestrian_intent(t, ctx)
            hyps = predict_track(t, intent, ctx, horizon=args.horizon, dt=0.1)
            predictions.append((t, intent, hyps))

        events = red_light_events(predictions, ctx) + \
            interaction_events(predictions, ctx)
        for e in events:
            key = (e["type"], tuple(e["ids"]))
            e_out = {"frame": n, "t_s": round(n * dt, 2), **e}
            ev_file.write(json.dumps(e_out) + "\n")
            if key not in seen:
                seen.add(key)
                print(f"[{n * dt:6.2f}s] {e['type']} ids={e['ids']} "
                      f"risk={e['risk']:.0%} :: {'; '.join(e['rationale'])}")

        writer.write(draw(frame, predictions, events, ctx))
        n += 1

    cap.release()
    writer.release()
    ev_file.close()
    el = time.time() - t0
    print(f"\n{n} frames in {el:.1f}s -> {n / el:.1f} fps processing "
          f"({fps:.0f} fps source)")


if __name__ == "__main__":
    main()
