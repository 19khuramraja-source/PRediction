# API_CONTRACT.md — stable interfaces

Additive changes only. Renaming/removing any field or endpoint below is a
breaking change and requires explicit sign-off.

## 1. Event schema (bus, JSONL, REST, webhooks)
Required on every alert:
```json
{
  "topic": "traffic.collision_predicted",
  "ts": 1752230423.10,          // wall clock, s
  "frame": 230, "t": 7.67,      // video frame index, video time s
  "type": "collision_predicted",
  "severity": "medium|high|critical",
  "rationale": ["plain-English reason", "..."]   // never empty
}
```
Optional, reserved meanings: `subtype` ("pedestrian_strike" |
"secondary_strike" | "queue_end_impact" | ...), `tti_s`, `eta_s`,
`confidence` (0–1), `risk` (0–1), `ids` [trackIds] or `track` (single),
`labels`, `site`, `zone`, `with_train`.

Topic namespace: `<module>.<event>` — `traffic.*`, `rail.*`,
`integrations.*`. New domains add a namespace; they do not reuse others.

## 2. REST (ff/api.py)
```
GET /health   -> {status, processing_fps, frame}
GET /tracks   -> [{id,label,x,y,speed_ms}]
GET /events?topic=&n=   (newest first; topic = prefix filter)
GET /config   -> active site YAML as JSON
GET /stream.mjpg        (multipart/x-mixed-replace)
GET /         -> dashboard
```
Planned additive (T9–T11): `WS /events/live`, `POST /signal_state`,
`?site=` filters, bearer auth via `FF_API_TOKEN` (absent env = auth off).

## 3. Python interfaces
```python
predict_track(track, intent: dict, ctx, horizon=3.0, dt=0.1) -> list[Hypothesis]
# Hypothesis: label, prob, points (N,2), sigma (N,), times (N,)
pedestrian_intent(track, ctx) -> dict   # keys incl. cross/wait/walk_away
vehicle_intent(track, ctx) -> dict      # keys incl. proceed/stop/run_red
Plugin.process(ctx: FrameCtx) -> None   # publish via self.emit / bus
EventBus.publish(topic, payload) / subscribe(topic|"*", fn)
Tracker.step(detections) -> confirmed tracks (id, label, pos, vel, speed,
                                              accel(), box, history)
```

## 4. Webhook payload (T8)
POST `FF_WEBHOOK_URL`, JSON body = event object above, headers:
`Content-Type: application/json`, `X-FF-Signature: hex(hmac_sha256(secret,
raw_body))`, `X-FF-Event: <topic>`. Receiver must tolerate unknown fields.

## 5. Config (YAML per site)
Top-level keys: `site`, `detector` (yolo|motion), `detector_options`,
`detect_stride`, `scene{road_polygon, crossing_zone, stop_line,
approach_dir, light_roi, px_per_m, homography?}`, `modules[{name,
options}]`, `intent{model?}`. Unknown keys are ignored (forward-compat).

## 6. Environment variables
See `.env.example`. All optional; absence = feature off, never a crash.
