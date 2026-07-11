# FutureFrame v0.2 — Architecture

Modular, event-driven platform for predictive monitoring on fixed-camera
video. One core engine; operational domains (rail, traffic) are plugin sets
configured per site in YAML. Hardware-agnostic: any RTSP/file/archived
source OpenCV can read.

## Component diagram

```
                       ┌───────────────────────────────────────────┐
                       │                 ff.core                   │
                       │  EventBus · Config · PluginRegistry       │
                       └────────────▲──────────────▲───────────────┘
                                    │ events       │ register/create
┌──────────┐   frames   ┌───────────┴───────────┐  │
│ video    ├───────────►│      ff.pipeline      │  │
│ source   │            │  detect → track → ctx │  │
└──────────┘            └───────────┬───────────┘  │
                          FrameCtx  │ (tracks, scene, extras)
              ┌─────────────────────┼──────────────────────┐
              ▼                     ▼                      ▼
   ┌────────────────┐    ┌──────────────────┐    ┌──────────────────┐
   │ ff.modules.    │    │ ff.modules.rail  │    │  (your domain    │
   │ traffic        │    │ train_monitor    │    │   module here)   │
   │ conflict_pred  │    │ obstruction      │    └──────────────────┘
   │ speed_flow     │    │ restricted_zone  │
   │ stopped_vehicle│    │ crowd_density    │
   │ wrong_way,queue│    └──────────────────┘
   └────────────────┘
              │ publish(topic, payload)
              ▼
        ┌───────────┐   subscribe   ┌──────────────┬──────────────┐
        │ EventBus  ├──────────────►│ JSONL sink   │ ff.api        │
        └───────────┘               │ console sink │ REST+MJPEG+UI │
                                    └──────────────┴──────────────┘
```

## Data flow (per frame)

```
frame ─► detector (yolo | motion) ─► Detections
      ─► Tracker (Kalman + Hungarian, object permanence) ─► Tracks
      ─► SceneContext.update_light(frame) ─► signal state
      ─► FrameCtx{frame, t, tracks, scene, extras}
      ─► plugin[0..n].process(ctx)          # order = config order
             ├─ traffic.conflict_prediction writes ctx.extras.predictions
             │      (multi-hypothesis rollouts, reused by viz/API)
             └─ each plugin → bus.publish(topic, {type, severity,
                                    rationale[], tti_s?, confidence?, ...})
      ─► sinks (JSONL, console, API ring buffer, dashboard)
```

## Layers ↔ brief mapping

| Brief requirement | Where | Status |
|---|---|---|
| Real-time detection + MOT | ff/detect.py, ff/track.py | done (YOLO + fallback; SORT-like Kalman/Hungarian, object permanence) |
| Motion/trajectory estimation | ff/track.py (Kalman), ff/predict.py | done |
| Behaviour recognition | ff/intent.py | done (heuristic priors; learned-model swap path documented) |
| Short-term movement prediction | ff/predict.py | done (multi-hypothesis kinematic rollouts + uncertainty) |
| Abnormal/hazard event detection | plugin sets | done (9 plugins) |
| Confidence per prediction | Hypothesis.prob, event confidence/risk | done |
| Low latency, edge/cloud | bench.py; stride coasting; Docker | done (≈100 fps CPU motion path; YOLO needs GPU for real time) |
| Plugin analytics engine | ff/core.PluginRegistry | done |
| Event-driven architecture | ff/core.EventBus | done |
| REST API | ff/api.py | done |
| Config management | YAML per site, ff/core.Config | done |
| Logging/diagnostics | JSONL sink, /health | done (structured logs: basic) |
| Model version mgmt | detector_options.model_path | stub (registry/rollback: roadmap) |
| Automated testing | tests/ (pytest, 11 tests) | done |
| Containerised deployment | docker/Dockerfile | done |
| GPU acceleration | ultralytics device option | pass-through (untested here) |
| Dashboard | static/index.html + /stream.mjpg | done (single-page v1) |
| Multi-camera train tracking | — | roadmap (cross-camera re-ID) |
| Train arrival/dwell | rail.train_monitor | done (single-view heuristic) |
| Travel time between sites | — | roadmap (needs multi-camera + clock sync) |

## Extending to a new domain

1. Create `ff/modules/<domain>.py`; subclass `BasePlugin`, decorate with
   `@PluginRegistry.register("<domain>.<name>")`, implement `process(ctx)`.
2. Publish events with `self.emit(...)` (debounced) or `bus.publish(...)`.
3. Add the module and options to the site YAML. No core changes required.

## Known limitations

Static cameras only (no ego-motion compensation); pixel-space geometry
(homography calibration recommended for metric accuracy); heuristic intent
priors; single-view; signal state from pixel sampling (use SPaT/interlocking
feeds in production); MOG2 fallback classifier is crude — use YOLO on real
footage.
