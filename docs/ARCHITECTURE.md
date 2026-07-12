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

## T1 — Pedestrian-strike countdown

`ff/risk.py:pedestrian_strike_events` scores every (approaching
vehicle, pedestrian hypothesis) pair on the shared rollout time grid:
each pedestrian rollout step is projected onto the vehicle's swept
path; a conflict point exists where the lateral miss distance is under
`strike_radius_m` and both parties arrive within `sync_window_s` of
each other. The strike is then priced by the vehicle's braking margin
— the decel needed to stop short of the conflict point (`v²/2d`)
against 3.0 m/s² comfortable and 7.5 m/s² maximum braking — and
`confidence = P(vehicle hyp) × P(pedestrian hyp) × braking-margin
deficit`, so a driver who could still stop comfortably raises no
alarm and severity escalates high → critical as `v²/2d` passes the
comfort and max thresholds. Enabled per site via the
`traffic.conflict_prediction` option `pedestrian_strike: true`; events
carry `subtype: "pedestrian_strike"`, a `tti_s` countdown, both track
ids, and rationale strings that name the pedestrian hypothesis and
show the braking arithmetic.

## T2 — Vehicle–vehicle secondary strike

`ff/risk.py:secondary_strike_events` predicts the deadliest
all-lane-running sequence: a stopped or rapidly-slowing vehicle
in-lane and a follower that fails to react. Targets are shared by
`traffic.stopped_vehicle` through `ctx.extras["stopped_vehicles"]`
(state producers now run before `traffic.conflict_prediction` in the
module list), with a track-state fallback when the plugin is not
configured. Per approaching vehicle the test is: same lane (lateral
offset < `lane_half_width_m`, default 1.8 m), no-lane-change evidence
(lateral speed < 0.5 m/s), closing speed against the
bumper-to-bumper gap, and the braking margin `closing²/2·gap` —
severity high past 3.0 m/s² comfortable braking, critical past
7.5 m/s² maximum; a follower already braking harder than required is
suppressed. `make_secondary_clip.py` scripts the scenario (lead car
stops in lane, follower never brakes) and the acceptance test asserts
the `subtype: "secondary_strike"` countdown fires ≥ 2 s before the
scripted impact.

## T3 — Queue-end impact predictor

`traffic.queue` now publishes its state through
`ctx.extras["queue"]` — tail position, tail track id, member ids,
length and count — every frame a line-anchored queue exists, and
`ff/risk.py:queue_end_events` consumes it (no queue, no events). Each
approaching vehicle that is not itself a queue member gets a
time-to-impact countdown against the tail and the decel required to
stop short of it (`closing²/2·gap`, same 3.0/7.5 m/s² severity
ladder and observed-braking suppression as the secondary strike);
events carry `subtype: "queue_end_impact"`. Queue members are
excluded from secondary-strike targeting so one physical situation
raises one alert family. `make_queue_clip.py` scripts two cars
queuing at a red with an approacher that only harsh-brakes at the
last moment; the acceptance test asserts the alert precedes the
scripted harsh-brake moment.

## T4 — Interaction-aware pedestrian rollout

Pedestrian "cross" rollouts in `ff/predict.py` now carry a minimal
social-force repulsion term: `traffic.conflict_prediction` rolls
vehicles out first, shares each vehicle's most probable moving path
through the scene context (`vehicle_paths`, same time grid), and the
pedestrian rollout then holds its step whenever a predicted vehicle
position lies within `ped_yield_radius_m` (config, default 4 m) of
the pedestrian's next position — so crossing hypotheses pause for
oncoming traffic and resume behind it instead of walking through it.
`predict_track`'s contractual signature is unchanged; with no vehicle
paths on the context the rollout is the plain kinematic one (v0.1
`main.py` and unit callers are unaffected). The strike detector's
arrival-time sync window absorbs the yield delay, so T1 pedestrian
strikes still fire; the regression test asserts a yielding "cross"
enters the road measurably later than the no-vehicle baseline.

## T5 — Intent classifier v2 (self-labelled)

`ff/features.py` is the single per-track-frame feature extractor
(speed, accel, signed distance to kerb, distance to stop line,
heading-to-road angle, dwell time, signal state) used identically at
training and inference time: the `core.track_logger` plugin logs
`extract()` output per frame into the event stream (topic
`core.track_state`, persisted by JSONL sinks, invisible to the
console), and the live model path inside `pedestrian_intent` /
`vehicle_intent` calls the same `extract()` — no train/serve skew by
construction. `train_intent.py --events runs/*.jsonl` self-labels the
logged runs (pedestrian: entered the road within N s of the frame;
vehicle: eventually crossed the stop line vs stopped short), trains
one scikit-learn GBM per class with a per-track train/test split, and
writes the pickle plus a model card JSON (features, AUCs, sample and
track counts) alongside it. Sites opt in with
`intent: {model: path.pkl}`; sklearn is an optional extra behind a
lazy import and any load/inference failure falls back to the
heuristic priors — degraded, never crashed.

## T6 — Homography calibration

`calibrate.py` takes ≥ 4 operator-measured image↔ground point pairs,
fits an image-px → ground-metres homography (refusing to write when
the max reprojection error exceeds `--max-err-m`), and stores it as
`scene.homography` in the site YAML. When present, `SceneContext`
computes metric positions (`ground_pos`), metric distances between
image points (`dist_m`) and track speeds (`speed_ms`, finite
difference along the track velocity through the homography) on the
ground plane, so a vehicle deep in a perspective view reads its true
speed. Without a homography every helper reduces to the exact
px_per_m arithmetic used before (a regression test asserts
bit-identical values), and scalar px↔m conversions (`to_m`/`to_px`)
keep using px_per_m — calibrate it to the average ground scale.

## T7 — Eval harness

`eval.py` measures the whole stack offline in one command with zero
downloads: it (re)generates the demo clips if missing, runs the
pipeline, and prints one table per clip — rollout ADE/FDE in metres
(sampled most-probable hypotheses against what each track actually
did, homography-aware via `scene.dist_m`), plus safety-critical alert
precision, recall and median lead time against a per-clip labels JSON
(`eval_labels/*.json`, incidents with onset `t`, `type` and optional
`subtype`). Alert families are grouped by (type, subtype, ids); a
generic `collision_predicted` may match a subtype-pinned label, a
wrong subtype may not. An ETH/UCY adapter behind `--eth-ucy` scores
pedestrian rollouts (ADE/FDE) on standard 4-column or obsmat
annotation files without touching the video pipeline.

## T7b — Plausibility gate on speed-derived alerts

`ff/track.py:speed_plausible` walks a track's recent speed history
(default 0.4 s) and returns False when any consecutive pair implies
an acceleration beyond `max_accel_ms2` (config, default 8 m/s²) —
the signature of a background-subtraction artifact: blob fade-outs
and occlusion merges teleport the centroid, and the Kalman speed
spikes to values no road vehicle can reach. `traffic.speeding` and
`traffic.wrong_way` consult the gate before alerting, which removes
the phantom speeding reading previously seen while a stopping car's
blob was being absorbed into the background. Genuine hard braking
within the same window stays plausible (regression test), and the
teleport case is pinned with a synthetic track driven through the
real tracker.

## T15 — Retrospective accident validation

`ff/datasets/` reads LOCAL folders only (downloads are manual —
layout, sources and licence notes in `docs/DATASETS.md`): the CADP
adapter pairs `videos/*.mp4` with a tolerant parse of
`annotations_CADP.json` (several published annotation shapes; frame
counts converted with annotation-local fps; unparseable onsets become
`None` and are excluded from lead-time statistics), and the TU-DAT
adapter keeps `real/` and `sim/` clips as separate sources. The
pipeline gains a geometry-free mode: with no `scene` config the
whole frame is live carriageway, stop-line/signal logic self-skips,
lane axes come from each follower's own heading (lane-change evidence
from the follower→target line), and the queue anchors on the
observed traffic flow — so pedestrian_strike, secondary_strike,
queue_end and trajectory-convergence physics all run on arbitrary
CCTV clips (`retrodict.py --no-geometry`; YOLO at conf 0.25 /
imgsz 1280 by default; broken container framerates fall back to 30).
`retrodict.py` records, per clip, the first
collision_predicted/red_light_run alert before the annotated onset
(predicted, lead_time_s, subtype, confidence; false alerts on
negatives), and `report.py` aggregates to markdown + JSON — recall,
median/p25/p75 lead time, false-alert rate, subtype breakdown, with
real and simulated footage reported separately and never pooled. CI
runs the whole path on two bundled synthetic clips, so tests need no
downloads.
