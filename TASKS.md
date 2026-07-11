# TASKS.md — Collision prediction backlog (Codex work queue)

Work top-down. Each task: code + tests + config example + doc paragraph +
demo event visible via `run.py`. Keep `pytest -q` green and `bench.py`
motion path ≥ 60 fps.

## P0 — Collision prediction core

### T1. Pedestrian-strike countdown
For every (approaching vehicle, pedestrian hypothesis) pair, compute the
strike probability and time-to-impact: closing speed along the vehicle path,
lateral offset of the pedestrian hypothesis at the crossing point, vehicle
braking margin (`v²/2a_comfort` vs gap). Emit
`type: "collision_predicted", subtype: "pedestrian_strike"` with `tti_s`,
`confidence`, both track ids, and rationale naming the pedestrian hypothesis
(e.g. "cross road p=0.62") and the braking-margin arithmetic.
- Where: extend `ff/risk.py` (new `pedestrian_strike_events(preds, ctx)`),
  wire into `traffic.conflict_prediction`.
- Accept: on `test_clip.mp4` the runner×crossing-pedestrian conflict emits a
  `pedestrian_strike` with tti within ±0.5 s of hand-computed value; unit
  test with synthetic tracks and exact expected tti.

### T2. Vehicle–vehicle secondary strike
A stopped or rapidly slowing vehicle in-lane + an approaching vehicle:
predict the strike per approaching vehicle — same-lane check (lateral offset
< lane half-width), closing speed, no-lane-change evidence (lateral velocity
≈ 0), required decel vs comfortable/max. Emit `subtype: "secondary_strike"`
with countdown; escalate severity as braking margin passes comfort → max.
- Where: `ff/risk.py` + `traffic.conflict_prediction`; reuse
  `traffic.stopped_vehicle` state via `ctx.extras`.
- Accept: new synthetic clip `make_secondary_clip.py` (car stops lane 1,
  follower doesn't brake) fires `secondary_strike` ≥ 2 s before scripted
  impact; braking-margin unit test.

### T3. Queue-end impact predictor
Consume `traffic.queue` tail position; for each approaching vehicle compute
tti to queue tail and required decel; emit `subtype: "queue_end_impact"`.
- Accept: synthetic queue clip; alert precedes scripted harsh-brake moment.

### T4. Interaction-aware pedestrian rollout
Pedestrian hypotheses currently ignore vehicles. Add a yield/accelerate term
(simple social-force: repulsion from predicted vehicle positions) so
"cross" rollouts bend or pause realistically. Keep `predict_track` signature.
- Accept: with a vehicle bearing down, the "cross" hypothesis shows delayed
  entry vs the no-vehicle baseline (assert in test); ADE improves on the
  eval harness once T7 lands.

## P1 — Learning & calibration

### T5. Intent classifier v2 (self-labelled)
Feature extractor per track-frame (speed, accel, dist-to-kerb/stop-line,
heading-to-road angle, dwell, signal state). Self-labelling from logged
tracks: pedestrian label = entered road within N s; vehicle label =
stopped/ran the line. Train scikit-learn GBM; load behind
`pedestrian_intent`/`vehicle_intent` via config
`intent: {model: path.pkl}` with heuristic fallback.
- Accept: `python train_intent.py --events runs/*.jsonl` produces model;
  AUC report; pipeline runs unchanged with and without model.

### T6. Homography calibration
CLI: operator supplies ≥ 4 image↔ground point pairs → homography stored in
site YAML (`homography: [[...]]`); `SceneContext` uses it for metric
positions/speeds when present, else falls back to `px_per_m`.
- Accept: synthetic test where a known 10 m/s object reads 10 ± 0.5 m/s.

### T7. Eval harness
`eval.py`: ADE/FDE for rollouts vs ground-truth futures; event
precision/recall/lead-time vs a labels JSON per clip. Adapters: folder of
CCTV clips + labels, and ETH/UCY pedestrian format.
- Accept: one command prints a metrics table for the demo clips.

## P2 — API & integrations

### T8. Webhook dispatcher (finish `ff/modules/integrations.py`)
Severity-filtered POST of events to `FF_WEBHOOK_URL`: HMAC-SHA256 signature
header (`X-FF-Signature`, secret `FF_WEBHOOK_SECRET`), retry with backoff
(3 attempts), non-blocking (queue + worker thread), Slack-format option.
- Accept: unit test with a local HTTP server asserting payload + signature;
  demo config `configs/with_webhook.yaml`.

### T9. Live push + auth
WebSocket `/events/live` (fan-out from EventBus); bearer-token auth on all
endpoints via `FF_API_TOKEN` (skip when unset for dev).
- Accept: `wscat`-style test in pytest via `fastapi.testclient`.

### T10. Multi-stream runner
`python -m ff.multirun --sites configs/*.yaml` — one Pipeline per source
(RTSP or file), namespaced events (`site` field), single API.
- Accept: two demo clips run concurrently; `/events?site=` filter works.

### T11. Signal-state ingestion
`POST /signal_state {site, state}` overrides pixel sampling (SPaT-ready).
- Accept: posting `red` flips `run_red` logic in a test.

## P3 — Robustness
T12 ByteTrack-style association (keep Tracker interface) · T13 ONNX/edge
export for the detector · T14 camera-shake compensation (global motion
estimate) — design notes welcome before code.
