# AGENTS.md — FutureFrame (pedestrian prediction focus)

You are working on FutureFrame, a modular platform that predicts accidents
from fixed-camera video. Current mission: **collision prediction** — both
**pedestrian strikes** and **vehicle–vehicle collisions** (secondary strikes
on stopped vehicles, queue-end impacts, junction conflicts) — predicted
seconds before impact with a time-to-impact countdown.
Read `docs/ARCHITECTURE.md` first, then `TASKS.md` for the backlog.

## Setup & commands
```bash
pip install -r requirements.txt        # ultralytics optional (yolo detector)
python make_test_video.py && python make_rail_clip.py   # synthetic clips
pytest tests/ -q                       # must stay green — 13 tests at handoff
python run.py --config configs/traffic_junction.yaml --video test_clip.mp4
python -m ff.api --config configs/traffic_junction.yaml --video test_clip.mp4
python bench.py                        # fps regression check
```

## Architecture in one paragraph
`ff/pipeline.py` runs frame → detector (`ff/detect.py`) → tracker
(`ff/track.py`, Kalman+Hungarian with object permanence) → `FrameCtx` →
plugins. Plugins live in `ff/modules/`, register via
`@PluginRegistry.register("name")`, and publish events on the `EventBus`
(`ff/core.py`). Pedestrian logic: intent priors in `ff/intent.py`
(`pedestrian_intent`), multi-hypothesis rollouts in `ff/predict.py`,
vehicle–pedestrian conflict scoring in `ff/risk.py`, orchestrated by the
`traffic.conflict_prediction` plugin. REST/dashboard: `ff/api.py`.

## Invariants — do not break
1. **Event schema is contractual** (`docs/API_CONTRACT.md`). Every alert MUST
   carry `type`, `severity`, and a non-empty plain-English `rationale[]`.
   Additive changes only.
2. **Public interfaces stay stable**: `predict_track(track, intent, ctx,
   horizon, dt) -> [Hypothesis]`, `pedestrian_intent(track, ctx) -> dict`,
   plugin `process(ctx)`, `EventBus.publish(topic, payload)`. Improve the
   internals, keep the signatures.
3. **Tests green before every commit**; add tests for every new behaviour.
   Physics claims (TTI, braking margins) need a unit test with hand-computed
   expected values.
4. **No new hard dependencies in the core path.** Heavy deps (torch etc.)
   must be optional extras behind lazy imports; the motion-detector CPU path
   must keep running with base requirements only.
5. **Benchmark discipline**: `python bench.py` motion path must stay ≥ 60 fps
   on the reference clip. If a change costs fps, gate it behind config.
6. **Secrets via env only** — see `.env.example`. Never commit keys.
7. Keep rationale strings human-readable; they are shown to control-room
   operators and read by investigators.

## Style
Python 3.11+, PEP8, ≤ 79 cols to match existing files, docstrings explain
*why*, type hints on new public functions. Prefer numpy vectorisation in
per-frame loops. Config-tunable thresholds — no magic numbers in plugins.

## Definition of done for any task
Code + tests + config example + one paragraph in the relevant doc + demo
event visible via `run.py` on a synthetic or provided clip.
