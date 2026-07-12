# FutureFrame v0.2 — Predictive Monitoring & Event Detection Platform

Modular AI platform that analyses existing fixed-camera video to detect,
track and **predict** events in real time — no additional sensing hardware.
One reusable core engine; rail and traffic delivered as interchangeable
plugin modules configured per site in YAML.

## Quickstart
```bash
pip install -r requirements.txt
python make_test_video.py && python make_rail_clip.py     # demo clips

# traffic junction: red-light-run + collision prediction, speed/flow,
# stopped vehicle (incl. predicted stop), wrong-way, queue
python run.py --config configs/traffic_junction.yaml --video test_clip.mp4

# level crossing: train monitor, obstruction + collision countdown,
# restricted-zone incursion (actual + predicted), crowd density
python run.py --config configs/rail_crossing.yaml --video rail_clip.mp4

# dashboard + REST API + live annotated stream
python -m ff.api --config configs/rail_crossing.yaml --video rail_clip.mp4
# open http://localhost:8000

pytest tests/          # unit + clip acceptance tests
python bench.py        # fps per detector
python eval.py         # ADE/FDE + event precision/recall/lead-time

# retrospective accident validation (local datasets, docs/DATASETS.md)
python retrodict.py --no-geometry --out results/retrodict.json
python report.py --results results/retrodict.json

# learned intent (optional): log runs, self-label, train, enable
python train_intent.py --events "runs/*.jsonl" --out models/intent_v2.pkl
#   then in the site YAML:  intent: {model: models/intent_v2.pkl}
```

## What fires on the demo clips (validated)
```
traffic:  [3.00s] red_light_run        — 9.7 m/s, line in 1.5 s, stopping needs 3.2 m/s²
          [4.10s] collision_predicted  — run-red (p .89) × cross (p .80), 2.3 m in 0.8 s
          [4.63s] stop_predicted       — sustained -4.3 m/s² in live lane
rail:     [1.77s] zone_incursion_predicted — pedestrian 2.8 s from 'lineside_north'
          [2.70s] zone_incursion       — pedestrian inside 'lineside_north'
          [5.90s] track_obstruction    — vehicle stationary in corridor
          [7.43s] collision_predicted  — CRITICAL: train closing 7.2 m/s, impact in 3.5 s
```
Every alert carries `severity`, `confidence`/`risk`, and a plain-English
`rationale[]` — explainability is part of the event schema, not a bolt-on.

## Benchmarks (single CPU core, 640×480)
| detector | pipeline fps | notes |
|---|---|---|
| motion (bg-subtraction) | ~180–220 | static cameras; full predict+risk stack |
| yolov8n | ~4 (CPU) | GPU or `detect_stride` for real time |

## Layout
```
ff/core.py       EventBus · Config · PluginRegistry · sinks
ff/pipeline.py   frame → detect → track → plugins
ff/detect.py     YoloDetector | MotionDetector (pluggable)
ff/track.py      Kalman + Hungarian MOT, object permanence for stalled objects
ff/intent.py     scene context + behavioural priors (P(run_red), P(cross)…)
ff/predict.py    multi-hypothesis rollouts with uncertainty cones
ff/risk.py       interaction + red-light events with rationale
ff/modules/      traffic.py (5 plugins) · rail.py (4 plugins)
ff/api.py        FastAPI: /health /tracks /events /config /stream.mjpg /
static/          dashboard
configs/         per-site YAML (geometry, modules, thresholds)
tests/ docs/ docker/ bench.py
```

Docs: `docs/ARCHITECTURE.md` (component + data-flow diagrams, brief→status
mapping), `docs/API.md`, `docs/DEPLOYMENT.md`.

## Extensibility
New domain = one file: subclass `BasePlugin`, register a name, publish
events; add it to a site YAML. Core untouched. Heuristic intent and
kinematic prediction are deliberate v1 stand-ins behind stable interfaces —
the logged tracks + outcomes are the training data for their learned
replacements.
