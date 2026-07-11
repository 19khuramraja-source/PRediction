# FutureFrame REST API

Base: `http://host:8000`

| Method | Path | Description |
|---|---|---|
| GET | /health | `{status, processing_fps, frame}` |
| GET | /tracks | Current confirmed tracks `[{id,label,x,y,speed_ms}]` |
| GET | /events?topic=&n= | Recent events, newest first. `topic` = prefix filter (e.g. `rail.`) |
| GET | /config | Active site config (JSON) |
| GET | /stream.mjpg | Annotated MJPEG live stream |
| GET | / | Dashboard |

## Event schema
```json
{"topic":"rail.obstruction","ts":1752230423.1,"frame":230,"t":7.67,
 "type":"collision_predicted","track":1,"with_train":5,"tti_s":3.6,
 "severity":"critical",
 "rationale":["vehicle stationary in track corridor 2.8 s",
              "train 5 closing at 7.7 m/s, impact in 3.6 s"]}
```
Common fields: `type`, `severity` (medium|high|critical), `rationale[]`
(always present on alerts — explainability is contractual), optional
`tti_s`, `eta_s`, `confidence`, `risk`.

## Run
```
FF_VIDEO=cam.mp4 FF_CONFIG=configs/site.yaml uvicorn ff.api:app
# or: python -m ff.api --config configs/site.yaml --video cam.mp4
```
