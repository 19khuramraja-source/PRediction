"""REST + dashboard: /health /tracks /events /config /stream.mjpg /

  python -m ff.api --config configs/site.yaml --video cam.mp4
  FF_VIDEO=cam.mp4 FF_CONFIG=configs/site.yaml uvicorn ff.api:app
"""
import argparse
import os
import threading
import time
from pathlib import Path

import cv2
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse

import ff.modules.rail     # noqa: F401 — register plugins
import ff.modules.traffic  # noqa: F401
from .core import Config, EventBus
from .pipeline import Pipeline
from .viz import draw

app = FastAPI(title="FutureFrame")
_state = {"pipe": None, "bus": None, "cfg": None,
          "frame": None, "n": 0}


def _runner(video, cfg, bus):
    pipe = Pipeline(cfg, bus)
    _state["pipe"] = pipe

    def on_frame(ctx):
        preds = ctx.extras.get(
            "predictions", [(t, {}, []) for t in ctx.tracks])
        recent = [e for e in bus.history[-4:] if e.get("severity")]
        _state["frame"] = draw(ctx.frame, preds, recent, pipe.scene)
        _state["n"] = ctx.n

    while True:  # loop the source for demo/file playback
        pipe.run_video(video, on_frame=on_frame)
        time.sleep(0.2)


def start(video=None, config=None):
    video = video or os.environ.get("FF_VIDEO")
    config = config or os.environ.get("FF_CONFIG")
    if not video or not config:
        raise SystemExit("set --video/--config or FF_VIDEO/FF_CONFIG")
    _state["bus"] = EventBus()
    _state["cfg"] = Config.load(config)
    threading.Thread(target=_runner,
                     args=(video, _state["cfg"], _state["bus"]),
                     daemon=True).start()


@app.on_event("startup")
def _auto_start():
    if _state["pipe"] is None and os.environ.get("FF_VIDEO"):
        start()


@app.get("/health")
def health():
    pipe = _state["pipe"]
    return {"status": "ok" if pipe else "starting",
            "processing_fps": round(pipe.fps_processing, 1)
            if pipe else 0.0,
            "frame": _state["n"]}


@app.get("/tracks")
def tracks():
    pipe = _state["pipe"]
    if pipe is None or pipe.tracker is None:
        return []
    scene = pipe.scene
    return [{"id": t.id, "label": t.label,
             "x": round(float(t.pos[0]), 1),
             "y": round(float(t.pos[1]), 1),
             "speed_ms": round(scene.speed_ms(t), 2)}
            for t in pipe.tracker.confirmed()]


@app.get("/events")
def events(topic: str = "", n: int = 50):
    bus = _state["bus"]
    if bus is None:
        return []
    out = [e for e in bus.history if e["topic"].startswith(topic)]
    return list(reversed(out[-n:]))


@app.get("/config")
def config():
    cfg = _state["cfg"]
    return cfg.data if cfg else {}


@app.get("/stream.mjpg")
def stream():
    def gen():
        while True:
            frame = _state["frame"]
            if frame is not None:
                ok, jpg = cv2.imencode(".jpg", frame)
                if ok:
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n"
                           + jpg.tobytes() + b"\r\n")
            time.sleep(1 / 15)
    return StreamingResponse(
        gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/", response_class=HTMLResponse)
def dashboard():
    page = Path(__file__).resolve().parent.parent / "static/index.html"
    return page.read_text() if page.exists() else "<h1>FutureFrame</h1>"


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    start(video=args.video, config=args.config)
    uvicorn.run(app, host=args.host, port=args.port)
