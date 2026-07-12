"""Per-frame loop: frame -> detector -> tracker -> FrameCtx -> plugins.

Plugins run in config order and communicate through ctx.extras (e.g.
traffic.conflict_prediction publishes its rollouts there for viz/API
reuse) and through the EventBus.
"""
import time

import cv2

from .core import PluginRegistry
from .detect import MotionDetector, YoloDetector
from .intent import SceneContext
from .track import Tracker


class FrameCtx:
    """Everything a plugin may need for one frame."""

    __slots__ = ("frame", "n", "t", "tracks", "scene", "extras")

    def __init__(self, frame, n, t, tracks, scene):
        self.frame = frame
        self.n = n
        self.t = t
        self.tracks = tracks
        self.scene = scene
        self.extras = {}


class Pipeline:
    def __init__(self, cfg, bus):
        self.cfg = cfg
        self.bus = bus
        data = cfg.data
        name = data.get("detector", "motion")
        opts = data.get("detector_options") or {}
        self.detector = (YoloDetector(**opts) if name == "yolo"
                         else MotionDetector(**opts))
        self.stride = int(data.get("detect_stride", 1))
        self.scene = SceneContext.from_dict(data.get("scene"))
        self._load_intent_model((data.get("intent") or {}).get("model"))
        self.plugins = [
            PluginRegistry.create(m["name"], m.get("options"), bus)
            for m in data.get("modules", [])]
        self.tracker = None
        self.fps_processing = 0.0
        self.frames = 0

    def _load_intent_model(self, path):
        """T5: learned intent from `intent: {model: path.pkl}` in the
        site YAML. Any failure (missing file, sklearn not installed)
        keeps the heuristic — degraded, never crashed."""
        if not path:
            return
        import pickle
        try:
            with open(path, "rb") as f:
                self.scene.intent_model = pickle.load(f)
            print(f"[ff] intent model loaded: {path}")
        except Exception as exc:
            print(f"[ff] intent model '{path}' unavailable ({exc}); "
                  f"using heuristic intent")

    def _mask_signal(self, dets, pad=6):
        """Drop detections centred on the signal head — its colour
        change reads as motion to a background subtractor."""
        roi = self.scene.light_roi
        if roi is None:
            return dets
        x, y, w, h = roi
        return [d for d in dets
                if not (x - pad <= d.centre[0] <= x + w + pad
                        and y - pad <= d.centre[1] <= y + h + pad)]

    def run_video(self, path, on_frame=None, max_frames=None):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise IOError(f"cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps != fps or fps <= 1.0 or fps > 240.0:
            fps = 30.0  # broken/unstable container metadata (T15)
        dt = 1.0 / fps
        self.tracker = Tracker(dt=dt)
        n, t0 = 0, time.time()
        while True:
            if max_frames is not None and n >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            self.scene.update_light(frame)
            if n % self.stride == 0:
                dets = self._mask_signal(self.detector(frame))
                tracks = self.tracker.step(dets)
            else:
                tracks = self.tracker.coast()
            ctx = FrameCtx(frame, n, n * dt, tracks, self.scene)
            for plugin in self.plugins:
                plugin.process(ctx)
            if on_frame is not None:
                on_frame(ctx)
            n += 1
        cap.release()
        self.frames = n
        elapsed = max(time.time() - t0, 1e-6)
        self.fps_processing = n / elapsed
        return n
