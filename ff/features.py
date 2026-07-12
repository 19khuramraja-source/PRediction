"""Shared per-track-frame feature extractor (T5).

ONE implementation used identically at training and inference time:
the core.track_logger plugin logs extract() output per frame, and the
learned intent models inside pedestrian_intent / vehicle_intent call
the same extract() live — so there is no train/serve skew by
construction. No sklearn import here; this module stays in the core
path.
"""
import cv2
import numpy as np

FEATURES = [
    "speed_ms",            # scalar speed
    "accel_ms2",           # along-track acceleration
    "dist_to_kerb_m",      # signed distance to road edge (+ inside)
    "dist_to_stop_line_m",  # along approach_dir; NO_LINE if no line
    "heading_to_road_deg",  # angle between velocity and approach_dir
    "dwell_s",             # how long currently (nearly) stationary
    "signal_red",          # 1.0 while the signal reads red
]
NO_LINE = 99.0
STILL_MS = 0.5


def _dist_to_kerb_m(pos, scene):
    if scene.road_polygon is None:
        return 0.0
    d = cv2.pointPolygonTest(
        scene.road_polygon.astype(np.float32),
        (float(pos[0]), float(pos[1])), True)
    return float(d) / scene.px_per_m


def _heading_to_road_deg(track, scene):
    v = np.asarray(track.vel, float)
    speed = float(np.linalg.norm(v))
    if speed / scene.px_per_m < 0.05:
        return 90.0  # heading undefined at rest — neutral value
    cosang = float(np.dot(v / speed, scene.approach_dir))
    return float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))


def _dwell_s(track, scene):
    """Seconds the track has currently been below STILL_MS."""
    hist = getattr(track, "history", None)
    if not hist:
        return 0.0
    still_px = scene.to_px(STILL_MS)
    t_last = hist[-1][0]
    t_moving = None
    for t, _pos, v_px in reversed(hist):
        if v_px >= still_px:
            t_moving = t
            break
    if t_moving is None:
        t_moving = hist[0][0]  # never seen moving
    return float(t_last - t_moving)


def extract(track, scene) -> np.ndarray:
    """Feature vector for one track at the current frame.

    Order and length are pinned by FEATURES — training data, model
    card and live inference all reference the same list.
    """
    d_line = scene.stop_line_dist(track.pos)
    return np.array([
        scene.speed_ms(track),
        track.accel() / scene.px_per_m,
        _dist_to_kerb_m(track.pos, scene),
        scene.to_m(d_line) if d_line is not None else NO_LINE,
        _heading_to_road_deg(track, scene),
        _dwell_s(track, scene),
        1.0 if scene.light == "red" else 0.0,
    ])
