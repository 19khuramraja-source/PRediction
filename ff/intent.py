"""Scene context + behavioural intent priors.

The intent functions return probability dicts (heuristic v1 — a
deliberate stand-in behind a stable interface; TASKS T5 swaps in a
learned model). Keys are contractual: vehicles get proceed/stop/run_red,
pedestrians get cross/wait/walk_away.
"""
import json

import cv2
import numpy as np

A_COMFORT = 3.0  # m/s^2 comfortable service braking
A_MAX = 7.5      # m/s^2 emergency braking on dry tarmac


class SceneContext:
    """Per-site geometry + live signal state, all in pixel space with a
    px_per_m scale (fit a homography for metric accuracy — TASKS T6)."""

    def __init__(self, road_polygon=None, crossing_zone=None,
                 stop_line=None, approach_dir=(1, 0), light_roi=None,
                 px_per_m=10.0, homography=None, **extra):
        self.road_polygon = (np.array(road_polygon, float)
                             if road_polygon is not None else None)
        self.crossing_zone = (np.array(crossing_zone, float)
                              if crossing_zone is not None else None)
        self.stop_line = (np.array(stop_line, float)
                          if stop_line is not None else None)
        d = np.array(approach_dir, float)
        self.approach_dir = d / (np.linalg.norm(d) or 1.0)
        self.light_roi = light_roi
        self.px_per_m = float(px_per_m)
        # T6: image->ground homography (3x3, px -> metres). When
        # present, metric positions and speeds use it; scalar px<->m
        # conversions keep px_per_m (calibrate it to the average
        # scale). None = px_per_m everywhere (bit-identical to the
        # uncalibrated behaviour).
        self.homography = homography
        self.H = (np.array(homography, float)
                  if homography is not None else None)
        self.extra = extra
        self.light = "unknown"
        # learned intent models (T5), loaded by Pipeline from the site
        # YAML `intent: {model: path.pkl}`; None = heuristic intent
        self.intent_model = None
        # set per frame by traffic.conflict_prediction (T4): predicted
        # vehicle paths for interaction-aware pedestrian rollouts
        self.vehicle_paths = None
        self.ped_yield_radius_m = float(
            extra.get("ped_yield_radius_m", 4.0))

    @classmethod
    def from_dict(cls, d):
        return cls(**(d or {}))

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    # -- units ----------------------------------------------------------
    def to_m(self, px):
        return float(px) / self.px_per_m

    def to_px(self, m):
        return float(m) * self.px_per_m

    def ground_pos(self, pt):
        """Metric ground-plane position of an image point."""
        if self.H is None:
            return np.asarray(pt, float) / self.px_per_m
        v = self.H @ np.array([pt[0], pt[1], 1.0])
        return v[:2] / v[2]

    def dist_m(self, p1, p2):
        """Metric distance between two image points."""
        if self.H is None:
            return float(np.linalg.norm(
                np.asarray(p1, float) - np.asarray(p2, float))
                / self.px_per_m)
        return float(np.linalg.norm(
            self.ground_pos(p1) - self.ground_pos(p2)))

    def speed_ms(self, track, eps_s=0.2):
        if self.H is None:
            return track.speed / self.px_per_m
        # local ground-plane speed: finite difference along the
        # track's velocity through the homography
        p2 = track.pos + track.vel * eps_s
        return self.dist_m(track.pos, p2) / eps_s

    # -- geometry -------------------------------------------------------
    @staticmethod
    def _inside(poly, pt):
        if poly is None:
            return False
        return cv2.pointPolygonTest(
            poly.astype(np.float32), (float(pt[0]), float(pt[1])),
            False) >= 0

    def in_road(self, pt):
        # geometry-free mode (T15): with no road polygon the whole
        # frame is treated as live carriageway
        if self.road_polygon is None:
            return True
        return self._inside(self.road_polygon, pt)

    def in_crossing(self, pt):
        return self._inside(self.crossing_zone, pt)

    def road_centroid(self):
        if self.road_polygon is None:
            return np.zeros(2)
        return self.road_polygon.mean(axis=0)

    def stop_line_dist(self, pt):
        """Distance (px) from pt to the stop line along approach_dir;
        positive = line still ahead. None if the site has no line."""
        if self.stop_line is None:
            return None
        centre = self.stop_line.mean(axis=0)
        return float(np.dot(centre - np.asarray(pt, float),
                            self.approach_dir))

    # -- signal state ---------------------------------------------------
    def update_light(self, frame):
        """Classify the signal head by pixel sampling (replace with a
        SPaT/controller feed in production — TASKS T11)."""
        if self.light_roi is None:
            return self.light
        x, y, w, h = self.light_roi
        roi = frame[y:y + h, x:x + w]
        if roi.size == 0:
            return self.light
        b, g, r = roi.reshape(-1, 3).mean(axis=0)
        if r > 80 and r > 1.25 * g:
            self.light = "red"
        elif g > 80 and g > 1.25 * r:
            self.light = "green"
        return self.light


def _model_prob(track, ctx, kind):
    """P(positive class) from the learned model, or None to fall back
    to the heuristic (no model configured, sklearn missing, or any
    inference failure — degraded, never crashed)."""
    model = getattr(ctx, "intent_model", None)
    if not model:
        return None
    est = model.get(kind)
    if est is None:
        return None
    try:
        from .features import extract
        x = extract(track, ctx).reshape(1, -1)
        return float(est.predict_proba(x)[0, 1])
    except Exception:
        return None


def vehicle_intent(track, ctx) -> dict:
    """P(proceed | stop | run_red) for one vehicle track."""
    v = ctx.speed_ms(track)
    a = track.accel() / ctx.px_per_m
    d_line = ctx.stop_line_dist(track.pos)
    approaching = float(np.dot(track.vel, ctx.approach_dir)) > 0
    scores = {"proceed": 1.0, "stop": 0.1, "run_red": 0.02}

    if (ctx.light == "red" and approaching and d_line is not None
            and d_line > 3.0 and v > 1.0):
        d = ctx.to_m(d_line)
        a_req = v * v / (2 * d)
        t_line = d / v
        braking = a < -0.7
        p_go = _model_prob(track, ctx, "vehicle")
        if p_go is not None:
            # learned P(crosses the line) replaces the heuristic in
            # the red-approach decision zone only
            scores = {"run_red": 0.05 + 0.9 * p_go,
                      "stop": 0.05 + 0.9 * (1.0 - p_go),
                      "proceed": 0.05}
        elif braking:
            scores["stop"] = 2.0 + min(-a / max(a_req, 0.3), 2.0)
            scores["run_red"] = 0.1
            scores["proceed"] = 0.2
        else:
            # unbraked toward a red: commitment grows with the decel a
            # stop would now need, and with proximity to the line
            commit = (max(0.0, a_req / A_COMFORT - 0.25)
                      + max(0.0, 1.5 - t_line) * 0.5)
            scores["run_red"] = 0.3 + commit
            scores["stop"] = max(0.2, 1.2 - a_req / A_COMFORT)
            scores["proceed"] = 0.3
    total = sum(scores.values())
    return {k: s / total for k, s in scores.items()}


def pedestrian_intent(track, ctx) -> dict:
    """P(cross | wait | walk_away) for one person track."""
    v = ctx.speed_ms(track)
    if ctx.road_polygon is None:
        # geometry-free (T15): no kerb to reason about — motion is
        # the only signal
        if v > 0.3:
            scores = {"cross": 0.5 + min(v * 0.05, 0.3),
                      "wait": 0.3, "walk_away": 0.2}
        else:
            scores = {"wait": 0.6, "cross": 0.3, "walk_away": 0.1}
    elif ctx.in_road(track.pos):
        scores = {"cross": 0.8, "wait": 0.15, "walk_away": 0.05}
    else:
        to_road = ctx.road_centroid() - track.pos
        toward = float(np.dot(track.vel, to_road)) > 0
        p_cross = _model_prob(track, ctx, "pedestrian")
        if p_cross is not None:
            # learned P(enters the road within N s); the remaining
            # mass splits by observed motion direction
            rest = 1.0 - p_cross
            if v > 0.3 and not toward:
                scores = {"cross": p_cross, "walk_away": rest * 0.75,
                          "wait": rest * 0.25}
            else:
                scores = {"cross": p_cross, "wait": rest * 0.75,
                          "walk_away": rest * 0.25}
        elif v > 0.3 and toward:
            scores = {"cross": 0.6 + min(v * 0.1, 0.2),
                      "wait": 0.25, "walk_away": 0.1}
        elif v > 0.3:
            scores = {"walk_away": 0.7, "wait": 0.2, "cross": 0.1}
        else:
            scores = {"wait": 0.55, "cross": 0.35, "walk_away": 0.10}
    total = sum(scores.values())
    return {k: s / total for k, s in scores.items()}
