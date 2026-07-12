"""SORT-like multi-object tracker.

Constant-velocity Kalman filter per track, Hungarian assignment on
centre distance, and object permanence: a stalled object that the
background model swallows (no detections) keeps its track alive, pinned
at its last position — essential for stopped-vehicle and obstruction
logic downstream.
"""
import itertools
from collections import Counter, deque

import numpy as np
from scipy.optimize import linear_sum_assignment


class Track:
    _ids = itertools.count(1)

    def __init__(self, det, dt):
        self.id = next(Track._ids)
        # area-weighted vote — clipped slivers on frame entry and
        # fading fragments on exit are small and often misclassified
        self._label_votes = Counter({det.label: det.box[2] * det.box[3]})
        self.label = det.label
        self.dt = dt
        cx, cy = det.centre
        self.x = np.array([cx, cy, 0.0, 0.0])  # [x, y, vx, vy]
        self.P = np.diag([16.0, 16.0, 400.0, 400.0])
        self.box = det.box
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.t = 0.0
        # (t, pos, speed) ring — feeds accel() and downstream features
        self.history = deque(maxlen=120)
        # measured (not predicted) positions — permanence decisions
        # must not look at coasted state
        self.meas = deque(maxlen=40)
        # latched while seen: fading blobs drift at the moment of loss,
        # so "was stationary" must be decided before the loss
        self.stalled_latch = False
        self._move_streak = 0

    @property
    def pos(self):
        return self.x[:2].copy()

    @property
    def vel(self):
        return self.x[2:].copy()

    @property
    def speed(self):
        return float(np.hypot(self.x[2], self.x[3]))

    def accel(self, window_s=0.25):
        """Along-track acceleration (px/s^2) from the speed history."""
        if len(self.history) < 3:
            return 0.0
        t1, _, v1 = self.history[-1]
        t0, v0 = t1, v1
        for t, _, v in reversed(self.history):
            t0, v0 = t, v
            if t1 - t >= window_s:
                break
        span = t1 - t0
        if span <= 1e-6:
            return 0.0
        return (v1 - v0) / span


def speed_plausible(track, px_per_m, max_accel_ms2=8.0,
                    window_s=0.4) -> bool:
    """Plausibility gate for speed-derived alerts (T7b).

    False when the track's recent speed history implies an
    acceleration beyond max_accel_ms2: background-subtraction
    fade-outs and blob merges teleport centroids, and the resulting
    speed jumps are physically impossible for a road vehicle. Tracks
    without enough history pass (nothing to judge against).
    """
    hist = getattr(track, "history", None)
    if not hist or len(hist) < 2:
        return True
    t_last = hist[-1][0]
    newer = None
    for t, _pos, v_px in reversed(hist):
        if t_last - t > window_s:
            break
        if newer is not None:
            t_n, v_n = newer
            dt = t_n - t
            if dt > 1e-6 and \
                    abs(v_n - v_px) / dt / px_per_m > max_accel_ms2:
                return False
        newer = (t, v_px)
    return True


class Tracker:
    """step(detections) -> confirmed tracks (see docs/API_CONTRACT.md)."""

    def __init__(self, dt=1 / 30.0, max_dist=60.0, max_age=12,
                 max_age_stalled=600, min_hits=3, stalled_speed=18.0,
                 dup_dist=30.0, dup_min_hits=20):
        self.dt = dt
        self.max_dist = max_dist
        self.max_age = max_age
        self.max_age_stalled = max_age_stalled
        self.min_hits = min_hits
        self.stalled_speed = stalled_speed  # px/s
        self.dup_dist = dup_dist            # ghost-vs-live reap radius
        self.dup_min_hits = dup_min_hits    # ghosts with fewer hits die
        self.tracks = []
        self._t = 0.0
        # constant-velocity Kalman matrices
        self._F = np.eye(4)
        self._F[0, 2] = self._F[1, 3] = dt
        self._H = np.zeros((2, 4))
        self._H[0, 0] = self._H[1, 1] = 1.0
        q = dt
        self._Q = np.diag([4.0 * q, 4.0 * q, 1500.0 * q, 1500.0 * q])
        self._R = np.diag([9.0, 9.0])

    def _meas_speed(self, tr, span_s=0.35):
        """Speed (px/s) over the last measured positions, or None."""
        if len(tr.meas) < 2:
            return None
        t1, p1 = tr.meas[-1]
        t0, p0 = t1, p1
        for t, p in reversed(tr.meas):
            t0, p0 = t, p
            if t1 - t >= span_s:
                break
        span = t1 - t0
        if span <= 1e-6:
            return None
        return float(np.linalg.norm(p1 - p0)) / span

    def _is_wake_ghost(self, det, radius=35.0, lookback_s=1.5,
                       max_area=600):
        """Small detections sitting on a spot a tracked object recently
        passed through are background-subtraction holes, not objects."""
        if det.box[2] * det.box[3] >= max_area:
            return False
        c = det.centre
        for tr in self.tracks:
            for t, p, v in tr.history:
                if (self._t - t <= lookback_s and v > self.stalled_speed
                        and np.hypot(*(p - c)) < radius):
                    return True
        return False

    def _is_stalled(self, tr):
        if tr.stalled_latch:
            return True
        v = self._meas_speed(tr)
        if v is None:
            return tr.speed < self.stalled_speed
        return v < self.stalled_speed

    # -- Kalman ---------------------------------------------------------
    def _predict(self, tr):
        if tr.time_since_update > 1 and self._is_stalled(tr):
            # object permanence: unseen + stationary => pin in place
            tr.x[2:] = 0.0
        else:
            tr.x = self._F @ tr.x
            tr.P = self._F @ tr.P @ self._F.T + self._Q
        tr.age += 1
        tr.t = self._t

    def _update(self, tr, det):
        z = det.centre
        y = z - self._H @ tr.x
        S = self._H @ tr.P @ self._H.T + self._R
        K = tr.P @ self._H.T @ np.linalg.inv(S)
        tr.x = tr.x + K @ y
        tr.P = (np.eye(4) - K @ self._H) @ tr.P
        tr.box = det.box
        tr.hits += 1
        tr.time_since_update = 0
        tr.meas.append((self._t, det.centre))
        ms = self._meas_speed(tr)
        if ms is not None:
            if ms < self.stalled_speed:
                tr.stalled_latch = True
                tr._move_streak = 0
            elif ms > 2 * self.stalled_speed:
                # unlatch only on *sustained* motion — fade-out jitter
                # spikes the measured speed right before track loss
                tr._move_streak += 1
                if tr._move_streak >= 5:
                    tr.stalled_latch = False
            else:
                tr._move_streak = 0
        tr._label_votes[det.label] += det.box[2] * det.box[3]
        tr.label = tr._label_votes.most_common(1)[0][0]

    # -- public ---------------------------------------------------------
    def step(self, detections):
        self._t += self.dt
        for tr in self.tracks:
            tr.time_since_update += 1
            self._predict(tr)

        if detections and self.tracks:
            cost = np.array([[np.hypot(*(tr.pos - d.centre))
                              for d in detections] for tr in self.tracks])
            # size gate: a track cannot shrink to a small fragment of
            # itself in one step — those are background-model holes
            for r, tr in enumerate(self.tracks):
                t_area = max(tr.box[2] * tr.box[3], 1)
                for c, d in enumerate(detections):
                    ratio = d.box[2] * d.box[3] / t_area
                    if ratio < 0.25 or ratio > 4.0:
                        cost[r, c] = 1e6
            rows, cols = linear_sum_assignment(cost)
            used = set()
            for r, c in zip(rows, cols):
                if cost[r, c] <= self.max_dist:
                    self._update(self.tracks[r], detections[c])
                    used.add(c)
            new = [d for i, d in enumerate(detections) if i not in used]
        else:
            new = list(detections)

        for d in new:
            if self._is_wake_ghost(d):
                continue
            tr = Track(d, self.dt)
            tr.t = self._t
            self.tracks.append(tr)

        seen = [t for t in self.tracks if t.time_since_update == 0]
        alive = []
        for tr in self.tracks:
            # reap short-lived ghosts sitting on an actively-tracked
            # object — they are fragments of it, not real objects
            dup = (tr.time_since_update > 3
                   and tr.hits < self.dup_min_hits
                   and any(np.linalg.norm(tr.pos - s.pos)
                           < self.dup_dist for s in seen))
            limit = (self.max_age_stalled
                     if tr.hits >= self.min_hits
                     and self._is_stalled(tr) else self.max_age)
            if not dup and tr.time_since_update <= limit:
                tr.history.append((tr.t, tr.pos, tr.speed))
                alive.append(tr)
        self.tracks = alive
        return self.confirmed()

    def coast(self):
        """Predict-only step (detector skipped this frame)."""
        self._t += self.dt
        for tr in self.tracks:
            tr.time_since_update += 1
            self._predict(tr)
            tr.history.append((tr.t, tr.pos, tr.speed))
        return self.confirmed()

    def confirmed(self):
        return [t for t in self.tracks if t.hits >= self.min_hits]
