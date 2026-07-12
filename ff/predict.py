"""Multi-hypothesis kinematic rollouts with uncertainty.

Each intent key becomes one Hypothesis: a (N,2) pixel path sampled every
`dt` seconds out to `horizon`, a per-step positional sigma (px, grows
with lookahead), and the hypothesis probability from the intent prior.
All hypotheses for one call share the same time grid, so downstream
conflict scoring can compare paths step-for-step.

T4 — interaction-aware pedestrian rollouts: when the scene context
carries predicted vehicle paths (ctx.vehicle_paths, set per frame by
traffic.conflict_prediction on the same time grid), a "cross" rollout
yields: the pedestrian holds its step whenever a predicted vehicle
position is within ctx.ped_yield_radius_m (default 4 m) of the
pedestrian's next position — a minimal social-force repulsion term,
so crossing hypotheses pause for traffic instead of walking through
it. With no vehicle paths the rollout is the plain kinematic one.
"""
from dataclasses import dataclass

import numpy as np

from .intent import A_COMFORT

WALK_SPEED_MS = 1.4   # nominal pedestrian crossing speed
SIGMA0_M = 0.4        # base positional uncertainty
SIGMA_GROWTH_M_S = 0.6


@dataclass
class Hypothesis:
    label: str
    prob: float
    points: np.ndarray   # (N, 2) px
    sigma: np.ndarray    # (N,) px
    times: np.ndarray    # (N,) s


def predict_track(track, intent: dict, ctx, horizon=3.0, dt=0.1) \
        -> list:
    """Roll one track's intent prior out into per-hypothesis paths.

    Signature is contractual (docs/API_CONTRACT.md) — improve the
    internals, keep the interface.
    """
    n = max(1, int(round(horizon / dt)))
    times = np.arange(1, n + 1) * dt
    if track.label == "vehicle":
        hyps = _vehicle_hyps(track, intent, ctx, times)
    else:
        hyps = _pedestrian_hyps(track, intent, ctx, times, dt)
    total = sum(h.prob for h in hyps) or 1.0
    for h in hyps:
        h.prob /= total
    return hyps


def _sigma(ctx, times, factor=1.0):
    return ctx.to_px(SIGMA0_M) + \
        ctx.to_px(SIGMA_GROWTH_M_S) * times * factor


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros_like(v)


def _const_velocity(track, times):
    return track.pos[None, :] + track.vel[None, :] * times[:, None]


def _vehicle_hyps(track, intent, ctx, times):
    hyps = []
    v_px = track.speed
    u = _unit(track.vel)
    for label, prob in intent.items():
        if prob <= 0:
            continue
        if label in ("proceed", "run_red") and v_px > 1e-6:
            pts = _const_velocity(track, times)
        elif label == "stop" and v_px > 1e-6:
            # decelerate to rest — at the stop line if one lies ahead
            # on a red, else at comfortable service braking
            v_ms = ctx.speed_ms(track)
            d_line = ctx.stop_line_dist(track.pos)
            if (ctx.light == "red" and d_line is not None
                    and d_line > 3.0):
                a = v_ms * v_ms / (2 * ctx.to_m(d_line))
                a = float(np.clip(a, 1.0, 7.5))
            else:
                a = A_COMFORT
            a_px = ctx.to_px(a)
            s = np.minimum(v_px * times - 0.5 * a_px * times ** 2,
                           v_px ** 2 / (2 * a_px))
            s = np.maximum.accumulate(np.maximum(s, 0.0))
            pts = track.pos[None, :] + u[None, :] * s[:, None]
        else:
            pts = np.repeat(track.pos[None, :], len(times), axis=0)
        hyps.append(Hypothesis(label, prob, pts,
                               _sigma(ctx, times), times.copy()))
    return hyps


def _cross_direction(track, ctx):
    """Unit direction for a crossing rollout: current heading if the
    person is moving, else straight across the carriageway."""
    if track.speed / ctx.px_per_m > 0.3:
        return _unit(track.vel)
    normal = np.array([-ctx.approach_dir[1], ctx.approach_dir[0]])
    if ctx.road_polygon is None:
        return normal  # geometry-free: no kerb to head for
    to_road = ctx.road_centroid() - track.pos
    return normal if np.dot(normal, to_road) >= 0 else -normal


def _vehicle_near(paths, k, pt, r_px):
    for pv in paths:
        i = k if k < len(pv) else len(pv) - 1
        d = pv[i] - pt
        if d[0] * d[0] + d[1] * d[1] < r_px * r_px:
            return True
    return False


def _cross_points(track, ctx, times, dt, direction, speed_px):
    veh_paths = getattr(ctx, "vehicle_paths", None)
    if not veh_paths:
        return track.pos[None, :] + \
            direction[None, :] * speed_px * times[:, None]
    r_px = ctx.to_px(getattr(ctx, "ped_yield_radius_m", 4.0))
    step = direction * speed_px * dt
    p = track.pos.astype(float).copy()
    pts = np.empty((len(times), 2))
    for k in range(len(times)):
        nxt = p + step
        if _vehicle_near(veh_paths, k, nxt, r_px):
            pts[k] = p  # yield: hold this step, let the vehicle pass
        else:
            p = nxt
            pts[k] = p
    return pts


def _pedestrian_hyps(track, intent, ctx, times, dt):
    hyps = []
    v_ms = ctx.speed_ms(track)
    for label, prob in intent.items():
        if prob <= 0:
            continue
        if label == "cross":
            speed_px = ctx.to_px(max(v_ms, WALK_SPEED_MS))
            direction = _cross_direction(track, ctx)
            pts = _cross_points(track, ctx, times, dt, direction,
                                speed_px)
            sig = _sigma(ctx, times)
        elif label == "walk_away":
            away = (_unit(track.vel) if v_ms > 0.3 else
                    -_cross_direction(track, ctx))
            speed_px = ctx.to_px(max(v_ms, WALK_SPEED_MS))
            pts = track.pos[None, :] + \
                away[None, :] * speed_px * times[:, None]
            sig = _sigma(ctx, times, 1.2)
        else:  # wait
            pts = np.repeat(track.pos[None, :], len(times), axis=0)
            sig = _sigma(ctx, times, 0.6)
        hyps.append(Hypothesis(label, prob, pts, sig, times.copy()))
    return hyps
