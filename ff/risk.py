"""Conflict scoring: turns per-track hypothesis rollouts into risk
events with plain-English rationale (contractual — every alert carries
a non-empty rationale[]; see docs/API_CONTRACT.md).

All physics is metric via SceneContext.px_per_m. Functions accept
either a FrameCtx (v0.2 pipeline) or a bare SceneContext (v0.1
main.py) — see _scene()/_extras().
"""
import numpy as np

from .intent import A_COMFORT, A_MAX


def _scene(ctx):
    return getattr(ctx, "scene", ctx)


def _extras(ctx):
    return getattr(ctx, "extras", {})


def _severity(a_req, a_comfort=A_COMFORT, a_max=A_MAX):
    if a_req > a_max:
        return "critical"
    if a_req > a_comfort:
        return "high"
    return "medium"


def red_light_events(predictions, ctx, min_p=0.4) -> list:
    """Vehicles committed to running a red signal."""
    scene = _scene(ctx)
    if scene.light != "red":
        return []
    events = []
    for track, intent, _hyps in predictions:
        if track.label != "vehicle":
            continue
        p_run = intent.get("run_red", 0.0)
        d_px = scene.stop_line_dist(track.pos)
        if p_run < min_p or d_px is None or d_px <= 3.0:
            continue
        v = scene.speed_ms(track)
        if v < 1.0 or float(np.dot(track.vel, scene.approach_dir)) <= 0:
            continue
        d = scene.to_m(d_px)
        a_req = v * v / (2 * d)
        a = track.accel() / scene.px_per_m
        if a < -1.0 and -a >= a_req:
            continue  # already braking hard enough to hold the line
        t_line = d / v
        events.append({
            "type": "red_light_run",
            "ids": [track.id],
            "risk": round(p_run, 2),
            "tti_s": round(t_line, 1),
            "severity": "high",
            "rationale": [
                f"signal red, vehicle {track.id} approaching at "
                f"{v:.1f} m/s, stop line in {t_line:.1f} s",
                f"stopping now needs {a_req:.1f} m/s^2, braking "
                f"observed {a:+.1f} m/s^2",
            ],
        })
    return events


def interaction_events(predictions, ctx, radius_m=2.5,
                       min_risk=0.05) -> list:
    """Pairwise hypothesis conflicts: any two tracks whose predicted
    paths pass within radius_m at the same rollout step."""
    scene = _scene(ctx)
    events = []
    for i in range(len(predictions)):
        ti, _, hi = predictions[i]
        for j in range(i + 1, len(predictions)):
            tj, _, hj = predictions[j]
            if ti.label != "vehicle" and tj.label != "vehicle":
                continue  # person-person proximity is not a collision
            if scene.speed_ms(ti) < 0.5 and scene.speed_ms(tj) < 0.5:
                continue  # both effectively parked
            gap_now = scene.to_m(np.linalg.norm(ti.pos - tj.pos))
            if gap_now < max(1.6 * radius_m, 4.0):
                continue  # overlapping already: duplicate/merged blobs
            best = None
            for a in hi:
                for b in hj:
                    pp = a.prob * b.prob
                    if pp < 0.02:
                        continue
                    n = min(len(a.points), len(b.points))
                    dd = np.linalg.norm(
                        a.points[:n] - b.points[:n], axis=1)
                    k = int(np.argmin(dd))
                    d_min = scene.to_m(dd[k])
                    if d_min > radius_m:
                        continue
                    risk = pp * max(0.0, 1.0 - d_min / radius_m)
                    if best is None or risk > best[0]:
                        best = (risk, a, b, d_min, float(a.times[k]))
            if best is None:
                continue
            risk, a, b, d_min, tti = best
            if risk < min_risk:
                continue
            sev = ("critical" if risk > 0.5 and tti < 1.5 else
                   "high" if risk > 0.25 else "medium")
            events.append({
                "type": "collision_predicted",
                "ids": [ti.id, tj.id],
                "risk": round(risk, 2),
                "confidence": round(a.prob * b.prob, 2),
                "tti_s": round(tti, 1),
                "severity": sev,
                "rationale": [
                    f"{ti.label} {ti.id} '{a.label}' (p {a.prob:.2f}) x "
                    f"{tj.label} {tj.id} '{b.label}' (p {b.prob:.2f})",
                    f"predicted paths within {d_min:.1f} m of each "
                    f"other in {tti:.1f} s",
                ],
            })
    return events
