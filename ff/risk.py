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


def _hyp_moves(hyp, min_px=2.0):
    return float(np.linalg.norm(hyp.points[-1] - hyp.points[0])) > min_px


def _follower_axis(v_vec_ms, scene, min_ms=0.5):
    speed = float(np.linalg.norm(v_vec_ms))
    if speed < min_ms:
        return scene.approach_dir
    return np.asarray(v_vec_ms, float) / speed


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


def pedestrian_strike_events(predictions, ctx, a_comfort=A_COMFORT,
                             a_max=A_MAX, strike_radius_m=2.5,
                             sync_window_s=1.5, min_confidence=0.05,
                             min_speed_ms=1.0) -> list:
    """T1: pedestrian-strike countdown.

    For every (approaching vehicle, pedestrian hypothesis) pair,
    project both forward on the shared rollout grid and find the
    conflict point — where the pedestrian path meets the vehicle's
    swept path with both parties arriving within sync_window_s of each
    other. The strike is then scored by the vehicle's braking margin:
    the decel needed to stop short of the conflict point (v^2/2d)
    against comfortable (3 m/s^2) and maximum (7.5 m/s^2) braking.
    Confidence = P(vehicle hyp) x P(pedestrian hyp) scaled by the
    braking-margin deficit, so a driver who could still stop
    comfortably does not raise an alarm.
    """
    scene = _scene(ctx)
    events = []
    radius_px = scene.to_px(strike_radius_m)
    vehicles = [(t, h) for t, _i, h in predictions
                if t.label == "vehicle"
                and scene.speed_ms(t) >= min_speed_ms]
    peds = [(t, h) for t, _i, h in predictions if t.label == "person"]
    for vt, vhyps in vehicles:
        vh = max((h for h in vhyps if _hyp_moves(h)),
                 key=lambda h: h.prob, default=None)
        if vh is None:
            continue
        v_ms = scene.speed_ms(vt)
        # arc length along the vehicle path -> braking distance to any
        # conflict point on it
        steps = np.linalg.norm(
            np.diff(np.vstack([vt.pos[None, :], vh.points]), axis=0),
            axis=1)
        arc = np.cumsum(steps)
        for pt, phyps in peds:
            sep = (pt.pos - vt.pos) / scene.px_per_m
            rel = (vt.vel - pt.vel) / scene.px_per_m
            closing = float(np.dot(rel, sep)
                            / (np.linalg.norm(sep) or 1.0))
            if closing <= 0.2:
                continue  # separating — no strike geometry
            best = None
            for ph in phyps:
                if ph.prob < 0.05:
                    continue
                dists = np.linalg.norm(
                    ph.points[:, None, :] - vh.points[None, :, :],
                    axis=2)
                near = np.argmin(dists, axis=1)
                lat = dists[np.arange(len(near)), near]
                cand = np.where(
                    (lat < radius_px)
                    & (np.abs(vh.times[near] - ph.times)
                       <= sync_window_s))[0]
                if len(cand) == 0:
                    continue
                i = int(cand[np.argmin(vh.times[near[cand]])])
                k = int(near[i])
                tti = float(vh.times[k])
                t_ped = float(ph.times[i])
                d_conf = scene.to_m(arc[k])
                a_req = v_ms ** 2 / (2 * max(d_conf, 0.3))
                deficit = float(np.clip(
                    (a_req - a_comfort) / (a_max - a_comfort), 0.0, 1.0))
                conf = vh.prob * ph.prob * deficit
                if conf < min_confidence:
                    continue
                if best is None or conf > best[0]:
                    best = (conf, ph, vh, tti, t_ped, d_conf, a_req)
            if best is None:
                continue
            conf, ph, vh_b, tti, t_ped, d_conf, a_req = best
            events.append({
                "type": "collision_predicted",
                "subtype": "pedestrian_strike",
                "ids": [vt.id, pt.id],
                "tti_s": round(tti, 2),
                "confidence": round(conf, 2),
                "risk": round(conf, 2),
                "severity": _severity(a_req, a_comfort, a_max),
                "rationale": [
                    f"pedestrian {pt.id} hypothesis '{ph.label}' "
                    f"(p={ph.prob:.2f}) reaches vehicle {vt.id} path "
                    f"in {t_ped:.1f} s",
                    f"vehicle {vt.id} '{vh_b.label}' (p={vh_b.prob:.2f})"
                    f" closing at {closing:.1f} m/s, conflict point "
                    f"{d_conf:.1f} m ahead, impact in {tti:.1f} s",
                    f"stopping needs v^2/2d = {v_ms:.1f}^2/"
                    f"(2*{d_conf:.1f}) = {a_req:.1f} m/s^2 vs "
                    f"{a_comfort:.1f} comfortable, {a_max:.1f} max",
                ],
            })
    return events


def secondary_strike_events(predictions, ctx, lane_half_width_m=1.8,
                            lat_vel_max_ms=0.5, vehicle_length_m=4.4,
                            horizon_s=3.0, min_closing_ms=1.5,
                            min_a_req_ms2=1.0, slowing_decel_ms2=3.0,
                            a_comfort=A_COMFORT, a_max=A_MAX) -> list:
    """T2: secondary strike on a stopped/rapidly-slowing vehicle.

    Targets come from traffic.stopped_vehicle via
    ctx.extras["stopped_vehicles"] when the plugin runs upstream in
    the same frame; otherwise they are recovered from the tracks
    directly. For each approaching vehicle: same-lane test (lateral
    offset < half lane width), no-lane-change evidence (lateral speed
    < lat_vel_max_ms), closing speed, and braking margin vs the
    bumper-to-bumper gap. Severity escalates high when the required
    decel passes comfortable braking, critical past maximum braking.
    """
    scene, extras = _scene(ctx), _extras(ctx)
    # queue members are covered by the queue-end predictor (T3) —
    # only isolated stopped vehicles are secondary-strike targets
    queue_ids = set((extras.get("queue") or {}).get("ids", ()))
    targets = extras.get("stopped_vehicles")
    if targets is None:
        targets = []
        for t, _i, _h in predictions:
            if t.label != "vehicle" or not scene.in_road(t.pos):
                continue
            v = scene.speed_ms(t)
            a = t.accel() / scene.px_per_m
            if v < 1.0 or (a < -slowing_decel_ms2 and v < 6.0):
                targets.append({
                    "id": t.id, "pos": t.pos,
                    "vel_ms": (t.vel / scene.px_per_m).tolist()})
    events = []
    for tgt in targets:
        if tgt["id"] in queue_ids:
            continue
        tgt_pos = np.asarray(tgt["pos"], float)
        for tr, _i, _h in predictions:
            if tr.label != "vehicle" or tr.id == tgt["id"]:
                continue
            v_vec = tr.vel / scene.px_per_m
            # lane axis = the follower's own heading (works with or
            # without site geometry; approach_dir when near-stationary)
            axis = _follower_axis(v_vec, scene)
            gap_vec = (tgt_pos - tr.pos) / scene.px_per_m
            along = float(np.dot(gap_vec, axis))
            lat = float(np.linalg.norm(gap_vec - along * axis))
            if along <= 0.5 or lat > lane_half_width_m:
                continue  # behind, or not the same lane
            # lane-change evidence: velocity escaping the
            # follower->target collision line
            g_hat = gap_vec / (np.linalg.norm(gap_vec) or 1.0)
            lat_v = float(np.linalg.norm(
                v_vec - float(np.dot(v_vec, g_hat)) * g_hat))
            if lat_v > lat_vel_max_ms:
                continue  # lane change under way
            tgt_v = (np.asarray(tgt["vel_ms"], float)
                     if "vel_ms" in tgt
                     else float(tgt.get("along_ms", 0.0)) * axis)
            closing = float(np.dot(v_vec - tgt_v, g_hat))
            tgt_along = float(np.dot(tgt_v, axis))
            if closing < min_closing_ms:
                continue
            gap = along - vehicle_length_m
            if gap <= 0.1:
                continue
            tti = gap / closing
            if tti > horizon_s:
                continue
            a_req = closing ** 2 / (2 * gap)
            if a_req < min_a_req_ms2:
                continue
            a_obs = tr.accel() / scene.px_per_m
            if a_obs < -1.0 and -a_obs >= a_req:
                continue  # follower already braking hard enough
            events.append({
                "type": "collision_predicted",
                "subtype": "secondary_strike",
                "ids": [tr.id, tgt["id"]],
                "tti_s": round(tti, 2),
                "confidence": round(min(1.0, a_req / a_max), 2),
                "risk": round(min(1.0, a_req / a_max), 2),
                "severity": _severity(a_req, a_comfort, a_max),
                "rationale": [
                    f"vehicle {tgt['id']} stopped/slowing in lane "
                    f"({abs(tgt_along):.1f} m/s), vehicle {tr.id} "
                    f"closing at {closing:.1f} m/s with {gap:.1f} m "
                    f"gap",
                    f"same lane: lateral offset {lat:.1f} m < "
                    f"{lane_half_width_m} m, no lane change (lateral "
                    f"speed {lat_v:.1f} m/s < {lat_vel_max_ms} m/s)",
                    f"stopping needs {closing:.1f}^2/(2*{gap:.1f}) = "
                    f"{a_req:.1f} m/s^2 vs {a_comfort:.1f} comfortable,"
                    f" {a_max:.1f} max; impact in {tti:.1f} s",
                ],
            })
    return events


def queue_end_events(predictions, ctx, lane_half_width_m=1.8,
                     vehicle_length_m=4.4, horizon_s=3.0,
                     min_closing_ms=1.5, min_a_req_ms2=1.0,
                     a_comfort=A_COMFORT, a_max=A_MAX) -> list:
    """T3: queue-end impact prediction.

    Consumes the queue tail published by traffic.queue via
    ctx.extras["queue"] (no queue, no events). For each approaching
    vehicle not already in the queue: time-to-impact against the tail
    and the decel required to stop short of it, with the same braking
    thresholds and suppression rules as the secondary strike.
    """
    scene, extras = _scene(ctx), _extras(ctx)
    queue = extras.get("queue")
    if not queue:
        return []
    tail = np.asarray(queue["tail"], float)
    queue_ids = set(queue.get("ids", ()))
    events = []
    for tr, _i, _h in predictions:
        if tr.label != "vehicle" or tr.id in queue_ids:
            continue
        v_vec = tr.vel / scene.px_per_m
        axis = _follower_axis(v_vec, scene)
        along_v = float(np.dot(v_vec, axis))
        if along_v < min_closing_ms:
            continue
        gap_vec = (tail - tr.pos) / scene.px_per_m
        along = float(np.dot(gap_vec, axis))
        lat = float(np.linalg.norm(gap_vec - along * axis))
        if along <= 0.5 or lat > lane_half_width_m:
            continue
        gap = along - vehicle_length_m
        if gap <= 0.1:
            continue
        tti = gap / along_v
        if tti > horizon_s:
            continue
        a_req = along_v ** 2 / (2 * gap)
        if a_req < min_a_req_ms2:
            continue
        a_obs = tr.accel() / scene.px_per_m
        if a_obs < -1.0 and -a_obs >= a_req:
            continue  # already braking hard enough for the tail
        events.append({
            "type": "collision_predicted",
            "subtype": "queue_end_impact",
            "ids": [tr.id, queue["tail_id"]],
            "tti_s": round(tti, 2),
            "confidence": round(min(1.0, a_req / a_max), 2),
            "risk": round(min(1.0, a_req / a_max), 2),
            "severity": _severity(a_req, a_comfort, a_max),
            "rationale": [
                f"queue of {queue['count']} vehicles "
                f"({queue['length_m']:.0f} m), tail {gap:.1f} m ahead "
                f"of vehicle {tr.id} closing at {along_v:.1f} m/s",
                f"impact in {tti:.1f} s; stopping needs "
                f"{along_v:.1f}^2/(2*{gap:.1f}) = {a_req:.1f} m/s^2 "
                f"vs {a_comfort:.1f} comfortable, {a_max:.1f} max",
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
