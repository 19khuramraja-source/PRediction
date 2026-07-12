"""Traffic plugin set: conflict prediction, speed/flow, stopped
vehicle (actual + predicted stop), wrong way, queue.

All thresholds are config options — no magic numbers in process().
"""
import numpy as np

from ..core import BasePlugin, PluginRegistry
from ..intent import pedestrian_intent, vehicle_intent
from ..predict import predict_track
from ..risk import (interaction_events, pedestrian_strike_events,
                    queue_end_events, red_light_events,
                    secondary_strike_events)
from ..track import speed_plausible


@PluginRegistry.register("traffic.conflict_prediction")
class ConflictPrediction(BasePlugin):
    """Multi-hypothesis rollouts + conflict scoring for every track.

    Writes ctx.extras["predictions"] = [(track, intent, hyps)] so viz
    and the API reuse the same rollouts instead of recomputing them.
    """

    def process(self, ctx):
        horizon = float(self.opt("horizon_s", 3.0))
        scene = ctx.scene
        vehicles, others = [], []
        for tr in ctx.tracks:
            if tr.label == "vehicle":
                vehicles.append(
                    (tr, vehicle_intent(tr, scene)))
            else:
                others.append((tr, pedestrian_intent(tr, scene)))
        preds = [(tr, it, predict_track(tr, it, scene, horizon=horizon))
                 for tr, it in vehicles]
        # T4: pedestrian "cross" rollouts yield to predicted vehicle
        # paths (most probable moving hypothesis per vehicle, shared
        # via the scene context on the same time grid)
        scene.ped_yield_radius_m = float(
            self.opt("ped_yield_radius_m", 4.0))
        paths = []
        for _tr, _it, hyps in preds:
            best = None
            for h in hyps:
                if (np.linalg.norm(h.points[-1] - h.points[0]) > 2.0
                        and (best is None or h.prob > best.prob)):
                    best = h
            if best is not None:
                paths.append(best.points)
        scene.vehicle_paths = paths or None
        try:
            preds += [(tr, it,
                       predict_track(tr, it, scene, horizon=horizon))
                      for tr, it in others]
        finally:
            scene.vehicle_paths = None
        ctx.extras["predictions"] = preds

        events = red_light_events(
            preds, ctx, min_p=float(self.opt("run_red_min_p", 0.4)))
        events += interaction_events(
            preds, ctx, min_risk=float(self.opt("min_risk", 0.05)))
        if self.opt("pedestrian_strike", False):
            events += pedestrian_strike_events(
                preds, ctx,
                strike_radius_m=float(
                    self.opt("strike_radius_m", 2.5)),
                min_confidence=float(
                    self.opt("min_confidence", 0.05)))
        if self.opt("secondary_strike", False):
            events += secondary_strike_events(
                preds, ctx,
                lane_half_width_m=float(
                    self.opt("lane_half_width_m", 1.8)),
                lat_vel_max_ms=float(
                    self.opt("lat_vel_max_ms", 0.5)),
                horizon_s=horizon)
        if self.opt("queue_end", False):
            events += queue_end_events(
                preds, ctx,
                lane_half_width_m=float(
                    self.opt("lane_half_width_m", 1.8)),
                horizon_s=horizon)
        for e in events:
            key = (e["type"], e.get("subtype"), tuple(e["ids"]))
            self.emit(ctx, "traffic." + e["type"], e, key=key)


@PluginRegistry.register("traffic.speed_flow")
class SpeedFlow(BasePlugin):
    """Speeding alerts + flow count over a virtual line."""

    def __init__(self, options, bus):
        super().__init__(options, bus)
        self._sides = {}
        self.count = 0

    def process(self, ctx):
        limit = float(self.opt("speed_limit_ms", 13.4))
        line = self.opt("count_line")
        scene = ctx.scene
        h_img, w_img = ctx.frame.shape[:2]
        for tr in ctx.tracks:
            if tr.label != "vehicle":
                continue
            v = scene.speed_ms(tr)
            if line is not None:
                (x1, y1), (x2, y2) = line
                side = np.sign((x2 - x1) * (tr.pos[1] - y1)
                               - (y2 - y1) * (tr.pos[0] - x1))
                prev = self._sides.get(tr.id)
                if prev is not None and side != 0 and side != prev:
                    self.count += 1
                    self.bus.publish("traffic.flow", {
                        "frame": ctx.n, "t": round(ctx.t, 2),
                        "type": "flow_count", "track": tr.id,
                        "count": self.count})
                if side != 0:
                    self._sides[tr.id] = side
            x, y, w, h = tr.box
            clipped = (x <= 2 or y <= 2 or x + w >= w_img - 2
                       or y + h >= h_img - 2)
            plausible = speed_plausible(
                tr, scene.px_per_m,
                float(self.opt("max_accel_ms2", 8.0)))
            if v > limit and scene.in_road(tr.pos) and not clipped \
                    and plausible:
                self.emit(ctx, "traffic.speeding", {
                    "type": "speeding", "track": tr.id,
                    "severity": "medium",
                    "rationale": [
                        f"vehicle {tr.id} at {v:.1f} m/s exceeds "
                        f"limit {limit:.1f} m/s"],
                }, key=tr.id)


@PluginRegistry.register("traffic.stopped_vehicle")
class StoppedVehicle(BasePlugin):
    """Stationary vehicle in a live lane, plus the predicted stop
    (hard deceleration signature) before the vehicle is stationary."""

    def __init__(self, options, bus):
        super().__init__(options, bus)
        self._since = {}
        self._decel_since = {}

    def process(self, ctx):
        min_stopped = float(self.opt("min_stopped_s", 1.5))
        scene = ctx.scene
        # stopped/rapidly-slowing state shared with downstream plugins
        # (traffic.conflict_prediction consumes it for T2 secondary
        # strikes) — published every frame, independent of debounce
        shared = ctx.extras.setdefault("stopped_vehicles", [])
        for tr in ctx.tracks:
            if tr.label != "vehicle" or not scene.in_road(tr.pos):
                continue
            v = scene.speed_ms(tr)
            a = tr.accel() / scene.px_per_m
            along = float(np.dot(tr.vel, scene.approach_dir)) \
                / scene.px_per_m
            if (v < float(self.opt("stopped_speed_ms", 0.7))
                    or (a < -float(self.opt("slowing_decel_ms2", 3.0))
                        and v < 6.0)):
                shared.append({
                    "id": tr.id, "pos": tr.pos, "along_ms": along,
                    "vel_ms": (tr.vel / scene.px_per_m).tolist()})
            if v < float(self.opt("stopped_speed_ms", 0.7)):
                since = self._since.setdefault(tr.id, ctx.t)
                dur = ctx.t - since
                d_line = scene.stop_line_dist(tr.pos)
                # waiting upstream of a red signal is compliance,
                # not a live-lane hazard
                queueing = (self.opt("suppress_at_red", True)
                            and scene.light == "red"
                            and d_line is not None and d_line >= 0)
                if dur >= min_stopped and not queueing:
                    self.emit(ctx, "traffic.stopped_vehicle", {
                        "type": "stopped_vehicle", "track": tr.id,
                        "severity": "high",
                        "rationale": [
                            f"vehicle {tr.id} stationary "
                            f"{dur:.1f} s in live lane"],
                    }, key=tr.id)
            else:
                self._since.pop(tr.id, None)
                x, y, w, h = tr.box
                h_img, w_img = ctx.frame.shape[:2]
                clipped = (x <= 2 or y <= 2 or x + w >= w_img - 2
                           or y + h >= h_img - 2)
                hard = (a < -float(self.opt("hard_decel_ms2", 4.0))
                        and not clipped)
                if not hard:
                    self._decel_since.pop(tr.id, None)
                    continue
                # occlusion merges cause brief phantom decels — only a
                # sustained braking signature predicts a stop
                d_since = self._decel_since.setdefault(tr.id, ctx.t)
                sustain = float(self.opt("sustain_s", 0.3))
                if ctx.t - d_since >= sustain - 1e-6:
                    self.emit(ctx, "traffic.stop_predicted", {
                        "type": "stop_predicted", "track": tr.id,
                        "severity": "medium",
                        "rationale": [
                            f"vehicle {tr.id} decelerating "
                            f"{a:.1f} m/s^2 in live lane, "
                            f"stop predicted"],
                    }, key=tr.id)


@PluginRegistry.register("traffic.wrong_way")
class WrongWay(BasePlugin):
    def __init__(self, options, bus):
        super().__init__(options, bus)
        self._since = {}

    def process(self, ctx):
        min_v = float(self.opt("min_speed_ms", 2.0))
        min_dur = float(self.opt("min_duration_s", 1.0))
        scene = ctx.scene
        for tr in ctx.tracks:
            if tr.label != "vehicle" or not scene.in_road(tr.pos):
                self._since.pop(tr.id, None)
                continue
            along = float(np.dot(tr.vel, scene.approach_dir)) \
                / scene.px_per_m
            if along >= -min_v or not speed_plausible(
                    tr, scene.px_per_m,
                    float(self.opt("max_accel_ms2", 8.0))):
                self._since.pop(tr.id, None)
                continue
            # must be sustained — braking jitter briefly reads negative
            since = self._since.setdefault(tr.id, ctx.t)
            if ctx.t - since >= min_dur:
                self.emit(ctx, "traffic.wrong_way", {
                    "type": "wrong_way", "track": tr.id,
                    "severity": "high",
                    "rationale": [
                        f"vehicle {tr.id} moving {-along:.1f} m/s "
                        f"against traffic direction"],
                }, key=tr.id)


@PluginRegistry.register("traffic.queue")
class Queue(BasePlugin):
    """Queue length upstream of the stop line."""

    def process(self, ctx):
        scene = ctx.scene
        alert_m = float(self.opt("alert_m", 25.0))
        if scene.stop_line is not None:
            stopped = self._line_anchored(ctx, scene)
        else:
            stopped = self._flow_anchored(ctx, scene)
        if not stopped:
            return
        tail_d, tail_tr = stopped[-1]
        length_m = scene.to_m(tail_d) + float(
            self.opt("vehicle_length_m", 4.4))
        # tail position shared with traffic.conflict_prediction for
        # T3 queue-end impact prediction
        ctx.extras["queue"] = {
            "tail": tail_tr.pos, "tail_id": tail_tr.id,
            "ids": [tr.id for _, tr in stopped],
            "length_m": length_m, "count": len(stopped)}
        if length_m >= alert_m:
            self.emit(ctx, "traffic.queue", {
                "type": "queue", "severity": "medium",
                "ids": [tr.id for _, tr in stopped],
                "rationale": [
                    f"queue of {len(stopped)} vehicles, "
                    f"{length_m:.0f} m back from the stop line"],
            }, key="queue")

    def _stopped_in_road(self, ctx, scene):
        limit = float(self.opt("stopped_speed_ms", 1.0))
        return [tr for tr in ctx.tracks
                if tr.label == "vehicle" and scene.in_road(tr.pos)
                and scene.speed_ms(tr) < limit]

    def _line_anchored(self, ctx, scene):
        """Queue anchored at the stop line, ordered by distance to it;
        also publishes ctx.extras['queue']."""
        stopped = []
        for tr in self._stopped_in_road(ctx, scene):
            d = scene.stop_line_dist(tr.pos)
            if d is None or d < -2.0:
                continue  # past the line
            stopped.append((d, tr))
        if not stopped:
            return []
        stopped.sort(key=lambda x: x[0])
        # a queue is anchored at the line — a lone stopped vehicle far
        # upstream is a stopped-vehicle hazard, not a queue
        if scene.to_m(stopped[0][0]) > float(
                self.opt("head_max_m", 8.0)):
            return []
        return stopped

    def _flow_anchored(self, ctx, scene):
        """Geometry-free (T15): with no stop line, a queue is >= 2
        stopped vehicles ordered along the observed traffic flow."""
        stopped = self._stopped_in_road(ctx, scene)
        if len(stopped) < int(self.opt("min_queue_count", 2)):
            return []
        movers = [tr.vel for tr in ctx.tracks
                  if tr.label == "vehicle"
                  and scene.speed_ms(tr) > 2.0]
        if movers:
            flow = np.mean(movers, axis=0)
            norm = float(np.linalg.norm(flow))
            axis = flow / norm if norm > 1e-6 else scene.approach_dir
        else:
            axis = scene.approach_dir
        along = [float(np.dot(tr.pos, axis)) for tr in stopped]
        head = max(along)
        # order as (distance behind the head, track): tail last, so
        # the shared extras/tail logic matches the line-anchored case
        ordered = sorted(zip((head - a for a in along), stopped))
        return [(d, tr) for d, tr in ordered]
