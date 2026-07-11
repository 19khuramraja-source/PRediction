"""Rail plugin set: train monitor, track obstruction + collision
countdown, restricted-zone incursion (actual + predicted), crowd
density."""
import numpy as np

from ..core import BasePlugin, PluginRegistry
from ..intent import SceneContext


def _inside(zone, pt):
    return SceneContext._inside(np.asarray(zone, float), pt)


@PluginRegistry.register("rail.train_monitor")
class TrainMonitor(BasePlugin):
    """Classify large blobs in the track corridor as trains; publish
    arrivals and share train tracks via ctx.extras for other plugins."""

    def __init__(self, options, bus):
        super().__init__(options, bus)
        self._known = set()

    def process(self, ctx):
        zone = self.opt("track_zone")
        min_area = float(self.opt("min_train_area_px", 4500))
        trains = []
        for tr in ctx.tracks:
            x, y, w, h = tr.box
            if w * h < min_area or zone is None \
                    or not _inside(zone, tr.pos):
                continue
            trains.append(tr)
            if tr.id not in self._known:
                self._known.add(tr.id)
                self.bus.publish("rail.train_arrival", {
                    "frame": ctx.n, "t": round(ctx.t, 2),
                    "type": "train_arrival", "track": tr.id,
                    "rationale": [f"train {tr.id} entered the "
                                  f"monitored section"]})
        ctx.extras["trains"] = trains
        ctx.extras["train_ids"] = {t.id for t in trains}


@PluginRegistry.register("rail.obstruction")
class Obstruction(BasePlugin):
    """Non-train object dwelling in the track corridor; with a train
    approaching, escalate to a collision countdown."""

    def __init__(self, options, bus):
        super().__init__(options, bus)
        self._since = {}

    def process(self, ctx):
        zone = self.opt("track_zone")
        min_dwell = float(self.opt("min_dwell_s", 0.8))
        scene = ctx.scene
        train_ids = ctx.extras.get("train_ids", set())
        trains = ctx.extras.get("trains", [])
        for tr in ctx.tracks:
            if tr.id in train_ids or zone is None \
                    or not _inside(zone, tr.pos):
                self._since.pop(tr.id, None) if zone else None
                continue
            if scene.speed_ms(tr) > 1.0:
                self._since.pop(tr.id, None)
                continue
            since = self._since.setdefault(tr.id, ctx.t)
            dwell = ctx.t - since
            if dwell < min_dwell:
                continue
            self.emit(ctx, "rail.obstruction", {
                "type": "track_obstruction", "track": tr.id,
                "severity": "high",
                "rationale": [
                    f"{tr.label} {tr.id} stationary in track "
                    f"corridor {dwell:.1f} s"],
            }, key=tr.id)
            for train in trains:
                u = train.vel / (train.speed or 1.0)
                x, y, w, h = train.box
                # measure the gap from the train's leading face
                front = np.array([x + w if u[0] >= 0 else x,
                                  train.pos[1]])
                along = float(np.dot(tr.pos - front, u))
                v = scene.speed_ms(train)
                if along <= 0 or v < 1.0:
                    continue
                tti = scene.to_m(along) / v
                if tti > float(self.opt("collision_horizon_s", 10.0)):
                    continue
                self.emit(ctx, "rail.collision_predicted", {
                    "type": "collision_predicted", "track": tr.id,
                    "with_train": train.id,
                    "tti_s": round(tti, 1), "severity": "critical",
                    "rationale": [
                        f"{tr.label} {tr.id} stationary in track "
                        f"corridor {dwell:.1f} s",
                        f"train {train.id} closing at {v:.1f} m/s, "
                        f"impact in {tti:.1f} s"],
                }, key=(tr.id, train.id))


@PluginRegistry.register("rail.restricted_zone")
class RestrictedZone(BasePlugin):
    """Person inside a restricted zone (actual) or on a heading that
    enters one within horizon_s (predicted)."""

    def process(self, ctx):
        zones = self.opt("zones") or {}
        horizon = float(self.opt("horizon_s", 3.0))
        min_age = float(self.opt("min_age_s", 0.5))
        for tr in ctx.tracks:
            if tr.label != "person" or tr.age * tr.dt < min_age:
                continue  # young tracks carry spawn jitter
            for name, poly in zones.items():
                if _inside(poly, tr.pos):
                    self.emit(ctx, "rail.zone_incursion", {
                        "type": "zone_incursion", "track": tr.id,
                        "zone": name, "severity": "high",
                        "rationale": [
                            f"person {tr.id} inside restricted "
                            f"zone '{name}'"],
                    }, key=(tr.id, name))
                elif tr.speed > 1e-6:
                    for tau in np.arange(0.2, horizon + 1e-9, 0.2):
                        if _inside(poly, tr.pos + tr.vel * tau):
                            self.emit(
                                ctx, "rail.zone_incursion_predicted", {
                                    "type": "zone_incursion_predicted",
                                    "track": tr.id, "zone": name,
                                    "eta_s": round(float(tau), 1),
                                    "severity": "medium",
                                    "rationale": [
                                        f"person {tr.id} predicted to "
                                        f"enter '{name}' in "
                                        f"{tau:.1f} s"],
                                }, key=(tr.id, name))
                            break


@PluginRegistry.register("rail.crowd_density")
class CrowdDensity(BasePlugin):
    def process(self, ctx):
        zone = self.opt("platform_zone")
        alert = int(self.opt("alert_count", 6))
        if zone is None:
            return
        n = sum(1 for tr in ctx.tracks
                if tr.label == "person" and _inside(zone, tr.pos))
        if n >= alert:
            self.emit(ctx, "rail.crowd_density", {
                "type": "crowd_density", "count": n,
                "severity": "medium",
                "rationale": [
                    f"{n} people on the platform "
                    f"(alert threshold {alert})"],
            }, key="crowd")
