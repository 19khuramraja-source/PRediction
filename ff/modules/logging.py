"""Track-state logger (T5).

Publishes one core.track_state record per confirmed track per frame:
the shared feature vector (ff/features.py) plus the geometry facts
that self-labelling needs (in_road, past_line). Records carry no
severity, so the console ignores them while JSONL sinks persist them
— pipe runs into runs/*.jsonl and feed train_intent.py.
"""
from ..core import BasePlugin, PluginRegistry
from ..features import extract


@PluginRegistry.register("core.track_logger")
class TrackLogger(BasePlugin):
    def process(self, ctx):
        every = int(self.opt("every_n_frames", 1))
        if every > 1 and ctx.n % every:
            return
        scene = ctx.scene
        for tr in ctx.tracks:
            d = scene.stop_line_dist(tr.pos)
            self.bus.publish("core.track_state", {
                "frame": ctx.n, "t": round(ctx.t, 3),
                "track": tr.id, "label": tr.label,
                "x": round(float(tr.pos[0]), 1),
                "y": round(float(tr.pos[1]), 1),
                "features": [round(float(f), 4)
                             for f in extract(tr, scene)],
                "in_road": bool(scene.in_road(tr.pos)),
                "past_line": bool(d is not None and d < 0),
            })
