"""Core plumbing: EventBus, Config, PluginRegistry, sinks, BasePlugin.

Everything domain-specific lives in ff/modules/*; this file only moves
events around. The event schema is contractual (docs/API_CONTRACT.md):
alerts always carry type, severity and a non-empty rationale[].
"""
import json
import time

import yaml

SEVERITY_RANK = {"medium": 0, "high": 1, "critical": 2}


class EventBus:
    """Publish/subscribe with topic-prefix matching ("*" = everything)."""

    def __init__(self):
        self._subs = []      # (prefix, fn)
        self.history = []    # every published event, in publish order

    def subscribe(self, topic, fn):
        self._subs.append((topic, fn))

    def publish(self, topic, payload):
        evt = {"topic": topic, "ts": time.time(), **payload}
        self.history.append(evt)
        for prefix, fn in self._subs:
            if prefix == "*" or topic.startswith(prefix):
                fn(evt)
        return evt


class Config:
    """Per-site YAML config. Unknown keys are ignored (forward-compat)."""

    def __init__(self, data):
        self.data = data or {}

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(yaml.safe_load(f))

    def get(self, key, default=None):
        return self.data.get(key, default)


class PluginRegistry:
    """Name -> plugin class. Modules self-register on import."""

    _plugins = {}

    @classmethod
    def register(cls, name):
        def deco(klass):
            klass.name = name
            cls._plugins[name] = klass
            return klass
        return deco

    @classmethod
    def create(cls, name, options, bus):
        if name not in cls._plugins:
            raise KeyError(f"unknown plugin '{name}' "
                           f"(available: {sorted(cls._plugins)})")
        return cls._plugins[name](options, bus)

    @classmethod
    def available(cls):
        return sorted(cls._plugins)


class BasePlugin:
    """Subclass, register a name, implement process(ctx)."""

    name = "base"

    def __init__(self, options, bus):
        self.options = options or {}
        self.bus = bus
        self._last = {}  # (topic, key) -> (t, severity)

    def opt(self, key, default=None):
        return self.options.get(key, default)

    def emit(self, ctx, topic, payload, key=None, min_interval_s=2.0):
        """Publish with per-(topic, key) debounce.

        A severity escalation bypasses the debounce — operators must see
        a developing conflict get worse without waiting for the window.
        """
        k = (topic, key)
        sev = payload.get("severity")
        last = self._last.get(k)
        if last is not None:
            last_t, last_sev = last
            escalated = (SEVERITY_RANK.get(sev, -1)
                         > SEVERITY_RANK.get(last_sev, -1))
            if ctx.t - last_t < min_interval_s and not escalated:
                return None
        self._last[k] = (ctx.t, sev)
        return self.bus.publish(
            topic, {"frame": ctx.n, "t": round(ctx.t, 2), **payload})

    def process(self, ctx):
        raise NotImplementedError


class JsonlSink:
    """Append every event to a JSONL file (one event per line)."""

    def __init__(self, path):
        self._f = open(path, "w")

    def __call__(self, evt):
        self._f.write(json.dumps(evt) + "\n")
        self._f.flush()


class ConsoleSink:
    """Print alerts (events that carry a severity) to stdout."""

    def __call__(self, evt):
        if not evt.get("severity"):
            return
        r = "; ".join(evt.get("rationale", []))
        print(f"[{evt.get('t', 0):6.2f}s] {evt['topic']} "
              f"sev={evt['severity']} :: {r}")
