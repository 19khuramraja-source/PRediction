from ff.core import BasePlugin, EventBus, PluginRegistry


def test_bus_prefix_subscribe_and_history():
    bus = EventBus()
    got_all, got_rail = [], []
    bus.subscribe("*", got_all.append)
    bus.subscribe("rail.", got_rail.append)
    bus.publish("traffic.red_light_run", {"type": "red_light_run"})
    bus.publish("rail.obstruction", {"type": "track_obstruction"})
    assert len(got_all) == 2
    assert len(got_rail) == 1
    assert got_rail[0]["topic"] == "rail.obstruction"
    assert len(bus.history) == 2
    assert all("ts" in e and "topic" in e for e in bus.history)


def test_registry_creates_registered_plugin():
    @PluginRegistry.register("test.dummy")
    class Dummy(BasePlugin):
        def process(self, ctx):
            pass

    plugin = PluginRegistry.create("test.dummy", {"x": 1}, EventBus())
    assert isinstance(plugin, Dummy)
    assert plugin.opt("x") == 1
    assert "test.dummy" in PluginRegistry.available()
