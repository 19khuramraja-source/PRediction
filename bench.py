"""Benchmark: processing fps per detector on a reference clip."""
import sys, time, cv2
import ff.modules.traffic, ff.modules.rail
from ff.core import Config, EventBus
from ff.pipeline import Pipeline

clip = sys.argv[1] if len(sys.argv) > 1 else "test_clip.mp4"
for det in ("motion", "yolo"):
    cfg = Config.load("configs/traffic_junction.yaml")
    cfg.data["detector"] = det
    try:
        pipe = Pipeline(cfg, EventBus())
        t0 = time.time(); pipe.run_video(clip, max_frames=150)
        print(f"{det:>7}: {150/(time.time()-t0):6.1f} fps "
              f"(pipeline incl. detect+track+predict+risk)")
    except Exception as e:
        print(f"{det:>7}: unavailable ({e})")
