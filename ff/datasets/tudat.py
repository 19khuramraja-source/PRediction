"""TU-DAT adapter (T15) — reads a LOCAL folder only.

Real CCTV clips and BeamNG simulated clips are separate sources and
are never pooled downstream. Expected layout (see docs/DATASETS.md):

  data/tudat/real/*.mp4            # real CCTV clips ONLY
  data/tudat/sim/*.mp4             # BeamNG simulated clips
  data/tudat/annotations.json      # optional {clip: onset_s | {...}}
  data/tudat/{real,sim}/negatives/*.mp4   # optional controls
"""
import json
from pathlib import Path

from . import ClipRecord


def _onset(ann):
    if isinstance(ann, (int, float)):
        return float(ann)
    if isinstance(ann, dict):
        for key in ("onset_s", "accident_start_s", "start_s", "t"):
            if ann.get(key) is not None:
                return float(ann[key])
    return None


def tudat_clips(root="data/tudat") -> list:
    root = Path(root)
    annotations = {}
    ann_path = root / "annotations.json"
    if ann_path.exists():
        with open(ann_path) as f:
            annotations = json.load(f)
    clips = []
    for sub, source in (("real", "tudat-real"), ("sim", "tudat-sim")):
        base = root / sub
        for video in sorted(base.glob("*.mp4")):
            ann = annotations.get(video.name,
                                  annotations.get(video.stem))
            clips.append(ClipRecord(
                str(video), source, True, _onset(ann),
                {"annotated": ann is not None}))
        for video in sorted((base / "negatives").glob("*.mp4")):
            clips.append(ClipRecord(str(video), source, False))
    return clips
