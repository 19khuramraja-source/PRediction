"""CADP adapter (T15) — reads a LOCAL folder only.

Expected layout (see docs/DATASETS.md for sources and licence —
CADP is non-commercial research use only):

  data/cadp/videos/*.mp4
  data/cadp/annotations_CADP.json
  data/cadp/negatives/*.mp4        # optional non-accident clips
"""
import json
from pathlib import Path

from . import ClipRecord


def _onset_seconds(ann, fps):
    """Tolerant onset extraction across annotation shapes: dicts with
    start/accident_start/start_frame/keyframes/..., or lists of such.
    Keys ending in '_s' or containing 'time' are seconds; bare frame
    counts are divided by fps (annotation-local fps wins)."""
    if isinstance(ann, (int, float)):
        return float(ann) / fps  # bare frame number
    if isinstance(ann, list):
        vals = [v for v in (_onset_seconds(a, fps) for a in ann)
                if v is not None]
        return min(vals) if vals else None
    if not isinstance(ann, dict):
        return None
    if "fps" in ann:
        try:
            fps = float(ann["fps"]) or fps
        except (TypeError, ValueError):
            pass
    for key in ("accident_start_s", "start_s", "onset_s",
                "start_time", "accident_time"):
        if ann.get(key) is not None:
            return float(ann[key])
    for key in ("accident_start", "start", "start_frame", "begin",
                "frame"):
        if ann.get(key) is not None:
            return float(ann[key]) / fps
    for key in ("keyframes", "annotations", "segments", "accidents"):
        if ann.get(key) is not None:
            return _onset_seconds(ann[key], fps)
    return None


def cadp_clips(root="data/cadp", default_fps=30.0) -> list:
    root = Path(root)
    clips = []
    ann_path = root / "annotations_CADP.json"
    annotations = {}
    if ann_path.exists():
        with open(ann_path) as f:
            annotations = json.load(f)
    for video in sorted((root / "videos").glob("*.mp4")):
        ann = annotations.get(video.name, annotations.get(video.stem))
        onset = (_onset_seconds(ann, default_fps)
                 if ann is not None else None)
        clips.append(ClipRecord(str(video), "cadp", True, onset,
                                {"annotated": ann is not None}))
    for video in sorted((root / "negatives").glob("*.mp4")):
        clips.append(ClipRecord(str(video), "cadp", False))
    return clips
