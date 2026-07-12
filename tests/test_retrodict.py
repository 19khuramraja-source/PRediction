"""T15 — retrospective validation: adapters, geometry-free
retrodiction on two bundled synthetic clips (no downloads), report
aggregation with real/sim kept separate."""
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from ff.datasets import cadp_clips, tudat_clips
from ff.datasets.cadp import _onset_seconds

retrodict = importlib.import_module("retrodict")
report = importlib.import_module("report")

ROOT = Path(__file__).resolve().parents[1]


def _make_negative_clip(path, secs=5):
    """One car crossing at constant speed: nothing to predict."""
    w, h, fps = 640, 480, 30
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                          fps, (w, h))
    for i in range(fps * secs):
        frame = np.full((h, w, 3), 70, np.uint8)
        cv2.rectangle(frame, (0, 200), (w, 280), (55, 55, 55), -1)
        x = int(-60 + 90 * i / fps)
        cv2.rectangle(frame, (x, 246), (x + 44, 268),
                      (30, 140, 220), -1)
        out.write(frame)
    out.release()


def test_onset_parser_tolerates_shapes():
    assert _onset_seconds({"start": 150, "fps": 30}, 30) == 5.0
    assert _onset_seconds({"start_s": 4.2}, 30) == 4.2
    assert _onset_seconds({"keyframes": [{"frame": 90}]}, 30) == 3.0
    assert _onset_seconds([{"start": 300}, {"start": 150}], 30) == 5.0
    assert _onset_seconds(120, 30) == 4.0
    assert _onset_seconds({"unknown": 1}, 30) is None


def test_tudat_adapter_layout_and_separation(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "sim").mkdir()
    (tmp_path / "real" / "a.mp4").touch()
    (tmp_path / "sim" / "b.mp4").touch()
    (tmp_path / "annotations.json").write_text('{"a.mp4": 4.5}')
    clips = tudat_clips(tmp_path)
    by_src = {c.source: c for c in clips}
    assert by_src["tudat-real"].onset_s == 4.5
    assert by_src["tudat-sim"].onset_s is None
    assert by_src["tudat-real"].positive


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    """CADP-layout folder with the two bundled synthetic clips:
    the scripted secondary-strike accident + a negative clip."""
    root = tmp_path_factory.mktemp("data") / "cadp"
    (root / "videos").mkdir(parents=True)
    (root / "negatives").mkdir()
    gen = subprocess.run([sys.executable, "make_secondary_clip.py"],
                         cwd=ROOT, check=True, capture_output=True,
                         text=True)
    impact_t = float(
        gen.stdout.split("impact at t=")[1].split("s")[0])
    shutil.copy(ROOT / "secondary_clip.mp4",
                root / "videos" / "crash01.mp4")
    _make_negative_clip(root / "negatives" / "flow01.mp4")
    (root / "annotations_CADP.json").write_text(json.dumps(
        {"crash01.mp4": {"start": int(impact_t * 30), "fps": 30}}))
    return root, impact_t


def test_retrodict_end_to_end_geometry_free(data_root, tmp_path):
    root, impact_t = data_root
    out = tmp_path / "retrodict.json"
    retrodict.main(["--cadp-root", str(root),
                    "--tudat-root", str(tmp_path / "missing"),
                    "--detector", "motion", "--no-geometry",
                    "--out", str(out)])
    payload = json.loads(out.read_text())
    recs = {r["clip"]: r for r in payload["clips"]}

    crash = recs["crash01.mp4"]
    assert crash["predicted"] is True
    assert crash["lead_time_s"] >= 1.5
    assert crash["confidence"] is not None
    assert abs(crash["onset_s"] - impact_t) < 0.1

    negative = recs["flow01.mp4"]
    assert negative["false_alert"] is False

    # report keeps real and sim separate and computes recall on real
    md_out = tmp_path / "report.md"
    js_out = tmp_path / "report.json"
    report.main(["--results", str(out), "--out-md", str(md_out),
                 "--out-json", str(js_out)])
    groups = json.loads(js_out.read_text())["groups"]
    real = groups["REAL (all real sources)"]
    assert real["recall"] == 1.0
    assert real["false_alert_rate"] == 0.0
    assert real["lead_time_s"]["median"] >= 1.5
    assert groups["SIM (never pooled with real)"]["n_clips"] == 0
    md = md_out.read_text()
    assert "cadp" in md and "reported separately" in md


def test_cadp_adapter_reads_layout(data_root):
    root, impact_t = data_root
    clips = cadp_clips(root)
    positives = [c for c in clips if c.positive]
    negatives = [c for c in clips if not c.positive]
    assert len(positives) == 1 and len(negatives) == 1
    assert abs(positives[0].onset_s - impact_t) < 0.1
