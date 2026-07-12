"""T6 — homography calibration: metric speed through a perspective
view, CLI round-trip, and bit-identical px_per_m fallback."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from ff.intent import SceneContext

ROOT = Path(__file__).resolve().parents[1]

# a genuinely perspective view: a 20 m x 50 m ground patch seen as a
# trapezoid (far edge foreshortened)
PAIRS = [((100, 400), (0, 0)), ((540, 400), (20, 0)),
         ((240, 200), (0, 50)), ((400, 200), (20, 50))]


def _fit(pairs):
    src = np.array([p[0] for p in pairs], np.float64)
    dst = np.array([p[1] for p in pairs], np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    return H


def test_known_speed_reads_correctly(scene, fake_track):
    H = _fit(PAIRS)
    Hinv = np.linalg.inv(H)

    def img(ground):
        v = Hinv @ np.array([ground[0], ground[1], 1.0])
        return v[:2] / v[2]

    cal = SceneContext.from_dict({
        "road_polygon": [[0, 0], [640, 0], [640, 480], [0, 480]],
        "px_per_m": 10.0, "homography": H.tolist()})
    # object moving 10 m/s along the ground at two scene depths
    for ground0 in ((5.0, 10.0), (10.0, 40.0)):
        p0 = img(ground0)
        p1 = img((ground0[0] + 1.0, ground0[1]))  # +10 m/s * 0.1 s
        vel = (p1 - p0) / 0.1
        tr = fake_track(1, "vehicle", tuple(p0), tuple(vel))
        assert abs(cal.speed_ms(tr) - 10.0) <= 0.5
        # px_per_m alone would misread this depth-dependent speed
        raw = tr.speed / cal.px_per_m
        assert abs(raw - 10.0) > 0.5 or ground0 == (5.0, 10.0)


def test_calibrate_cli_writes_yaml(tmp_path):
    cfg_path = tmp_path / "site.yaml"
    yaml.safe_dump({"site": "t", "detector": "motion",
                    "scene": {"px_per_m": 10.0}}, cfg_path.open("w"))
    pairs = ["0,0:0,0", "100,0:10,0", "0,100:0,10", "100,100:10,10"]
    out = subprocess.run(
        [sys.executable, "calibrate.py", "--config", str(cfg_path)]
        + [a for p in pairs for a in ("--pair", p)],
        cwd=ROOT, check=True, capture_output=True, text=True)
    assert "reprojection error" in out.stdout
    cfg = yaml.safe_load(cfg_path.open())
    H = np.array(cfg["scene"]["homography"])
    assert H.shape == (3, 3)
    # pure 0.1 scale: 100 px/s object reads 10 m/s
    scene = SceneContext.from_dict(cfg["scene"])
    ground = scene.ground_pos((100, 100))
    assert np.allclose(ground, [10.0, 10.0], atol=1e-6)


def test_px_per_m_fallback_bit_identical(scene, fake_track):
    # without a homography, every metric helper must reduce to the
    # exact px_per_m arithmetic used before T6
    tr = fake_track(1, "vehicle", (300, 240), (90, 0))
    assert scene.H is None
    assert scene.speed_ms(tr) == tr.speed / scene.px_per_m
    assert np.array_equal(scene.ground_pos((300, 240)),
                          np.array([300, 240]) / scene.px_per_m)
    assert scene.dist_m((0, 0), (30, 40)) == 5.0
