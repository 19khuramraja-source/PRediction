"""Homography calibration CLI (T6).

An operator supplies >= 4 image<->ground point pairs (image px,
ground metres); the resulting homography is written into the site
YAML as scene.homography, and SceneContext then uses it for metric
positions and speeds (px_per_m remains the fallback and the scalar
px<->m scale — set it to the average ground scale).

  python calibrate.py --config configs/site.yaml \
      --pair 100,400:0,0 --pair 540,400:20,0 \
      --pair 240,200:0,50 --pair 400,200:20,50

Note: the YAML is rewritten with yaml.safe_dump — comments in the
file are not preserved.
"""
import argparse

import cv2
import numpy as np
import yaml


def parse_pair(text):
    """'u,v:X,Y' -> ((u, v), (X, Y))"""
    img, ground = text.split(":")
    u, v = (float(x) for x in img.split(","))
    x, y = (float(x) for x in ground.split(","))
    return (u, v), (x, y)


def fit_homography(pairs):
    """-> (3x3 H mapping image px to ground metres, max reproj err m)."""
    if len(pairs) < 4:
        raise ValueError("need at least 4 image<->ground point pairs")
    src = np.array([p[0] for p in pairs], np.float64)
    dst = np.array([p[1] for p in pairs], np.float64)
    H, _mask = cv2.findHomography(src, dst, 0)
    if H is None:
        raise ValueError("homography estimation failed "
                         "(degenerate points?)")
    proj = cv2.perspectiveTransform(
        src.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.max(np.linalg.norm(proj - dst, axis=1)))
    return H, err


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="site YAML")
    ap.add_argument("--pair", action="append", required=True,
                    help="u,v:X,Y (image px : ground metres); repeat")
    ap.add_argument("--max-err-m", type=float, default=0.5,
                    help="refuse to write if reprojection error above")
    args = ap.parse_args(argv)

    pairs = [parse_pair(p) for p in args.pair]
    H, err = fit_homography(pairs)
    print(f"homography fitted from {len(pairs)} pairs; "
          f"max reprojection error {err:.3f} m")
    if err > args.max_err_m:
        raise SystemExit(
            f"error {err:.3f} m exceeds --max-err-m {args.max_err_m}; "
            f"re-measure the point pairs")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("scene", {})["homography"] = [
        [round(float(v), 8) for v in row] for row in H]
    with open(args.config, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"scene.homography written to {args.config}")


if __name__ == "__main__":
    main()
