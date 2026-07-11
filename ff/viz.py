"""Overlay: scene geometry, tracks, hypothesis fans, active alerts."""
import cv2
import numpy as np

_HYP_COLORS = {
    "proceed": (200, 200, 60), "stop": (60, 200, 60),
    "run_red": (0, 0, 240), "cross": (0, 120, 255),
    "wait": (160, 160, 160), "walk_away": (140, 140, 60),
}
_SEV_COLOR = {"medium": (0, 200, 255), "high": (0, 120, 255),
              "critical": (0, 0, 255)}


def draw(frame, predictions, events, scene):
    out = frame.copy()
    if scene.road_polygon is not None:
        cv2.polylines(out, [scene.road_polygon.astype(int)], True,
                      (90, 90, 90), 1)
    if scene.crossing_zone is not None:
        cv2.polylines(out, [scene.crossing_zone.astype(int)], True,
                      (180, 180, 90), 1)
    if scene.stop_line is not None:
        p1, p2 = scene.stop_line.astype(int)
        cv2.line(out, tuple(p1), tuple(p2), (200, 200, 200), 1)
    cv2.putText(out, f"signal: {scene.light}", (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 230) if scene.light == "red" else (0, 200, 0), 1)

    for track, _intent, hyps in predictions:
        x, y, w, h = (int(v) for v in track.box)
        cv2.rectangle(out, (x, y), (x + w, y + h), (240, 240, 240), 1)
        cv2.putText(out, f"{track.label[:1]}{track.id}", (x, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
        for hyp in hyps:
            if hyp.prob < 0.15 or len(hyp.points) < 2:
                continue
            color = _HYP_COLORS.get(hyp.label, (200, 200, 200))
            pts = hyp.points.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], False, color, 1)
            k = len(hyp.points) - 1
            cv2.circle(out, tuple(hyp.points[k].astype(int)),
                       max(2, int(hyp.sigma[k] * 0.5)), color, 1)

    y0 = out.shape[0] - 8
    for evt in list(events)[-3:]:
        sev = evt.get("severity")
        text = f"{evt.get('type', evt.get('topic', '?'))}: " \
               f"{'; '.join(evt.get('rationale', []))}"
        cv2.putText(out, text[:110], (8, y0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    _SEV_COLOR.get(sev, (200, 200, 200)), 1)
        y0 -= 16
    return out
