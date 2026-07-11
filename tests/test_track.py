import numpy as np

from ff.detect import Detection
from ff.track import Tracker

DT = 1 / 30.0


def _det(x, y, label="vehicle"):
    return Detection((x - 22, y - 11, 44, 22), label)


def test_tracker_follows_constant_velocity():
    tk = Tracker(dt=DT)
    confirmed = []
    for i in range(30):
        x = 100 + 3.0 * i  # 3 px/frame = 90 px/s
        confirmed = tk.step([_det(x, 240)])
    assert len(confirmed) == 1
    tr = confirmed[0]
    assert abs(tr.pos[0] - (100 + 3.0 * 29)) < 5
    assert abs(tr.speed - 90.0) < 12  # px/s
    assert abs(tr.vel[1]) < 5


def test_object_permanence_for_stalled_object():
    tk = Tracker(dt=DT)
    # object drives in, slows and stops
    xs = list(np.linspace(100, 200, 25)) + [200] * 15
    tracks = []
    for x in xs:
        tracks = tk.step([_det(x, 240)])
    tid = tracks[0].id
    pos = tracks[0].pos
    # background model 'loses' it: no detections for 3 seconds
    for _ in range(90):
        tracks = tk.step([])
    assert [t.id for t in tracks] == [tid]
    assert np.linalg.norm(tracks[0].pos - pos) < 8  # pinned in place
