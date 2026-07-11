"""Synthetic queue-end clip (T3), in the style of make_test_video.py.

Scripted: two cars queue at a red signal (head at the stop line);
an approaching car closes at 10 m/s and only harsh-brakes at
BRAKE_GAP px from the tail — the queue_end_impact alert must precede
that scripted harsh-brake moment.
Use --detector motion on this clip (blobs, not photoreal objects)."""
import cv2
import numpy as np

W, H, FPS, SECS = 640, 480, 30, 8
ROAD_Y0, ROAD_Y1 = 200, 280
STOP_X = 380
LIGHT_ROI = [560, 30, 26, 26]
CAR_W = 44

# (start x, stop x of left edge): head stops with its front bumper at
# the line, the second car 10 px behind it
QUEUE = [(200.0, STOP_X - CAR_W), (110.0, STOP_X - 2 * CAR_W - 10)]
Q_V, Q_A = 80.0, 80.0

APP_X0, APP_V, APP_A = -400.0, 100.0, 75.0
BRAKE_GAP = 85.0                       # px from tail rear when braking
TAIL_X = QUEUE[1][1]
BRAKE_T = (TAIL_X - BRAKE_GAP - CAR_W - APP_X0) / APP_V


def queue_x(t, x0, x_stop):
    decel_at = x_stop - Q_V ** 2 / (2 * Q_A)
    x = x0 + Q_V * t
    if x < decel_at:
        return x
    t0 = (decel_at - x0) / Q_V
    dt = min(t - t0, Q_V / Q_A)
    return decel_at + Q_V * dt - 0.5 * Q_A * dt ** 2


writer = cv2.VideoWriter("queue_clip.mp4",
                         cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
N = FPS * SECS

for i in range(N):
    t = i / FPS
    frame = np.full((H, W, 3), 70, np.uint8)
    cv2.rectangle(frame, (0, ROAD_Y0), (W, ROAD_Y1), (55, 55, 55), -1)
    for x in range(0, W, 40):
        cv2.line(frame, (x, 240), (x + 20, 240), (160, 160, 160), 2)
    cv2.line(frame, (STOP_X, ROAD_Y0), (STOP_X, ROAD_Y1),
             (230, 230, 230), 3)
    x, y, w, h = LIGHT_ROI
    cv2.rectangle(frame, (x - 4, y - 4), (x + w + 4, y + h + 4),
                  (30, 30, 30), -1)
    cv2.circle(frame, (x + w // 2, y + h // 2), 11, (0, 0, 230), -1)

    for k, (x0, x_stop) in enumerate(QUEUE):
        qx = queue_x(t, x0, x_stop)
        color = (30, 140, 220) if k == 0 else (30, 190, 120)
        cv2.rectangle(frame, (int(qx), 246), (int(qx) + CAR_W, 268),
                      color, -1)

    if t < BRAKE_T:
        ax = APP_X0 + APP_V * t
    else:
        dt = min(t - BRAKE_T, APP_V / APP_A)
        ax = APP_X0 + APP_V * BRAKE_T + APP_V * dt \
            - 0.5 * APP_A * dt ** 2
    cv2.rectangle(frame, (int(ax), 246), (int(ax) + CAR_W, 268),
                  (220, 140, 30), -1)
    writer.write(frame)

writer.release()
final_gap = TAIL_X - (APP_X0 + APP_V * BRAKE_T
                      + APP_V ** 2 / (2 * APP_A) + CAR_W)
print(f"wrote queue_clip.mp4 ({SECS}s @ {FPS}fps); queue tail at "
      f"x={TAIL_X:.0f}, scripted harsh brake at t={BRAKE_T:.2f}s "
      f"(stops {final_gap:.0f} px short of the tail)")
