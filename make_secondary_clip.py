"""Synthetic secondary-strike clip (T2), in the style of
make_test_video.py.

Scripted: the lead car brakes hard and stops in the live lane (green
signal throughout); the follower approaches at constant speed and
never brakes. The follower's front bumper reaches the lead car's rear
at IMPACT_T — the secondary_strike alert must fire >= 2 s earlier.
Use --detector motion on this clip (blobs, not photoreal objects)."""
import cv2
import numpy as np

W, H, FPS, SECS = 640, 480, 30, 8
ROAD_Y0, ROAD_Y1 = 200, 280
STOP_X = 380
LIGHT_ROI = [560, 30, 26, 26]

LEAD_X0, LEAD_V, BRAKE_T, BRAKE_A = 280.0, 70.0, 1.5, 70.0
FOLLOW_X0, FOLLOW_V = -200.0, 100.0
CAR_W = 44

stop_t = BRAKE_T + LEAD_V / BRAKE_A                 # 2.5 s
lead_stop_x = LEAD_X0 + LEAD_V * BRAKE_T + LEAD_V ** 2 / (2 * BRAKE_A)
IMPACT_T = (lead_stop_x - CAR_W - FOLLOW_X0) / FOLLOW_V

writer = cv2.VideoWriter("secondary_clip.mp4",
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
    cv2.circle(frame, (x + w // 2, y + h // 2), 11, (0, 200, 0), -1)

    if t < BRAKE_T:
        lead_x = LEAD_X0 + LEAD_V * t
    elif t < stop_t:
        dt = t - BRAKE_T
        lead_x = LEAD_X0 + LEAD_V * BRAKE_T + LEAD_V * dt \
            - 0.5 * BRAKE_A * dt ** 2
    else:
        lead_x = lead_stop_x
    follow_x = min(FOLLOW_X0 + FOLLOW_V * t, lead_x - CAR_W)

    cv2.rectangle(frame, (int(lead_x), 246),
                  (int(lead_x) + CAR_W, 268), (30, 140, 220), -1)
    cv2.rectangle(frame, (int(follow_x), 246),
                  (int(follow_x) + CAR_W, 268), (220, 140, 30), -1)
    writer.write(frame)

writer.release()
print(f"wrote secondary_clip.mp4 ({SECS}s @ {FPS}fps); lead stops at "
      f"t={stop_t:.2f}s x={lead_stop_x:.0f}, scripted impact at "
      f"t={IMPACT_T:.2f}s")
