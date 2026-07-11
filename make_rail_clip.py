"""Synthetic level-crossing clip for the rail module.
Scripted: pedestrian walks toward lineside restricted zone (predicted
incursion, then incursion); car drives onto crossing and stalls; train
enters and closes on the stalled car -> collision countdown."""
import cv2
import numpy as np

W, H, FPS, SECS = 640, 480, 30, 14
TRACK_Y0, TRACK_Y1 = 150, 260
ROAD_Y0, ROAD_Y1 = 320, 400
CROSS_X0, CROSS_X1 = 280, 360

writer = cv2.VideoWriter("rail_clip.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                         FPS, (W, H))
N = FPS * SECS

train_x = -420.0
car_y = H + 30.0
car_stalled_y = (TRACK_Y0 + TRACK_Y1) / 2
ped_x, ped_y = 60.0, 90.0

for i in range(N):
    t = i / FPS
    f = np.full((H, W, 3), 68, np.uint8)
    # platform, lineside zone, track corridor, road
    cv2.rectangle(f, (0, 60), (W, 120), (90, 90, 90), -1)       # platform
    cv2.rectangle(f, (0, 120), (W, 150), (60, 75, 60), -1)      # lineside
    cv2.rectangle(f, (0, TRACK_Y0), (W, TRACK_Y1), (50, 50, 55), -1)
    for y in (TRACK_Y0 + 25, TRACK_Y1 - 25):
        cv2.line(f, (0, y), (W, y), (110, 110, 115), 3)
    for x in range(0, W, 26):
        cv2.line(f, (x, TRACK_Y0 + 18), (x, TRACK_Y1 - 18), (80, 70, 60), 4)
    cv2.rectangle(f, (0, ROAD_Y0), (W, ROAD_Y1), (55, 55, 55), -1)
    cv2.rectangle(f, (CROSS_X0, TRACK_Y0), (CROSS_X1, ROAD_Y1),
                  (75, 75, 75), -1)
    lc = (0, 0, 230) if t > 4 else (0, 200, 0)
    cv2.rectangle(f, (556, 26), (590, 60), (30, 30, 30), -1)
    cv2.circle(f, (573, 43), 11, lc, -1)

    # pedestrian: walks down from platform into lineside zone, then stops
    if t > 1 and ped_y < 135:
        ped_y += 20.0 / FPS
    cv2.rectangle(f, (int(ped_x) - 5, int(ped_y) - 12),
                  (int(ped_x) + 5, int(ped_y) + 12), (60, 60, 200), -1)

    # car: drives up the crossing road, stalls on the tracks at t~5
    car_v = 70.0 if t < 5 else 0.0
    if car_y > car_stalled_y:
        car_y -= max(car_v, 0.1 if t < 5 else 0) / FPS * 1.0
        car_y = max(car_y, car_stalled_y)
    cv2.rectangle(f, (CROSS_X0 + 22, int(car_y) - 12),
                  (CROSS_X0 + 58, int(car_y) + 12), (30, 140, 220), -1)

    # train: enters at t=7 from the left, 150 px/s
    if t >= 7:
        train_x += 150.0 / FPS
    cv2.rectangle(f, (int(train_x), TRACK_Y0 + 20),
                  (int(train_x) + 400, TRACK_Y1 - 20), (160, 160, 40), -1)
    cv2.rectangle(f, (int(train_x) + 380, TRACK_Y0 + 28),
                  (int(train_x) + 398, TRACK_Y1 - 28), (200, 220, 220), -1)

    writer.write(f)

writer.release()
print(f"wrote rail_clip.mp4 ({SECS}s @ {FPS}fps)")
