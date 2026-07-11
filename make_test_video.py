"""Generate a synthetic intersection clip + matching scene.json to validate
the pipeline end-to-end without real footage.

Scripted events:
  - car A approaches at speed, light turns red, does not brake -> runs it
  - car B approaches behind, brakes and stops at the line
  - pedestrian waits at kerb, then crosses while A is inbound
Use --detector motion on this clip (blobs, not photoreal objects)."""
import json
import cv2
import numpy as np

W, H, FPS, SECS = 640, 480, 30, 12
ROAD_Y0, ROAD_Y1 = 200, 280
STOP_X = 380
LIGHT_ROI = [560, 30, 26, 26]

scene = {
    "road_polygon": [[0, ROAD_Y0], [W, ROAD_Y0], [W, ROAD_Y1], [0, ROAD_Y1]],
    "crossing_zone": [[STOP_X + 20, ROAD_Y0], [STOP_X + 70, ROAD_Y0],
                      [STOP_X + 70, ROAD_Y1], [STOP_X + 20, ROAD_Y1]],
    "stop_line": [[STOP_X, ROAD_Y0], [STOP_X, ROAD_Y1]],
    "approach_dir": [1, 0],
    "light_roi": LIGHT_ROI,
    "px_per_m": 10.0,
}
with open("scene.json", "w") as f:
    json.dump(scene, f, indent=2)

writer = cv2.VideoWriter("test_clip.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                         FPS, (W, H))
N = FPS * SECS
red_at = 3.0  # light turns red at t=3s

car_a_x = -60.0          # runner: constant 90 px/s
car_b_x = -260.0         # stopper
car_b_v = 90.0
ped_y = ROAD_Y1 + 60.0   # waits, crosses at t=4s
ped_x = STOP_X + 45

for i in range(N):
    t = i / FPS
    frame = np.full((H, W, 3), 70, np.uint8)
    cv2.rectangle(frame, (0, ROAD_Y0), (W, ROAD_Y1), (55, 55, 55), -1)
    for x in range(0, W, 40):
        cv2.line(frame, (x, 240), (x + 20, 240), (160, 160, 160), 2)
    cv2.line(frame, (STOP_X, ROAD_Y0), (STOP_X, ROAD_Y1), (230, 230, 230), 3)
    for k in range(4):
        cv2.rectangle(frame, (STOP_X + 24, ROAD_Y0 + 8 + k * 18),
                      (STOP_X + 64, ROAD_Y0 + 18 + k * 18),
                      (200, 200, 200), -1)
    light = "green" if t < red_at else "red"
    lc = (0, 200, 0) if light == "green" else (0, 0, 230)
    x, y, w, h = LIGHT_ROI
    cv2.rectangle(frame, (x - 4, y - 4), (x + w + 4, y + h + 4),
                  (30, 30, 30), -1)
    cv2.circle(frame, (x + w // 2, y + h // 2), 11, lc, -1)

    car_a_x += 90.0 / FPS
    if t >= red_at and car_b_x < STOP_X - 30:
        car_b_v = max(0.0, car_b_v - 60.0 / FPS)
    car_b_x += car_b_v / FPS
    if t >= 2.8 and ped_y > ROAD_Y0 - 20:
        ped_y -= 45.0 / FPS

    cv2.rectangle(frame, (int(car_a_x), 246), (int(car_a_x) + 44, 268),
                  (30, 140, 220), -1)
    cv2.rectangle(frame, (int(car_b_x), 246), (int(car_b_x) + 44, 268),
                  (220, 140, 30), -1)
    cv2.rectangle(frame, (int(ped_x) - 5, int(ped_y) - 12),
                  (int(ped_x) + 5, int(ped_y) + 12), (60, 60, 200), -1)
    writer.write(frame)

writer.release()
print(f"wrote test_clip.mp4 ({SECS}s @ {FPS}fps) + scene.json")
