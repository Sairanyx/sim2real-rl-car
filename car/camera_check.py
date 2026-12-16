"""
Checks that the camera is centred and sees the same view as the simulator.

Put the car straight on a dashed line or center of the track line and run:
    python camera_check.py

Then compare check_obs.png with the simulator images.
"""

import argparse, cv2, numpy as np
from car_camera import open_camera, read_rgb, prepare_camera_frame
from car_config import CAM_CENTER_X, CAM_CROP_TOP
from preprocessing import preprocess_frame


def tape_x(gray, r0=0.70, r1=0.88, c0=0.2, c1=0.8):
    """Finds the x position of the dark tape in the lower part of the image."""
    h, w = gray.shape
    band = gray[int(h*r0):int(h*r1), :].astype(float).mean(axis=0)
    k = max(3, w // 64)
    band = np.convolve(band, np.ones(k) / k, mode='same')
    lo, hi = int(w*c0), int(w*c1)
    seg = band[lo:hi]
    i = int(np.argmin(seg))
    thr = (seg.min() + np.median(seg)) / 2
    l = r = i
    while l > 0 and seg[l-1] < thr: l -= 1
    while r < len(seg)-1 and seg[r+1] < thr: r += 1
    return lo + (l + r) / 2


p = argparse.ArgumentParser()
p.add_argument("--center-x", type=float, default=CAM_CENTER_X)
args = p.parse_args()

cap = open_camera(); rgb = read_rgb(cap); cap.release()
x_raw = tape_x(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
frame = prepare_camera_frame(rgb, args.center_x)               # 160x120 RGB
x_out = tape_x(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))
obs = preprocess_frame(frame, CAM_CROP_TOP)[..., 0]            # 40x160 gray
near = obs[-20:]

print(f"raw frame: tape at x={x_raw:.0f} -> suggested CAM_CENTER_X = {x_raw:.0f}")
print(f"processed (CAM_CENTER_X={args.center_x:.0f}): tape at {x_out/160:.3f} of the width (0.500 = centered)")
print("bottom rows: p1", int(np.percentile(near, 1)),
      "median", int(np.median(near)), "p95", int(np.percentile(near, 95)))

big = cv2.cvtColor(cv2.resize(obs, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
cv2.line(big, (big.shape[1]//2, 0), (big.shape[1]//2, big.shape[0]), (0, 0, 255), 1)
cv2.imwrite("check_obs.png", big)                              # What the policy sees, 4x, center line in red

full = cv2.cvtColor(cv2.resize(frame, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR)
for row in (CAM_CROP_TOP, CAM_CROP_TOP + 40):
    cv2.line(full, (0, row*4), (639, row*4), (0, 255, 0), 1)
cv2.line(full, (320, 0), (320, 479), (0, 0, 255), 1)
cv2.imwrite("check_full.png", full)                             # Uncropped frame with the crop rows in green

raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
cv2.line(raw, (int(args.center_x), 0), (int(args.center_x), 719), (0, 0, 255), 2)
cv2.imwrite("check_raw.jpg", raw)                               # Full frame with the window center marked
