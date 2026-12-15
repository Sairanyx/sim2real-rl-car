# car_camera.py
# (car only, not used in training) in case you have tilted camera.

import cv2
import numpy as np
import time

PIPELINE = ("nvarguscamerasrc sensor-id=0 sensor-mode=2 wbmode=3 ! "
            "video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! "
            "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink drop=1 max-buffers=1")

def open_camera():
    cap = cv2.VideoCapture(PIPELINE, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise RuntimeError("camera did not open (is donkeycar using it?)")
    return cap

def read_rgb(cap, warmup=60):
    for _ in range(warmup):          # let auto exposure settle
        cap.read()
    ok, bgr = cap.read()
    if not ok:
        raise RuntimeError("no frame")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

CROP_W, OUT_W, OUT_H = 960, 160, 120      # window of the 1280x720 frame

def prepare_camera_frame(frame_rgb, center_x):
    """frame_rgb: 720x1280x3 uint8 RGB. center_x: x (in the 1280 px frame)
    where the car's straight-ahead direction appears, e.g. 506."""
    h, w = frame_rgb.shape[:2]
    assert (w, h) == (1280, 720), f"unexpected frame size {w}x{h}"
    x0 = int(round(center_x)) - CROP_W // 2
    if not 0 <= x0 <= w - CROP_W:
        print(f"warning: center_x={center_x} is too far off center, window clamped")
        x0 = max(0, min(w - CROP_W, x0))
    crop = frame_rgb[:, x0:x0 + CROP_W]
    return cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)

class ShiftedCSICamera:
    """Donkeycar camera part: 1280x720 capture, shifted window, 160x120 RGB output."""
    def __init__(self, center_x):
        self.center_x = center_x
        self.cap = open_camera()
        for _ in range(60):                       # let auto exposure settle
            self.cap.read()
        self.frame = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
        self.running = True

    def update(self):                             # donkeycar runs this in a thread
        while self.running:
            ok, bgr = self.cap.read()
            if ok:
                self.frame = prepare_camera_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.center_x)
            else:
                time.sleep(0.01)

    def run_threaded(self):
        return self.frame

    def shutdown(self):
        self.running = False
        time.sleep(0.3)
        self.cap.release()