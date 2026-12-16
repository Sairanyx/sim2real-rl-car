"""
Simple way to drive the car with an ONNX model, without the Donkeycar web page.

    python drive_onnx.py --steps 100 --save-every 20      # Camera test, car does not move
    python drive_onnx.py --model run1.onnx --dry-run      # Model runs, car does not move
    python drive_onnx.py --model run1.onnx                # Drives

--max-throttle scales the throttle down again (0.2 by default). Use 1.0 for the same speed as manage.py.
"""

import argparse, os, time
import cv2, numpy as np, onnxruntime as ort
from car_camera import open_camera, prepare_camera_frame
from car_config import CAM_CENTER_X, CAM_CROP_TOP, POLICY
from preprocessing import preprocess_frame
from policy_pilot import PolicyPilot

I2C_BUS, PCA_ADDR = 7, 0x40
STEER_LEFT, STEER_RIGHT = 465, 335               # From donkey calibrate, compare with myconfig.py
THR_MAX, THR_ZERO, THR_MIN = 490, 370, 220

p = argparse.ArgumentParser()
p.add_argument("--model", default=None, help="without a model: camera + preprocessing test only")
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--hz", type=float, default=20.0, help="must match the sim's control rate")
p.add_argument("--max-throttle", type=float, default=0.2)
p.add_argument("--center-x", type=float, default=CAM_CENTER_X)
p.add_argument("--crop-top", type=int, default=CAM_CROP_TOP)
p.add_argument("--dry-run", action="store_true", help="run the model but don't drive")
p.add_argument("--save-every", type=int, default=0, help="save the observation every N steps")
a = p.parse_args()

if a.model is None:
    print("no --model given: camera-test mode, the car will not be driven")
a.dry_run = a.dry_run or a.model is None

pilot = None
if a.model:
    pilot = PolicyPilot(a.model, a.crop_top, **{**POLICY, "print_every": 0})

steering = throttle = None
if not a.dry_run:
    from donkeycar.parts.actuator import PCA9685, PWMSteering, PWMThrottle
    steering = PWMSteering(PCA9685(0, PCA_ADDR, busnum=I2C_BUS), left_pulse=STEER_LEFT, right_pulse=STEER_RIGHT)
    throttle = PWMThrottle(PCA9685(1, PCA_ADDR, busnum=I2C_BUS),
                           max_pulse=THR_MAX, zero_pulse=THR_ZERO, min_pulse=THR_MIN)

cap = open_camera()
for _ in range(60):                                    # Lets auto exposure settle
    cap.read()


def observe():
    """Reads one camera frame and prepare it for the model."""
    ok, bgr = cap.read()
    return prepare_camera_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), a.center_x) if ok else None


if observe() is None:
    raise SystemExit("no frame from the camera")
if a.save_every:
    os.makedirs("drive_debug", exist_ok=True)
if not a.dry_run:
    for s in (3, 2, 1):
        print(f"driving in {s}..."); time.sleep(1)

dt = 1.0 / a.hz
next_t = t0 = time.time()
n = 0
try:
    for step in range(a.steps):
        frame = observe()                              # 160x120 RGB
        if frame is None:
            print("no frame, stopping"); break
        if pilot is not None:
            steer, thr = pilot.run(frame)
            thr *= a.max_throttle
            line = f"steering={steer:+.3f} throttle={thr:.3f}"
        else:
            steer = thr = 0.0
            o = preprocess_frame(frame, a.crop_top)[..., 0]
            line = f"mean={o.mean():.0f} p5={int(np.percentile(o, 5))} p95={int(np.percentile(o, 95))}"
        if step % 10 == 0:
            print(f"step={step:5d} {line}")
        if a.save_every and step % a.save_every == 0:
            cv2.imwrite(f"drive_debug/obs_{step:05d}.png", preprocess_frame(frame, a.crop_top)[..., 0])
        if steering is not None:
            steering.run(steer); throttle.run(thr)
        n += 1
        next_t += dt
        delay = next_t - time.time()
        if delay > 0:
            time.sleep(delay)
        else:
            next_t = time.time()
except KeyboardInterrupt:
    pass
finally:
    if steering is not None:
        steering.run(0); throttle.run(0)                # Always end centered and stopped
    cap.release()
    print(f"ran {n} steps at {n / max(time.time() - t0, 1e-6):.1f} Hz")
