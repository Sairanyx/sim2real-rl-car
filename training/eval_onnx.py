"""
Test ONNX models in the simulator, with the same steering smoothing as the car.

    python eval_onnx.py models/onnx_models/sac/run1_sym.onnx [more.onnx ...] --steps 600

For each model and track it prints the crashes, longest run, distance from the line (cte), wobble and speed.
"""

import argparse, time, uuid
import cv2, numpy as np, gymnasium as gym, gym_donkeycar  # noqa: F401
import onnxruntime as ort
from preprocessing import preprocess_frame

p = argparse.ArgumentParser()
p.add_argument("models", nargs="+")
p.add_argument("--steps", type=int, default=600, help="steps per track")
p.add_argument("--smoothing", type=float, default=0.5)
p.add_argument("--max_cte", type=float, default=3.5)
p.add_argument("--tracks", nargs="+", default=["donkey-generated-roads-v0", "donkey-warren-track-v0"])
a = p.parse_args()

# Same simulator settings as in training

conf = {"exe_path": "manual", "port": 9091, "host": "host.docker.internal", "guid": str(uuid.uuid4()),
        "body_style": "f1", "body_rgb": (0, 128, 255), "car_name": "EVAL", "font_size": 10,
        "max_cte": 10.0, "frame_skip": 1, "throttle_min": 0.1, "throttle_max": 0.6,
        "cam_config": {"img_w": 640, "img_h": 480, "img_d": 3, "fov": 50,
                       "offset_x": 0.0, "offset_y": 0.2, "offset_z": 1.0, "rot_x": -5.0}}


def obs_of(frame):
    """Turn a simulator frame into the 40x160 image the model sees."""
    small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
    return preprocess_frame(small)[..., 0]                       # 40x160 uint8, same as training

# Drives every model on every track

results = []
for track in a.tracks:
    env = gym.make(track, conf=dict(conf))
    for model in a.models:
        sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        frame, _ = env.reset()
        prev = 0.0; ctes, dsteer, speeds = [], [], []; crashes = 0; run = 0; best_run = 0
        for _ in range(a.steps):
            act = sess.run(None, {"observation": obs_of(frame)[None, None]})[0][0]
            steer = a.smoothing * float(act[0]) + (1 - a.smoothing) * prev
            dsteer.append(abs(steer - prev)); prev = steer
            frame, _, term, trunc, info = env.step(np.array([steer, float(act[1])], dtype=np.float32))
            cte = float(info.get("cte", 0.0)); ctes.append(abs(cte)); speeds.append(info.get("forward_vel", 0.0))
            run += 1
            if term or trunc or abs(cte) > a.max_cte:
                crashes += 1; best_run = max(best_run, run); run = 0; prev = 0.0
                frame, _ = env.reset()

        # Results for this model and track

        best_run = max(best_run, run)
        r = dict(model=model.split("/")[-1], track=track.split("-")[1], crashes=crashes, longest=best_run,
                 cte=np.mean(ctes), wobble=np.mean(dsteer), speed=np.mean(speeds))
        results.append(r)
        print(f"{r['model']:24s} {r['track']:9s} crashes={crashes:2d} longest={best_run:4d}  "
              f"|cte|={r['cte']:.2f}  wobble={r['wobble']:.3f}  speed={r['speed']:.2f}", flush=True)
    env.unwrapped.viewer.exit_scene(); time.sleep(1.0); env.close(); time.sleep(2.0)

# Both tracks together

print("\nsummary (both tracks):")
for m in a.models:
    rs = [r for r in results if r["model"] == m.split("/")[-1]]
    print(f"{rs[0]['model']:24s} crashes={sum(r['crashes'] for r in rs):3d}  |cte|={np.mean([r['cte'] for r in rs]):.2f}  "
          f"wobble={np.mean([r['wobble'] for r in rs]):.3f}  speed={np.mean([r['speed'] for r in rs]):.2f}")
