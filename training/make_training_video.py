"""Video of the policy at different training checkpoints driving in the sim.
Left: the car's camera. Right: what the policy sees (40x160 grayscale) + steering / speed.

    python make_training_video.py --out media/training_progress.mp4
"""
import argparse, time, uuid
import cv2, numpy as np, gymnasium as gym, gym_donkeycar  # noqa: F401
import onnxruntime as ort
from preprocessing import preprocess_frame

p = argparse.ArgumentParser()
p.add_argument("--out", default="training_progress.mp4")
p.add_argument("--steps", type=int, default=260)
p.add_argument("--env", default="donkey-generated-roads-v0")
a = p.parse_args()

M = "models/onnx_models/sac/"
stages = [("10k steps - just started", M + "run2_10000.onnx"),
          ("40k steps - learning the line", M + "run2_40000.onnx"),
          ("80k steps - driving", M + "run2_80000.onnx"),
          ("180k steps - final model (demo day)", M + "run2b_180000_sym.onnx")]

conf = {"exe_path": "manual", "port": 9091, "host": "host.docker.internal", "guid": str(uuid.uuid4()),
        "body_style": "f1", "body_rgb": (255, 0, 0), "car_name": "SAC", "font_size": 10,
        "max_cte": 10.0, "throttle_min": 0.1, "throttle_max": 0.6,
        "cam_config": {"img_w": 640, "img_h": 480, "img_d": 3, "fov": 50,
                       "offset_x": 0.0, "offset_y": 0.2, "offset_z": 1.0, "rot_x": -5.0}}
W, H, FPS = 1280, 540, 20
vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
env = gym.make(a.env, conf=conf)

def card(text, sub, n=FPS * 2):
    f = np.full((H, W, 3), 20, np.uint8)
    cv2.putText(f, text, (60, 250), cv2.FONT_HERSHEY_DUPLEX, 1.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(f, sub, (60, 310), cv2.FONT_HERSHEY_DUPLEX, 0.9, (180, 180, 180), 1, cv2.LINE_AA)
    for _ in range(n): vw.write(f)

card("Training a self-driving car with RL", "SAC in a Unity simulator -> ONNX -> real JetRacer", FPS * 3)
for title, model in stages:
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    card(title, model.split("/")[-1], FPS)
    frame, _ = env.reset(); prev = 0.0
    for step in range(a.steps):
        small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
        obs = preprocess_frame(small)[..., 0]
        act = sess.run(None, {"observation": obs[None, None]})[0][0]
        steer = 0.5 * float(act[0]) + 0.5 * prev; prev = steer           # same smoothing as the real car
        frame, _, term, trunc, info = env.step(np.array([steer, float(act[1])], dtype=np.float32))
        # compose
        out = np.full((H, W, 3), 25, np.uint8)
        cam = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (720, 540))
        out[:, :720] = cam
        big = cv2.cvtColor(cv2.resize(obs, (520, 130), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        out[60:190, 740:1260] = big
        cv2.putText(out, "what the policy sees (40x160)", (740, 45), 0, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        cx = 1000; cv2.rectangle(out, (760, 240), (1240, 270), (80, 80, 80), 1)
        cv2.rectangle(out, (cx, 242), (int(cx + 238 * steer), 268), (0, 200, 0), -1)
        cv2.putText(out, f"steering {steer:+.2f}", (760, 230), 0, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(out, f"speed {info.get('forward_vel', 0):.2f}   off-centre {abs(info.get('cte', 0)):.2f}",
                    (760, 320), 0, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(out, title, (760, 400), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 200, 255), 1, cv2.LINE_AA)
        cv2.putText(out, "SAC policy, deterministic", (760, 440), 0, 0.55, (160, 160, 160), 1, cv2.LINE_AA)
        if term or trunc or abs(info.get("cte", 0)) > 3.5:
            cv2.putText(out, "CRASH - reset", (40, 80), cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 0, 255), 2, cv2.LINE_AA)
            for _ in range(FPS // 2): vw.write(out)
            frame, _ = env.reset(); prev = 0.0
        vw.write(out)
    print("done", title, flush=True)
card("Then: the same model on the real car", "1st place - Autonomous Car RL Challenge 2026, Turku UAS", FPS * 3)
vw.release()
env.unwrapped.viewer.exit_scene(); time.sleep(1); env.close()
print("saved", a.out)
