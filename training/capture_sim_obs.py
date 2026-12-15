"""Save what the policy sees in the sim, in the same style as Real_car/camera_check.py.

Uses the exact wrapper classes and base_conf from train_sac.py (parsed out of the file,
so this always matches training), drives slowly straight ahead and saves:
  sim_obs/full_XXXX.png      160x120 frame (x4) with the crop row in green   (like check_full.png)
  sim_obs/clean_XXXX.png     policy input, test pipeline (no jitter)        (like check_obs.png)
  sim_obs/jitter_XXXX.png    policy input, training pipeline (pose + appearance jitter)

    python capture_sim_obs.py --env_name donkey-generated-roads-v0 --steps 200 --every 20
"""
import argparse, ast, os, uuid
import cv2, numpy as np, gymnasium as gym, gym_donkeycar  # noqa: F401
from preprocessing import preprocess_frame, CROP_TOP

p = argparse.ArgumentParser()
p.add_argument("--env_name", default="donkey-generated-roads-v0")
p.add_argument("--port", type=int, default=9091)
p.add_argument("--steps", type=int, default=200)
p.add_argument("--every", type=int, default=20)
p.add_argument("--throttle", type=float, default=0.25)
p.add_argument("--out", default="sim_obs")
a = p.parse_args()

# ---- pull base_conf + wrapper classes out of train_sac.py without running it ----
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_sac.py")).read()
ns = dict(np=np, cv2=cv2, gym=gym, math=__import__("math"), uuid=uuid,
          preprocess_frame=preprocess_frame, CROP_TOP=CROP_TOP,
          args=argparse.Namespace(sim="manual", port=a.port))
for node in ast.parse(src).body:
    is_conf = isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "base_conf" for t in node.targets)
    if is_conf or (isinstance(node, ast.ClassDef) and node.name.endswith("Wrapper")):
        exec(compile(ast.Module([node], []), "train_sac.py", "exec"), ns)
conf = ns["base_conf"]
print("camera:", conf["cam_config"])

def big(gray):                              # x4 + red center line, like camera_check.py
    b = cv2.cvtColor(cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    cv2.line(b, (b.shape[1] // 2, 0), (b.shape[1] // 2, b.shape[0]), (0, 0, 255), 1)
    return b

env = ns["SupersampleWrapper"](gym.make(a.env_name, conf=conf))   # -> 160x120 RGB, same as training
pose = ns["PoseJitterWrapper"](env, fov=conf["cam_config"].get("fov", 50))
look = ns["AppearanceJitterWrapper"](ns["CropGrayscaleWrapper"](pose))
os.makedirs(a.out, exist_ok=True)

obs, _ = env.reset(); pose.reset(); look.reset()
for step in range(a.steps):
    obs, _, term, trunc, info = env.step(np.array([0.0, a.throttle]))
    if step % a.every == 0:
        clean = preprocess_frame(obs)[..., 0]
        jit = look.observation(preprocess_frame(pose.observation(obs)))[..., 0]
        full = cv2.cvtColor(cv2.resize(obs, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR)
        cv2.line(full, (0, CROP_TOP * 4), (639, CROP_TOP * 4), (0, 255, 0), 1)
        cv2.line(full, (320, 0), (320, 479), (0, 0, 255), 1)
        cv2.imwrite(f"{a.out}/full_{step:04d}.png", full)
        cv2.imwrite(f"{a.out}/clean_{step:04d}.png", big(clean))
        cv2.imwrite(f"{a.out}/jitter_{step:04d}.png", big(jit))
        print(f"step {step}: cte={info.get('cte', 0):+.2f} mean={clean.mean():.0f} "
              f"p5={int(np.percentile(clean, 5))} p95={int(np.percentile(clean, 95))}")
    if term or trunc:
        obs, _ = env.reset(); pose.reset(); look.reset()
env.close()
print("saved to", a.out)
