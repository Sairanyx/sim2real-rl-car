"""
Train the SAC driving model in the simulator.

Start the simulator first, then:
    python train_sac.py --timesteps 100000 --output run1

Continue from a checkpoint:
    python train_sac.py --output run1b --load models/sac_models/run1/checkpoints/sac_donkey_100000_steps.zip

Watch the training at http://localhost:6006 with:
    tensorboard --logdir models/sac_models/ --bind_all
"""

import argparse
import uuid
import os
import numpy as np
import math
import cv2
import time
import subprocess

from preprocessing import preprocess_frame, CROP_TOP, DebugImageCallback

import gymnasium as gym
import gym_donkeycar  # noqa: F401
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage

debugimg = False

# ============================================================
# ENVIRONMENTS
# ============================================================

env_list = [
    "donkey-generated-roads-v0",
    "donkey-warren-track-v0",
]

# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(description="SAC training for DonkeyCar")
parser.add_argument("--sim", type=str, default="manual", help="Path to Unity simulator. Use 'manual' when starting simulator yourself.")
parser.add_argument("--port", type=int, default=9091, help="DonkeySim TCP port.")
parser.add_argument("--env_name", type=str, default="donkey-generated-roads-v0", choices=env_list, help="DonkeySim environment.")
parser.add_argument("--timesteps", type=int, default=100000, help="Number of SAC training timesteps.")
parser.add_argument("--load", type=str, default=None, help="Path to existing SAC model to continue training.")
parser.add_argument("--test", action="store_true", help="Load the trained model and drive the simulator.")
parser.add_argument("--test_steps", type=int, default=5000, help="Number of simulator steps during testing.")
parser.add_argument("--output", type=str, default="sac_donkey", help="Path/name for final SAC model.(saved under models/sac_models/)")
args = parser.parse_args()

# Making directories

MODEL_DIR = "models/sac_models"
output_path = os.path.join(MODEL_DIR, args.output)
checkpoint_dir = os.path.join(output_path, "checkpoints")
tensorboard_dir = os.path.join(output_path, "tb_logs")

os.makedirs(output_path, exist_ok=True)
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(tensorboard_dir, exist_ok=True)

# ============================================================
# SAC HYPERPARAMETERS
# ============================================================

LEARNING_RATE = 3e-4            # Default: 3e-4
BUFFER_SIZE = 100000            # Default: 1000000, too much memory for images
LEARNING_STARTS = 1000          # Default: 100
BATCH_SIZE = 128                # Default: 256
TAU = 0.005                     # Default: 0.005
GAMMA = 0.99                    # Default: 0.99
TRAIN_FREQ = 1                  # Default: 1
GRADIENT_STEPS = 1              # Default: 1
ENT_COEF = "auto"               # Default: "auto"
CHECKPOINT_FREQ = 10000         # No default. Also exports an ONNX for the car

# ============================================================
# DONKEY SIM CONFIGURATION
# ============================================================

base_conf = {
    "exe_path": args.sim,
    "port": args.port,
    "bio": "SAC Learning to Drive",
    "guid": str(uuid.uuid4()),
    "host": "host.docker.internal",
    "body_style": "f1",
    "body_rgb": (255, 0, 0),
    "car_name": "SAC_Agent",
    "font_size": 10,
    "max_cte": 10.0,
    "frame_skip": 1,
    "throttle_min": 0.1,            # Real car never goes below thr_min (0.17), so don't learn to stop
    "throttle_max": 0.6,            # Real PolicyPilot treats raw >= 0.4 as full throttle

    "cam_config": {
        "img_w": 640,
        "img_h": 480,
        "img_d": 3,
        "fov": 50,

        # Camera position

        "offset_x": 0.0,
        "offset_y": 0.2,
        "offset_z": 1.0,
        "rot_x": -5.0,                # Looks a bit higher, closer to the real camera
    },
}


# ============================================================
# IMAGE PREPROCESSING WRAPPERS
# ============================================================

class SupersampleWrapper(gym.ObservationWrapper):
    """Shrinks the large simulator image to 160x120, the same way the car camera does."""

    def __init__(self, env, out_w=160, out_h=120):
        super().__init__(env)
        self.out_w, self.out_h = out_w, out_h
        self.observation_space = gym.spaces.Box(0, 255, (out_h, out_w, 3), dtype=np.uint8)

    def observation(self, obs):
        """Returns the smaller image."""
        if not getattr(self, "_printed", False):
            print("sim frame before resize:", obs.shape)
            self._printed = True
        return cv2.resize(obs, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)


class PoseJitterWrapper(gym.ObservationWrapper):
    """
    Moves the camera a little in every episode, because the real camera is never in exactly the same place.

    It changes the pitch, side position, height and zoom. Training only.
    """

    def __init__(self, env, fov=50.0, horizon_row=55, pitch_deg=1.0, shift_frac=0.02,
                 height_frac=0.05, fov_deg=3.0):
        super().__init__(env)
        self.h, self.w, _ = env.observation_space.shape
        self.fov, self.horizon_row = fov, horizon_row
        self.pitch_deg, self.shift_frac = pitch_deg, shift_frac
        self.height_frac, self.fov_deg = height_frac, fov_deg
        self.M = np.eye(3)[:2]

    def reset(self, **kwargs):
        """Picks a new random camera position for this episode."""
        rng = np.random.default_rng()
        half = math.radians(self.fov / 2)
        f = (self.h / 2) / math.tan(half)                                      # Focal length in pixels
        dy = f * math.tan(math.radians(rng.uniform(-self.pitch_deg, self.pitch_deg)))
        dx = rng.uniform(-self.shift_frac, self.shift_frac) * self.w
        sy = 1.0 + rng.uniform(-self.height_frac, self.height_frac)
        z = math.tan(half) / math.tan(math.radians((self.fov + rng.uniform(-self.fov_deg, self.fov_deg)) / 2))
        cx, cy, yh = self.w / 2, self.h / 2, self.horizon_row
        H = np.array([[1, 0, 0], [0, sy, yh * (1 - sy)], [0, 0, 1]])           # Height
        Z = np.array([[z, 0, cx * (1 - z)], [0, z, cy * (1 - z)], [0, 0, 1]])  # Zoom
        T = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]])                      # Pitch + side shift
        self.M = (T @ Z @ H)[:2]
        return super().reset(**kwargs)

    def observation(self, obs):
        """Applies the camera position to the image."""
        return cv2.warpAffine(obs, self.M, (self.w, self.h),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class CropGrayscaleWrapper(gym.ObservationWrapper):
    """Crops the image and makes it gray."""

    def __init__(self, env):
        super().__init__(env)
        h, w, _ = env.observation_space.shape
        new_h = h - CROP_TOP
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(new_h, w, 1), dtype=np.uint8
        )

    def observation(self, obs):
        """Return the 40x160 image the model sees."""
        return preprocess_frame(obs)


class AppearanceJitterWrapper(gym.ObservationWrapper):
    """
    Changes how the image looks, because the real camera is blurrier and noisier.

    It changes the brightness, contrast, noise, glare and blur. Training only.
    """

    def __init__(self, env, contrast=(0.75, 1.25), brightness=20, gamma=(0.8, 1.25),
                 noise_max=8.0, glare_max=2, glare_amp=(20, 60), blur_max=1.0):
        super().__init__(env)
        self.contrast, self.brightness, self.gamma = contrast, brightness, gamma
        self.noise_max, self.glare_max, self.glare_amp = noise_max, glare_max, glare_amp
        self.blur_max = blur_max
        self.h, self.w, _ = env.observation_space.shape
        self.yy, self.xx = np.mgrid[0:self.h, 0:self.w]
        self.rng = np.random.default_rng()
        self._new_episode()

    def _new_episode(self):
        """Picks new random settings."""
        r = self.rng
        self.c = r.uniform(*self.contrast)
        self.b = r.uniform(-self.brightness, self.brightness)
        self.g = r.uniform(*self.gamma)
        self.sigma = r.uniform(0.0, self.noise_max)
        self.blur = r.uniform(0.0, self.blur_max)          # Gaussian sigma in pixels, per episode
        self.glare = [(r.uniform(0, self.w), r.uniform(0, self.h), r.uniform(3, 10), r.uniform(*self.glare_amp))
                      for _ in range(int(r.integers(0, self.glare_max + 1)))]

    def reset(self, **kwargs):
        """Picks new settings at the start of each episode."""
        self._new_episode()
        return super().reset(**kwargs)

    def observation(self, obs):
        """Applies the settings to the image."""
        x = (obs[..., 0].astype(np.float32) / 255.0) ** self.g
        m = x.mean()
        x = ((x - m) * self.c + m) * 255.0 + self.b
        if self.blur > 0.3:
            x = cv2.GaussianBlur(x, (0, 0), self.blur)
        for cx, cy, s, a in self.glare:
            x += a * np.exp(-((self.xx - cx) ** 2 + (self.yy - cy) ** 2) / (2 * s * s))
        x += self.rng.normal(0.0, self.sigma, x.shape)
        return np.clip(x, 0, 255).astype(np.uint8)[..., np.newaxis]

# ============================================================
# TRACK VARIETY (training only)
# ============================================================

class TrackSwitchWrapper(gym.Wrapper):
    """
    Switches between the tracks every switch_every episodes, so the model does not learn only one track.

    Changing the track drops the simulator connection, so the environment is closed and made again.
    """

    def __init__(self, env, env_names, make_fn, switch_every=25, regen_every=0):   # regen_road makes a yellow-line asphalt road -> off
        super().__init__(env)
        self.names, self.make_fn = list(env_names), make_fn
        self.idx = self.names.index(args.env_name) if args.env_name in self.names else 0
        self.switch_every, self.regen_every = switch_every, regen_every
        self.episodes = 0
        self.rng = np.random.default_rng()

    def reset(self, **kwargs):
        """Counts the episode and change the track if it is time."""
        self.episodes += 1
        if self.switch_every and self.episodes % self.switch_every == 0:
            self._switch()
        elif self.regen_every and self.episodes % self.regen_every == 0 \
                and self.names[self.idx] == "donkey-generated-roads-v0":
            self._regen()
        return self.env.reset(**kwargs)

    def _regen(self):
        """Makes a new random road. Turned off, because it gives a road with a yellow line."""
        seed = int(self.rng.integers(0, 1_000_000))
        style = int(self.rng.integers(0, 4))
        turn = float(self.rng.uniform(0.7, 1.8))
        self.env.unwrapped.viewer.handler.queue_message({
            "msg_type": "regen_road", "road_style": str(style),
            "rand_seed": str(seed), "turn_increment": f"{turn:.2f}"})
        time.sleep(2.0)
        print(f"[track] new road: seed={seed} style={style} turn_increment={turn:.2f}")

    def _switch(self):
        """Closes the current track and open the next one."""
        try:
            self.env.unwrapped.viewer.exit_scene()
            time.sleep(1.0)
        except Exception as e:
            print("[track] exit_scene failed:", e)
        self.env.close()
        time.sleep(2.0)
        self.idx = (self.idx + 1) % len(self.names)
        self.env = self.make_fn(self.names[self.idx])
        print(f"[track] switched to {self.names[self.idx]}")

# ============================================================
# STEERING SMOOTHING (same as car/policy_pilot.py: steer = a*raw + (1-a)*prev)
# Set the same value in car/car_config.py POLICY["smoothing"].
# ============================================================

STEER_SMOOTHING = 0.5


class SteeringSmoothingWrapper(gym.ActionWrapper):
    """Smooths the steering the same way as the car does."""

    def __init__(self, env, alpha=STEER_SMOOTHING):
        super().__init__(env)
        self.alpha, self.prev = alpha, 0.0

    def reset(self, **kwargs):
        """Forgets the previous steering value."""
        self.prev = 0.0
        return self.env.reset(**kwargs)

    def action(self, action):
        """Mixes the new steering with the previous one."""
        action = np.array(action, dtype=np.float32).copy()
        action[0] = self.alpha * action[0] + (1.0 - self.alpha) * self.prev
        self.prev = float(action[0])
        return action

# ============================================================
# MIRROR (training only): half the episodes are a mirrored world, so the policy has
# no left/right bias from the sim tracks (the real track may turn the other way).
# ============================================================

class MirrorWrapper(gym.Wrapper):
    """Flips the world left to right in half of the episodes so the car learns both directions equally."""

    def __init__(self, env, p=0.5):
        super().__init__(env)
        self.p, self.flip = p, False
        self.rng = np.random.default_rng()

    def reset(self, **kwargs):
        """Decides if this episode is mirrored."""
        self.flip = bool(self.rng.random() < self.p)
        obs, info = self.env.reset(**kwargs)
        return (obs[:, ::-1].copy() if self.flip else obs), info

    def step(self, action):
        """Flips the steering and the image if the episode is mirrored."""
        if self.flip:
            action = np.array(action, dtype=np.float32).copy()
            action[0] = -action[0]
        obs, r, term, trunc, info = self.env.step(action)
        return (obs[:, ::-1].copy() if self.flip else obs), r, term, trunc, info

# ============================================================
# REWARD
# ============================================================

class SimpleRewardWrapper(gym.Wrapper):
    """
    Reward = centred on the line * speed + small survival bonus - steering penalties.

    Speed only pays when the car is on the line so it has to be fast and centred at the same time.
    """

    def __init__(self, env, max_cte=3.5, center_sigma=0.8, target_speed=1.5,
                 survival_bonus=0.05, steering_penalty=0.10, steer_mag_penalty=0.05):   # Lighter: smoothing handles wobble, S-turns need fast flips
        super().__init__(env)
        self.max_cte, self.center_sigma = max_cte, center_sigma
        self.target_speed = target_speed
        self.survival_bonus, self.steering_penalty = survival_bonus, steering_penalty
        self.steer_mag_penalty = steer_mag_penalty
        self.prev_steer = 0.0

    def reset(self, **kwargs):
        """Forgets the previous steering value."""
        self.prev_steer = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        """Takes one step and calculates the reward. Leaving the track gives -1 and ends the episode."""
        obs, _, terminated, truncated, info = self.env.step(action)
        cte = info.get("cte", 0.0)
        speed = info.get("forward_vel", 0.0)

        if abs(cte) > self.max_cte:
            return obs, -1.0, True, truncated, info

        center = float(np.exp(-(cte / self.center_sigma) ** 2))
        if speed <= self.target_speed:
            speed_term = max(0.0, speed / self.target_speed)
        elif speed <= 1.3 * self.target_speed:          # No penalty for a bit faster than target
            speed_term = 1.0
        else:
            speed_term = max(0.0, 1.0 - (speed - 1.3 * self.target_speed) / self.target_speed)
        reward = center * speed_term + self.survival_bonus

        steer = float(action[0])
        reward -= self.steering_penalty * abs(steer - self.prev_steer)   # No zig-zag
        reward -= self.steer_mag_penalty * steer * steer                 # No full lock unless needed
        self.prev_steer = steer
        return obs, reward, terminated, truncated, info

# ============================================================
# ENVIRONMENT
# ============================================================

def make_sim(env_name):
    """Opens one simulator track."""
    return gym.make(env_name, conf=dict(base_conf))


def make_env():
    """Puts all the wrappers together. The random changes are skipped in test mode."""
    env = make_sim(args.env_name)
    if not args.test:
        env = TrackSwitchWrapper(env, env_list, make_sim)
    env = SteeringSmoothingWrapper(env)       # Also in test mode: the car does the same
    env = SupersampleWrapper(env)
    if not args.test:
        env = PoseJitterWrapper(env, fov=base_conf["cam_config"]["fov"])
    env = CropGrayscaleWrapper(env)
    if not args.test:
        env = AppearanceJitterWrapper(env)
        env = MirrorWrapper(env)
    env = SimpleRewardWrapper(env)
    env = Monitor(env)
    return env


env = DummyVecEnv([make_env])
env = VecTransposeImage(env)

# ============================================================
# SAC CHECKPOINT CALLBACK
# ============================================================

class SACCheckpointCallback(BaseCallback):
    """Saves the model, the replay buffer and an ONNX file every save_freq steps."""

    def __init__(self, save_freq, save_path, name_prefix="sac_donkey", verbose=1):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix

    def _on_step(self):
        """Saves a checkpoint when it is time."""
        if self.num_timesteps % self.save_freq == 0:

            model_path = (
                f"{self.save_path}/"
                f"{self.name_prefix}_{self.num_timesteps}_steps"
            )

            buffer_path = model_path + "_buffer.pkl"

            self.model.save(model_path)

            # Keep only the newest replay buffer (~640 MB each)

            for old in os.listdir(self.save_path):
                if old.endswith("_buffer.pkl"):
                    os.remove(os.path.join(self.save_path, old))
            self.model.save_replay_buffer(buffer_path)

            # ONNX for the real car, in the background: models/onnx_models/sac/<run>_<steps>.onnx

            subprocess.Popen(["python", "export_onnx.py", "--algo", "sac", "--model", model_path + ".zip",
                              "--output", f"{args.output}_{self.num_timesteps}"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            if self.verbose:
                print()
                print("===================================")
                print("SAC CHECKPOINT SAVED")
                print("===================================")
                print("Model:", model_path + ".zip")
                print("Replay buffer:", buffer_path)
                print()

        return True

# ============================================================
# CODE LOG CALLBACK
# ============================================================

class CodeLogCallback(BaseCallback):
    """Saves this script in TensorBoard, so we know which settings each run used."""

    def _on_training_start(self) -> None:
        """Write the script to the TEXT tab."""
        with open(os.path.abspath(__file__)) as f:
            text = "\n".join("    " + line for line in f.read().splitlines())   # 4 spaces = code block
        self.logger.record("code/train_sac.py", text, exclude=("stdout", "log", "json", "csv"))
        self.logger.dump(self.num_timesteps)

    def _on_step(self) -> bool:
        """Nothing to do during training."""
        return True

# ============================================================
# TEST MODE
# ============================================================

if args.test:
    model_path = args.load or output_path
    print()
    print("===================================")
    print("SAC MODEL TEST")
    print("===================================")
    print("Model:", model_path)
    print("Environment:", args.env_name)
    print("Port:", args.port)
    print("Steps:", args.test_steps)
    print()

    model = SAC.load(model_path, env=env, device="cuda")
    obs = env.reset()

    try:
        for step in range(args.test_steps):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)

            if step % 20 == 0:
                steering = float(action[0][0])
                throttle = float(action[0][1])
                print(f"step={step:5d} | steering={steering:+.3f} | throttle={throttle:.3f}")

            if done[0]:
                obs = env.reset()

    except KeyboardInterrupt:
        print("\nTest interrupted.")
    finally:
        env.close()

    print("Test finished.")
    exit(0)

# ============================================================
# MODEL
# ============================================================

if args.load:
    print()
    print("Loading SAC model:")
    print(args.load)

    model = SAC.load(args.load, env=env, device="cuda", tensorboard_log=tensorboard_dir)

    buffer_path = args.load.replace(".zip", "_buffer.pkl")

    print("Loading replay buffer:")
    print(buffer_path)

    model.load_replay_buffer(buffer_path)
    print("Continuing SAC training...")

else:
    print()
    print("Creating new SAC model...")
    policy_kwargs = dict(net_arch=dict(pi=[256, 256], qf=[256, 256]))
    model = SAC("CnnPolicy", 
        env, 
        learning_rate=LEARNING_RATE, 
        buffer_size=BUFFER_SIZE,
        learning_starts=LEARNING_STARTS, 
        batch_size=BATCH_SIZE, 
        tau=TAU,
        gamma=GAMMA, 
        train_freq=TRAIN_FREQ, 
        gradient_steps=GRADIENT_STEPS,
        ent_coef=ENT_COEF, 
        policy_kwargs=policy_kwargs,
        optimize_memory_usage=True, 
        replay_buffer_kwargs=dict(handle_timeout_termination=False),
        verbose=1, 
        device="cuda",
        tensorboard_log=tensorboard_dir
        )

# ============================================================
# CHECKPOINTS
# ============================================================

checkpoint_callback = SACCheckpointCallback(
    save_freq=CHECKPOINT_FREQ, 
    save_path=checkpoint_dir, 
    name_prefix="sac_donkey"
    )


class SpeedLoggingCallback(BaseCallback):
    """Logs the average speed of each episode to TensorBoard."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_speeds = None

    def _on_training_start(self) -> None:
        """Make an empty speed list for each environment."""
        n_envs = self.training_env.num_envs
        self.episode_speeds = [[] for _ in range(n_envs)]

    def _on_step(self) -> bool:
        """Collect the speed and log the average when the episode ends."""
        infos = self.locals["infos"]
        dones = self.locals["dones"]

        for i, info in enumerate(infos):
            self.episode_speeds[i].append(info.get("forward_vel", 0.0))

            if dones[i]:
                speeds = self.episode_speeds[i]
                if speeds:
                    self.logger.record("rollout/avg_speed", sum(speeds) / len(speeds))
                self.episode_speeds[i] = []

        return True


speed_callback = SpeedLoggingCallback()
callbacks = [checkpoint_callback, speed_callback]
callbacks.append(CodeLogCallback())

# Debugs image

if debugimg:
    debug_callback = DebugImageCallback(save_freq=50, save_path="debug_images")
    callbacks.append(debug_callback)
    print("Debug image callback enabled to debug_images/")

# ============================================================
# TRAINING
# ============================================================

print()
print("===================================")
print("SAC TRAINING")
print("===================================")
print("Environment:", args.env_name)
print("Timesteps:", args.timesteps)
print("Buffer size:", BUFFER_SIZE)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Learning starts:", LEARNING_STARTS)
print("Output:", args.output)
print()


model.learn(
    total_timesteps=args.timesteps,
    callback=callbacks,
    progress_bar=True,
    reset_num_timesteps=False,
    log_interval=10,
    tb_log_name=args.output
)

# ============================================================
# SAVE MODEL
# ============================================================

model.save(output_path)

buffer_path = output_path + "_buffer.pkl"
model.save_replay_buffer(buffer_path)

print()
print("===================================")
print("TRAINING COMPLETE")
print("===================================")
print("Model saved to:", output_path + ".zip")
print("Replay buffer saved to:", buffer_path)

# ============================================================
# CLOSE
# ============================================================

env.close()
