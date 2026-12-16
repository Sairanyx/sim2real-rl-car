"""Runs the trained model on the car. Used by both manage.py and drive_onnx.py."""

import os, time
import cv2
import numpy as np
from preprocessing import preprocess_frame


class PolicyPilot:
    """Takes a camera frame and returns steering and throttle."""

    def __init__(self, model_path, crop_top, smoothing=1.0, deadzone=0.0,
                 steer_limits=(-1.0, 1.0), 
                 throttle_max=0.26, thr_min=0.16, thr_dead=0.0,
                 invert_throttle=False, input_scale=1.0, print_every=20,
                 debug_dir=None, debug_every=0, debug_full=False):
        import onnxruntime as ort
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.inp = self.session.get_inputs()[0]
        self.crop_top = crop_top
        self.alpha, self.deadzone = smoothing, deadzone
        self.steer_limits = steer_limits
        self.throttle_max = throttle_max
        self.thr_min, self.thr_dead = thr_min, thr_dead
        self.invert_throttle = invert_throttle
        self.input_scale = input_scale
        self.print_every = print_every
        self.prev_steer, self.n, self.checked = 0.0, 0, False
        print("model input:", self.inp.name, self.inp.shape, self.inp.type)
        if self.inp.type == "tensor(float)":
            print(f"float input: feeding pixel values x {input_scale}; "
                  "set input_scale to 1/255 in car_config.POLICY if the export expects 0..1")

        # Debug images: POLICY_DEBUG=N in the environment saves every N-th step, no editing needed

        env = os.environ.get("POLICY_DEBUG")
        if env:
            debug_every = int(env) if env.isdigit() and int(env) > 0 else 5
            debug_dir = debug_dir or "drive_debug"
        self.debug_every, self.debug_full = debug_every, debug_full
        self.debug_dir = self.log = None
        if debug_dir and debug_every:
            self.debug_dir = os.path.join(debug_dir, time.strftime("run_%Y%m%d_%H%M%S"))
            os.makedirs(self.debug_dir, exist_ok=True)
            self.log = open(os.path.join(self.debug_dir, "log.csv"), "w")
            self.log.write("step,time,raw_steer,raw_throttle,steer,throttle\n")
            print("saving debug images to", self.debug_dir)

    def shape_throttle(self, t):
        """Map the model throttle to the range our car can use (thr_min to throttle_max)."""
        t = float(np.clip(t, 0.0, 1.0))
        t = min(t / 0.4, 1.0)   # Treat raw 0.4 as "full throttle"
        if t < self.thr_dead:
            return 0.0
        span = max(1.0 - self.thr_dead, 1e-6)
        return self.thr_min + (self.throttle_max - self.thr_min) * (t - self.thr_dead) / span

    def reset_state(self):
        """Forget the previous steering value."""
        self.prev_steer = 0.0

    def run(self, img_arr):
        """Run the model on one frame, smooth the steering and return (steering, throttle)."""
        if img_arr is None:
            return 0.0, 0.0
        img = preprocess_frame(img_arr, self.crop_top)                  # (40,160,1) uint8: exactly what the model gets
        obs = np.transpose(img, (2, 0, 1))[None]                        # (1,1,40,160)
        if self.inp.type == "tensor(float)":
            obs = obs.astype(np.float32) * self.input_scale
        if not self.checked:
            exp = self.inp.shape[1:]
            if all(isinstance(d, int) for d in exp) and tuple(exp) != obs.shape[1:]:
                raise RuntimeError(f"model expects {self.inp.shape}, pipeline gives {obs.shape}")
            self.checked = True
        action = self.session.run(None, {self.inp.name: obs})[0]

        raw_s, raw_t = float(action[0][0]), float(action[0][1])
        steer = self.alpha * raw_s + (1.0 - self.alpha) * self.prev_steer
        if abs(steer) < self.deadzone:
            steer = 0.0
        self.prev_steer = steer
        steer = float(np.clip(steer, *self.steer_limits))
        thr = self.shape_throttle(raw_t)
        if os.environ.get("THR_TEST"):          # Temporary, for finding thr_min
            thr = float(os.environ["THR_TEST"])
        if self.invert_throttle:
            thr = -thr
        self.n += 1

        if self.print_every and self.n % self.print_every == 0:
            print(f"policy raw [steer {raw_s:+.3f} thr {raw_t:+.3f}] -> out [steer {steer:+.3f} thr {thr:+.3f}]")
        if self.log:
            self.log.write(f"{self.n},{time.time():.3f},{raw_s:.4f},{raw_t:.4f},{steer:.4f},{thr:.4f}\n")
            self.log.flush()
            if self.n % self.debug_every == 0:
                name = f"{self.n:06d}_s{steer:+.2f}_t{thr:.2f}"
                cv2.imwrite(os.path.join(self.debug_dir, f"obs_{name}.png"), img[..., 0])
                if self.debug_full:
                    cv2.imwrite(os.path.join(self.debug_dir, f"full_{name}.png"),
                                cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR))
        return steer, thr

    def shutdown(self):
        """Close the debug log."""
        if self.log:
            self.log.close()
