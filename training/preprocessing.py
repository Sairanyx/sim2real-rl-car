"""Turns a simulator frame into the 40x160 gray image the model sees. The car has its own version in car/."""

import numpy as np

# ==============================================================
# CONFIG
# ==============================================================

# Rows to remove from the top of the image (sky / horizon / background).

CROP_TOP = 80

# Grayscale channel weights (standard luma / ITU-R BT.601 weights,
# same ones OpenCV's cv2.cvtColor(..., COLOR_RGB2GRAY) uses).

GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


# ==============================================================
# CORE TRANSFORM
# ==============================================================

def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Cut off the top rows and convert the rest to gray."""
    cropped = frame[CROP_TOP:, :, :]
    gray = np.dot(cropped[..., :3].astype(np.float32), GRAY_WEIGHTS)
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray[..., np.newaxis]


def output_shape(input_h: int, input_w: int) -> tuple:
    """Return the image shape after preprocessing."""
    return (input_h - CROP_TOP, input_w, 1)


# ==============================================================
# DEBUG CALLBACK (SB3)
# ==============================================================

from pathlib import Path
import cv2
from stable_baselines3.common.callbacks import BaseCallback


class DebugImageCallback(BaseCallback):
    """Saves what the model sees as a PNG every save_freq steps, so we can check the crop during training."""

    def __init__(self, save_freq=1000, save_path="debug_images", verbose=1):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = Path(save_path)
        self.save_path.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        """Save the current image when it is time."""
        if self.num_timesteps % self.save_freq == 0:
            # new_obs shape: (n_envs, C, H, W) after VecTransposeImage

            obs = self.locals["new_obs"][0]        # First env
            img = np.transpose(obs, (1, 2, 0))     # CHW -> HWC
            if img.shape[2] == 1:
                img = img[:, :, 0]                 # Drop channel dim for grayscale

            filename = self.save_path / f"step_{self.num_timesteps}.png"
            cv2.imwrite(str(filename), img)

            if self.verbose:
                print(f"[DebugImageCallback] saved {filename}")

        return True
