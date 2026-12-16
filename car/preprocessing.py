"""Turns a camera frame into the 40x160 gray image the model was trained on."""

from car_config import CAM_CROP_TOP
import numpy as np

# ==============================================================
# CONFIG
# ==============================================================

# Rows to keep. Must match the image height used in training.

OUT_ROWS = 40

# Grayscale channel weights (standard luma / ITU-R BT.601 weights,
# same ones OpenCV's cv2.cvtColor(..., COLOR_RGB2GRAY) uses).

GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


# ==============================================================
# CORE TRANSFORM
# ==============================================================

def preprocess_frame(frame, crop_top=None):
    """Keeps 40 rows starting at crop_top and convert them to gray."""
    top = CAM_CROP_TOP if crop_top is None else crop_top
    assert 0 <= top <= frame.shape[0] - OUT_ROWS, f"crop_top {top} out of range"

    cropped = frame[top:top + OUT_ROWS:, :, :]
    gray = np.dot(cropped[..., :3].astype(np.float32), GRAY_WEIGHTS)
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray[..., np.newaxis]


def output_shape(input_h, input_w):
    """Returns the image shape after preprocessing."""
    return (OUT_ROWS, input_w, 1)
