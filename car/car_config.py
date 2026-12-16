"""Settings for the car: camera position, image crop and how the model output is used."""

CAM_CENTER_X = 526             # Per car, edit by hand
CAM_CROP_TOP = 57              # First row the model sees: keeps rows 57-96 of the 160x120 image
POLICY = dict(smoothing=0.5,   # Must match STEER_SMOOTHING in train_sac.py
              deadzone=0.0, steer_limits=(-1.0, 1.0),
                throttle_max=0.26, thr_min=0.17, thr_dead=0.0, invert_throttle=False,
                input_scale=1.0, print_every=20)
