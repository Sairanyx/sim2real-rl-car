CAM_CENTER_X = 526   # per car, edit by hand
CAM_CROP_TOP = 57              # original image size is 120 x 160, crop top 47 pixels to get 73 x 160 image
POLICY = dict(smoothing=0.5,  # must match STEER_SMOOTHING in train_sac.py
              deadzone=0.0, steer_limits=(-1.0, 1.0),
                throttle_max=0.26, thr_min=0.17, thr_dead=0.0, invert_throttle=False,
                input_scale=1.0, print_every=20)