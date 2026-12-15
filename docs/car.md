# Car guide

This guide takes an exported ONNX model and drives the real car with it.

Our car is a JetRacer with a CSI camera, running [Donkeycar](https://github.com/autorope/donkeycar) and ONNX Runtime. The commands assume a virtual environment at `~/racer_env` on the car.

## 1. Prepare the car

1. Connect the battery, red to red and black to black, and secure it.
2. Switch the car on. If it keeps beeping, unplug the battery: the cables are wrong or the battery is low.
3. Find the car's IP address by running `hostname -I` on it. It can change between sessions.

## 2. Copy the files

On the car, create a project folder:

```bash
source ~/racer_env/bin/activate
donkey createcar --path ~/mycar
```

On your computer, from the root of this repo:

```bash
scp car/*.py <user>@<car-ip>:~/mycar/
scp models/run2b_180000_sym.onnx <user>@<car-ip>:~/mycar/models/
```

This replaces `myconfig.py` on the car, so back up your own calibration values first.

## 3. Calibrate steering and throttle

**Put the car on a stand with its wheels off the ground.** They can start spinning suddenly.

```bash
donkey calibrate --channel 0 --bus 7    # steering
donkey calibrate --channel 1 --bus 7    # throttle
```

- **Steering:** find the left and right limits in steps of 5. Stop before the servo buzzes.
- **Throttle:** find the value where the motor is still and quiet, then a careful forward maximum.

Write the results into `PWM_STEERING_THROTTLE` in `myconfig.py`. The values in this repo are for our car, and every car is different.

`drive_onnx.py` does not read `myconfig.py`. It has its own calibration values at the top of the file, and its left and right values are the other way round. Check them before you drive with that script.

## 4. Match the camera

**Do not skip this step.** It is what made our car drive.

Place the car on the dashed line, pointing straight along it, and run:

```bash
python camera_check.py
```

Open `check_obs.png`, which shows what the model sees, and compare it with the simulator views:

![Real and simulated views](../media/how_the_car_sees.png)

Fix the differences in this order:

1. **Up and down: tilt the camera itself.** If the view reaches too far ahead or shows too much of the room, the camera points too high. We put folded paper behind it to tilt it down. Run the check again after each change.
2. **Left and right:** set `CAM_CENTER_X` in `car_config.py` to the value the script suggests.
3. **Fine adjustment:** change `CAM_CROP_TOP` in `car_config.py` (0 to 80) to move the 40-row crop up or down.

Check again whenever the camera is bumped.

## 5. Test without driving

```bash
python drive_onnx.py --model models/run2b_180000_sym.onnx --dry-run
```

The motors stay off. Move the car by hand to the left and right of the line and check that the printed steering changes direction to bring it back.

## 6. Drive

```bash
python manage.py drive --model models/run2b_180000_sym.onnx
```

1. Open `http://<car-ip>:8887` in a browser.
2. Put the car on the line.
3. Select **Full (A)uto** to start.
4. Select **(U)ser** to stop, then press Ctrl+C in the terminal.

Keep someone close to the car, ready to pick it up.

## Settings

These are in `car_config.py`:

| Setting | Value | Meaning |
|---|---|---|
| `CAM_CENTER_X` | 526 | Camera column that points straight ahead. Different for each car. |
| `CAM_CROP_TOP` | 57 | First image row the model sees |
| `smoothing` | 0.5 | Must match the value used in training |
| `thr_min` | 0.17 | Lowest throttle while driving |
| `throttle_max` | 0.26 | Highest throttle |

## Troubleshooting

| Problem | Try |
|---|---|
| Drives in the simulator but not on the track | Repeat step 4. Check the camera angle first. |
| Always pulls to one side | Correct `CAM_CENTER_X`, then check the steering calibration |
| Wobbles | Check that `smoothing` is 0.5, then try the 150k or 160k model |
| Does not move | Raise `thr_min` in small steps |
| Barely moves with `drive_onnx.py` | That script scales throttle down again. Add `--max-throttle 1.0`, or use `manage.py`. |
| `model expects ..., pipeline gives ...` | The crop does not match the model's 40×160 input |

To save what the model sees while driving, along with a log of its steering and throttle:

```bash
POLICY_DEBUG=5 python manage.py drive --model models/run2b_180000_sym.onnx
```

This saves every fifth frame in `drive_debug/`.
