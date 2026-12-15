# How we got it driving on the real car

The car is a JetRacer with a camera, running [Donkeycar](https://github.com/autorope/donkeycar) and scripts from the course. It runs the exported ONNX model on its own computer. The code is in [`car/`](../car).

![The car on the lab track](../media/car_on_track.jpg)

## From simulator to car

1. We exported the trained model to ONNX and copied it to the car.
2. We calibrated steering and throttle with the wheels off the ground, because every car has different limits.
3. We checked the camera image against the simulator image.
4. We placed the car on the line and switched it to autonomous mode.

## It worked in the simulator and crashed on the track

Our earlier models drove smoothly in the simulator. On the real track, the best of them followed the straights, took one turn and then hit the wall.

We first suspected the reward, the steering limits and old versions of the scripts. We restored the original scripts, recalibrated the car and retrained. The car now reached the first corner, but it still could not finish a lap.

## The camera was pointing too high

Antton Veijalainen, our student assistant, helped us find the main problem. The real camera was tilted too high, so the dashes and the track edges appeared in different places from where the model had learned to expect them.

The fix was simple: we put some folded paper behind the camera to tilt it down, until its view looked like the cropped simulator image. Then it drove very well.

## The settings we used

| Setting | Value | Why |
|---|---|---|
| Camera centre | column 526 of 1280 | Our camera did not point exactly straight ahead |
| Image crop | 40 rows, starting at row 57 | Matches the simulator view |
| Steering smoothing | 0.5 | The same as in training |
| Throttle range | 0.17 to 0.26 | Keeps the car moving without going too fast |

## Competition day

We ran the 180,000-step model and won 1st place.

| | |
|---|---|
| ![Gold medal](../media/medal.jpg) | ![First place rosette](../media/rosette.jpg) |

## What we would do first next time

Compare what the model sees on the car with what it saw in training, before changing anything else. We spent a long time improving rewards and retraining when the biggest problem was the angle of the camera.
