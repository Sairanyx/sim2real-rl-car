# How we got it driving on the real car

The car is a JetRacer built at the university's INSIGHT Lab for the Reinforcement Learning course. An NVIDIA Jetson Orin Nano on the car runs everything: [Donkeycar](https://github.com/autorope/donkeycar), the scripts from the course and our exported ONNX model. The code is in [`car/`](../car).

![The car on the lab track](../media/car_on_track.jpg)

## The hardware

| Part | What was used |
|---|---|
| Computer | NVIDIA Jetson Orin Nano on an AVerMedia D131S carrier board, with JetPack 6.2.2 on an NVMe drive |
| Camera | One CSI camera at the front, 1280×720 at 30 frames per second |
| Motor control | PCA9685 PWM driver over I2C (bus 7, address 0x40) |
| Steering | Servo on PCA9685 channel 0 |
| Throttle | Electronic speed controller (ESC) on PCA9685 channel 1 |
| Power | Two separate batteries, so the motor does not disturb the computer |
| Body | Four-wheel RC car with a foam bumper, and a case for the computer and camera |

We did not build the car. An intern at the INSIGHT Lab worked on its hardware: the two-battery power system, the motor control wiring, the Jetson setup and the build documentation. The computer, carrier board and power details above come from that work.

## From camera to wheels

The camera is the car's only sensor for driving. This loop runs 20 times per second:

1. **Camera:** takes a 1280×720 frame.
2. **Centre:** cuts a 960 pixel wide window around column 526, where our car points straight ahead.
3. **Resize:** shrinks it to 160×120.
4. **Crop:** keeps rows 57 to 96 and turns them gray. This is the 40×160 image the model was trained on.
5. **Model:** runs on the CPU with ONNX Runtime and returns steering and throttle.
6. **Smooth:** mixes the new steering with the previous one, half and half.
7. **Limit:** maps the throttle to between 0.17 and 0.26.
8. **Drive:** sends both values to the servo and the ESC through the PCA9685.

## From simulator to car

1. We exported the trained model to ONNX and copied it to the car.
2. We calibrated steering and throttle with the wheels off the ground, because every car has different limits.
3. We checked the camera image against the simulator image.
4. We connected an Xbox controller and drove the car ourselves, to check how sensitive the throttle and the steering were.
5. We let the model do only the steering, while we gave the throttle with the controller. This way we could test the steering at a safe speed.
6. We switched to full autonomous mode, where the model controls both the steering and the throttle.

## It worked in the simulator and crashed on the track

Our earlier models drove smoothly in the simulator. On the real track, the best of them followed the straights, took one turn and then hit the wall.

We first suspected the reward, the steering limits and old versions of the scripts. We restored the original scripts, recalibrated the car and retrained many times. The car could reach the first corner, but it still could not finish a lap.

## The camera was pointing too high

With guidance from Antton Veijalainen, our teacher assistant, we found the main problem. The real camera was tilted too high, so the dashes and the track edges appeared in different places from where the model had learned to expect them.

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
