# Sim-to-real self-driving car with reinforcement learning

![Python 3.12](https://img.shields.io/badge/python-3.12-1f4e99)
![SAC with Stable-Baselines3](https://img.shields.io/badge/RL-SAC%20%7C%20Stable--Baselines3-1f4e99)
![DonkeyCar simulator in Unity](https://img.shields.io/badge/simulator-DonkeyCar%20%7C%20Unity-1f4e99)
![JetRacer with a Jetson Orin Nano](https://img.shields.io/badge/car-JetRacer%20%7C%20Jetson%20Orin%20Nano-1f4e99)
![Course at Turku AMK](https://img.shields.io/badge/course-Turku%20AMK-b5271f)
![Built at INSIGHT Lab, Turku](https://img.shields.io/badge/built%20at-INSIGHT%20Lab%2C%20Turku-b5271f)
![1st place, RL Challenge 2026](https://img.shields.io/badge/RL%20Challenge%202026-1st%20place-b5271f)

A small car that learned to drive in a simulator with reinforcement learning, then drove a real track.
It won **1st place in the Autonomous Car RL Challenge 2026** at Turku University of Applied Sciences.

We did this in the practical part of the course *Reinforcement Learning*. Most of the work was done on the INSIGHT lab's machines on site, hence the lack of git use. This repo has the part we did in our own time and documents the final results.

| Real car | Simulator |
|---|---|
| ![Real car following the dashed line](media/real_car.gif) | ![The trained model driving in the simulator](media/sim.gif) |

See more: [full video of the real car](media/real_car_demo.mp4) and [the model at 10k, 40k, 80k and 180k steps](docs/training.md#the-winning-model-stage-by-stage)

## How it works

1. **Train in simulation.** A Soft Actor-Critic (SAC) agent drives a car in a Unity DonkeyCar simulator. Its only input is a 40×160 grayscale image and it outputs steering and throttle.
2. **Export.** The trained policy is converted to ONNX, so the car only needs ONNX Runtime and not PyTorch.
3. **Drive.** A JetRacer runs the same policy on its own camera. The camera frames are cropped and resized to look like the simulator frames.

The policy that won was trained only in simulation, for 180,000 steps. It had no fine-tuning on the real car.

## What we used

| | |
|---|---|
| **Car** | JetRacer with an NVIDIA Jetson Orin Nano, a CSI camera and a PCA9685 driver for steering and throttle |
| **On the car** | Donkeycar, OpenCV and ONNX Runtime |
| **Training** | SAC from Stable-Baselines3, PyTorch, gym-donkeycar, TensorBoard and Docker |
| **Simulator** | DonkeyCar simulator (`donkey_sim`, Unity 2021.3.45f2), in the course's own build with two tracks |
| **Model** | A small convolutional network with about 795,000 parameters |

The full parts list is in [the car page](docs/car.md#the-hardware) and all the settings are in [the training page](docs/training.md#the-model-and-its-settings).

## What went wrong and what fixed it

We trained many, many models before one worked. The earlier ones drove well in the simulator, but on the real track even the best of them managed about one turn and then hit the wall. These were the main problems:

| Problem | Fix |
|---|---|
| **The real camera pointed too high**, so the car saw a different view from the one it trained on. | We put folded paper behind the car's camera to tilt it down until the view matched the simulator crop. After that it drove very well. We found this one with guidance from Antton Veijalainen, our lab instructor. |
| **The reward went up while the driving got worse.** A large survival bonus taught the car to crawl. | Speed now pays only when the car is centred on the line, and the survival bonus is small. |
| **The car wobbled.** | Steering smoothing, applied identically in training and on the car, plus small steering penalties. |
| **It steered better to one side than the other.** | Half of the training episodes are mirrored and the exported model averages its output with that of the mirrored image. |
| **Real images are noisier and blurrier and have glare.** | Random blur, noise, glare, brightness and camera position during training. |

The biggest lesson: check what the model actually sees. A better reward could not make up for a camera at the wrong angle.

![What the policy sees on the real car and in the simulator](media/how_the_car_sees.png)

## Training results

![Episode length, reward and speed during training](media/training_curves.png)

We compared checkpoints in the simulator with 600 steps on each of two tracks and no randomisation:

| Model | Crashes | Mean distance from line | Mean speed |
|---|---|---|---|
| **180k steps (used in the competition)** | **0** | 0.44 | **2.43** |
| 160k steps | 1 | 0.37 | 2.26 |
| 150k steps | 1 | 0.39 | 2.37 |

Distance and speed are in simulator units. This was one run per model on each track, so we treated small differences as noise.

This model came after many, many others, trained over several weeks on the lab machines and then on a laptop. The first lab assignment alone had ten SAC runs:

![TensorBoard with ten early SAC runs](media/lab_pc_all_sac_runs.png)

Those rewards cannot be compared with the curves above, because the reward function was different.

## Read more

- **[How we trained it](docs/training.md):** what the agent sees, the reward, the randomisation and the winning run
- **[How we got it driving on the real car](docs/car.md):** the camera, the calibration and competition day

This repo is a record of our project, not a ready-to-run package. Running it needs the course's Unity simulator, which is not included, and a JetRacer set up like ours.

## What is in the repo

```
training/      simulator training, evaluation and ONNX export
  docker/      GPU container for training
car/           scripts that run on the JetRacer
best_models/   exported ONNX models (the 180k model won)
docs/          how we trained it and how we got it driving
media/         videos, photos and plots
```

## Team and credits

**Team:** Eduard Rednic, Viktor Trilar and Ritesh Bhandari

**Course:** Golnaz Sahebi (Lecturer) and Antton Veijalainen (Teacher Assistant, Lab Instructor), Turku University of Applied Sciences

**Car hardware:** built at the INSIGHT Lab, with work by an intern

Thank you to the INSIGHT Lab for sharing the space, the computers and the cars with us.

The Docker setup, the base training and export scripts and the car scripts were provided by the course. We changed the training script and car settings and added symmetric export and a script that tests the exported models in the simulator. We also calibrated the car.

Built on [Donkeycar](https://github.com/autorope/donkeycar), [gym-donkeycar](https://github.com/tawnkramer/gym-donkeycar) and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

| | |
|---|---|
| ![Gold medal with the challenge name engraved](media/medal.jpg) | ![First place rosette and medal](media/rosette.jpg) |

---

Part of my portfolio. More projects and my studies: [journey-to-ai-robotics](https://github.com/Sairanyx/journey-to-ai-robotics)
