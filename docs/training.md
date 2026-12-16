# How we trained it

We trained a Soft Actor-Critic (SAC) agent in a Unity DonkeyCar simulator provided by the course. Most of our work was done on the INSIGHT lab's machines. This page is mostly about how we trained the winning model in our own time, on a laptop.

The code is in [`training/`](../training), mainly [`train_sac.py`](../training/train_sac.py).

![The car in the simulator, on the dashed line](../media/simulator.jpg)

## Many, many models

The winning model was far from the first. We trained many, many models on the lab's machines, changing the reward, the discount factor, the speed and the steering penalties each time. These are ten runs from the first lab assignment alone:

![Ten early SAC runs in TensorBoard](../media/lab_pc_all_sac_runs.png)

Most of them taught us what not to do. The rest of this page describes what we ended up with.

## The tools

| | |
|---|---|
| Algorithm | SAC from Stable-Baselines3 2.8.0, on PyTorch 2.13 |
| Simulator | DonkeyCar simulator (`donkey_sim`), made with Unity 2021.3.45f2. This is the course's own build with two tracks, `generated_road` and `warren`. It is not included in this repo |
| Connection to the simulator | [gym-donkeycar](https://github.com/tawnkramer/gym-donkeycar) and Gymnasium 1.2.3 |
| Images | OpenCV 4.11 |
| Curves | TensorBoard 2.21 |
| Export | ONNX, opset 17 |
| Setup | Docker with Ubuntu 24.04 and Python 3.12 |
| Computer for the winning run | Laptop with an NVIDIA RTX 4050 |

## What the agent sees

The simulator renders 640×480. We shrank each frame to 160×120, removed the top 80 rows and converted the rest to grayscale. The agent drives from that 40×160 image alone.

The real car builds an image of the same shape from its own camera. Making those two images match turned out to be the most important part of the project ([the car story](car.md)).

![What the policy sees on the real car and in the simulator](../media/how_the_car_sees.png)

## The model and its settings

The model is a small neural network with about 795,000 parameters. Three convolution layers read the image and fully connected layers of 512, 256 and 256 units turn it into two numbers: steering and throttle. The exported file is 3.2 MB.

| Setting | Value | Library default |
|---|---|---|
| Learning rate | 0.0003 | 0.0003 |
| Discount factor (gamma) | 0.99 | 0.99 |
| Batch size | 128 | 256 |
| Replay buffer | 100,000 | 1,000,000 |
| Steps before learning starts | 1,000 | 100 |
| Soft update (tau) | 0.005 | 0.005 |
| Entropy coefficient | automatic | automatic |

The replay buffer is smaller because a million images would not fit in memory.

## The reward

This is the reward our winning model finished its training with:

```
reward = centring × speed + 0.05
         − 0.10 × |change in steering|
         − 0.05 × steering²
```

- **Centring** is 1 on the dashed line and falls towards 0 as the car drifts away.
- **Speed** rises to its maximum at the target speed of 1.5, stays there up to 1.95, then falls.
- Leaving the track ended the episode with a reward of −1.

Because centring and speed are multiplied, the agent earns little by going fast off the line or by standing still on it.

### How the reward changed

In the lab we changed the reward many, many times. With a large bonus for staying alive, the car slowed from 1.1 to 0.3 and still earned more. That is why the final reward multiplies centring by speed and keeps the bonus small.

These are the versions that led to the winning model, trained in our own time:

| | Reward | Why we changed it |
|---|---|---|
| 1 | centring × speed + 0.05 − 0.15 × \|change in steering\| | Our starting point. The car wobbled a lot |
| 2 | centring × speed + 0.05 − 0.30 × \|change in steering\| − 0.10 × steering² | Stronger penalties to stop the wobble |
| 3 | centring × speed + 0.05 − 0.20 × \|change in steering\| − 0.10 × steering² | We added steering smoothing, so the penalty could be smaller. Used for the winning run from 0 to 100k steps |
| 4 | centring × speed + 0.05 − 0.10 × \|change in steering\| − 0.05 × steering² | Sharp S-turns need fast steering, so we halved both penalties. Used from 100k steps to the end |

We were not looking only at the reward curve. In TensorBoard we also watched the episode length, the average speed, the actor loss, the critic loss and the entropy coefficient.

### Fast, or slow in the turns?

The fastest lap was one of the competition criteria. A real car should slow down before a turn, but here we didn't want that. Nothing in the reward tells the model to brake, and it hardly does: in the simulator its speed was about 2.6 on the straights and 2.5 in the turns.

## The winning model, stage by stage

The same training run at four points with the reward it was using at the time.

![10,000 steps](../media/stage_10k.gif)

![40,000 steps](../media/stage_40k.gif)

![80,000 steps](../media/stage_80k.gif)

![180,000 steps](../media/stage_180k.gif)

## How we made decisions

We tried to measure each problem before fixing it:

| Question | How we checked | What we found | What we did |
|---|---|---|---|
| Is the reward teaching good driving? | Compared the reward with the speed | The reward went up while the speed fell from 1.1 to 0.3 | Made the reward depend on centring × speed |
| Why does the car swerve? | Looked at the steering values and the drives | The steering jumped from side to side | Added smoothing and tuned the steering penalties |
| Does it steer the same both ways? | Gave the model an image and its mirror image | The two answers did not match | Mirrored half of the episodes and the exported model |
| Which checkpoint is best? | Drove each one for 600 steps on two tracks and counted crashes, distance from the line and speed | The last model was not the best | Took the 180,000-step model |
| Does the real car see what the simulator shows? | Compared the two 40×160 images | The real camera pointed too high | Tilted the camera down ([the car story](car.md)) |

The last one mattered the most.

## Preparing for the real world

Real images are darker, blurrier and noisier than simulated ones and they have glare. During training we varied:

- camera pitch, height, sideways position and field of view
- brightness, contrast, gamma, blur, glare and sensor noise
- the direction of the turns, by mirroring the world in half of the episodes
- the track, by switching between two tracks every 25 episodes

We also smoothed the steering (`0.5 × new + 0.5 × previous`) in training, because the car does the same. The agent learned to drive with the smoothing instead of being surprised by it.

## The winning run

| Stage | Steps | What changed |
|---|---|---|
| 1 | 0 to 100k | Started from scratch |
| 2 | 100k to 200k | Added mirroring and halved the steering penalties because sharp S-turns need fast steering |

![Training curves](../media/training_curves.png)

We saved a model every 10,000 steps and tested them in the simulator. The last one was not the best: the 180,000-step model had no crashes in our test, so that is the one we took to the competition.

We also looked at what was happening inside the agent:

![Critic loss and entropy coefficient](../media/learning_curves.png)

- **Critic loss** shows how wrong the agent is when it predicts its future reward. It went up while the car was learning to drive, then came down to about 1.
- **Entropy coefficient** shows how much the agent is pushed to explore. It started near 1 and dropped quickly, to between 0.02 and 0.04 for most of the training. SAC tunes it by itself.
