# How we trained it

We trained a Soft Actor-Critic (SAC) agent in a Unity DonkeyCar simulator provided by the course. Training ran in a Docker container on a laptop GPU, with the simulator running beside it. 100,000 steps took about 40 minutes.

The code is in [`training/`](../training), mainly [`train_sac.py`](../training/train_sac.py).

## Many, many models

The winning model was far from the first. We trained many, many models on the lab PC, changing the reward, the discount factor, the speed and the steering penalties each time. These are ten runs from the first lab assignment alone:

![Ten early SAC runs in TensorBoard](../media/lab_pc_all_sac_runs.png)

Most of them taught us what not to do. The rest of this page describes what we ended up with.

## What the agent sees

The simulator renders 640×480. We shrank each frame to 160×120, removed the top 80 rows and converted the rest to grayscale. The agent drives from that 40×160 image alone.

The real car builds an image of the same shape from its own camera. Making those two images match turned out to be the most important part of the project ([the car story](car.md)).

![What the policy sees on the real car and in the simulator](../media/how_the_car_sees.png)

## The reward

Our early rewards taught the wrong things. With a large survival bonus, the car slowed from about 1.1 to 0.3 while its reward kept rising: staying alive paid better than driving. When we then punished speeding too hard, it slowed down again.

The final reward was:

```
reward = centring × speed + 0.05
         − 0.10 × |change in steering|
         − 0.05 × steering²
```

- **Centring** is 1 on the dashed line and falls towards 0 as the car drifts away.
- **Speed** rises to its maximum at the target speed of 1.5, stays there up to 1.95, then falls.
- Leaving the track ended the episode with a reward of −1.

Because centring and speed are multiplied, the agent earns little by going fast off the line or by standing still on it.

After that we never trusted the reward curve alone. We watched episode length and average speed next to it.

## Preparing for the real world

Real images are darker, blurrier and noisier than simulated ones, and they have glare. During training we varied:

- camera pitch, height, sideways position and field of view
- brightness, contrast, gamma, blur, glare and sensor noise
- the direction of the turns, by mirroring the world in half of the episodes
- the track, by switching between two tracks every 25 episodes

We also smoothed the steering (`0.5 × new + 0.5 × previous`) in training, because the car does the same. The agent learned to drive with the smoothing instead of being surprised by it.

## The wrong road

We wanted more variety, so we let the simulator generate new random roads. The generated roads were asphalt with a yellow line, nothing like the black dashes in our lab. Two runs had mostly practised on the wrong track before we noticed. We turned the feature off and started again from zero.

## The winning run

| Stage | Steps | What changed |
|---|---|---|
| 1 | 0 to 100k | Started from scratch on the correct tracks |
| 2 | 100k to 200k | Added mirroring and halved the steering penalties, because sharp S-turns need fast steering |

![Training curves](../media/training_curves.png)

We saved a model every 10,000 steps and tested them in the simulator. The last one was not the best: the 180,000-step model had no crashes in our test, so that is the one we took to the competition.

## Removing the left/right bias

The trained policy still steered differently to the left and to the right. When exporting to ONNX, we made the model process each image twice, once as it is and once mirrored, and combine the two answers. That removed the bias and made the steering calmer.
