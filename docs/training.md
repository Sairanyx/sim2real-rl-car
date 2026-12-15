# Training guide

This guide takes you from an empty machine to an ONNX model that can run on the car.

## You need

- An NVIDIA GPU, Docker with Compose, and the NVIDIA Container Toolkit
- The course's Unity DonkeyCar simulator build (not included in this repo). Its `generated_road` track has black dashes on a light floor. Other DonkeyCar builds may look different, and a model trained on them may not work on this track.

## 1. Start the simulator

Run the Unity simulator on the host, not in the container, and leave it at its menu. It listens on port 9091.

## 2. Start the container

```bash
cd training/docker
docker compose up -d --build
docker compose exec -u racer jetracer bash
cd ~/project
```

`~/project` is the `training/` folder of this repo. Run every command below from there.

**On Linux:**

- If the container cannot reach the simulator, the firewall is the likely cause. With ufw, run `sudo ufw allow from 172.16.0.0/12 to any port 9091 proto tcp`.
- The container user has UID 1000. The container also changes the owner of `training/` to that user each time it starts. If your UID is different, change it in the `Dockerfile` first.
- The container uses port 22 on localhost. If an SSH server already runs on your machine, change that port in `compose.yml`.

## 3. Train

```bash
python train_sac.py --timesteps 100000 --output run1
```

On our laptop, 100,000 steps took about 40 minutes. To continue from a checkpoint:

```bash
python train_sac.py --timesteps 100000 --output run1b \
  --load models/sac_models/run1/checkpoints/sac_donkey_100000_steps.zip
```

Here `--timesteps` means additional steps. Continuing also needs the replay buffer saved next to the checkpoint, and only the newest buffer is kept because each one is about 640 MB. In practice you can continue only from the latest checkpoint.

Every 10,000 steps the script saves a checkpoint in `models/sac_models/<run>/checkpoints/` and a plain ONNX file in `models/onnx_models/sac/`.

## 4. Watch the training

```bash
tensorboard --logdir models/sac_models --bind_all    # http://localhost:6006
python tb_summary.py run1                            # the same numbers as a table
```

Do not rely on reward alone. Check these together:

| Curve | Good sign | Warning sign |
|---|---|---|
| `ep_len_mean` | Rises: the car survives longer | Flat after about 50k steps |
| `avg_speed` | Rises, then holds | Falls while reward rises: the car is learning to crawl |
| `ep_rew_mean` | Rises with the other two | Rises alone |

Rewards from runs with different reward functions cannot be compared.

## 5. Export and evaluate

```bash
python export_onnx.py --algo sac --symmetric --output run1_100000_sym \
  --model models/sac_models/run1/checkpoints/sac_donkey_100000_steps.zip

python eval_onnx.py models/onnx_models/sac/run1_100000_sym.onnx --steps 600
```

Stop training before you evaluate, because both use the simulator.

`--symmetric` runs the policy on the image and on its mirror image and combines the two. This removes left/right bias. In our tests it also steered more smoothly, so use this version on the car.

Evaluate several checkpoints, because the last one is not always the best. We trained to 200,000 steps and used the 180,000-step model.

## How the training is set up

### What the agent sees

The simulator renders 640×480. The frame is shrunk to 160×120, the top 80 rows are removed and the rest is converted to grayscale, giving 40×160. The car builds an image of the same shape from its own camera ([car guide](car.md#4-match-the-camera)).

**If you change the crop, change it on the car too and retrain.** To see what the agent sees, run `python capture_sim_obs.py` and look in `sim_obs/`.

### Reward

```
reward = centring × speed + 0.05
         − 0.10 × |change in steering|
         − 0.05 × steering²
```

- **Centring** is 1 on the dashed line and falls towards 0 as the car drifts away.
- **Speed** rises to its maximum at the target speed of 1.5, stays there up to 1.95, then falls.
- Leaving the track (more than 3.5 from the line) ends the episode with a reward of −1.

Multiplying centring by speed means the agent earns little by going fast off the line or by standing still on it.

### Randomisation

These apply only during training:

- Camera pitch, height, sideways position and field of view, per episode
- Brightness, contrast, gamma, blur and glare per episode, with sensor noise on every frame
- A mirrored world in half of the episodes
- A switch between the `generated_road` and `warren` tracks every 25 episodes

### Steering smoothing

`steering = 0.5 × new + 0.5 × previous`. The car must use the same value: `STEER_SMOOTHING` in `train_sac.py` has to match `smoothing` in `car/car_config.py`.

### The winning model

It was trained in two stages:

1. **0 to 100k steps:** steering penalties of 0.20 and 0.10, without mirroring
2. **100k to 200k steps:** penalties reduced to 0.10 and 0.05, with mirroring added

`train_sac.py` contains the settings of the second stage, so a new run will not reproduce the first stage exactly.

## Known problems

- **Do not turn on road regeneration** (`regen_every`). In our simulator build it creates an asphalt road with a yellow line, which looks nothing like the real track.
- `export_onnx.py` still lists a `bc` (behaviour cloning) option from the course. It expects a 50-row image and fails with the 40-row crop used here.

## Other tools

| Script | Use |
|---|---|
| `plot_curves.py` | Draws the training curves in the README |
| `make_training_video.py` | Records checkpoints driving in the simulator |
| `buffer_debug.py` | Shows images stored in a replay buffer, without the simulator |

`plot_curves.py` and `make_training_video.py` have our run names written into them. Change those to your own.
