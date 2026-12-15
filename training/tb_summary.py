"""Print the key TensorBoard curves of a run as a table:  python tb_summary.py run1"""
import sys, glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
run = sys.argv[1] if len(sys.argv) > 1 else "run1"
tags = ["rollout/ep_rew_mean", "rollout/ep_len_mean", "rollout/avg_speed",
        "train/actor_loss", "train/critic_loss", "train/ent_coef"]
data = {}
for d in sorted(glob.glob(f"models/sac_models/{run}/tb_logs/*")):
    ea = EventAccumulator(d); ea.Reload()
    for t in tags:
        if t in ea.Tags()["scalars"]:
            data.setdefault(t, []).extend((e.step, e.value) for e in ea.Scalars(t))
if not data: sys.exit("no data yet")
last = max(s for v in data.values() for s, _ in v)
bins = sorted({min(last, b) for b in range(0, last + 5000, 5000)} - {0})
print(f"{'step':>7} " + " ".join(f"{t.split('/')[1][:11]:>11}" for t in tags))
for b in bins:
    row = []
    for t in tags:
        vals = [v for s, v in data.get(t, []) if b - 5000 < s <= b]
        row.append(f"{sum(vals)/len(vals):11.3f}" if vals else f"{'-':>11}")
    print(f"{b:7d} " + " ".join(row))
