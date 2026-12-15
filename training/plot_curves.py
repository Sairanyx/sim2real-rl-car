"""Training curves of the winning run (run2 0-100k + run2b 100k-200k) -> media/training_curves.png
Run from training/ after `mkdir -p media`."""
import glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
def load(run, tag):
    pts = []
    for d in glob.glob(f"models/sac_models/{run}/tb_logs/*"):
        ea = EventAccumulator(d); ea.Reload()
        if tag in ea.Tags()["scalars"]:
            pts += [(e.step, e.value) for e in ea.Scalars(tag)]
    return sorted(pts)
tags = [("rollout/ep_len_mean", "Episode length (steps before crash)"),
        ("rollout/ep_rew_mean", "Episode reward"),
        ("rollout/avg_speed", "Average speed")]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (tag, title) in zip(axes, tags):
    for run, col, lab in (("run2", "#2a6fdb", "run2 (0-100k)"), ("run2b", "#e8590c", "run2b: + mirroring, lighter steering penalty")):
        p = load(run, tag)
        if p: ax.plot([s for s, _ in p], [v for _, v in p], color=col, lw=1.8, label=lab)
    ax.axvline(180000, color="#555", ls="--", lw=1); ax.text(177000, ax.get_ylim()[0], "competition model (180k)", fontsize=8, va="bottom", ha="right")
    ax.set_title(title, fontsize=11); ax.set_xlabel("training steps"); ax.set_xticks(range(0, 200001, 50000), ["0", "50k", "100k", "150k", "200k"]); ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylim(top=760); axes[0].legend(fontsize=8, frameon=False, loc="upper left")
fig.suptitle("SAC training in the DonkeyCar simulator (final model)", fontsize=13)
fig.tight_layout(); fig.savefig("media/training_curves.png", dpi=150)
print("saved media/training_curves.png")
