"""Debug images + checkpoint checks from a saved SAC replay buffer (no sim needed).
   python buffer_debug.py <buffer.pkl> [onnx ...]"""
import sys, pickle, cv2, numpy as np, onnxruntime as ort
buf = pickle.load(open(sys.argv[1], "rb"))
n = buf.buffer_size if buf.full else buf.pos
obs = buf.observations[:n, 0, 0]                      # (n, 40, 160) uint8
act = buf.actions[:n, 0]; rew = buf.rewards[:n, 0]
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(n, 300, replace=False))
print(f"buffer: {n} frames; reward mean {rew.mean():.2f}")

# grid of 24 recent training views, with the steering the agent took (green bar)
recent = np.linspace(max(0, n - 5000), n - 1, 24).astype(int)
tiles = []
for i in recent:
    t = cv2.cvtColor(cv2.resize(obs[i], (320, 80), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    x = int(160 + 150 * act[i][0]); cv2.line(t, (160, 74), (x, 74), (0, 200, 0), 4)
    cv2.line(t, (160, 0), (160, 79), (0, 0, 255), 1)
    cv2.putText(t, f"s{act[i][0]:+.2f} r{rew[i]:.2f}", (4, 12), 0, 0.4, (0, 0, 255), 1)
    tiles.append(t)
rows = [np.hstack(tiles[k:k + 3]) for k in range(0, 24, 3)]
cv2.imwrite("buffer_views.png", np.vstack(rows)); print("saved buffer_views.png")

for model in sys.argv[2:]:
    s = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    f = lambda o: s.run(None, {"observation": o[None, None]})[0][0]
    a = np.array([f(obs[i]) for i in idx]); m = np.array([f(np.ascontiguousarray(obs[i][:, ::-1])) for i in idx])
    sym = np.abs(a[:, 0] + m[:, 0]).mean()
    print(f"{model.split('/')[-1]:22s} |steer| mean={np.abs(a[:,0]).mean():.2f}  full-lock(>0.9)={(np.abs(a[:,0])>0.9).mean()*100:3.0f}%  "
          f"mirror error={sym:.2f}  raw thr mean={a[:,1].mean():.2f}")
