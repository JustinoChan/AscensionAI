"""Combat value net V(s) for MCTS leaves (GPU). Usage: .venv_train/bin/python value_train.py OUT_NPZ DATADIR [DATADIR ...]
Target: the honest K=64 search value of each labelled combat state, V(s) = max_a Q(s,a) (Q = mean discounted play-out
return with exi1 play-outs, score points: HP delta + 0.5 x enemy damage, +-50 terminal). Input: obs1235 (visible only).
MLP 1235 -> 512 -> 256 -> 1, Huber loss, 10% of seeds held out; reports held-out MAE / R^2 vs a constant predictor.
Writes l0..l2 weights + target mean/std (npz)."""
import glob, json, os, sys
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
out, dirs = sys.argv[1], sys.argv[2:]
EPOCHS = int(os.environ.get("VAL_EPOCHS", "15")); dev = "cuda"
O, Y, VAL = [], [], []
for f in sorted(p for d in dirs for p in glob.glob(d + "/seed_*.npz") if ".tmp." not in p):
    try:
        z = np.load(f); q = z["q"]; nl = z["n_legal"]
    except Exception:
        continue
    k = nl >= 1
    v = np.nanmax(np.where(np.arange(128)[None] < nl[:, None], q, np.nan), 1)
    k &= np.isfinite(v)
    if not k.any():
        continue
    s = int(f.rsplit("_", 1)[1].split(".")[0])
    O.append(z["obs"][k]); Y.append(v[k].astype(np.float32)); VAL.append(np.full(int(k.sum()), (s * 2654435761 % 1000003) % 10 == 0))
O = np.concatenate(O); Y = np.concatenate(Y); VAL = np.concatenate(VAL)
mu, sd = float(Y[~VAL].mean()), float(Y[~VAL].std() + 1e-6)
print(json.dumps({"states": int(len(Y)), "held_out": int(VAL.sum()), "target_mean": mu, "target_sd": sd}), flush=True)
g = lambda: nn.GELU(approximate="tanh")
m = nn.Sequential(nn.Linear(1235, 512), g(), nn.Linear(512, 256), g(), nn.Linear(256, 1)).to(dev)
opt = torch.optim.Adam(m.parameters(), lr=3e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
tr, va = np.where(~VAL)[0], np.where(VAL)[0]
Yn = (Y - mu) / sd


def ev():
    m.eval(); P = []
    with torch.no_grad():
        for k in range(0, len(va), 8192):
            P.append(m(torch.tensor(O[va[k:k + 8192]].astype(np.float32), device=dev))[:, 0].cpu().numpy())
    m.train(); p = np.concatenate(P) * sd + mu; y = Y[va]
    return float(np.abs(p - y).mean()), float(1 - ((p - y) ** 2).mean() / y.var()), float(np.abs(y - mu).mean())


best = (1e9, None)
for ep in range(EPOCHS):
    np.random.shuffle(tr)
    for k in range(0, len(tr), 2048):
        b = tr[k:k + 2048]
        x = torch.tensor(O[b].astype(np.float32), device=dev); y = torch.tensor(Yn[b], device=dev)
        loss = F.smooth_l1_loss(m(x)[:, 0], y); opt.zero_grad(); loss.backward(); opt.step()
    sch.step(); mae, r2, cmae = ev()
    print(json.dumps({"epoch": ep, "mae": mae, "r2": r2, "const_mae": cmae}), flush=True)
    if mae < best[0]:
        best = (mae, {k: v.detach().cpu().numpy().astype(np.float32) for k, v in m.state_dict().items()})
s = best[1]
np.savez(out + ".tmp.npz", **{"l0.weight": s["0.weight"], "l0.bias": s["0.bias"], "l1.weight": s["2.weight"], "l1.bias": s["2.bias"],
                              "l2.weight": s["4.weight"], "l2.bias": s["4.bias"], "mu": np.float32(mu), "sd": np.float32(sd)})
os.replace(out + ".tmp.npz", out); print(json.dumps({"best_mae": best[0], "out": out}))
