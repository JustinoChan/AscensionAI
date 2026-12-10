"""(w_train2: dropout + strong weight decay + lr 1e-4 + W_CACHE data cache) Run-win value W(run state) (bridging step, 2026-12-10). Usage: .venv_train/bin/python w_train.py OUT_NPZ DIR [DIR ...]
Data: deck-policy logs (MACRO_POLICY_LOG npz) from PPO rounds under exi1 combat. States: obs1200 at REWARDS (fight end) and
MAP_SCREEN decisions (up to 10 per game), plus act one-hot and floor/50. Target: the run was won (binary cross-entropy).
10% of games held out by seed: reports AUC, log-loss vs a constant, and calibration (ECE over 10 bins)."""
import glob, json, os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
out, dirs = sys.argv[1], sys.argv[2:]
CACHE = os.environ.get("W_CACHE", "")
rng = np.random.default_rng(0); X, Y, VAL = [], [], []
for f in ([] if CACHE and os.path.exists(CACHE) else None) or (p for d in dirs for p in glob.glob(d + "/it*/seed_*.npz")):
    try:
        z = np.load(f)
    except Exception:
        continue
    ss, nc, fl, act, run = z["ss"], z["ncand"], z["floor"], z["act"], z["run"]
    if len(nc) == 0:
        continue
    off = np.concatenate([[0], np.cumsum(nc)[:-1]])
    idx = [i for i in range(len(ss)) if ss[i] in ("REWARDS", "MAP_SCREEN")]
    if not idx:
        continue
    idx = rng.choice(idx, min(10, len(idx)), replace=False)
    obs = z["feats"][off[idx]][:, :1200].astype(np.float32)
    a1 = np.eye(4, dtype=np.float32)[np.clip(act[idx], 1, 4) - 1]
    x = np.concatenate([obs, a1, (fl[idx] / 50.0)[:, None].astype(np.float32)], 1)
    X.append(x.astype(np.float16)); Y.append(np.full(len(idx), float(run[2]), np.float32))
    VAL.append(np.full(len(idx), (int(run[0]) * 2654435761 % 1000003) % 10 == 0))
if CACHE and os.path.exists(CACHE):
    c = np.load(CACHE); X, Y, VAL = c["X"], c["Y"], c["VAL"]
else:
    X = np.concatenate(X); Y = np.concatenate(Y); VAL = np.concatenate(VAL)
    if CACHE: np.savez(CACHE, X=X, Y=Y, VAL=VAL)
print(json.dumps({"states": int(len(Y)), "held_out": int(VAL.sum()), "win_rate": float(Y.mean())}), flush=True)
mu = X[~VAL].astype(np.float32).mean(0); sd = X[~VAL].astype(np.float32).std(0) + 1e-3
dev = "cuda"; g = lambda: nn.GELU(approximate="tanh")
m = nn.Sequential(nn.Dropout(0.1), nn.Linear(X.shape[1], 512), g(), nn.Dropout(0.3), nn.Linear(512, 256), g(), nn.Dropout(0.3), nn.Linear(256, 1)).to(dev)
opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=3e-2)
tr, va = np.where(~VAL)[0], np.where(VAL)[0]
Xn = lambda i: torch.tensor((X[i].astype(np.float32) - mu) / sd, device=dev)


def ev():
    m.eval()
    with torch.no_grad():
        p = torch.cat([torch.sigmoid(m(Xn(va[k:k + 8192]))[:, 0]) for k in range(0, len(va), 8192)]).cpu().numpy()
    m.train(); y = Y[va]
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1); P = y.sum(); N = len(y) - P
    auc = float((r[y == 1].sum() - P * (P + 1) / 2) / max(1, P * N))
    ll = float(-(y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7)).mean()); c = Y[tr].mean()
    ll0 = float(-(y * np.log(c) + (1 - y) * np.log(1 - c)).mean())
    bins = np.clip((p * 10).astype(int), 0, 9); ece = float(sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any()))
    return {"auc": auc, "logloss": ll, "logloss_const": ll0, "ece": ece}, p


best = (1e9, None, None)
for ep in range(int(os.environ.get("W_EPOCHS", "12"))):
    np.random.shuffle(tr)
    for k in range(0, len(tr), 2048):
        b = tr[k:k + 2048]; l = F.binary_cross_entropy_with_logits(m(Xn(b))[:, 0], torch.tensor(Y[b], device=dev)); opt.zero_grad(); l.backward(); opt.step()
    r, _ = ev(); print(json.dumps({"epoch": ep, **r}), flush=True)
    if r["logloss"] < best[0]:
        best = (r["logloss"], {k: v.detach().cpu().numpy() for k, v in m.state_dict().items()}, r)
s = best[1]
np.savez(out, **{"l0.weight": s["1.weight"], "l0.bias": s["1.bias"], "l1.weight": s["4.weight"], "l1.bias": s["4.bias"],
                 "l2.weight": s["7.weight"], "l2.bias": s["7.bias"], "mu": mu, "sd": sd})
print(json.dumps({"best": best[2], "out": out}))
