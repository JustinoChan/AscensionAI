"""Strong-player learner (GPU), from az_train.py: value on REALIZED returns of the 1-ply+gamma mainline, policy on its
soft 1-ply Q (softmax(Q/AZ_TAU) over the searched candidates; unsearched = masked). Original doc:
AlphaZero loop, learner (GPU). Usage:
  .venv_train/bin/python az_train.py V_INIT PI_INIT V_OUT PI_OUT AZDIR [AZDIR ...]   (env: AZ_MIX_DIRS = old K=64 dirs)
Value: warm start V_INIT; targets = REALIZED discounted fight returns from MCTS self-play (az_collect.py), optionally mixed
with the old search values max_a Q (AZ_MIX_DIRS, AZ_MIX_W fraction of batches). Policy: warm start PI_INIT (varN layout);
cross-entropy to the normalized MCTS root visit counts. 10% of seeds held out; reports held-out value MAE (init vs new)
and policy agreement with the most-visited action (init vs new)."""
import glob, json, os, sys
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
vin, pin, vout, pout, dirs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
dev = "cuda"; EP = int(os.environ.get("AZ_EPOCHS", "10")); MIXW = float(os.environ.get("AZ_MIX_W", "0.3"))
O, R, VIS, NL, VAL = [], [], [], [], []
for f in sorted(p for d in dirs for p in glob.glob(d + "/seed_*.npz") if ".tmp." not in p):
    z = np.load(f); s = int(f.rsplit("_", 1)[1].split(".")[0])
    qq = z["q"]; tq = np.where(np.isfinite(qq), qq, -1e9); TAU = float(os.environ.get("AZ_TAU", "1.0"))
    vis = np.exp((tq - tq.max(1, keepdims=True)) / TAU) * np.isfinite(qq)
    O.append(z["obs"]); R.append(z["ret"]); VIS.append(vis.astype(np.float32)); NL.append(z["n_legal"]); VAL.append(np.full(len(z["ret"]), (s * 2654435761 % 1000003) % 10 == 0))
O = np.concatenate(O).astype(np.float32); R = np.concatenate(R); VIS = np.concatenate(VIS); NL = np.concatenate(NL).astype(np.int64); VAL = np.concatenate(VAL)
MO, MY = [], []
for d in [x for x in os.environ.get("AZ_MIX_DIRS", "").split(",") if x]:
    for f in glob.glob(d + "/seed_*.npz"):
        if ".tmp." in f:
            continue
        z = np.load(f); q = z["q"]; nl = z["n_legal"]
        v = np.nanmax(np.where(np.arange(128)[None] < nl[:, None], q, np.nan), 1); k = np.isfinite(v)
        MO.append(z["obs"][k]); MY.append(v[k].astype(np.float32))
MO = np.concatenate(MO).astype(np.float16) if MO else None; MY = np.concatenate(MY) if MY else None
print(json.dumps({"az_states": int(len(R)), "held_out": int(VAL.sum()), "mix_states": 0 if MY is None else int(len(MY))}), flush=True)
g = lambda: nn.GELU(approximate="tanh")
zv = np.load(vin); vmu, vsd = float(zv["mu"]), float(zv["sd"])
V = nn.Sequential(nn.Linear(1235, 512), g(), nn.Linear(512, 256), g(), nn.Linear(256, 1))
for i, li in ((0, 0), (1, 2), (2, 4)):
    V[li].weight.data = torch.tensor(zv["l%d.weight" % i]); V[li].bias.data = torch.tensor(zv["l%d.bias" % i])
V = V.to(dev)
zp = np.load(pin)
Pn = nn.Sequential(nn.Linear(1235, 512), g(), nn.Linear(512, 256), g(), nn.Linear(256, 256), g(), nn.Linear(256, 128))
for i in (0, 2, 4):
    Pn[i].weight.data = torch.tensor(zp["pbody.%d.weight" % i]); Pn[i].bias.data = torch.tensor(zp["pbody.%d.bias" % i])
Pn[6].weight.data = torch.tensor(zp["pi.weight"]); Pn[6].bias.data = torch.tensor(zp["pi.bias"]); Pn = Pn.to(dev)
tr, va = np.where(~VAL)[0], np.where(VAL)[0]
legal = (np.arange(128)[None] < NL[:, None]) & (VIS > 0)
T = VIS / np.maximum(VIS.sum(1, keepdims=True), 1e-9)


def evaluate():
    V.eval(); Pn.eval()
    with torch.no_grad():
        x = torch.tensor(O[va], device=dev)
        pv = V(x)[:, 0].cpu().numpy() * vsd + vmu
        lg = Pn(x).masked_fill(~torch.tensor(legal[va], device=dev), -1e9).argmax(1).cpu().numpy()
    V.train(); Pn.train()
    return float(np.abs(pv - R[va]).mean()), float((lg == VIS[va].argmax(1)).mean())


m0, a0 = evaluate(); print(json.dumps({"init_value_mae": m0, "init_policy_agree": a0, "const_mae": float(np.abs(R[va] - R[tr].mean()).mean())}), flush=True)
ov = torch.optim.Adam(V.parameters(), lr=1e-4); op = torch.optim.Adam(Pn.parameters(), lr=5e-5)
best = (m0, None, a0, None)
for ep in range(EP):
    np.random.shuffle(tr)
    for k in range(0, len(tr), 512):
        b = tr[k:k + 512]; x = torch.tensor(O[b], device=dev)
        y = torch.tensor((R[b] - vmu) / vsd, device=dev); lv = F.smooth_l1_loss(V(x)[:, 0], y)
        if MY is not None and np.random.rand() < MIXW:
            j = np.random.randint(0, len(MY), 512)
            lv = lv + F.smooth_l1_loss(V(torch.tensor(MO[j].astype(np.float32), device=dev))[:, 0], torch.tensor((MY[j] - vmu) / vsd, device=dev))
        ov.zero_grad(); lv.backward(); ov.step()
        lg = Pn(x).masked_fill(~torch.tensor(legal[b], device=dev), -1e9)
        lp = -(torch.tensor(T[b], device=dev) * F.log_softmax(lg, 1)).sum(1).mean()
        op.zero_grad(); lp.backward(); op.step()
    mae, agr = evaluate(); print(json.dumps({"epoch": ep, "value_mae": mae, "policy_agree": agr}), flush=True)
    if mae < best[0]:
        best = (mae, {k: v.detach().cpu().numpy() for k, v in V.state_dict().items()}, best[2], best[3])
    if agr > best[2]:
        best = (best[0], best[1], agr, {k: v.detach().cpu().numpy() for k, v in Pn.state_dict().items()})
sv = best[1] or {k: v.detach().cpu().numpy() for k, v in V.state_dict().items()}
np.savez(vout, **{"l0.weight": sv["0.weight"], "l0.bias": sv["0.bias"], "l1.weight": sv["2.weight"], "l1.bias": sv["2.bias"],
                  "l2.weight": sv["4.weight"], "l2.bias": sv["4.bias"], "mu": np.float32(vmu), "sd": np.float32(vsd)})
sp = best[3] or {k: v.detach().cpu().numpy() for k, v in Pn.state_dict().items()}
d = {"pbody.0.weight": sp["0.weight"], "pbody.0.bias": sp["0.bias"], "pbody.2.weight": sp["2.weight"], "pbody.2.bias": sp["2.bias"],
     "pbody.4.weight": sp["4.weight"], "pbody.4.bias": sp["4.bias"], "pi.weight": sp["6.weight"], "pi.bias": sp["6.bias"]}
for k in ("vbody.0.weight", "vbody.0.bias", "vbody.2.weight", "vbody.2.bias", "v.weight", "v.bias", "zmean", "zstd"):
    d[k] = zp[k]
np.savez(pout, **{k: np.asarray(v, np.float32) for k, v in d.items()})
print(json.dumps({"value_mae": best[0], "init_value_mae": m0, "policy_agree": best[2], "init_policy_agree": a0}))
