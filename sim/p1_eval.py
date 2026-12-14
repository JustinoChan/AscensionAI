"""Greedy (or sampled) evaluation of a P1 network in sts_vecenv (2026-12-10).
Usage: .venv_train/bin/python p1_eval.py CKPT SEED0 N STEP [--sample] [--out FILE.jsonl]
Plays N full runs (seeds SEED0 + i*STEP) with one batched forward pass per decision, no search. Reports wins / floor.
The same seeds give the same games as the Python pipeline (determinism-checked), so eval500 seeds are comparable."""
import argparse, json, time
import numpy as np, torch
import p1_model as M

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("seed0", type=int); ap.add_argument("n", type=int); ap.add_argument("step", type=int)
ap.add_argument("--sample", action="store_true"); ap.add_argument("--out", default=""); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--max_steps", type=int, default=6000); ap.add_argument("--dev", default="cuda")
a = ap.parse_args()
net = M.Net().to(a.dev).eval()
ck = torch.load(a.ckpt, map_location=a.dev)
net.load_state_dict(ck["model"] if "model" in ck else ck)
v = M.V.VecEnv(a.n, 0, a.threads)
seeds = [a.seed0 + i * a.step for i in range(a.n)]
for i, s in enumerate(seeds):
    v.reset(i, s)
B = M.buffers(a.n); t0 = time.time(); dec = 0
for t in range(a.max_steps):
    st = v.state()
    live = (st["done"] == 0) & (st["n_legal"] > 0)
    if not live.any():
        break
    M.encode(v, B)
    act, _, _ = M.act(net, B, a.n, greedy=not a.sample, dev=a.dev)
    dec += int(live.sum())
    v.step(act)
st = v.state()
wins = int((st["outcome"] == 1).sum())
res = {"ckpt": a.ckpt, "seed0": a.seed0, "n": a.n, "step": a.step, "sample": a.sample, "wins": wins,
       "win_rate": wins / a.n, "mean_floor": float(st["floor"].mean()), "unfinished": int(((st["done"] == 0) & (st["n_legal"] > 0)).sum()),
       "decisions": dec, "secs": round(time.time() - t0, 1), "invalid": int(st["invalid"].sum())}
print(json.dumps(res), flush=True)
if a.out:
    with open(a.out, "a") as f:
        for i, s in enumerate(seeds):
            f.write(json.dumps({"seed": s, "win": int(st["outcome"][i] == 1), "floor": int(st["floor"][i])}) + "\n")
