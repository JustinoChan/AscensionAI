"""P2: honest K-sample 1-ply search on top of a P1 network, in sts_vecenv (2026-12-11).
Usage: .venv_train/bin/python p2_search.py CKPT SEED0 N STEP [--K 8] [--M 6] [--c 5] [--G 32] [--out FILE.jsonl]
Out of combat: the net plays greedily. In combat, every decision: the top-M moves by the net's policy are each tried in K
determinized copies of the current state (hidden info resampled from a fresh random stream: the true draw order, enemy
rolls and seed are never read), then the net plays each copy greedily to the end of the fight. Score per move:
mean(final HP, or -50 if the fight is lost) + c * log pi(move). K=0 means plain greedy play (sanity baseline)."""
import argparse, json, os, time
import numpy as np, torch
import torch.nn.functional as Fn
import p1_model as M

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("seed0", type=int); ap.add_argument("n", type=int); ap.add_argument("step", type=int)
ap.add_argument("--K", type=int, default=8); ap.add_argument("--M", type=int, default=6); ap.add_argument("--c", type=float, default=5.0)
ap.add_argument("--G", type=int, default=32); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--out", default="")
ap.add_argument("--max_steps", type=int, default=6000); ap.add_argument("--roll_cap", type=int, default=300)
ap.add_argument("--pv", type=float, default=0.0)  # price per potion used (drunk or discarded) in a copy
a = ap.parse_args()
net = M.Net().cuda().eval()
ck = torch.load(a.ckpt, map_location="cuda"); net.load_state_dict(ck["model"] if "model" in ck else ck)
rng = np.random.default_rng()                       # determinization stream: independent of the game seed
G, K, Mx = a.G, a.K, a.M
S = G * Mx * K                                       # scratch envs for search copies
v = M.V.VecEnv(G + S, 0, a.threads); B = M.buffers(G + S)


@torch.no_grad()
def logits(rows):
    tb = M.to_torch(B, np.asarray(rows))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg, _ = net(tb)
    return Fn.log_softmax(lg.float(), -1).cpu().numpy()


def play_block(seeds):
    for i, s in enumerate(seeds):
        v.reset(i, s)
    for j in range(len(seeds), G):
        v.reset(j, 1)
    alive = np.zeros(G, bool); alive[:len(seeds)] = True
    for t in range(a.max_steps):
        st = v.state()
        live = np.where(alive & (st["done"][:G] == 0) & (st["n_legal"][:G] > 0))[0]
        if len(live) == 0:
            break
        M.encode(v, B)
        lp = logits(live)
        act = np.zeros(G + S, np.int32)
        for r, i in enumerate(live):
            act[i] = int(lp[r][: st["n_legal"][i]].argmax())
        combat = [r for r, i in enumerate(live) if st["in_combat"][i] == 1 and st["n_legal"][i] > 1] if K > 0 else []
        if combat:
            v.clear_snaps()
            jobs = []                                 # (game row r, candidate action, scratch env index)
            nxt = G
            for r in combat:
                i = live[r]; nl = st["n_legal"][i]
                cands = np.argsort(-lp[r][:nl])[:Mx]
                slot = v.save(int(i))
                for c_ in cands:
                    for _ in range(K):
                        v.restore(nxt, slot, int(rng.integers(1, 2**62)))
                        jobs.append((r, int(c_), nxt)); nxt += 1
            sc = np.array([j[2] for j in jobs]); first = np.zeros(G + S, np.int32); pots = np.zeros(G + S)
            for r, c_, e in jobs:
                first[e] = c_
                pots[e] += B["at"][live[r], c_] in (1, 2)          # AT_POTION, AT_POTION_DISCARD
            mask_step(first, sc)                      # root move in every copy only (real games untouched)
            # play copies to the end of the fight with the greedy net
            for _ in range(a.roll_cap):
                s2 = v.state()
                run = sc[(s2["in_combat"][sc] == 1) & (s2["done"][sc] == 0) & (s2["n_legal"][sc] > 0)]
                if len(run) == 0:
                    break
                M.encode(v, B)
                lq = logits(run); a2 = np.zeros(G + S, np.int32)
                for r2, e in enumerate(run):
                    a2[e] = int(lq[r2][: s2["n_legal"][e]].argmax()); pots[e] += B["at"][e, a2[e]] in (1, 2)
                mask_step(a2, run)
            s2 = v.state()
            val = np.where(s2["outcome"][sc] == 2, -50.0, s2["hp"][sc].astype(float)) - a.pv * pots[sc]
            score = {}
            for (r, c_, e), x in zip(jobs, val):
                score.setdefault((r, c_), []).append(x)
            for r in combat:
                best = max((np.mean(xs) + a.c * lp[r][c_], c_) for (rr, c_), xs in score.items() if rr == r)
                act[live[r]] = best[1]
        step_games(act, live)
    st = v.state()
    return [(s, int(st["outcome"][i] == 1), int(st["floor"][i])) for i, s in enumerate(seeds)]


def mask_step(acts, rows):
    """Step only `rows`: other envs would advance too, so park them by stepping a copy-free subset via step1."""
    for e in rows:
        v.step1(int(e), int(acts[e]))


def step_games(acts, rows):
    for i in rows:
        v.step1(int(i), int(acts[i]))


seeds = [a.seed0 + i * a.step for i in range(a.n)]
res, t0 = [], time.time()
if a.out and os.path.exists(a.out):          # resume: keep finished seeds, play only the missing ones
    for l in open(a.out):
        d = json.loads(l); res.append((d["seed"], d["win"], d["floor"]))
    have = {x[0] for x in res}; seeds = [s for s in seeds if s not in have]
for b in range(0, len(seeds), G):
    blk = play_block(seeds[b:b + G]); res += blk
    if a.out:                                 # per-seed results written as each block finishes
        with open(a.out, "a") as f:
            for s_, w, fl in blk:
                f.write(json.dumps({"seed": s_, "win": w, "floor": fl, "K": K}) + "\n")
            f.flush(); os.fsync(f.fileno())
    print(json.dumps({"done": len(res), "wins": sum(x[1] for x in res), "floor": float(np.mean([x[2] for x in res])),
                      "secs": round(time.time() - t0)}), flush=True)
out = {"ckpt": a.ckpt, "K": K, "pv": a.pv, "M": Mx, "c": a.c, "seed0": a.seed0, "n": a.n, "step": a.step,
       "wins": sum(x[1] for x in res), "win_rate": sum(x[1] for x in res) / len(res),
       "mean_floor": float(np.mean([x[2] for x in res])), "secs": round(time.time() - t0)}
print(json.dumps(out), flush=True)
