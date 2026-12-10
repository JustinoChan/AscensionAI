"""P1 warm-start data (2026-12-10): play full runs with the stacked mainline at HONEST_K (default 8) and log every REAL
env.step index, plus, for combat decisions, the honest 1-ply root (legal action indices, mean play-out scores).
Runs are deterministic given (seed, actions), so sts_vecenv re-creates every state (tokens) from this log on the fly.
Usage: p1_teacher.py SEED0 N STEP OUTDIR   -> OUTDIR/seed_<s>.json {seed, win, floor, actions, roots: {step: [legal, q]}}"""
import os, sys, json, time
os.environ.setdefault("HONEST", "1"); os.environ.setdefault("HONEST_CPP", "1"); os.environ.setdefault("HONEST_K", "8")
import eval_fullrun_analytics_v2 as E, honest as H
from eval_fullrun_search import GAMMA, TOPK, ROLL_CAP
seed0, n, step, outdir = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
os.makedirs(outdir, exist_ok=True)
for i in range(n):
    s = seed0 + i * step; p = os.path.join(outdir, "seed_%d.json" % s)
    if os.path.exists(p):
        continue
    ev = H.make_honest(E.V2, GAMMA, TOPK, ROLL_CAP)("policy_varN.npz", "policy_varE.npz", "macro")
    acts, roots = [], {}
    st0 = ev.env.step
    def step_(a, ev=ev, st0=st0):
        if not getattr(ev, "_in_rollout", False):
            if ev.env.in_combat:
                lr = ev.__dict__.pop("_last_root", None)
                if lr is not None:
                    roots[len(acts)] = [list(map(int, lr[0])), [round(float(q), 3) for q in lr[1]]]
            acts.append(int(a))
        return st0(a)
    ev.env.step = step_
    t0 = time.time(); out = ev.play_v2(s)
    rec = {"seed": s, "win": int(out.get("win", 0)), "floor": int(out.get("floor", 0)), "secs": round(time.time() - t0, 1),
           "actions": acts, "roots": roots}
    json.dump(rec, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
    print(json.dumps({k: rec[k] for k in ("seed", "win", "floor", "secs")} | {"n_actions": len(acts), "n_roots": len(roots)}), flush=True)
