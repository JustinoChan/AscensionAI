"""Raw simulator speed (2026-12-10): combat steps/s inside C++ play-outs (rollout_qb), single thread, with and without the
exi1 policy net choosing play-out actions (policy=0 net, policy=1 if supported = cheap default)."""
import os, time
os.environ.setdefault("HONEST", "1")
import numpy as np
import eval_fullrun_analytics_v2 as A
from eval_fullrun_search import GAMMA, TOPK, ROLL_CAP
from honest import make_honest
import slaythespire as S
ev = make_honest(A.V2, GAMMA, TOPK, ROLL_CAP)("policy_varN.npz", "policy_varE.npz", "macro")
cn = ev._cnet(); states = []
for seed in [10007, 17926, 25845, 33764]:
    ev.env.reset(seed=seed)
    for step in range(3000):
        if ev.env.gc.outcome != S.GameOutcome.UNDECIDED: break
        if ev.env.in_combat and step % 4 == 0 and len(states) < 80:
            states.append((ev.env.gc.copy(), ev.env.bc.copy(), ev._mask().copy()))
        a = ev.net.greedy(ev._obs1235(), ev._mask()) if ev.env.in_combat else ev.vare.act(ev._obs1200(), ev._mask())
        ev.env.step(int(a))
dets = [(0xABCDEF + 7919 * k) & ((1 << 64) - 1) for k in range(64)]
for name, net, pol in (("exi1-net play-outs", cn, 0), ("no-net play-outs", None, 1)):
    t0 = time.process_time(); st = 0
    try:
        for gc, bc, mask in states:
            legal = [i for i in range(128) if mask[i]][:TOPK]
            _, s = S.rollout_qb(gc, bc, legal, dets, net, pol, GAMMA, ROLL_CAP, False); st += s
    except Exception as e:
        print(name, "failed:", e); continue
    dt = time.process_time() - t0
    print("%s: %d steps in %.1f cpu-s = %.0f steps/s; %.0f ms per 1-ply decision (K=64, top-6)" % (name, st, dt, st / dt, 1000 * dt / len(states)))
