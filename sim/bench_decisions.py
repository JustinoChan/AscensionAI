"""Self-play throughput benchmark (2026-12-10). Usage: bench_selfplay.py MODE SEED0 N OUT.jsonl
MODE: greedy (exi1 combat net, argmax, NO search) | k4 | k8 (honest 1-ply, K sampled worlds, mainline settings otherwise).
Deck/out-of-combat: rl15 policy (MACRO_POLICY env). Run single-threaded (OMP/BLAS threads = 1). Per run records CPU and wall
seconds, win, floor, and the CPU time inside C++ play-outs (rollout_qb) and inside out-of-combat policy inference."""
import json, os, sys, time
os.environ.setdefault("HONEST", "1"); os.environ.setdefault("HONEST_CPP", "1")
mode, seed0, n, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
os.environ["HONEST_K"] = {"greedy": "4", "k4": "4", "k8": "8"}[mode]
import numpy as np
import slaythespire as S
import eval_fullrun_analytics_v2 as E
import honest as H
from eval_fullrun_search import GAMMA, TOPK, ROLL_CAP
T = {"roll": 0.0, "pol": 0.0}
_rq = S.rollout_qb


def timed_rq(*a, **k):
    t = time.process_time(); r = _rq(*a, **k); T["roll"] += time.process_time() - t; return r


S.rollout_qb = timed_rq
H.slaythespire.rollout_qb = timed_rq
z = np.load(os.environ.get("HONEST_ROLLOUT_NET", "nets/exi1/rollout.npz"))
CNT = {"c": 0, "o": 0}
for i in range(n):
    s = seed0 + i * 434
    ev = H.make_honest(E.V2, GAMMA, TOPK, ROLL_CAP)("policy_varN.npz", "policy_varE.npz", "macro")
    pa = ev._policy_action

    def tp(*a, **k):
        t = time.process_time(); r = pa(*a, **k); T["pol"] += time.process_time() - t; return r
    ev._policy_action = tp
    if mode == "greedy":
        cn = S.CombatNet([z["pbody.%d.weight" % j] for j in (0, 2, 4)] + [z["pi.weight"]], [z["pbody.%d.bias" % j] for j in (0, 2, 4)] + [z["pi.bias"]],
                         ev.maxima.astype("float32"))
        base = ev._search_action

        def greedy():
            if getattr(ev, "_in_rollout", False):
                return base()
            n_ = min(len(ev.env.bc.get_possible_actions()), 128)
            return min(int(cn.greedy_state(ev.env.gc, ev.env.bc)), max(0, n_ - 1))
        ev._search_action = greedy
    _st = ev.env.step
    def cstep(a, _st=_st):
        CNT["c" if ev.env.in_combat else "o"] += 1; return _st(a)
    ev.env.step = cstep
    CNT["c"] = CNT["o"] = 0
    T["roll"] = T["pol"] = 0.0
    c0, w0 = time.process_time(), time.time()
    out = ev.play_v2(s)
    rec = {"mode": mode, "seed": s, "win": int(out.get("win", 0)), "floor": int(out.get("floor", 0)), "cpu_s": round(time.process_time() - c0, 2),
           "wall_s": round(time.time() - w0, 2), "rollout_cpu_s": round(T["roll"], 2), "deckpol_cpu_s": round(T["pol"], 2), "dec_combat": CNT["c"], "dec_other": CNT["o"]}
    open(outp, "a").write(json.dumps(rec) + "\n"); print(json.dumps(rec), flush=True)
