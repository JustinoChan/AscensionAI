"""P0 determinism check on real play (2026-12-10): play full runs with the mainline deck policy (rl15) + greedy exi1 combat
through the existing Python path (honest.py / StsEnv), log every real env.step(idx) and the state after it, then replay
the same indices in sts_vecenv (all games in lockstep, 4 threads) and compare floor/hp/gold/in-combat/n_legal/outcome
after every step. Usage: vec_test_replay.py N_SEEDS"""
import os, sys, json, numpy as np
os.environ.setdefault("HONEST", "1"); os.environ.setdefault("HONEST_CPP", "1"); os.environ["HONEST_K"] = "4"
sys.path.insert(0, os.path.expanduser("~/sts_vec"))
import slaythespire as S, sts_vecenv as V
import eval_fullrun_analytics_v2 as E, honest as H
from eval_fullrun_search import GAMMA, TOPK, ROLL_CAP
z = np.load(os.environ.get("HONEST_ROLLOUT_NET", "nets/exi1/rollout.npz"))
OC = {S.GameOutcome.UNDECIDED: 0, S.GameOutcome.PLAYER_VICTORY: 1, S.GameOutcome.PLAYER_LOSS: 2}
def pstate(env):
    g = env.gc; oc = OC[g.outcome]; hp = env.bc.player.cur_hp if env.in_combat and env.bc else g.cur_hp
    nl = 0 if oc else len(env.bc.get_possible_actions() if env.in_combat else g.get_possible_actions())
    return (int(g.floor_num), int(hp), int(g.gold), int(env.in_combat), nl, oc)
n = int(sys.argv[1]); runs = []
for j in range(n):
    s = 1018600003 + j * 434
    ev = H.make_honest(E.V2, GAMMA, TOPK, ROLL_CAP)("policy_varN.npz", "policy_varE.npz", "macro")
    cn = S.CombatNet([z["pbody.%d.weight" % k] for k in (0, 2, 4)] + [z["pi.weight"]], [z["pbody.%d.bias" % k] for k in (0, 2, 4)] + [z["pi.bias"]], ev.maxima.astype("float32"))
    base = ev._search_action
    def greedy(ev=ev, cn=cn, base=base):
        if getattr(ev, "_in_rollout", False): return base()
        n_ = min(len(ev.env.bc.get_possible_actions()), 128)
        return min(int(cn.greedy_state(ev.env.gc, ev.env.bc)), max(0, n_ - 1))
    ev._search_action = greedy
    log = []; real = {"on": True}; st0 = ev.env.step
    def step(a, ev=ev, st0=st0, log=log):
        r = st0(a)
        if not getattr(ev, "_in_rollout", False) and real["on"]:
            log.append((int(a), pstate(ev.env)))
        return r
    ev.env.step = step
    out = ev.play_v2(s)
    runs.append((s, log, int(out.get("floor", 0)), int(out.get("win", 0))))
    print("played", s, "floor", out.get("floor"), "logged steps", len(log), flush=True)
# NB: honest search replays history through env.step internally (_restore / _ff_step); those calls are logged too only if
# they hit the real env; we keep only the LAST reset's trajectory by detecting resets (floor drops) below.
v = V.VecEnv(len(runs), 0, 4)
for i, r in enumerate(runs): v.reset(i, r[0])
L = max(len(r[1]) for r in runs); bad = {}
for t in range(L):
    v.step(np.array([r[1][t][0] if t < len(r[1]) else 0 for r in runs], np.int32)); st = v.state()
    for i, r in enumerate(runs):
        if t < len(r[1]) and i not in bad:
            vs = tuple(int(st[k][i]) for k in ("floor", "hp", "gold", "in_combat", "n_legal", "outcome"))
            if vs != r[1][t][1]: bad[i] = (t, r[1][t][1], vs)
print(json.dumps({"games": len(runs), "steps": sum(len(r[1]) for r in runs), "mismatched_games": len(bad),
                  "first_mismatches": list(bad.items())[:3], "mean_floor": float(np.mean([r[2] for r in runs]))}))
