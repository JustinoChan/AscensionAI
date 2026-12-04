"""MCTS debug, step 2: on real boss decision states (Act GATE_ACT), compare the choice of
  oneply   : the live 1-ply search (mainline)                 oneply2 : 1-ply again with different sampled worlds (noise ceiling)
  degen    : MCTS depth 1, root-score selection, 1 play-out per leaf, sims = 1 + n*K   (should behave like 1-ply)
  mcts_rs  : MCTS depth 40, 200 sims x 4 play-outs, root-score selection (mean Q + c log pi)
  mcts_vis : same but selection by visit count (the original)
and the potion-pick rate of each. Writes sim_logs/mcts_debug6.json."""
import json, os, sys
import numpy as np
os.environ.setdefault("HONEST", "1"); os.environ.setdefault("HONEST_CPP", "1"); os.environ.setdefault("HONEST_K", "16")
import eval_fullrun_analytics_v2 as E
import honest as H
from eval_fullrun_search import GAMMA, TOPK, ROLL_CAP
import slaythespire as S
ACT = int(os.environ.get("GATE_ACT", "1")); K = int(os.environ.get("HONEST_K", "16"))
_UND = S.GameOutcome.UNDECIDED
OUT = []


class _Done(Exception):
    pass


def with_flags(ev, snap, ctr, fn, **kw):
    saved = {k: getattr(H, k) for k in kw}
    for k, v in kw.items():
        setattr(H, k, v)
    try:
        ev._hload(snap); ev._hctr = ctr
        return fn()
    finally:
        for k, v in saved.items():
            setattr(H, k, v)
        ev._hload(snap); ev._hctr = ctr


def run(seed):
    ev = H.make_honest(E.V2, GAMMA, TOPK, ROLL_CAP)("policy_varN.npz", "policy_varE.npz", "macro")
    base = ev._search_action

    def hooked():
        e = ev.env; gc = e.gc
        if not (not getattr(ev, "_in_rollout", False) and e.in_combat and str(gc.cur_room).split(".")[-1] == "BOSS" and int(gc.act) == ACT):
            return base()
        steps = 0
        while e.in_combat and e.gc.outcome == _UND and steps < 200:
            n = min(len(e.bc.get_possible_actions()), 128)
            if n <= 1:
                e.step(0); steps += 1; continue
            snap = ev._hsnap(); ctr = ev.__dict__.get("_hctr", 0)
            pots = [ev._is_potion(a) for a in range(n)]
            a1 = with_flags(ev, snap, ctr, base)
            a2 = with_flags(ev, snap, ctr + 7919, base)
            V = {}
            for nm, kw in (("d2eq", dict(HONEST_MCTS_DEPTH=2, HONEST_MCTS_ROOT_EQUAL=True)),
                           ("d2eqnp", dict(HONEST_MCTS_DEPTH=2, HONEST_MCTS_ROOT_EQUAL=True, HONEST_MCTS_NOPOT_DEEP=True)),
                           ("d3eqnp", dict(HONEST_MCTS_DEPTH=3, HONEST_MCTS_ROOT_EQUAL=True, HONEST_MCTS_NOPOT_DEEP=True)),
                           ("d40eqnp", dict(HONEST_MCTS_DEPTH=40, HONEST_MCTS_ROOT_EQUAL=True, HONEST_MCTS_NOPOT_DEEP=True))):
                V[nm] = with_flags(ev, snap, ctr, lambda: ev._mcts_value(200), HONEST_MCTS_BOSS=200, HONEST_MCTS_LEAF_K=4,
                                   HONEST_MCTS_ROOTSEL=True, HONEST_MCTS_TOPK=True, **kw)
            C = dict(oneply=int(a1), oneply2=int(a2), **{k: int(v) for k, v in V.items()})
            rec = {"seed": seed, "step": steps, "n": n, **C, "pot": {k: bool(pots[v]) if v < n else False for k, v in C.items()}}
            OUT.append(rec); print(json.dumps(rec), flush=True)
            e.step(int(a1)); steps += 1
        raise _Done()

    ev._search_action = hooked
    try:
        ev.play_v2(seed)
    except _Done:
        pass


if __name__ == "__main__":
    s0, ns = int(sys.argv[1]), int(sys.argv[2])
    for i in range(ns):
        run(s0 + i * 434)
    json.dump(OUT, open("sim_logs/mcts_debug6.json", "w"))
