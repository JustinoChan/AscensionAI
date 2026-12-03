"""MCTS debug, step 1 (degenerate case): on real boss decision states, compare per (candidate a, sampled world det_k):
  C++ 1-ply   : rollout_qb(state, [a], [det_k])                      (what the 1-ply search averages)
  Python tree : _hload(state, det_k); step a in Python; reward r (tree formula); if fight not over:
                r + gamma * rollout_qb(after-state, [greedy], [0], exact=True)   (continue in the SAME sampled world)
They must agree (same determinization scheme, same reward, same discount). Then compare argmax choices (+ potion use)
of the averaged Q both ways, and of the real _mcts_value (LEAF_K play-outs) with the 1-ply choice.
  mcts_debug.py SEED0 NSEEDS   (env: mainline flags, GATE_ACT, DBG_K)"""
import json, os, sys
import numpy as np
os.environ.setdefault("HONEST", "1"); os.environ.setdefault("HONEST_CPP", "1"); os.environ.setdefault("HONEST_K", "16")
import eval_fullrun_analytics_v2 as E
import honest as H
from eval_fullrun_search import GAMMA, TOPK, ROLL_CAP
import slaythespire as S
K = int(os.environ.get("DBG_K", "16")); ACT = int(os.environ.get("GATE_ACT", "1"))
_UND, _LOSS = S.GameOutcome.UNDECIDED, S.GameOutcome.PLAYER_LOSS
OUT = []


class _Done(Exception):
    pass


def run(seed):
    ev = H.make_honest(E.V2, GAMMA, TOPK, ROLL_CAP)("policy_varN.npz", "policy_varE.npz", "macro")
    base = ev._search_action

    def hooked():
        e = ev.env; gc = e.gc
        if not (not getattr(ev, "_in_rollout", False) and e.in_combat and str(gc.cur_room).split(".")[-1] == "BOSS" and int(gc.act) == ACT):
            return base()
        g = H.HONEST_GAMMA_BOSS or GAMMA
        steps = 0
        while e.in_combat and e.gc.outcome == _UND and steps < 200:
            n = min(len(e.bc.get_possible_actions()), 128)
            if n <= 1:
                e.step(0); steps += 1; continue
            snap = ev._hsnap(); ctr = ev.__dict__.get("_hctr", 0); cn = ev._cnet()
            last = getattr(e, "_last", None); lastl = [] if last is None else [int(v) for v in last]
            legal = list(range(n)); dets = [((seed * 0x9E3779B1) ^ (steps * 0x85EBCA77) ^ (k * 0xC2B2AE35) ^ 0xBEEF) & H._M64 for k in range(K)]
            qc, _ = S.rollout_qb(e.gc, e.bc, legal, dets, cn, 0, g, ROLL_CAP, False, lastl)
            qp = np.zeros((n, K)); pots = [ev._is_potion(a) for a in legal]
            for a in legal:
                for k, d in enumerate(dets):
                    ev._hload(snap, d)
                    hp0 = int(e.bc.player.cur_hp); eh0 = e._enemy_hp()
                    e.step(int(a))
                    inc = e.in_combat and e.bc is not None and e.gc.outcome == _UND
                    hp1 = int(e.bc.player.cur_hp) if inc else int(e.gc.cur_hp); eh1 = e._enemy_hp() if inc else 0
                    r = (hp1 - hp0) + 0.5 * max(0, eh0 - eh1)
                    if not inc:
                        qp[a, k] = r + (-50.0 if e.gc.outcome == _LOSS else 50.0); continue
                    x = ev._obs1235().astype(np.float32)
                    nn_ = min(len(e.bc.get_possible_actions()), 128)
                    ag = int(cn.greedy_state(e.gc, e.bc)) if hasattr(cn, "greedy_state") else 0
                    l2 = getattr(e, "_last", None)
                    sc, _ = S.rollout_qb(e.gc, e.bc, [min(ag, nn_ - 1)], [0], cn, 0, g, ROLL_CAP, True, [] if l2 is None else [int(v) for v in l2])
                    qp[a, k] = r + g * sc[0][0]
            ev._hload(snap); ev._hctr = ctr
            Qc = np.array([np.mean(r) for r in qc]); Qp = qp.mean(1)
            lpi = ev._root_logpi_net()[:n] if H.HONEST_ROOT_NET else np.zeros(n)
            held, cap = ev._potion_slots(); pv = H.POTION_VALUE * (H.POTION_FULL_FRAC if cap and held >= cap else 1.0)
            pvv = np.array([pv if pots[a] else 0.0 for a in legal])
            Q1 = Qc + H.HONEST_ROOT_C * lpi - pvv            # the 1-ply score (no TOPK pruning here)
            Qpv = Qc - pvv                                    # without the prior term
            rec = {"seed": seed, "step": steps, "n": n, "max_abs_diff": float(np.abs(np.array([list(r) for r in qc]) - qp).max()),
                   "argmax_c": int(Qc.argmax()), "argmax_p": int(Qp.argmax()), "potion_c": bool(pots[int(Qc.argmax())]), "potion_p": bool(pots[int(Qp.argmax())]),
                   "argmax_1ply_score": int(Q1.argmax()), "argmax_q_minus_pv": int(Qpv.argmax()), "potion_q_minus_pv": bool(pots[int(Qpv.argmax())]),
                   "prior_term_on_potions": float(np.mean([H.HONEST_ROOT_C * lpi[a] for a in legal if pots[a]])) if any(pots) else None,
                   "prior_term_on_cards": float(np.mean([H.HONEST_ROOT_C * lpi[a] for a in legal if not pots[a]]))}
            # the real tree (play-out leaves, PUCT, depth) vs the real 1-ply choice, same state + sample counter
            a1 = base(); ev._hload(snap); ev._hctr = ctr
            H.HONEST_MCTS_BOSS, H.HONEST_MCTS_LEAF_K = 200, 4
            try:
                am = ev._mcts_value(200)
            finally:
                H.HONEST_MCTS_BOSS, H.HONEST_MCTS_LEAF_K = 0, 0
            ev._hload(snap); ev._hctr = ctr
            rec.update(oneply=int(a1), mcts=int(am), potion_1ply=bool(pots[a1]) if a1 < n else False, potion_mcts=bool(pots[am]) if am < n else False,
                       mcts_visits=getattr(ev, "_mcts_root", None))
            OUT.append(rec); print(json.dumps({k: v for k, v in rec.items() if k != "mcts_visits"}), flush=True)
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
    json.dump(OUT, open(os.environ.get("DBG_OUT", "sim_logs/mcts_debug.json"), "w"))
