"""Act-level paired worker (honest). Usage: act_worker.py SEED ACT OUTPREFIX   (env: MACRO_POLICY, MACRO_POLICY_SAMPLE=1,
MACRO_POLICY_SAMPLE_ACT=ACT, MACRO_POLICY_SAMPLE_SALT=<member>, MACRO_POLICY_LOG=<dir>, mainline combat flags)
Plays the run (greedy deck policy before act ACT, sampled during it) and stops when act ACT ends: either the act boss is
beaten (entering act ACT+1, or the win if ACT=3) or the run dies. Writes OUTPREFIX.json {seed, act, salt, reward, ...} and the
policy log (all decisions; the trainer keeps act-ACT ones). Reward: beat the act boss -> 1 + 0.5 x HP fraction;
died -> 0.5 x fraction of the act's 17 floors cleared."""
import json, os, sys
os.environ.setdefault("HONEST", "1"); os.environ.setdefault("HONEST_CPP", "1")
import eval_fullrun_analytics_v2 as E
import honest as H
from eval_fullrun_search import GAMMA, TOPK, ROLL_CAP
seed, act, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]


class _Done(Exception):
    pass


ev = H.make_honest(E.V2, GAMMA, TOPK, ROLL_CAP)("policy_varN.npz", "policy_varE.npz", "macro")
st = {"start_floor": None}
for name in ("_search_action", "_policy_action"):
    f = getattr(ev, name)

    def wrap(f=f):
        def g(*a, **k):
            gc = ev.env.gc
            if int(gc.act) == act:
                if st["start_floor"] is None:
                    st["start_floor"] = int(gc.floor_num)
                st["hp"] = max(0, int(gc.cur_hp)) / max(1, int(gc.max_hp))   # last HP seen in the act (post-boss, before the heal)
            if int(gc.act) > act:
                raise _Done()
            return f(*a, **k)
        return g
    setattr(ev, name, wrap())
won = 0
try:
    out = ev.play_v2(seed)
    won = int(out.get("win", 0)) if act == 3 else 0
except _Done:
    won = 1
gc = ev.env.gc
fl = int(gc.floor_num); sf = st["start_floor"] if st["start_floor"] is not None else fl
hp = st.get("hp", max(0, int(gc.cur_hp)) / max(1, int(gc.max_hp))) if act < 3 else max(0, int(gc.cur_hp)) / max(1, int(gc.max_hp))
R = (1.0 + 0.5 * hp) if won else 0.5 * max(0, fl - sf) / 17.0
rec = {"seed": seed, "act": act, "salt": int(os.environ.get("MACRO_POLICY_SAMPLE_SALT", "0")), "reward": R, "won_act": won, "floor": fl,
       "reached": st["start_floor"] is not None}
d = os.environ.get("MACRO_POLICY_LOG")
if d and ev.__dict__.get("_pol_log"):
    ev._pol_dump(seed, {"floor": fl, "win": won, "act": int(gc.act)}, d)     # d is per member (trainer sets it)
json.dump(rec, open(outp + ".json", "w"))
print(json.dumps(rec), flush=True)
