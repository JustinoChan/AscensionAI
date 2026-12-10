"""Paired whole-run returns worker (plan item 1, 2026-12-10; honest). Usage: act_worker2.py SEED ACT OUTPREFIX
(env as act_worker.py: MACRO_POLICY, MACRO_POLICY_SAMPLE=1, MACRO_POLICY_SAMPLE_ACT=ACT, MACRO_POLICY_SAMPLE_SALT, MACRO_POLICY_LOG).
Like act_worker.py, the member plays greedily up to act ACT and samples the deck policy only during it, but then it
CONTINUES GREEDILY TO THE END OF THE RUN, and the reward is the run outcome: win + floor/50. The trainer still credits only
act-ACT decisions, so the comparison between paired members is "same start, different act-ACT choices, whole-run result"."""
import json, os, sys
os.environ.setdefault("HONEST", "1"); os.environ.setdefault("HONEST_CPP", "1")
import eval_fullrun_analytics_v2 as E
import honest as H
from eval_fullrun_search import GAMMA, TOPK, ROLL_CAP
seed, act, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
ev = H.make_honest(E.V2, GAMMA, TOPK, ROLL_CAP)("policy_varN.npz", "policy_varE.npz", "macro")
st = {"reached": False}
for name in ("_search_action", "_policy_action"):
    f = getattr(ev, name)

    def wrap(f=f):
        def g(*a, **k):
            if int(ev.env.gc.act) >= act:
                st["reached"] = True
            return f(*a, **k)
        return g
    setattr(ev, name, wrap())
out = ev.play_v2(seed)            # play_v2 dumps the policy log to MACRO_POLICY_LOG itself
won, fl = int(out.get("win", 0)), int(out.get("floor", 0))
rec = {"seed": seed, "act": act, "salt": int(os.environ.get("MACRO_POLICY_SAMPLE_SALT", "0")), "reward": won + fl / 50.0,
       "won_run": won, "floor": fl, "reached": st["reached"]}
json.dump(rec, open(outp + ".json", "w"))
print(json.dumps(rec), flush=True)
