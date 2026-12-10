import os, sys, json, numpy as np
os.environ.setdefault("HONEST", "1"); os.environ.setdefault("HONEST_CPP", "1")
import eval_fullrun_analytics_v2 as E, honest as H
from eval_fullrun_search import GAMMA, TOPK, ROLL_CAP
for s in (1018100003, 1018100437):
    ev = H.make_honest(E.V2, GAMMA, TOPK, ROLL_CAP)("policy_varN.npz", "policy_varE.npz", "macro")
    out = ev.play_v2(s); L = ev.__dict__.get("_w_log", [])
    p = [d / r for _, _, d, r in L if r > 0]
    print(json.dumps({"seed": s, "win": int(out.get("win", 0)), "floor": int(out.get("floor", 0)), "n_priced": len(L),
          "price_hp_med": float(np.median(p)) if p else None, "price_p10_p90": [float(np.percentile(p, 10)), float(np.percentile(p, 90))] if p else None,
          "W_by_floor": [(f, round(w, 3)) for f, w, _, _ in L[::max(1, len(L) // 8)]]}))
