"""Continuation gate (honest): paired run-level test of combat changes that captures carry-over effects (potions, HP).
  cont_gate.py SEED0 N OUTDIR     (env: the same PRIOR_* variant env as boss_prior_gate.py, mainline flags, GATE_SEEDSTEP,
                                   CONT_FROM_ACT=2)
Runs are deterministic given the seed and the honest sample counter, so every arm plays the run from the start IDENTICALLY
to the mainline until the first decision of the Act CONT_FROM_ACT boss fight; from there the arm's overrides are switched
on for the REST OF THE RUN (Act 2 boss -> Act 3 -> end). Scored by run wins (and floor). Seeds that never reach that boss
are identical across arms and recorded as such. Writes OUTDIR/seed_<s>.json {seed, reached, <arm>: {won, floor}}."""
import json, os, sys, time
os.environ.setdefault("HONEST", "1"); os.environ.setdefault("HONEST_CPP", "1"); os.environ.setdefault("HONEST_K", "64")
import boss_prior_gate as G          # reuses the arm definitions (VARIANTS) and the play-out net loader
H, E = G.H, G.E
FROM = int(os.environ.get("CONT_FROM_ACT", "2"))
FROM_ROOM = os.environ.get("CONT_FROM_ROOM", "BOSS")   # BOSS (default) or ANY: first fight of the act


def run_arm(seed, over):
    ev = H.make_honest(E.V2, G.GAMMA, G.TOPK, G.ROLL_CAP)("policy_varN.npz", "policy_varE.npz", "macro")
    base = ev._search_action
    st = {"on": False}
    ov = {k: v for k, v in over.items() if not k.startswith("_")}
    saved = {k: getattr(H, k) for k in ov}

    def hooked():
        gc = ev.env.gc
        if (not st["on"] and not getattr(ev, "_in_rollout", False) and ev.env.in_combat
                and (FROM_ROOM == "ANY" or str(gc.cur_room).split(".")[-1] == FROM_ROOM) and int(gc.act) == FROM):
            st["on"] = True
            for k, v in ov.items():
                setattr(H, k, v)
            if "_ROLL" in over:
                ev._cnet_obj = G._cnet(over["_ROLL"], ev)
        return base()

    ev._search_action = hooked
    t0 = time.time()
    try:
        out = ev.play_v2(seed)
    finally:
        for k, v in saved.items():
            setattr(H, k, v)
    return st["on"], {"won": int(out.get("win", 0)), "floor": int(out.get("floor", 0)), "secs": round(time.time() - t0, 1)}


if __name__ == "__main__":
    seed0, n, outdir = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    step = int(os.environ.get("GATE_SEEDSTEP", "434")); os.makedirs(outdir, exist_ok=True)
    for i in range(n):
        s = seed0 + i * step; p = os.path.join(outdir, "seed_%d.json" % s)
        if os.path.exists(p):
            continue
        r = {"seed": s}
        for name, over in G.VARIANTS:
            on, res = run_arm(s, over)
            r[name] = res; r["reached"] = on
            if not on:                     # never reached the Act FROM boss: all arms identical, skip the rest
                break
        json.dump(r, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
        print(json.dumps(r), flush=True)
