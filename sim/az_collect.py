"""AlphaZero loop, self-play collection (honest). Usage:
  az_collect.py SEED0 N OUTDIR   (env: mainline flags, AZ_VALUE, AZ_PRIOR, AZ_SIMS, AZ_EPS, AZ_ACTS, GATE_SEEDSTEP)
For each seed: play the run with the mainline (honest 1-ply K=16 for speed) until the first decision of an Act 2/3 BOSS
fight; then play AZ_EPS episodes of that fight, each in a freshly determinized world, choosing every action with honest
IS-MCTS (value-net leaves AZ_VALUE, policy prior AZ_PRIOR, AZ_SIMS simulations, boss gamma). Records per decision: obs1235,
root visit counts (policy target), step reward (HP delta + 0.5 x enemy damage - potion cost, +-50 terminal), and the
REALIZED discounted return from that state to the end of the fight (value target). Writes OUTDIR/seed_<s>.npz."""
import json, os, sys, time
import numpy as np
os.environ.setdefault("HONEST", "1"); os.environ.setdefault("HONEST_CPP", "1"); os.environ.setdefault("HONEST_K", "16")
import eval_fullrun_analytics_v2 as E
import honest as H
from eval_fullrun_search import GAMMA, TOPK, ROLL_CAP
import slaythespire as S

SIMS = int(os.environ.get("AZ_SIMS", "400")); EPS = int(os.environ.get("AZ_EPS", "2"))
ACTS = [int(x) for x in os.environ.get("AZ_ACTS", "2,3").split(",")]
_UND, _LOSS = S.GameOutcome.UNDECIDED, S.GameOutcome.PLAYER_LOSS


class _Done(Exception):
    pass


def run(seed):
    ev = H.make_honest(E.V2, GAMMA, TOPK, ROLL_CAP)("policy_varN.npz", "policy_varE.npz", "macro")
    base = ev._search_action
    rng = np.random.default_rng(seed * 104729 + 7)
    D = {"obs": [], "visits": [], "nl": [], "ret": [], "ep": [], "boss": ""}

    def hooked():
        gc = ev.env.gc
        if (not getattr(ev, "_in_rollout", False) and ev.env.in_combat and str(gc.cur_room).split(".")[-1] == "BOSS"
                and int(gc.act) in ACTS):
            snap = ev._hsnap(); ctr = ev.__dict__.get("_hctr", 0)
            D["boss"] = str(gc.encounter).split(".")[-1]
            saved = (H.HONEST_MCTS_BOSS, H.HONEST_VALUE_NET, H.HONEST_ROOT_NET)
            H.HONEST_MCTS_BOSS, H.HONEST_VALUE_NET = SIMS, os.environ["AZ_VALUE"]
            H.HONEST_ROOT_NET = os.environ.get("AZ_PRIOR", H.HONEST_ROOT_NET)
            g = H.HONEST_GAMMA_BOSS or GAMMA
            try:
                for ep in range(EPS):
                    ev._hload(snap, int(rng.integers(1, 2 ** 62)))
                    e = ev.env; rews, steps = [], 0
                    while e.in_combat and e.gc.outcome == _UND and steps < 300:
                        n = min(len(e.bc.get_possible_actions()), 128)
                        if n <= 0:
                            break
                        obs = ev._obs1235().astype(np.float16)
                        a = ev._mcts_value(SIMS) if n > 1 else 0
                        vis = np.zeros(128, np.float32)
                        if n > 1:
                            vis[:n] = ev._mcts_root
                        else:
                            vis[0] = 1.0
                        hp0 = int(e.bc.player.cur_hp); eh0 = e._enemy_hp(); pot = H.POTION_VALUE > 0 and ev._is_potion(a)
                        e.step(int(a)); steps += 1
                        inc = e.in_combat and e.bc is not None and e.gc.outcome == _UND
                        hp1 = int(e.bc.player.cur_hp) if inc else int(e.gc.cur_hp); eh1 = e._enemy_hp() if inc else 0
                        r = (hp1 - hp0) + 0.5 * max(0, eh0 - eh1) - (H.POTION_VALUE if pot else 0.0)
                        if not inc:
                            r += -50.0 if e.gc.outcome == _LOSS else 50.0
                        D["obs"].append(obs); D["visits"].append(vis); D["nl"].append(n); D["ep"].append(ep); rews.append(r)
                    G, rets = 0.0, []
                    for r in reversed(rews):
                        G = r + g * G; rets.append(G)
                    D["ret"].extend(reversed(rets))
            finally:
                H.HONEST_MCTS_BOSS, H.HONEST_VALUE_NET, H.HONEST_ROOT_NET = saved
            raise _Done()
        return base()

    ev._search_action = hooked
    try:
        ev.play_v2(seed)
    except _Done:
        pass
    return D


if __name__ == "__main__":
    seed0, n, outdir = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    step = int(os.environ.get("GATE_SEEDSTEP", "434")); os.makedirs(outdir, exist_ok=True)
    for i in range(n):
        s = seed0 + i * step; p = os.path.join(outdir, "seed_%d.npz" % s)
        if os.path.exists(p) or os.path.exists(p + ".none"):
            continue
        t0 = time.time(); D = run(s)
        if D["obs"]:
            np.savez_compressed(p + ".tmp.npz", obs=np.array(D["obs"]), visits=np.array(D["visits"]), n_legal=np.array(D["nl"], np.int16),
                                ret=np.array(D["ret"], np.float32), ep=np.array(D["ep"], np.int16), boss=np.array([D["boss"]]))
            os.replace(p + ".tmp.npz", p)
        else:
            open(p + ".none", "w").write("no act 2/3 boss reached\n")
        print(json.dumps({"seed": s, "states": len(D["obs"]), "boss": D["boss"], "secs": round(time.time() - t0, 1)}), flush=True)
