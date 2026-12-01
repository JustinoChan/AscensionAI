"""Strong-player collection for the value / policy nets (honest). Usage: az_collect1p.py SEED0 N OUTDIR
(env: the stacked mainline flags incl. HONEST_GAMMA_BOSS=0.99 and HONEST_K=64; AZ_EPS episodes; AZ_ROOMS=BOSS[,ELITE];
GATE_SEEDSTEP). For each seed: play the run with the mainline until the first decision of each Act 2/3 fight of the given
room types; play AZ_EPS episodes of that fight in freshly determinized worlds with the mainline 1-ply search itself
(1-ply + gamma 0.99 + exi1 prior/play-outs), recording per decision: obs1235, the 1-ply mean Q of every searched
candidate (soft policy target), potions held, step reward (HP delta + 0.5 x enemy damage - potion cost, +-50 terminal),
and the REALIZED discounted return (fight gamma) from that state to the end of the fight. Then restore and continue."""
import json, os, sys, time
import numpy as np
os.environ.setdefault("HONEST", "1"); os.environ.setdefault("HONEST_CPP", "1"); os.environ.setdefault("HONEST_K", "64")
import eval_fullrun_analytics_v2 as E
import honest as H
from eval_fullrun_search import GAMMA, TOPK, ROLL_CAP
import slaythespire as S
EPS = int(os.environ.get("AZ_EPS", "2")); ROOMS = os.environ.get("AZ_ROOMS", "BOSS").split(",")
_UND, _LOSS = S.GameOutcome.UNDECIDED, S.GameOutcome.PLAYER_LOSS


def run(seed):
    ev = H.make_honest(E.V2, GAMMA, TOPK, ROLL_CAP)("policy_varN.npz", "policy_varE.npz", "macro")
    base = ev._search_action
    rng = np.random.default_rng(seed * 7907 + 3)
    D = {"obs": [], "q": [], "nl": [], "ret": [], "pots": [], "room": [], "enc": []}
    seen = set()

    def hooked():
        gc = ev.env.gc; room = str(gc.cur_room).split(".")[-1]; key = (int(gc.act), int(gc.floor_num))
        if (not getattr(ev, "_in_rollout", False) and ev.env.in_combat and room in ROOMS and int(gc.act) >= 2 and key not in seen):
            seen.add(key)
            snap = ev._hsnap(); ctr = ev.__dict__.get("_hctr", 0)
            g = (H.HONEST_GAMMA_BOSS if room == "BOSS" else H.HONEST_GAMMA_ELITE) or GAMMA
            enc = str(gc.encounter).split(".")[-1]
            for ep in range(EPS):
                ev._hload(snap, int(rng.integers(1, 2 ** 62)))
                e = ev.env; rews, steps = [], 0
                while e.in_combat and e.gc.outcome == _UND and steps < 300:
                    n = min(len(e.bc.get_possible_actions()), 128)
                    if n <= 0:
                        break
                    obs = ev._obs1235().astype(np.float16); pots = ev._potion_slots()[0]
                    ev.__dict__.pop("_last_root", None)
                    a = base()
                    if a is None:
                        break
                    q = np.full(128, np.nan, np.float32)
                    lr = ev.__dict__.get("_last_root")
                    if lr:
                        for i, v in zip(*lr):
                            if i < 128:
                                q[i] = v
                    hp0 = int(e.bc.player.cur_hp); eh0 = e._enemy_hp(); pot = H.POTION_VALUE > 0 and ev._is_potion(a)
                    e.step(int(a)); steps += 1
                    inc = e.in_combat and e.bc is not None and e.gc.outcome == _UND
                    hp1 = int(e.bc.player.cur_hp) if inc else int(e.gc.cur_hp); eh1 = e._enemy_hp() if inc else 0
                    r = (hp1 - hp0) + 0.5 * max(0, eh0 - eh1) - (H.POTION_VALUE if pot else 0.0)
                    if not inc:
                        r += -50.0 if e.gc.outcome == _LOSS else 50.0
                    D["obs"].append(obs); D["q"].append(q); D["nl"].append(n); D["pots"].append(pots); D["room"].append(room); D["enc"].append(enc); rews.append(r)
                G, rets = 0.0, []
                for r in reversed(rews):
                    G = r + g * G; rets.append(G)
                D["ret"].extend(reversed(rets))
            ev._hload(snap); ev._hctr = ctr
        return base()

    ev._search_action = hooked
    try:
        ev.play_v2(seed)
    except Exception as ex:
        print(json.dumps({"seed": seed, "error": str(ex)[:120]}), flush=True)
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
            np.savez_compressed(p + ".tmp.npz", obs=np.array(D["obs"]), q=np.array(D["q"]), n_legal=np.array(D["nl"], np.int16),
                                ret=np.array(D["ret"], np.float32), pots=np.array(D["pots"], np.int8), room=np.array(D["room"], "U5"),
                                enc=np.array(D["enc"], "U24"))
            os.replace(p + ".tmp.npz", p)
        else:
            open(p + ".none", "w").write("no act 2/3 fight of the requested rooms\n")
        print(json.dumps({"seed": s, "states": len(D["obs"]), "secs": round(time.time() - t0, 1)}), flush=True)
