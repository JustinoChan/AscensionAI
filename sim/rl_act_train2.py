"""Plan item 1 (2026-12-10): paired WHOLE-RUN returns for the deck policy, from rl_act_train.py (#3). Members continue greedily
to the run end (act_worker2.py); reward = win + floor/50; credit = the sampled act's decisions only. Original doc:
Next direction #3: deck RL with act-level PAIRED returns (honest). Usage: .venv_train/bin/python rl_act_train.py ITERS
Reuses rl_macro_train.py as a library (scorer, PPO minibatches/log-prob, full-run validation); that file is not modified.
Each iteration: RLA_STARTS fresh seeds x RLA_M members. Every member replays the run greedily with the current policy up to
the target act (alternating RLA_ACTS), then SAMPLES the deck policy only during that act (own sampling salt), and stops when
the act ends (act_worker2.py). Reward per member: beat the act boss -> 1 + 0.5 x HP fraction; died -> 0.5 x fraction of the
act cleared. Advantage = reward - mean reward of the same start (paired, group-relative), / global std; PPO on that act's
decisions only. Full-run validation (100 games) every RL_EVAL_EVERY iterations -> OUT/train_history.json (rl_gate.sh format).
env: RL_OUT, RL_TMP, RL_COMBAT_K, RL_WORKERS, RL_LR, RL_EVAL_EVERY, RLA_STARTS, RLA_M, RLA_ACTS, RLA_SEED0, RLA_TIMEOUT."""
import glob, json, os, shutil, subprocess, sys, time
sys.argv = [sys.argv[0], "lib"] + sys.argv[1:]
import numpy as np
import torch, torch.nn as nn
import rl_macro_train as T
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
NS, M = int(os.environ.get("RLA_STARTS", "32")), int(os.environ.get("RLA_M", "4"))
ACTS = [int(x) for x in os.environ.get("RLA_ACTS", "2,3").split(",")]
SEED0 = int(os.environ.get("RLA_SEED0", "902000101")); TO = int(os.environ.get("RLA_TIMEOUT", "7200"))
TMP = os.environ.get("RL_TMP", "sim_logs/rla")


def play_group(pol, act, seeds, d):
    os.makedirs(d, exist_ok=True)
    env = "HONEST=1 HONEST_CPP=1 HONEST_K=%s MACRO_POLICY=%s MACRO_POLICY_SAMPLE=1 MACRO_POLICY_SAMPLE_ACT=%d" % (T.COMBAT_K, pol, act)
    script = ("s=$1; m=$2; [ -s {d}/r_${{s}}_$m.json ] && exit 0; env {env} MACRO_POLICY_SAMPLE_SALT=$m MACRO_POLICY_LOG={d}/m$m nice -n 5 timeout -s KILL {to} "
              ".venv/bin/python act_worker2.py $s {act} {d}/r_${{s}}_$m > /dev/null 2>&1; exit 0").format(d=d, env=env, to=TO, act=act)
    p = subprocess.Popen(["xargs", "-P", str(T.WORKERS), "-n", "2", "bash", "-c", script, "_"], stdin=subprocess.PIPE, text=True)
    p.communicate("\n".join("%d %d" % (s, m) for s in seeds for m in range(1, M + 1)) + "\n")
    G, R, GID = [], [], []
    for s in seeds:
        mem = []
        for m in range(1, M + 1):
            jf = "%s/r_%d_%d.json" % (d, s, m); nf = "%s/m%d/seed_%d.npz" % (d, m, s)
            if not (os.path.exists(jf) and os.path.exists(nf)):
                continue
            r = json.load(open(jf))
            if not r.get("reached"):
                continue
            g = T.load_logs([nf])
            if not g:
                continue
            f, nc, ac, lp, run, ss, acts = g[0]
            keep = np.where(acts == act)[0]
            if len(keep) == 0:
                continue
            off = np.concatenate([[0], np.cumsum(nc)])
            f2 = np.concatenate([f[off[i]:off[i + 1]] for i in keep])
            mem.append(((f2, nc[keep], ac[keep], lp[keep], run, ss[keep], acts[keep]), r["reward"]))
        if len(mem) >= 2:                                  # paired advantage needs at least two members of the start
            for gx, rx in mem:
                G.append(gx); R.append(rx); GID.append(s)
    return G, np.array(R, np.float32), np.array(GID)


def main():
    os.makedirs(T.OUT, exist_ok=True); os.makedirs(os.environ.get("RL_PROG", "sim_logs/honest/rl_macro"), exist_ok=True)
    hp = T.OUT + "/train_history.json"
    h = json.load(open(hp)) if os.path.exists(hp) else {"rl": [], "rl_val": []}
    cur = T.OUT + "/pol_latest.npz"
    if not os.path.exists(cur):
        shutil.copy(T.OUT + "/pol_bc.npz", cur)
    m = T.load_npz(T.scorer(), cur).to(T.dev)
    opt = torch.optim.Adam(m.parameters(), lr=T.LR)
    if not h["rl_val"]:
        h["rl_val"].append(T.evaluate_policy(T.OUT + "/pol_bc.npz", "bc")); json.dump(h, open(hp, "w"))
    for it in range(len(h["rl"]), ITERS):
        t0 = time.time(); act = ACTS[it % len(ACTS)]
        snap = T.OUT + "/pol_it%03d.npz" % it
        if not os.path.exists(snap):
            shutil.copy(cur, snap)
        seeds = [SEED0 + (it * NS + j) * 13 for j in range(NS)]
        G, R, GID = play_group(snap, act, seeds, "%s/it%03d" % (TMP, it))
        if len(G) < 4:
            print(json.dumps({"iter": it, "skip": "too few paired members", "n": len(G)}), flush=True); h["rl"].append({"iter": it, "skipped": True}); continue
        A = np.zeros_like(R)
        for s in set(GID.tolist()):
            k = GID == s; A[k] = R[k] - R[k].mean()
        A = A / (A.std() + 1e-6)
        getadv = lambda gi, di: (A[gi], G[gi][3][di])
        m.train()
        for _ in range(T.PPO_EPOCHS):
            for fs, nc, ac, ex, _ in T.minibatches(G, 512, extra=getadv):
                adv, LP = ex[:, 0], ex[:, 1]
                lp, ent = T.batch_logp(m, fs, nc, ac)
                ratio = torch.exp(lp - LP)
                loss = -torch.min(ratio * adv, torch.clamp(ratio, 1 - T.CLIP, 1 + T.CLIP) * adv).mean() - T.ENT * ent.mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        T.save_npz(m, cur)
        rec = {"iter": it, "act": act, "members": len(G), "starts": int(len(set(GID.tolist()))), "mean_R": float(R.mean()),
               "act_win_rate": float((R >= 1).mean()), "decisions": int(sum(len(g[2]) for g in G)), "secs": round(time.time() - t0, 1)}
        h["rl"].append(rec); print(json.dumps(rec), flush=True)
        if (it + 1) % T.EVAL_EVERY == 0:
            h["rl_val"].append(T.evaluate_policy(cur, "it%03d" % it))
        json.dump(h, open(hp + ".tmp", "w")); os.replace(hp + ".tmp", hp)


if __name__ == "__main__":
    main()
