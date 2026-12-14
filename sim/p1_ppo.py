"""P1b: self-play PPO at scale on sts_vecenv (2026-12-10). One entity-transformer (p1_model.Net) plays every decision of
the run (combat + out-of-combat), no search. Honest: the policy and the critic see only the token view.

Loop: NE games in lockstep; each iteration collects L decisions per game (NE*L samples), computes GAE, runs PPO epochs.
Reward (shaped, per decision, in "run units"):
  +FLOOR_R per floor gained, +ELITE_R per elite won, +BOSS_R per boss won, +WIN_R on run win, DEATH_R on loss,
  + HP_R * (gamma*Phi(s') - Phi(s)) with Phi = hp/max_hp  (potential-based, does not change the optimal policy)
Restarts (--restart_p > 0): with that probability a finished game is replaced by a saved boss/elite-entry snapshot whose
hidden information is resampled (determinized); slots are chosen by a failure-weighted score (recent losses per act-boss),
as in failure-driven restarts. Steps replayed from snapshots are real decisions (fresh randomness), and are trained on.
Training seeds: 3000000019 + k*4349 (ledger: p1-selfplay, training only).

Usage: .venv_train/bin/python p1_ppo.py OUTDIR [--ne 512] [--L 32] [--iters 100000] [--init CKPT] ..."""
import argparse, json, os, time, collections
import numpy as np, torch, torch.nn.functional as Fn
import p1_model as M

ap = argparse.ArgumentParser()
ap.add_argument("outdir"); ap.add_argument("--ne", type=int, default=512); ap.add_argument("--L", type=int, default=32)
ap.add_argument("--iters", type=int, default=1000000); ap.add_argument("--init", default="")
ap.add_argument("--kl_bc", type=float, default=0.0); ap.add_argument("--ref", default=""); ap.add_argument("--vf_warmup", type=int, default=0)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--mb", type=int, default=2048); ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--ent", type=float, default=0.01); ap.add_argument("--vf", type=float, default=0.5)
ap.add_argument("--gamma", type=float, default=0.999); ap.add_argument("--lam", type=float, default=0.95)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--max_game_steps", type=int, default=6000)
ap.add_argument("--floor_r", type=float, default=0.01); ap.add_argument("--elite_r", type=float, default=0.03)
ap.add_argument("--boss_r", type=float, default=0.15); ap.add_argument("--win_r", type=float, default=1.0)
ap.add_argument("--death_r", type=float, default=-0.1); ap.add_argument("--hp_r", type=float, default=0.1)
ap.add_argument("--restart_p", type=float, default=0.0); ap.add_argument("--snap_max", type=int, default=4000)
ap.add_argument("--save_every", type=int, default=25); ap.add_argument("--seed_base", type=int, default=3000000019)
ap.add_argument("--seed_step", type=int, default=4349); ap.add_argument("--tok_budget", type=int, default=120000); ap.add_argument("--value_from_bc", action="store_true")
# expert iteration: honest K-sample search (p2_lib) as teacher on a fraction of combat moves (default off)
ap.add_argument("--exit_p", type=float, default=0.0); ap.add_argument("--exit_max", type=int, default=64)
ap.add_argument("--exit_K", type=int, default=8); ap.add_argument("--exit_M", type=int, default=4)
ap.add_argument("--exit_pv", type=float, default=10.0); ap.add_argument("--exit_c", type=float, default=5.0)
ap.add_argument("--exit_w", type=float, default=1.0); ap.add_argument("--dev", default="cuda")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
LOG = open(os.path.join(a.outdir, "train.jsonl"), "a")
STATE_P = os.path.join(a.outdir, "state.json")
dev = a.dev
rng = np.random.default_rng(int(time.time()))

net = M.Net().to(dev)
start_it, next_seed = 0, 0
if os.path.exists(os.path.join(a.outdir, "ppo.pt")):       # resume
    ck = torch.load(os.path.join(a.outdir, "ppo.pt"), map_location=dev)
    net.load_state_dict(ck["model"]); start_it = ck.get("it", 0); next_seed = ck.get("next_seed", 0)
elif a.init:
    ck = torch.load(a.init, map_location=dev); net.load_state_dict(ck["model"] if "model" in ck else ck)
ref = None
if a.kl_bc > 0:                                   # frozen reference policy (BC) for a KL anchor
    ref = M.Net().to(dev); rk = torch.load(a.ref or a.init, map_location=dev)
    ref.load_state_dict(rk["model"] if "model" in rk else rk); ref.eval()
    for p_ in ref.parameters(): p_.requires_grad_(False)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99), eps=1e-6)
if os.path.exists(os.path.join(a.outdir, "ppo.pt")) and "opt" in ck:
    opt.load_state_dict(ck["opt"])

NE, L = a.ne, a.L
v = M.V.VecEnv(NE, 0, a.threads)
B = M.buffers(NE)
if a.exit_p > 0:
    import p2_lib
    SCR = M.V.VecEnv(a.exit_max * a.exit_K * a.exit_M, 0, a.threads); BS = M.buffers(SCR.size())
ROOM_ELITE, ROOM_BOSS = 3, 6     # sts Room enum: SHOP=0, REST, EVENT, ELITE, MONSTER, TREASURE, BOSS, ...


def new_seed():
    global next_seed
    s = a.seed_base + next_seed * a.seed_step; next_seed += 1
    return s


# ---- restarts: snapshots at boss / elite entry, failure-weighted ----
snaps = collections.deque()          # (slot_id, kind, act)
loss_w = collections.defaultdict(lambda: 1.0)   # (kind, act) -> failure score (EMA of losses)
slot_kind = [None] * NE              # what each game slot started from (None = fresh run)


def reset_slot(i):
    if a.restart_p > 0 and snaps and rng.random() < a.restart_p:
        keys = list({(k, ac) for _, k, ac in snaps})
        w = np.array([loss_w[k] for k in keys]); key = keys[rng.choice(len(keys), p=w / w.sum())]
        cand = [j for j, (_, k, ac) in enumerate(snaps) if (k, ac) == key]
        sid, kind, act = snaps[cand[rng.integers(len(cand))]]
        v.restore(i, sid, int(rng.integers(1, 2 ** 62)))
        slot_kind[i] = (kind, act)
    else:
        v.reset(i, new_seed()); slot_kind[i] = None


for i in range(NE):
    reset_slot(i)

OBS = {k: np.zeros((L,) + B[k].shape, np.float16 if k == "tf" else B[k].dtype) for k in M.TOK_KEYS + M.ACT_KEYS}
st = v.state()
prev = {k: st[k].copy() for k in ("floor", "hp", "max_hp", "in_combat", "room", "act", "outcome", "steps")}
ep_stats = collections.deque(maxlen=2000)       # (win, floor, fresh)
t_start = time.time(); dec_total = 0
for it in range(start_it, a.iters):
    t_it = time.time()
    acts = np.zeros((L, NE), np.int64); logps = np.zeros((L, NE), np.float32)
    vals = np.zeros((L + 1, NE), np.float32); rews = np.zeros((L, NE), np.float32); dones = np.zeros((L, NE), np.float32)
    valid = np.zeros((L, NE), bool); tgts = np.full((L, NE), -1, np.int64); t_exit = 0.0
    net.eval()
    for t in range(L):
        M.encode(v, B)
        has = B["am"].sum(1) > 0
        rows = np.where(has)[0]
        a_ = np.zeros(NE, np.int32); lp_ = np.zeros(NE, np.float32); vv = np.zeros(NE, np.float32)
        if len(rows):
            tb = M.to_torch(B, rows, dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                lg, val = net(tb)
            logp = Fn.log_softmax(lg, -1)
            smp = torch.distributions.Categorical(logits=logp).sample()
            a_[rows] = smp.int().cpu().numpy(); lp_[rows] = logp.gather(1, smp[:, None])[:, 0].cpu().numpy()
            vv[rows] = val.cpu().numpy()
            if a.exit_p > 0:                      # search-as-teacher labels; the game still plays the sampled move
                te = time.time(); sn = v.state()
                pick = [r for r, i in enumerate(rows) if sn["in_combat"][i] == 1 and sn["n_legal"][i] > 1 and rng.random() < a.exit_p][: a.exit_max]
                if pick:
                    lpn = logp.float().cpu().numpy()
                    idxs = [int(rows[r]) for r in pick]
                    lps = [lpn[r][: sn["n_legal"][rows[r]]] for r in pick]
                    tgts[t, idxs] = p2_lib.search(net, v, B, idxs, lps, SCR, BS, a.exit_K, a.exit_M, a.exit_pv, a.exit_c, rng, dev=dev)
                t_exit += time.time() - te
        # store trimmed token view for training (fp16 features)
        for k in M.TOK_KEYS + M.ACT_KEYS:
            OBS[k][t] = B[k]
        acts[t] = a_; logps[t] = lp_; vals[t] = vv; valid[t] = has
        nl_mult = int(has.sum()); dec_total += nl_mult
        v.step(a_)
        st = v.state()
        # rewards
        r = a.floor_r * np.maximum(0, st["floor"] - prev["floor"])
        ended_fight = (prev["in_combat"] == 1) & (st["in_combat"] == 0) & (st["outcome"] != 2)
        r += a.elite_r * (ended_fight & (prev["room"] == ROOM_ELITE)) + a.boss_r * (ended_fight & (prev["room"] == ROOM_BOSS))
        phi0 = prev["hp"] / np.maximum(1, prev["max_hp"]); phi1 = st["hp"] / np.maximum(1, st["max_hp"])
        r += a.hp_r * (a.gamma * phi1 - phi0)
        won = st["outcome"] == 1; lost = (st["outcome"] == 2) | ((st["done"] == 1) & (st["outcome"] == 0))
        over = st["steps"] >= a.max_game_steps
        r += a.win_r * won + a.death_r * lost
        term = (st["done"] == 1) | over
        rews[t] = np.where(has, r, 0.0); dones[t] = term
        # snapshots at boss / elite entry (first decision of the fight)
        if a.restart_p > 0:
            entered = (prev["in_combat"] == 0) & (st["in_combat"] == 1) & ~term
            for i in np.where(entered & ((st["room"] == ROOM_BOSS) | (st["room"] == ROOM_ELITE)))[0]:
                kind = "boss" if st["room"][i] == ROOM_BOSS else "elite"
                snaps.append((v.save(int(i)), kind, int(st["act"][i])))
            if len(snaps) > a.snap_max:          # forget the oldest (slot ids stay valid; storage grows until clear)
                for _ in range(len(snaps) - a.snap_max):
                    snaps.popleft()
            if v.n_snaps() > 5 * a.snap_max:     # bound C++ snapshot memory: start a fresh pool
                v.clear_snaps(); snaps.clear()
        for i in np.where(term)[0]:
            ep_stats.append((int(won[i]), int(st["floor"][i]), slot_kind[i] is None))
            if slot_kind[i] is not None:
                k = slot_kind[i]; loss_w[k] = 0.9 * loss_w[k] + 0.1 * (2.0 if not won[i] else 0.2)
            reset_slot(int(i))
        st = v.state()
        prev = {k: st[k].copy() for k in prev}
    t_roll = time.time() - t_it
    # bootstrap value
    M.encode(v, B); rows = np.where(B["am"].sum(1) > 0)[0]
    if len(rows):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, val = net(M.to_torch(B, rows, dev))
        vals[L, rows] = val.cpu().numpy()
    # GAE (dones cut the bootstrap; vals of a reset slot belong to the new game)
    adv = np.zeros((L, NE), np.float32); last = np.zeros(NE, np.float32)
    for t in reversed(range(L)):
        nonterm = 1.0 - dones[t]
        delta = rews[t] + a.gamma * vals[t + 1] * nonterm - vals[t]
        last = delta + a.gamma * a.lam * nonterm * last
        adv[t] = last
    ret = adv + vals[:L]
    # flatten valid samples
    idx = [(t, i) for t in range(L) for i in np.where(valid[t])[0]]
    N = len(idx)
    T_idx = np.array([x[0] for x in idx]); I_idx = np.array([x[1] for x in idx])
    advf = adv[T_idx, I_idx]; advf = (advf - advf.mean()) / (advf.std() + 1e-8)
    retf = ret[T_idx, I_idx]; lpf = logps[T_idx, I_idx]; actf = acts[T_idx, I_idx]; tgtf = tgts[T_idx, I_idx]
    # move the whole rollout to the GPU once (trimmed to this iteration's max token / action counts)
    tl = max(1, int(OBS["tm"].sum(-1).max())); al = max(1, int(OBS["am"].sum(-1).max()))
    flat = torch.from_numpy(T_idx * NE + I_idx).to(dev)
    G = {}
    for k in M.TOK_KEYS:
        x = torch.from_numpy(np.ascontiguousarray(OBS[k][:, :, :tl])).to(dev)
        G[k] = x.reshape((L * NE,) + x.shape[2:])
    for k in M.ACT_KEYS:
        x = torch.from_numpy(np.ascontiguousarray(OBS[k][:, :, :al])).to(dev)
        G[k] = x.reshape((L * NE,) + x.shape[2:])
    for k in ("tt", "tid", "tsub", "at", "asub", "ap0", "ap1"):
        G[k] = G[k].long()
    G["tm"] = G["tm"].bool(); G["am"] = G["am"].bool(); G["tf"] = G["tf"].float(); G["af"] = G["af"].float()
    net.train(); stats = collections.defaultdict(float); nmb = 0
    lens = OBS["tm"].sum(-1)[T_idx, I_idx].astype(np.int64); alens = OBS["am"].sum(-1)[T_idx, I_idx].astype(np.int64)
    for ep in range(a.epochs):
        # length-bucketed minibatches under a token budget (a few huge-deck games must not pad every batch to 200)
        order = np.argsort(lens + rng.random(N) * 4)
        mbs, cur, mx = [], [], 0
        for j in order:
            m2 = max(mx, lens[j])
            if cur and ((len(cur) + 1) * m2 > a.tok_budget or len(cur) >= a.mb):
                mbs.append(np.array(cur)); cur, m2 = [], lens[j]
            cur.append(j); mx = m2
        if cur:
            mbs.append(np.array(cur))
        rng.shuffle(mbs)
        for mb in mbs:
            fi = flat[torch.from_numpy(mb).to(dev)]
            tl_ = max(1, int(lens[mb].max())); al_ = max(1, int(alens[mb].max()))
            tb = {k: (G[k][fi][:, :tl_] if k in M.TOK_KEYS else G[k][fi][:, :al_]) for k in G}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, val = net(tb)
            logp_all = Fn.log_softmax(lg, -1)
            at_ = torch.from_numpy(actf[mb]).to(dev)
            lp = logp_all.gather(1, at_[:, None])[:, 0]
            ratio = torch.exp(lp - torch.from_numpy(lpf[mb]).to(dev))
            ad = torch.from_numpy(advf[mb]).to(dev)
            pl = -torch.min(ratio * ad, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * ad).mean()
            p = logp_all.exp(); ent = -(p * logp_all.masked_fill(~tb["am"], 0)).sum(-1).mean()
            vl = Fn.mse_loss(val, torch.from_numpy(retf[mb]).to(dev))
            pmul = 0.0 if it < a.vf_warmup else 1.0          # critic-only warm-up
            loss = pmul * (pl - a.ent * ent) + a.vf * vl
            if ref is not None:
                with torch.no_grad():
                    rlp = Fn.log_softmax(ref(tb)[0], -1)
                klb = (rlp.exp() * (rlp - logp_all)).masked_fill(~tb["am"], 0).sum(-1).mean()
                loss = loss + a.kl_bc * klb             # anchor also during warm-up (value grads move the shared trunk)
                stats["kl_bc"] += float(klb)
            if a.exit_p > 0:                          # cross-entropy toward the search's move on labelled states
                tg = torch.from_numpy(tgtf[mb]).to(dev); m_ = tg >= 0
                if bool(m_.any()):
                    lpt = logp_all[m_].gather(1, tg[m_][:, None])[:, 0]
                    loss = loss + pmul * a.exit_w * (-lpt.mean())
                    stats["exit_ce"] += float(-lpt.mean()); stats["exit_agree"] += float((logp_all[m_].argmax(-1) == tg[m_]).float().mean())
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            with torch.no_grad():
                kl = (torch.from_numpy(lpf[mb]).to(dev) - lp).mean()
                cf = ((ratio - 1).abs() > a.clip).float().mean()
            for k_, x in (("pl", pl), ("vl", vl), ("ent", ent), ("kl", kl), ("clipfrac", cf), ("gnorm", gn)):
                stats[k_] += float(x)
            nmb += 1
    del G; torch.cuda.empty_cache()
    fresh = [e for e in ep_stats if e[2]]
    rec = {"it": it + 1, "samples": N, "decisions_total": dec_total, "dps": round(N / (time.time() - t_it)),
           "hours": round((time.time() - t_start) / 3600, 3), "episodes_fresh": len(fresh),
           "win_fresh": float(np.mean([e[0] for e in fresh])) if fresh else None,
           "floor_fresh": float(np.mean([e[1] for e in fresh])) if fresh else None,
           "win_restart": float(np.mean([e[0] for e in ep_stats if not e[2]])) if any(not e[2] for e in ep_stats) else None,
           "snaps": len(snaps), "exit_labels": int((tgts >= 0).sum()), "t_exit": round(t_exit, 2), "t_roll": round(t_roll, 2), "t_total": round(time.time() - t_it, 2), "tok_len": int(OBS["tm"].sum(-1).max()), "ret_mean": float(retf.mean()), **{k: v_ / max(1, nmb) for k, v_ in stats.items()}}
    print(json.dumps(rec), flush=True); LOG.write(json.dumps(rec) + "\n"); LOG.flush()
    if (it + 1) % a.save_every == 0:
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "it": it + 1, "next_seed": next_seed, "args": vars(a)},
                   os.path.join(a.outdir, "ppo.pt.tmp"))
        os.replace(os.path.join(a.outdir, "ppo.pt.tmp"), os.path.join(a.outdir, "ppo.pt"))
        if (it + 1) % (a.save_every * 20) == 0:
            torch.save({"model": net.state_dict(), "it": it + 1}, os.path.join(a.outdir, "ppo_it%06d.pt" % (it + 1)))
