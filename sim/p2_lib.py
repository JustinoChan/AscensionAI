"""Honest K-sample 1-ply search as a library (2026-12-13), for search-as-teacher (expert iteration) in p1_ppo.py.
Same method as p2_search.py (the confirmed mainline, left unchanged): for each searched game, the top-M moves by the net's
policy are each tried in K determinized copies (hidden info resampled; the true draw order, enemy rolls and seed are
never read), copied into a separate scratch VecEnv with VecEnv.copy_to; the net plays every copy greedily to the end of
the fight. Score = mean(final HP, or -50 if lost) - pv * potions used in the copy + c * log pi(move)."""
import numpy as np, torch
import torch.nn.functional as Fn
import p1_model as M


@torch.no_grad()
def _logp(net, B, rows, dev):
    tb = M.to_torch(B, np.asarray(rows), dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
        lg, _ = net(tb)
    return Fn.log_softmax(lg.float(), -1).cpu().numpy()


def search(net, vmain, Bmain, idxs, lps, scratch, Bs, K=8, Mx=4, pv=10.0, c=5.0, rng=None, roll_cap=300, dev="cuda"):
    """idxs: game indices in vmain (all in combat with >1 legal move); lps[r]: the net's log-probs over game idxs[r]'s
    legal moves (length n_legal). Bmain must hold vmain's current encoding. Returns the chosen move per game."""
    rng = rng or np.random.default_rng()
    jobs, nxt = [], 0
    for r, i in enumerate(idxs):
        for c_ in np.argsort(-lps[r])[:Mx]:
            for _ in range(K):
                vmain.copy_to(scratch, int(i), nxt, int(rng.integers(1, 2 ** 62)))
                jobs.append((r, int(c_), nxt)); nxt += 1
    sc = np.array([j[2] for j in jobs]); pots = np.zeros(scratch.size())
    for r, c_, e in jobs:
        pots[e] += Bmain["at"][idxs[r], c_] in (1, 2)          # AT_POTION, AT_POTION_DISCARD
        scratch.step1(e, c_)
    for _ in range(roll_cap):
        s2 = scratch.state()
        run = sc[(s2["in_combat"][sc] == 1) & (s2["done"][sc] == 0) & (s2["n_legal"][sc] > 0)]
        if len(run) == 0:
            break
        M.encode(scratch, Bs)
        lq = _logp(net, Bs, run, dev)
        for r2, e in enumerate(run):
            a2 = int(lq[r2][: s2["n_legal"][e]].argmax()); pots[e] += Bs["at"][e, a2] in (1, 2)
            scratch.step1(int(e), a2)
    s2 = scratch.state()
    val = np.where(s2["outcome"][sc] == 2, -50.0, s2["hp"][sc].astype(float)) - pv * pots[sc]
    score = {}
    for (r, c_, e), x in zip(jobs, val):
        score.setdefault((r, c_), []).append(x)
    best = np.zeros(len(idxs), np.int64)
    for r in range(len(idxs)):
        best[r] = max((np.mean(xs) + c * lps[r][c_], c_) for (rr, c_), xs in score.items() if rr == r)[1]
    return best
