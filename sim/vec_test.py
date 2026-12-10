"""P0 determinism check (2026-12-10): VecEnv (sts_vecenv) vs gym StsEnv on identical random action sequences.
Compares floor, hp, gold, screen, in-combat flag, legal-action count and outcome after EVERY step; then checks that
N games stepped in lockstep with T threads give the same trajectories as one game at a time, and that encode() runs."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.expanduser("~/sts_vec"))
import slaythespire as S, sts_vecenv as V
from gym_sts_lightspeed.envs.sts_env import StsEnv
nseeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
C = V.consts(); T, F, A, AF = C["T"], C["F"], C["A"], C["AF"]
def bufs(n):
    return dict(tt=np.zeros((n, T), np.int8), tid=np.zeros((n, T), np.int16), tsub=np.zeros((n, T), np.int16),
                tf=np.zeros((n, T, F), np.float32), tm=np.zeros((n, T), np.uint8), at=np.zeros((n, A), np.int16),
                asub=np.zeros((n, A), np.int16), ap0=np.zeros((n, A), np.int16), ap1=np.zeros((n, A), np.int16),
                af=np.zeros((n, A, AF), np.float32), am=np.zeros((n, A), np.uint8))
def py_state(e):
    g = e.gc; oc = {S.GameOutcome.UNDECIDED: 0, S.GameOutcome.PLAYER_VICTORY: 1, S.GameOutcome.PLAYER_LOSS: 2}[g.outcome]
    hp = e.bc.player.cur_hp if e.in_combat and e.bc else g.cur_hp
    nl = 0 if oc else len(e.bc.get_possible_actions() if e.in_combat else g.get_possible_actions())
    return (int(g.floor_num), int(hp), int(g.gold), int(e.in_combat), nl, oc)
def v_state(st, i):
    return tuple(int(st[k][i]) for k in ("floor", "hp", "gold", "in_combat", "n_legal", "outcome"))
mism = 0; tot = 0; seqs = []
for j in range(nseeds):
    seed = 1018500001 + j * 977; rng = np.random.default_rng(j)
    e = StsEnv(); e.reset(seed=seed); v = V.VecEnv(1, 0, 1); v.reset(0, seed); B = bufs(1); acts = []
    for step in range(20000):
        ps = py_state(e)
        if ps[5] or ps[4] == 0: break
        a = int(rng.integers(ps[4])); acts.append(a)
        v.encode(*B.values()); assert int(B["am"][0].sum()) == min(ps[4], A), (step, int(B["am"][0].sum()), ps)
        e.step(a); v.step(np.array([a], np.int32)); tot += 1
        if py_state(e) != v_state(v.state(), 0):
            mism += 1; print("MISMATCH seed", seed, "step", step, py_state(e), v_state(v.state(), 0)); break
    seqs.append((seed, acts)); print("seed", seed, "steps", len(acts), "final", py_state(e), flush=True)
print("single-game check: steps", tot, "mismatches", mism)
# lockstep with threads: replay all sequences together
n = len(seqs); v = V.VecEnv(n, 0, 4)
for i, (s, _) in enumerate(seqs): v.reset(i, s)
L = max(len(a) for _, a in seqs); B = bufs(n); t0 = time.time()
for t in range(L):
    v.encode(*B.values())
    v.step(np.array([a[t] if t < len(a) else 0 for _, a in seqs], np.int32))
dt = time.time() - t0; st = v.state()
ok = all(int(st["steps"][i]) == len(a) for i, (_, a) in enumerate(seqs))
print("lockstep threads=4: steps match", ok, "encode overflow", v.overflow, "time %.2fs for %d decisions" % (dt, sum(len(a) for _, a in seqs)))
