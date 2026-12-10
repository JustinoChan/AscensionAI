"""P1a warm start (2026-12-10): behaviour cloning of the stacked mainline (K=8 teacher logs, p1_teacher.py) into the
entity-transformer (p1_model.Net), plus a value head trained on the run outcome (honest: same inputs as the policy).

Data never stores states: sts_vecenv replays each logged game from its seed with the logged action indices (bit-exact,
see vec_test_replay.py) and encodes tokens on the fly. NS replay slots run in lockstep; each iteration trains on every
slot whose current decision has >1 legal action, then advances all slots one step; finished slots load a random new game.
The game list is re-scanned every RESCAN iterations so training can start while the teacher is still generating.
Held out: games whose seed hash % 20 == 0 (policy accuracy / value log-loss reported every EVAL iterations).

Usage: .venv_train/bin/python p1_bc.py OUTDIR [--iters N] [--ns 512] [--lr 3e-4] [--init CKPT]"""
import argparse, glob, json, os, random, time
import numpy as np, torch, torch.nn.functional as Fn
import p1_model as M

ap = argparse.ArgumentParser()
ap.add_argument("outdir"); ap.add_argument("--data", default="sim_logs/p1_teacher/data")
ap.add_argument("--iters", type=int, default=200000); ap.add_argument("--ns", type=int, default=512)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--vw", type=float, default=0.5); ap.add_argument("--init", default="")
ap.add_argument("--rescan", type=int, default=2000); ap.add_argument("--eval", type=int, default=2000)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--min_games", type=int, default=200)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
LOG = open(os.path.join(a.outdir, "train.jsonl"), "a")
rng = random.Random(0)


def is_val(seed):
    return (seed * 2654435761 % 1000003) % 20 == 0


def scan():
    tr, va = [], []
    for p in glob.glob(os.path.join(a.data, "seed_*.json")):
        s = int(os.path.basename(p)[5:-5])
        (va if is_val(s) else tr).append(p)
    return sorted(tr), sorted(va)


cache = {}


def load(p):
    if p not in cache:
        r = json.load(open(p))
        cache[p] = (int(r["seed"]), np.asarray(r["actions"], np.int32), float(r["win"]))
    return cache[p]


class Replayer:
    def __init__(self, paths, ns):
        self.paths, self.ns = paths, ns
        self.v = M.V.VecEnv(ns, 0, a.threads)
        self.g = [None] * ns; self.t = np.zeros(ns, np.int64)
        self.B = M.buffers(ns)
        for i in range(ns):
            self._new(i)

    def _new(self, i):
        self.g[i] = load(rng.choice(self.paths)); self.t[i] = 0
        self.v.reset(i, self.g[i][0])

    def batch(self):
        """Encode all slots; return (rows, target actions, win targets) for decisions with >1 legal option."""
        M.encode(self.v, self.B)
        nl = self.B["am"].sum(1)
        rows, tgt, win = [], [], []
        for i in range(self.ns):
            seed, acts, w = self.g[i]
            t = self.t[i]
            if t < len(acts) and nl[i] > 1 and acts[t] < nl[i]:
                rows.append(i); tgt.append(acts[t]); win.append(w)
        return np.asarray(rows, np.int64), np.asarray(tgt, np.int64), np.asarray(win, np.float32)

    def advance(self):
        act = np.zeros(self.ns, np.int32)
        for i in range(self.ns):
            acts = self.g[i][1]
            act[i] = acts[self.t[i]] if self.t[i] < len(acts) else 0
        self.v.step(act)
        self.t += 1
        st = self.v.state()
        for i in range(self.ns):
            if self.t[i] >= len(self.g[i][1]) or st["done"][i]:
                self._new(i)


while True:
    tr, va = scan()
    if len(tr) >= a.min_games:
        break
    print(json.dumps({"waiting_for_games": len(tr)}), flush=True); time.sleep(600)

net = M.Net().cuda()
if a.init:
    ck = torch.load(a.init, map_location="cuda"); net.load_state_dict(ck["model"] if "model" in ck else ck)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
sched = lambda it: min(1.0, (it + 1) / 1000)
R = Replayer(tr, a.ns); RV = Replayer(va, 256) if va else None
t0 = time.time(); seen = 0; agg = {"loss": 0.0, "acc": 0.0, "vl": 0.0, "n": 0}
for it in range(a.iters):
    if it and it % a.rescan == 0:
        tr, va = scan(); R.paths = tr
        if va:
            if RV is None:
                RV = Replayer(va, 256)
            RV.paths = va
    rows, tgt, win = R.batch()
    if len(rows):
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(it)
        tb = M.to_torch(R.B, rows)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, v = net(tb)
        y = torch.from_numpy(tgt).cuda(); wt = torch.from_numpy(win).cuda()
        lp = Fn.cross_entropy(lg, y)
        lv = Fn.binary_cross_entropy_with_logits(v, wt)
        loss = lp + a.vw * lv
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        agg["loss"] += float(lp) * len(rows); agg["vl"] += float(lv) * len(rows)
        agg["acc"] += float((lg.argmax(-1) == y).float().sum()); agg["n"] += len(rows); seen += len(rows)
    R.advance()
    if (it + 1) % a.eval == 0:
        rec = {"it": it + 1, "games_train": len(tr), "games_val": len(va), "states_seen": seen,
               "states_per_s": round(seen / (time.time() - t0)),
               "train_ce": agg["loss"] / max(1, agg["n"]), "train_acc": agg["acc"] / max(1, agg["n"]),
               "train_vloss": agg["vl"] / max(1, agg["n"])}
        agg = {"loss": 0.0, "acc": 0.0, "vl": 0.0, "n": 0}
        if RV is not None:
            net.eval(); c = vl = n = 0
            with torch.no_grad():
                for _ in range(100):
                    rows, tgt, win = RV.batch()
                    if len(rows):
                        tb = M.to_torch(RV.B, rows)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lg, v = net(tb)
                        c += int((lg.argmax(-1).cpu().numpy() == tgt).sum()); n += len(rows)
                        vl += float(Fn.binary_cross_entropy_with_logits(v, torch.from_numpy(win).cuda())) * len(rows)
                    RV.advance()
            net.train()
            rec.update({"val_acc": c / max(1, n), "val_vloss": vl / max(1, n), "val_states": n})
        print(json.dumps(rec), flush=True); LOG.write(json.dumps(rec) + "\n"); LOG.flush()
        torch.save({"model": net.state_dict(), "it": it + 1, "args": vars(a)}, os.path.join(a.outdir, "bc.pt.tmp"))
        os.replace(os.path.join(a.outdir, "bc.pt.tmp"), os.path.join(a.outdir, "bc.pt"))
