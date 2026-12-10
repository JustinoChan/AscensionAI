"""Run-win value W for the combat search (HONEST_W_NET, 2026-12-10; Apotheosis-style resource pricing).
W(run state) = P(win run) from obs1200 (bc=None view) + act one-hot + floor/50 (w_train.py / w_train2.py).
price_potion(ev): HP-equivalent cost of drinking one potion now =
    [W(state) - W(state with one held potion slot emptied)] / [dW/dHP], dW/dHP from W(hp+H) - W(hp-H).
Honest: reads only observable state (HP, potions, deck, relics, floor, act)."""
import os
import numpy as np

H = float(os.environ.get("HONEST_W_DH", "5"))
PMAX = float(os.environ.get("HONEST_W_PMAX", "40"))


def _gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


class WNet:
    def __init__(self, path):
        z = np.load(path)
        self.W = [(z["l%d.weight" % i].astype(np.float64), z["l%d.bias" % i].astype(np.float64)) for i in range(3)]
        self.mu, self.sd = z["mu"].astype(np.float64), z["sd"].astype(np.float64)

    def __call__(self, X):
        h = (np.atleast_2d(X) - self.mu) / self.sd
        for i, (w, b) in enumerate(self.W):
            h = h @ w.T + b
            if i < 2:
                h = _gelu(h)
        return 1.0 / (1.0 + np.exp(-h[:, 0]))


def state_rows(ev):
    """Base raw obs (bc=None view, as in training) with live combat HP and live potion slots; returns (raw, extra)."""
    e = ev.env
    raw = np.asarray(e.nn.getObservation(e.gc, None), np.float64)
    if e.in_combat and e.bc is not None:
        raw[0] = e.bc.player.cur_hp
        try:
            raw[417:422] = np.asarray(e.nn.getObservation(e.gc, e.bc), np.float64)[417:422]
        except Exception:
            pass
    act = int(e.gc.act)
    extra = np.zeros(5)
    extra[min(max(act, 1), 4) - 1] = 1.0
    extra[4] = int(e.gc.floor_num) / 50.0
    return raw, extra


def price_potion(ev, net):
    raw, extra = state_rows(ev)
    mx = ev.maxima.astype(np.float64)
    rows = [raw.copy()]
    held = [i for i in range(417, 422) if raw[i] >= 2]
    for i in held:
        r = raw.copy(); r[i] = 1; rows.append(r)
    for d in (H, -H):
        r = raw.copy(); r[0] = min(max(1, raw[0] + d), raw[1]); rows.append(r)
    X = np.concatenate([np.stack(rows) / mx, np.repeat(extra[None], len(rows), 0)], 1)
    w = net(X)
    w0, wp, wh = w[0], w[1:1 + len(held)], w[1 + len(held):]
    dhp = rows[-2][0] - rows[-1][0]
    rate = max(1e-4, (wh[0] - wh[1]) / max(1.0, dhp))
    dw = float(np.mean(w0 - wp)) if len(held) else 0.0
    ev.__dict__.setdefault("_w_log", []).append((int(ev.env.gc.floor_num), float(w0), dw, rate))
    return float(min(PMAX, max(0.0, dw / rate)))
