"""P1 policy/value network over sts_vecenv entity tokens (2026-12-10).

One network for the whole game (combat + out-of-combat):
  token embedding = E[id] + E[sub] + Etype[type] + Linear(features)       (shared id vocabulary from sts_vecenv)
  6-layer pre-norm transformer encoder, width 256, 8 heads (padding-masked, no positional embedding: sets, not sequences)
  action logits   = MLP([Eact[type] + E[sub] + Linear(action feats) + h[ptr1],  h[ptr0],  h[global]])  over legal actions
  value           = MLP(h[global] ++ mean-pool(h))  -> logit of P(win run)  (honest critic: same inputs as the policy)
Helpers: Buffers (numpy encode buffers), to_torch (trims padding), act() for batched greedy / sampled actions."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import os, sys
sys.path.insert(0, os.path.expanduser("~/sts_vec"))
import sts_vecenv as V

C = V.consts()
T, F, A, AF, VOCAB = C["T"], C["F"], C["A"], C["AF"], C["VOCAB"]
TOK_KEYS = ("tt", "tid", "tsub", "tf", "tm")
ACT_KEYS = ("at", "asub", "ap0", "ap1", "af", "am")


def buffers(n):
    return dict(tt=np.zeros((n, T), np.int8), tid=np.zeros((n, T), np.int16), tsub=np.zeros((n, T), np.int16),
                tf=np.zeros((n, T, F), np.float32), tm=np.zeros((n, T), np.uint8), at=np.zeros((n, A), np.int16),
                asub=np.zeros((n, A), np.int16), ap0=np.zeros((n, A), np.int16), ap1=np.zeros((n, A), np.int16),
                af=np.zeros((n, A, AF), np.float32), am=np.zeros((n, A), np.uint8))


def encode(v, B):
    return v.encode(*(B[k] for k in ("tt", "tid", "tsub", "tf", "tm", "at", "asub", "ap0", "ap1", "af", "am")))


def to_torch(B, rows=None, dev="cuda"):
    """Slice rows (index array or None), trim token/action padding to the batch max, move to device."""
    S = {k: (B[k] if rows is None else B[k][rows]) for k in TOK_KEYS + ACT_KEYS}
    tl = max(1, int(S["tm"].sum(1).max())) if len(S["tm"]) else 1
    al = max(1, int(S["am"].sum(1).max())) if len(S["am"]) else 1
    out = {}
    for k in TOK_KEYS:
        out[k] = torch.from_numpy(np.ascontiguousarray(S[k][:, :tl])).to(dev, non_blocking=True)
    for k in ACT_KEYS:
        out[k] = torch.from_numpy(np.ascontiguousarray(S[k][:, :al])).to(dev, non_blocking=True)
    for k in ("tt", "tid", "tsub", "at", "asub", "ap0", "ap1"):
        out[k] = out[k].long()
    out["tm"] = out["tm"].bool(); out["am"] = out["am"].bool()
    return out


class Block(nn.Module):
    """Pre-norm transformer block using fused scaled-dot-product attention (flash / mem-efficient kernels)."""
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d); self.f1 = nn.Linear(d, 4 * d); self.f2 = nn.Linear(4 * d, d)

    def forward(self, x, keep):
        B, T_, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T_, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = Fn.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
        x = x + self.o(y.transpose(1, 2).reshape(B, T_, D))
        return x + self.f2(Fn.gelu(self.f1(self.n2(x)), approximate="tanh"))


class Net(nn.Module):
    def __init__(self, d=256, layers=6, heads=8):
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(VOCAB, d)
        self.temb = nn.Embedding(32, d)
        self.fproj = nn.Linear(F, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.aemb = nn.Embedding(64, d)
        self.aproj = nn.Linear(AF, d)
        self.head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.vhead = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, b):
        x = self.emb(b["tid"]) + self.emb(b["tsub"]) + self.temb(b["tt"]) + self.fproj(b["tf"])
        for blk in self.blocks:
            x = blk(x, b["tm"])
        h = self.norm(x)
        g = h[:, 0]
        m = b["tm"].unsqueeze(-1).float()
        pool = (h * m).sum(1) / m.sum(1).clamp(min=1)
        D = h.shape[-1]
        p0 = torch.gather(h, 1, b["ap0"].clamp(min=0)[..., None].expand(-1, -1, D)) * (b["ap0"] >= 0)[..., None]
        p1 = torch.gather(h, 1, b["ap1"].clamp(min=0)[..., None].expand(-1, -1, D)) * (b["ap1"] >= 0)[..., None]
        a = self.aemb(b["at"]) + self.emb(b["asub"]) + self.aproj(b["af"]) + p1
        lg = self.head(torch.cat([a, p0, g[:, None].expand_as(a)], -1))[..., 0]
        lg = lg.float().masked_fill(~b["am"], -1e9)
        v = self.vhead(torch.cat([g, pool], -1))[:, 0].float()
        return lg, v


@torch.no_grad()
def act(net, B, n, greedy=True, dev="cuda", temp=1.0):
    """Actions for all n rows (rows without legal actions get 0). Returns (actions int32[n], logp float[n], value[n])."""
    out = np.zeros(n, np.int32); lp = np.zeros(n, np.float32); val = np.zeros(n, np.float32)
    rows = np.where(B["am"].any(1))[0]
    if len(rows) == 0:
        return out, lp, val
    tb = to_torch(B, rows, dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg, v = net(tb)
    logp = Fn.log_softmax(lg / temp, -1)
    a = logp.argmax(-1) if greedy else torch.distributions.Categorical(logits=logp).sample()
    out[rows] = a.int().cpu().numpy()
    lp[rows] = logp.gather(1, a[:, None])[:, 0].cpu().numpy()
    val[rows] = torch.sigmoid(v).cpu().numpy()
    return out, lp, val
