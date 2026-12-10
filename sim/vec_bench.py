"""P0 throughput benchmark (2026-12-10): sts_vecenv with N games in lockstep.
(a) env step + honest token encoding, uniform-random legal actions (CPU only)
(b) same + a batched entity-transformer policy on the GPU choosing the actions (sampled from its masked softmax)."""
import os, sys, time, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.expanduser("~/sts_vec"))
import sts_vecenv as V
C = V.consts(); T, F, A, AF, VOC = C["T"], C["F"], C["A"], C["AF"], C["VOCAB"]
def bufs(n):
    return dict(tt=np.zeros((n, T), np.int8), tid=np.zeros((n, T), np.int16), tsub=np.zeros((n, T), np.int16),
                tf=np.zeros((n, T, F), np.float32), tm=np.zeros((n, T), np.uint8), at=np.zeros((n, A), np.int16),
                asub=np.zeros((n, A), np.int16), ap0=np.zeros((n, A), np.int16), ap1=np.zeros((n, A), np.int16),
                af=np.zeros((n, A, AF), np.float32), am=np.zeros((n, A), np.uint8))
class Net(nn.Module):
    def __init__(s, d=256, L=6, h=8):
        super().__init__(); s.emb = nn.Embedding(VOC, d); s.temb = nn.Embedding(32, d); s.f = nn.Linear(F, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, h, 4 * d, 0.0, batch_first=True, norm_first=True), L)
        s.aemb = nn.Embedding(64, d); s.asub = nn.Embedding(VOC, d); s.af = nn.Linear(AF, d)
        s.head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1)); s.v = nn.Linear(d, 1)
    def forward(s, b):
        x = s.emb(b["tid"]) + s.emb(b["tsub"]) + s.temb(b["tt"]) + s.f(b["tf"])
        h = s.enc(x, src_key_padding_mask=~b["tm"])
        g = h[:, 0]
        idx0 = b["ap0"].clamp(min=0); idx1 = b["ap1"].clamp(min=0)
        p0 = torch.gather(h, 1, idx0[..., None].expand(-1, -1, h.shape[-1])) * (b["ap0"] >= 0)[..., None]
        p1 = torch.gather(h, 1, idx1[..., None].expand(-1, -1, h.shape[-1])) * (b["ap1"] >= 0)[..., None]
        a = s.aemb(b["at"]) + s.asub(b["asub"]) + s.af(b["af"]) + p1
        lg = s.head(torch.cat([a, p0, g[:, None].expand_as(a)], -1))[..., 0].masked_fill(~b["am"], -1e9)
        return lg, s.v(g)[:, 0]
def run(n, th, steps, net=None, dev="cuda"):
    v = V.VecEnv(n, 0, th); rng = np.random.default_rng(0); seed = [1018700001]
    for i in range(n): v.reset(i, seed[0] + i)
    B = bufs(n); dec = 0; t_enc = t_net = t_step = 0.0; nxt = n
    t0 = time.time()
    for _ in range(steps):
        a = time.time(); v.encode(*B.values()); t_enc += time.time() - a
        st = v.state(); nl = st["n_legal"]
        a = time.time()
        if net is None:
            act = (rng.random(n) * np.maximum(nl, 1)).astype(np.int32)
        else:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tl = max(1, int(B["tm"].sum(1).max())); al = max(1, int(B["am"].sum(1).max()))
                tk = ("tid", "tsub", "tf", "tt", "tm"); ak = ("ap0", "ap1", "af", "asub", "at", "am")
                tb = {k: torch.from_numpy(np.ascontiguousarray(B[k][:, :tl])).to(dev, non_blocking=True) for k in tk}
                tb.update({k: torch.from_numpy(np.ascontiguousarray(B[k][:, :al])).to(dev, non_blocking=True) for k in ak})
                tb["tt"] = tb["tt"].long(); tb["tm"] = tb["tm"].bool(); tb["am"] = tb["am"].bool()
                for k in ("tid", "tsub", "ap0", "ap1", "asub", "at"): tb[k] = tb[k].long()
                lg, _ = net(tb)
                act = np.zeros(n, np.int32); act[:] = torch.distributions.Categorical(logits=lg.float()).sample().int().cpu().numpy()
        t_net += time.time() - a
        a = time.time(); live = (st["done"] == 0) & (nl > 0); dec += int(live.sum()); v.step(act); t_step += time.time() - a
        st = v.state()
        for i in np.where(st["done"] == 1)[0]:
            v.reset(int(i), seed[0] + nxt); nxt += 1
    dt = time.time() - t0
    return {"n": n, "threads": th, "net": net is not None, "decisions_per_s": round(dec / dt), "games_started": nxt,
            "share_encode": round(t_enc / dt, 2), "share_net": round(t_net / dt, 2), "share_step": round(t_step / dt, 2), "overflow": v.overflow}
if __name__ == "__main__":
    import json
    net = Net().cuda().eval(); print("params", sum(p.numel() for p in net.parameters()))
    for n, th in ((256, 4), (512, 8), (1024, 8)):
        print(json.dumps(run(n, th, 100, net)), flush=True)
