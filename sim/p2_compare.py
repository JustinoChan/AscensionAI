"""Paired comparison of two full-run result sets (2026-12-13). Each source is either a run_honest dir (seed_*.json with
"win"/"floor") or a p2_search jsonl. Usage: python3 p2_compare.py A_SRC B_SRC [N_EXPECTED]
Prints wins, floors, flips and the exact two-sided McNemar p on the seeds both have; exit 2 if fewer than N_EXPECTED."""
import glob, json, math, os, sys


def load(src):
    R = {}
    if os.path.isdir(src):
        for f in glob.glob(os.path.join(src, "seed_*.json")):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            R[int(d["seed"])] = (int(bool(d["win"])), d.get("floor", 0))
    else:
        for l in open(src):
            d = json.loads(l); R[int(d["seed"])] = (int(d["win"]), d["floor"])
    return R


A, B = load(sys.argv[1]), load(sys.argv[2]); need = int(sys.argv[3]) if len(sys.argv) > 3 else 0
S = sorted(set(A) & set(B))
b = sum(1 for s in S if B[s][0] and not A[s][0]); c = sum(1 for s in S if A[s][0] and not B[s][0])
n = b + c; p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0
wa, wb = sum(A[s][0] for s in S), sum(B[s][0] for s in S)
print("A = %s\nB = %s\npaired seeds: %d (A has %d, B has %d)" % (sys.argv[1], sys.argv[2], len(S), len(A), len(B)))
print("wins   A %d (%.1f%%)   B %d (%.1f%%)" % (wa, 100 * wa / max(1, len(S)), wb, 100 * wb / max(1, len(S))))
print("win flips: A-only %d, B-only %d -> exact McNemar p = %.3g" % (c, b, p))
print("avg floor A %.2f  B %.2f" % (sum(A[s][1] for s in S) / max(1, len(S)), sum(B[s][1] for s in S) / max(1, len(S))))
print("VERDICT_STATS wa=%d wb=%d p=%.6g n=%d" % (wa, wb, p, len(S)))
sys.exit(2 if len(S) < need else 0)
