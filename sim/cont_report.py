import json, glob, math, sys
R = [json.load(open(f)) for d in sys.argv[1:] for f in glob.glob(d + "/seed_*.json")]
R = [r for r in R if r.get("reached")]
names = [k for k in R[0] if isinstance(R[0][k], dict)] if R else []
n = len(R); print("continuation gate (%s): %d runs reached the Act 2 boss; arms switch on there for the rest of the run" % (" + ".join(sys.argv[1:]), n))
bw = sum(r["base"]["won"] for r in R)
best, bb = "base", bw
for m in names:
    w = sum(r[m]["won"] for r in R); fl = sum(r[m]["floor"] for r in R) / max(1, n)
    line = "  %-7s run wins %3d (%.1f%%)  mean floor %.1f" % (m, w, 100.0 * w / max(1, n), fl)
    if m != "base":
        x = sum(1 for r in R if r["base"]["won"] and not r[m]["won"]); y = sum(1 for r in R if r[m]["won"] and not r["base"]["won"]); k = x + y
        p = min(1.0, 2 * sum(math.comb(k, i) for i in range(min(x, y) + 1)) / 2 ** k) if k else 1.0
        line += "   vs base: flips %d/%d p=%.3f" % (x, y, p)
        if w > bb and p < 0.25:
            best, bb = m, w
    print(line)
print("BEST %s" % best)
