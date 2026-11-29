import re, statistics, sys

S = "/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad"
pre, n = sys.argv[1], int(sys.argv[2])
d = {}
arms = []
for r in range(1, n + 1):
    for l in open(f"{S}/{pre}_{r}.txt"):
        m = re.match(r"(\S+) (\S+): untraced min ([\d.]+) med [\d.]+ \| traced min ([\d.]+)", l)
        if m:
            d.setdefault((m[1], m[2]), []).append((float(m[3]), float(m[4])))
            if m[2] not in arms:
                arms.append(m[2])
cases = sorted({k[0] for k in d}, key=lambda c: (c[:3], int(c.split("_c")[1])))
for mode, i in (("traced", 1), ("untraced", 0)):
    print(f"== {mode} (median of {n}, ms; ratio vs push)")
    print(f"{'case':14s}" + "".join(f"{a:>14s}" for a in arms))
    for c in cases:
        a0 = statistics.median(x[i] for x in d[(c, arms[0])])
        print(
            f"{c:14s}"
            + "".join(
                (
                    f"{statistics.median(x[i] for x in d[(c,a)]):8.3f} {statistics.median(x[i] for x in d[(c,a)])/a0:5.3f}"
                    if (c, a) in d
                    else f"{'-':>14s}"
                )
                for a in arms
            )
        )
