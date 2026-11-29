"""python ratio3.py <tag> <pairs>: per case, median ms per arm and median per-pair ratios B/A, C/A, C/B."""
import re, statistics, sys

S = "/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad"
tag, pairs = sys.argv[1], int(sys.argv[2])
pat = re.compile(r"sparse MLA (.+?) (untraced|traced): ([0-9.]+) ms")


def read(arm, i):
    out = {}
    try:
        for line in open(f"{S}/spike_{tag}_{arm}{i}.log"):
            m = pat.search(line)
            if m and "outside" not in line:
                out[(m.group(1).replace("glm_5_3-no_indexer ", ""), m.group(2))] = float(m.group(3))
    except FileNotFoundError:
        pass
    return out


runs = {a: [read(a, i) for i in range(1, pairs + 1)] for a in "ABC"}
for a in "BC":
    if not any(runs[a]):
        runs[a] = runs["C" if a == "B" else "B"]
keys = sorted({k for r in runs["A"] for k in r})
med = lambda xs: statistics.median(xs) if xs else float("nan")
print(
    f"{'case':42s} {'mode':8s} {'push':>6s} {'kvd':>6s} {'kvd+rp':>6s} {'kvd/push':>8s} {'rp/push':>8s} {'rp/kvd':>7s} n"
)
for k in keys:
    v = {a: [r[k] for r in runs[a] if k in r] for a in "ABC"}
    rat = lambda x, y: med([runs[x][i][k] / runs[y][i][k] for i in range(pairs) if k in runs[x][i] and k in runs[y][i]])
    print(
        f"{k[0]:42s} {k[1]:8s} {med(v['A']):6.3f} {med(v['B']):6.3f} {med(v['C']):6.3f} {rat('B','A'):8.3f} {rat('C','A'):8.3f} {rat('C','B'):7.3f} {len(v['C'])}"
    )
