"""python abm_ratio.py <tag> <pairs>: per case, median ms of M (main push) and C (dispatch) and median per-pair C/M."""
import re, statistics, sys

S = "/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad"
tag, pairs = sys.argv[1], int(sys.argv[2])
pat = re.compile(r"^(glm_5_3\S*) sparse MLA (.+?) (untraced|traced): ([0-9.]+) ms")


def read(arm, i):
    out = {}
    try:
        for line in open(f"{S}/abm_{tag}_{arm}{i}.log"):
            m = pat.search(line)
            if m:
                out[(m.group(1), m.group(2), m.group(3))] = float(m.group(4))
    except FileNotFoundError:
        pass
    return out


runs = {a: [read(a, i) for i in range(1, pairs + 1)] for a in "MC"}
keys = sorted({k for r in runs["M"] + runs["C"] for k in r})
med = lambda xs: statistics.median(xs) if xs else float("nan")
for k in keys:
    m = [r[k] for r in runs["M"] if k in r]
    c = [r[k] for r in runs["C"] if k in r]
    rat = med([runs["C"][i][k] / runs["M"][i][k] for i in range(pairs) if k in runs["C"][i] and k in runs["M"][i]])
    print(f"{k[0]}|{k[1]}|{k[2]}|{med(m):.3f}|{med(c):.3f}|{rat:.3f}|{len(m)}/{len(c)}")
