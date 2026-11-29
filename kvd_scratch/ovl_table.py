import re

S = "/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad"
arms = ["A", "A2", "C", "C2", "G"]
pat = re.compile(r"^SECTION .*real (\S+ \S+) (\S+): median (\d+) us")
d = {}
for a in arms:
    for line in open(f"{S}/ovl_{a}.log"):
        m = pat.search(line)
        if m:
            d[(m.group(1), m.group(2), a)] = int(m.group(3))
cases = sorted({k[0] for k in d})
secs = sorted({k[1] for k in d})
for s in secs:
    print(f"== {s}")
    print(f"{'case':18s}" + "".join(f"{a:>7s}" for a in arms))
    for c in cases:
        print(f"{c:18s}" + "".join(f"{d.get((c, s, a), -1):7d}" for a in arms))
