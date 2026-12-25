"""Digest of a tt-triage dump: kernels grouped by RISC and the innermost frames. Usage: stacks.py <file.triage> [kernel name part ...]"""
import collections, re, sys

lines = open(sys.argv[1], errors="replace").read().split("\n")
start = max(i for i, l in enumerate(lines) if l.startswith("dump_callstacks.py"))
rows, cur = [], None
for l in lines[start + 2 :]:
    if l.startswith("└"):
        break
    c = [x.strip() for x in l.strip("│").split("│")]
    if not l.startswith("│") or len(c) < 12:
        continue
    if c[0]:
        cur = (c, [])
        rows.append(cur)
    elif cur:
        cur[1].append(c[11])
groups = collections.OrderedDict()
for r, frames in rows:
    fr = []
    for f in frames[:6]:
        m = re.search(r"(?:in )?([\w:<>~, ]+?) \(\) at \S*?([\w.]+) (\d+)", f)
        fr.append(f"{m[1].split(' in ')[-1]}@{m[2]}:{m[3]}" if m else f[:70])
    groups.setdefault((r[5], r[2], " < ".join(fr)), []).append(r[0] + r[1].split()[-1])
for (k, risc, st), v in sorted(groups.items(), key=lambda t: (t[0][0], t[0][1], -len(t[1]))):
    if k and k != "N/A" and (len(sys.argv) < 3 or any(a in k for a in sys.argv[2:])):
        print(f"{k:10s} {risc:7s} n={len(v):3d} {' '.join(v[:3]):24s} {st[:300]}")
