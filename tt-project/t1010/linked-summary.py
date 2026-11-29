#!/usr/bin/env python3
"""t1010: a table of what dedupe.py linked, by the task folder of the copy and of the kept file."""
import collections, json, re, sys

rows = collections.defaultdict(lambda: [0, 0])
for ledger in sys.argv[1:]:
    kind = "converted weights" if "/dit/" in ledger else "kernel cache"
    seen = set()
    for line in open(ledger):
        e = json.loads(line)
        t = lambda p: re.search(r"data/(t\d+)", p).group(1)
        r = rows[(kind, t(e["copy"]), t(e["kept"]))]
        r[0] += 1
        if e["old_ino"] not in seen:  # several paths of one old inode free its blocks once
            seen.add(e["old_ino"])
            r[1] += e["size"]
print("| what | copy replaced in | linked to the file in | paths | G freed |\n|---|---|---|---|---|")
for (kind, c, k), (n, b) in sorted(rows.items(), key=lambda kv: -kv[1][1]):
    if b >= 50 << 20:
        print(f"| {kind} | {c} | {k} | {n} | {b / 2**30:.1f} |")
small = [(n, b) for (n, b) in rows.values() if b < 50 << 20]
print(f"| both | {len(small)} more pairs under 0.05 G each | | {sum(n for n, _ in small)} | {sum(b for _, b in small) / 2**30:.1f} |")
print(f"| total | | | {sum(n for n, _ in rows.values())} | {sum(b for _, b in rows.values()) / 2**30:.1f} |")
