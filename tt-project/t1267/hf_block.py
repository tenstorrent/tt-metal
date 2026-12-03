"""hf_block.py CAD.JSONL: the rows of pair H1 in the layout of task 1213's TABLE.txt, and d[n] of both sides."""
import json, sys
import numpy as np

rows = {}
for l in open(sys.argv[1]):
    if l.startswith("CAD "):
        r = json.loads(l[4:]); rows[r["name"]] = r


def read(r):  # table.py of task 1213
    if min(r["samples"]) < 4:
        return "too few"
    if r["R"] < 0.5:
        return "uneven" if r["R"] <= 0.8 * min(r["R7"], r["R9"]) else "uneven, not period 8"
    return "even" if r["R"] > 0.7 else "in between"


print("%-18s %4s %3s %6s  %-48s %5s %5s %5s  %-9s %s" % ("clip", "fr", "grp", "median", "median of d by n mod 8 (0..7)", "R", "R7", "R9", "low at", "reading"))
for r in rows.values():
    print("%-18s %4d %3d %6.2f  %-48s %5.2f %5.2f %5.2f  %-9s %s" % (r["name"], r["frames"], r["groups"], r["median"],
          " ".join("%5.2f" % b for b in r["by_mod8"]), r["R"], r["R7"], r["R9"], ",".join(str(i) for i in r["low"]), read(r)))
c, t = rows["H1.cpu"]["d"], rows["H1.twin"]["d"]
print("\nH1, change into each frame (d[n]), CPU against twin; one group of 8 per block:")
for a in range(0, len(c), 8):
    n = range(a + 1, min(a + 9, len(c) + 1))
    print(" n    " + "".join("%6d" % i for i in n))
    print(" CPU  " + "".join("%6.2f" % c[i - 1] for i in n))
    print(" twin " + "".join("%6.2f" % t[i - 1] for i in n))
print(" correlation of the two series: %.3f" % np.corrcoef(c, t)[0, 1])
print(" correlation of the two lines of 8 medians: %.3f" % np.corrcoef(rows["H1.cpu"]["by_mod8"], rows["H1.twin"]["by_mod8"])[0, 1])
