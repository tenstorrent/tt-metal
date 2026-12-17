#!/usr/bin/env python3
"""Task 2055: the missed lines of each arm as a markdown table, copied from the judge files (none typed here).

  misses2055.py [--data DIR] [--cpu] ARM=LABEL ...

Reads DIR/read/<arm>/judge-<arm>.txt (with --cpu: judge-<arm>-cpu.txt where it exists). A row a missed line:
the 8 + 3 values and the arm's values for seeds 42 / 43 / 44, the difference, the bar, the seeds that miss and
how many times the bar each miss is (the judge file's own `miss:` line). Lines that pass are listed by name."""
import argparse
import re
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("arms", nargs="+"); ap.add_argument("--cpu", action="store_true")
ap.add_argument("--data", default="/home/smarton/fasth3/data/t2055"); a = ap.parse_args()
for spec in a.arms:
    arm, label = spec.split("=", 1)
    d = Path(a.data) / "read" / arm
    f = d / ("judge-%s-cpu.txt" % arm) if a.cpu and (d / ("judge-%s-cpu.txt" % arm)).exists() else d / ("judge-%s.txt" % arm)
    L = f.read_text().splitlines()
    ratio = {}
    for x in L:
        m = re.match(r"\s+miss: (.*?): (s4.*)$", x)
        if m:
            ratio[m.group(1).strip()] = m.group(2)
    print("### %s: missed lines (from `%s`)\n" % (label, f.name))
    print("| line | 8 + 3, seeds 42 / 43 / 44 | %s | difference | bar | misses, times the bar |" % label)
    print("|---|---|---|---|---|---|")
    passed, notfinal = [], []
    for x in L:
        if x.startswith(("COUNT", "MISSES", "first pass", " ")):
            if "NOT FINAL" in x:
                notfinal.append(x.strip())
            continue
        p = [q.strip() for q in x.split(" | ")]
        name = re.split(r"\s+srv[: ]", p[0])[0].strip() if "srv" in p[0] else p[0].split(":")[0].strip()
        name = re.sub(r"\s+", " ", name)
        if "MISS" not in p[-1]:
            if "row, not a line" not in p[-1]:
                passed.append(name + (" (near its bar)" if "NEAR" in p[-1] else ""))
            continue
        key = name[3:] if name.startswith("VB ") else name
        r = ratio.get(key) or ratio.get(name) or next((v for k, v in ratio.items() if k.startswith(key.split(" fast")[0])), p[-1])
        m = re.match(r".*?srv: (.*)$", p[0])
        if m and len(p) >= 5 and p[1].startswith(arm + ":") and p[2].startswith("diff"):
            print("| %s | %s | %s | %s | %s | %s |" % (name, m.group(1).replace(" ", " / "), p[1].split(": ", 1)[1].replace(" ", " / "),
                                                  p[2][5:].replace(" ", " / "), p[3][4:], r))
        else:
            print("| %s | %s | | | | %s |" % (name, "; ".join(p[:-1])[len(p[0].split(":")[0]) + 1 if ":" in p[0] and "srv" not in p[0].split(":")[0] else 0:].strip(), r))
    print("\nLines that pass: %s.\n" % ", ".join(passed))
    for n in notfinal:
        print("- %s" % n)
    fp = [x for x in L if x.startswith("first pass")]
    if fp:
        print("- %s (first pass only: these never count as a drop)\n" % fp[0])
