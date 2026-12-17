#!/usr/bin/env python3
"""Task 2055: the missed lines of each arm as a markdown table, copied from the judge files (none typed here).

  misses2055.py [--data DIR] [--cpu] ARM=LABEL ...

Reads DIR/read/<arm>/judge-<arm>.txt (with --cpu: the VBench lines within 0.002 of their bars come from judge-<arm>-cpu.txt). A row a missed line:
the 8 + 3 values and the arm's values for seeds 42 / 43 / 44, the difference, the bar, the seeds that miss and
how many times the bar each miss is (the judge file's own `miss:` line). Lines that pass are listed by name."""
import argparse
import builtins
import re
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("arms", nargs="+"); ap.add_argument("--cpu", action="store_true")
ap.add_argument("--data", default="/home/smarton/fasth3/data/t2055"); a = ap.parse_args()
for spec in a.arms:
    arm, label = spec.split("=", 1)
    d = Path(a.data) / "read" / arm
    f = d / ("judge-%s.txt" % arm)
    L = f.read_text().splitlines()
    src = f.name
    fc = d / ("judge-%s-cpu.txt" % arm)
    if a.cpu and fc.exists():
        # a device row within 0.002 of its bar takes the CPU rescore's row and miss line, and loses its NOT FINAL line;
        # a device row that is not near keeps its device verdict (the CPU row is shown beside it in vb-cpu.md)
        C = fc.read_text().splitlines()
        for dim in ("background_consistency", "motion_smoothness"):
            i = next((k for k, x in enumerate(L) if x.startswith("VB " + dim) and "NEAR" in x), None)
            c = next((x for x in C if x.startswith("VB " + dim)), None)
            if i is None or c is None:
                continue
            L[i] = c
            L = [x for x in L if not (x.startswith(" ") and "VBench " + dim in x)]
            L += [x for x in C if re.match(r"\s+miss: VBench " + dim, x)]
        src = "%s`, the near VBench lines from `%s" % (f.name, fc.name)
    ratio = {}
    for x in L:
        m = re.match(r"\s+miss: (.*?): (.*)$", x)
        if m:
            ratio[m.group(1).strip()] = m.group(2)
    def print(*a):  # a name with bars in it would break the table
        builtins.print(*[x.replace("|luma - picture|", "luma distance to the start picture").replace("|luma - last pic| last", "luma distance to the last picture, last frame") for x in a])
    print("### %s: missed lines (from `%s`)\n" % (label, src))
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
        vb = re.match(r"VB (\S+)\s+srv mean (\S+) sd (\S+)$", p[0])
        bg = re.match(r"background ratio \S+: (.*)$", p[0])
        if bg:
            name = "background ratio (arm's swim over 8 + 3's)"
        if vb:
            name = "VBench " + vb.group(1)
        if "MISS" not in p[-1]:
            if "row, not a line" not in p[-1]:
                passed.append(name + ((" (near its bar on the device backend and on CPU; passes on CPU)" if a.cpu else
                                              " (near its bar)") if "NEAR" in p[-1] else ""))
            continue
        if vb:
            am = float(p[1].split("mean ")[1])
            print("| %s, mean of the 3 seeds [%s] | %s (seed SD %s) | %s | %+.4f | arm mean not under %s | %s |" % (
                name, p[-1].split("[")[-1].rstrip("]"), vb.group(2), vb.group(3), p[1].split("mean ")[1],
                am - float(vb.group(2)), p[2][4:], ratio.get(name, "MISS").replace("its bar", "the seed SD")))
            continue
        if bg:
            print("| %s | swim %s | ratio %s | | %s | %s |" % (name, re.match(r"srv swim (\S+ \S+ \S+)", p[1]).group(1).replace(" ", " / "),
                                                         bg.group(1).replace(" ", " / "), p[2], ratio.get("background ratio", p[-1])))
            continue
        key = name[3:] if name.startswith("VB ") else name
        r = ratio.get(key) or ratio.get(name) or next((v for k, v in ratio.items() if k.startswith(key.split(" fast")[0])), p[-1])
        m = re.match(r".*?srv: (.*)$", p[0])
        if m and len(p) >= 5 and p[1].startswith(arm + ":") and p[2].startswith("diff"):
            if "x its bar" not in r and re.fullmatch(r"[0-9.]+", p[3][4:].strip()):
                # the judge file names the seeds only: the size is the seed's difference over the bar
                df_, bar_ = [float(v) for v in p[2][5:].split()], float(p[3][4:])
                sz = ["s%s %.2fx its bar" % (q, abs(df_[int(q) - 42]) / bar_) for q in re.findall(r"s(4[234])", r)]
                r = ", ".join(sz) if sz and bar_ > 0 else r
            print("| %s | %s | %s | %s | %s | %s |" % (name, m.group(1).replace(" ", " / "), p[1].split(": ", 1)[1].replace(" ", " / "),
                                                  p[2][5:].replace(" ", " / "), p[3][4:], r))
        else:
            print("| %s | %s | | | | %s |" % (name, "; ".join(p[:-1])[len(p[0].split(":")[0]) + 1 if ":" in p[0] and "srv" not in p[0].split(":")[0] else 0:].strip(), r))
    # the sound floor line is not in the judge file: its numbers are the floor column of table-<arm>.md
    fl = {"srv": [], arm: []}
    for x in (d / ("table-%s.md" % arm)).read_text().splitlines():
        c = [q.strip() for q in x.strip("|").split("|")]
        if len(c) == 7 and c[0].startswith(arm + "-s") and c[1] in fl:
            fl[c[1]].append(float(c[6]))
    if len(fl["srv"]) == 3 and len(fl[arm]) == 3:
        mean = sum(fl["srv"]) / 3; sd = (sum((v - mean) ** 2 for v in fl["srv"]) / 2) ** 0.5
        df = [b - a for a, b in zip(fl["srv"], fl[arm])]
        ms = ["s%d %.2fx its bar%s" % (42 + i, v / sd, " (3 dB or more)" if v >= 3 else "") for i, v in enumerate(df) if v > sd or v >= 3]
        row = "| sound floor dBFS | %s | %s | %s | %.2f dB (8 + 3's seed SD), never 3 dB or more | %s |" % (
            " / ".join("%.2f" % v for v in fl["srv"]), " / ".join("%.2f" % v for v in fl[arm]), " / ".join("%+.2f" % v for v in df), sd, ", ".join(ms))
        if ms:
            print(row)
        else:
            passed.append("sound floor (%s dB against the bar %.2f)" % (" / ".join("%+.2f" % v for v in df), sd))
    print("\nLines that pass: %s.\n" % ", ".join(passed))
    for n in notfinal:
        print("- %s" % n)
    fp = [x for x in L if x.startswith("first pass")]
    if fp:
        print("- %s (first pass only: these never count as a drop)\n" % fp[0])
