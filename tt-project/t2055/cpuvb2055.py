#!/usr/bin/env python3
"""The CPU rescore beside the device backend's rows, as a markdown section.
  cpuvb2055.py [--data DIR] ARM=LABEL ...   > DIR/read/vb-cpu.md
Reads the `VB <dim> ...` lines of DIR/read/<arm>/judge-<arm>.txt (device) and judge-<arm>-cpu.txt (CPU).
The verdict of a line the device backend put within 0.002 of its bar is the CPU row's; a line that was not
near keeps its device verdict, and a CPU row that disagrees with it is named. No number is typed here."""
import argparse
import re
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("arms", nargs="+")
ap.add_argument("--data", default="/home/smarton/fasth3/data/t2055")
a = ap.parse_args()
DIMS = ("background_consistency", "motion_smoothness")


def vb(path):
    out = {}
    for x in path.read_text().splitlines():
        m = re.match(r"VB (\S+)\s+srv mean (\S+) sd (\S+) \| \S+ mean (\S+) \| bar (\S+) \| (.*)$", x)
        if m:
            v = m.group(6)
            out[m.group(1)] = dict(srv=m.group(2), sd=m.group(3), arm=m.group(4), bar=m.group(5),
                                   verdict="MISS" if "MISS" in v else "pass", near="NEAR" in v)
    return out


print("## VBench on CPU\n")
print("The device backend put background_consistency or motion_smoothness within 0.002 of its bar on some recipes, so both "
      "dimensions were scored again on CPU for all 12 clips (Beanfield host yyz2-d26u08, CPUs only). A line that was "
      "near takes the CPU row's verdict; a line that was not near keeps its device verdict, with the CPU row beside it.\n")
print("| recipe | dimension | backend | 8 + 3 mean (seed SD) | recipe mean | recipe minus 8 + 3 | bar | row says | the verdict |")
print("|---|---|---|---|---|---|---|---|---|")
notes = []
for spec in a.arms:
    arm, label = spec.split("=", 1)
    d = Path(a.data) / "read" / arm
    dev, cpu = vb(d / ("judge-%s.txt" % arm)), vb(d / ("judge-%s-cpu.txt" % arm))
    for dim in DIMS:
        if dim not in dev or dim not in cpu:
            notes.append("%s, %s: a row is missing (device %s, CPU %s)" % (label, dim, dim in dev, dim in cpu))
            continue
        near = dev[dim]["near"]
        final = cpu[dim]["verdict"] if near else dev[dim]["verdict"]
        for name, r in (("device", dev[dim]), ("CPU", cpu[dim])):
            says = r["verdict"] + (", within 0.002 of the bar" if r["near"] else "")
            mine = (name == "CPU") == near
            print("| %s | %s | %s | %s (%s) | %s | %+.4f | %s | %s | %s |" % (
                label, dim, name, r["srv"], r["sd"], r["arm"], float(r["arm"]) - float(r["srv"]), r["bar"], says,
                ("**%s**" % ("MISSED" if final == "MISS" else "passes")) if mine else ""))
        if not near and cpu[dim]["verdict"] != dev[dim]["verdict"]:
            notes.append("%s, %s: the device row says %s and was not near its bar, the CPU row says %s (recipe mean %s "
                         "against bar %s). The written rule keeps the device verdict; the two backends disagree here." % (
                             label, dim, dev[dim]["verdict"], cpu[dim]["verdict"], cpu[dim]["arm"], cpu[dim]["bar"]))
        if near and cpu[dim]["near"]:
            notes.append("%s, %s: still within 0.002 of its bar on CPU (recipe mean %s, bar %s): %s by %.4f." % (
                label, dim, cpu[dim]["arm"], cpu[dim]["bar"], "missed" if final == "MISS" else "passes",
                abs(float(cpu[dim]["arm"]) - float(cpu[dim]["bar"]))))
print()
for n in notes:
    print("- " + n)
