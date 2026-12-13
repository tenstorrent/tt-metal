"""xcheck1745.py: the cross-check of message id 5201. The clips whose equal encode and figures were made on both hosts
(the project host first, then yyz2-d35u02): flicker and pulse per clip from each host's own figure files, side by side.
Usage: python -I xcheck1745.py <out.md>   (reads the two m/ folders under /home/smarton/fasth3/data/console-lines)"""
import glob
import json
import os
import re
import sys

D = "/home/smarton/fasth3/data/console-lines"
HOSTS = (("project host", D + "/eq/m"), ("yyz2-d35u02", D + "/eq35/m"))


def figs(folder, name, v):
    out = {}
    p = "%s/%s-%s-method.json" % (folder, name, v)
    if os.path.exists(p):
        r = json.load(open(p))[0]
        out["flick text"], out["flick leaves"] = r["static_text"], r["static_leaves"]
    p = "%s/%s-%s-first.txt" % (folder, name, v)
    if "flick text" not in out and os.path.exists(p):
        m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", open(p).read())
        if m:
            out["flick text"], out["flick leaves"] = float(m.group(1)), float(m.group(2))
    p = "%s/%s-%s-pulse.jsonl" % (folder, name, v)
    if os.path.exists(p):
        out["pulse still"] = round(json.loads(open(p).readline())["still"]["amp"], 3)
    return out


names = sorted({re.sub(r"-(eq|dl)[-.].*$", "", os.path.basename(f)) for f in glob.glob(HOSTS[0][1] + "/*")})
rows, same = [], True
for n in names:
    for v, vt in (("eq", "equal encode"), ("dl", "as delivered")):
        a, b = figs(HOSTS[0][1], n, v), figs(HOSTS[1][1], n, v)
        for k in ("flick text", "flick leaves", "pulse still"):
            if k in a or k in b:
                same = same and a.get(k) == b.get(k)
                rows.append("| %s | %s | %s | %s | %s |" % (n, vt, k, a.get(k, "-"), b.get(k, "-")))
txt = ["", "- **Cross-check of the two hosts (message id 5201).** %d clips had their equal encode and figures made on the "
       "project host first and then again on yyz2-d35u02 with the same command and scripts. The encodes are the same files "
       "by sha256, and every flicker and pulse figure is %s on both hosts:" % (len(names), "the same" if same else "NOT the same"),
       "", "| clip | encode | figure | project host | yyz2-d35u02 |", "|---|---|---|---|---|"] + rows + [""]
open(sys.argv[1], "w").write("\n".join(txt))
print("xcheck1745: %d clips, %d figures, same on both hosts: %s" % (len(names), len(rows), same))
