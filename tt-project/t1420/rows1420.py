#!/usr/bin/env python3
"""task 1420: the rows of RULE-1420.txt from one or more post folders (perframe.txt, first.txt, dark.txt, pub.txt).
  python3 -I rows1420.py POSTDIR [POSTDIR ...]
Per folder (one seed): the table, then ours against ref by the pass lines P1 (D >= 0.95 x ref), P2 (FF, ST, LV <= 1.05 x
ref), P3 (mean Y of dark.py within 2.0 grey levels; the head-window luma of perframe.py is printed beside it as a note).
With several folders: the same on the mean over the seeds. Reads text files only; P4 (the look) is not decided here."""
import re, sys, os, json

ARMS = {"ref": "ref", "main": "main", "hfs": "S", "hfo": "O", "hfm": "M", "hfv": "V", "hfa": "A"}

def arm(clip):
    return ARMS.get(clip.split("-")[0])

def read(d):
    r = {}
    lines = open(os.path.join(d, "perframe.txt")).read().splitlines()
    for i, l in enumerate(lines):
        m = re.match(r"(\S+) frames \d+ still (\d+)% flicker ([\d.]+)", l)
        if not m or arm(m.group(1)) is None:
            continue
        fr = lines[i + 1].split(":")[1].split(); de = lines[i + 2].split(":")[1].split(); lu = lines[i + 3].split(":")[1].split()
        a = r.setdefault(arm(m.group(1)), {})
        a["FF"] = float(m.group(3)); a["still"] = int(m.group(2))
        for f in ("8", "24", "96"):
            a["D" + f] = float(de[fr.index(f)]); a["W" + f] = float(lu[fr.index(f)])
    for l in open(os.path.join(d, "first.txt")).read().splitlines():
        m = re.match(r"(\S+)\s.*static text ([\d.]+) leaves ([\d.]+)", l)
        if m and arm(m.group(1)):
            a = r.setdefault(arm(m.group(1)), {}); a["ST"] = float(m.group(2)); a["LV"] = float(m.group(3))
            for f in ("8", "24", "96"):
                k = re.search(r"\| .*?\b%s:([+-][\d.]+)" % f, l.split("| soft")[0])
                if k: a["K" + f] = float(k.group(1))
    cur = None
    for l in open(os.path.join(d, "dark.txt")).read().splitlines():
        m = re.match(r"(\S+)\s+tags ", l)
        if m:
            cur = arm(m.group(1)); continue
        if cur and "mean Y / U / V" in l:
            for f in ("8", "24", "96"):
                k = re.search(r"f%s ([\d.]+)/" % f, l)
                if k: r.setdefault(cur, {})["L" + f] = float(k.group(1))
    for l in open(os.path.join(d, "pub.txt")).read().splitlines():
        if l.startswith("PUB "):
            j = json.loads(l[4:])
            if arm(j["clip"]):
                a = r.setdefault(arm(j["clip"]), {}); a["sharp"] = j.get("sharp_mean")
                for k in j:
                    if "flicker" in k and isinstance(j[k], (int, float)): a["wflick"] = j[k]
    return r

def show(title, r):
    print(title)
    print("clip | D8 / D24 / D96 | FF | ST | LV | mean Y 8/24/96 | head-window luma 8/24/96 | dark vs f0 8/24/96 | sharp | still flicker")
    for n in ("ref", "main", "O", "S", "M", "V", "A"):
        a = r.get(n)
        if not a: continue
        g = lambda k, f="%.2f": (f % a[k]) if a.get(k) is not None else "-"
        print("%-4s | %s / %s / %s | %s | %s | %s | %s / %s / %s | %s / %s / %s | %s / %s / %s | %s | %s" % (
            n, g("D8"), g("D24"), g("D96"), g("FF"), g("ST", "%.3f"), g("LV", "%.3f"), g("L8", "%.1f"), g("L24", "%.1f"), g("L96", "%.1f"),
            g("W8", "%+.1f"), g("W24", "%+.1f"), g("W96", "%+.1f"), g("K8", "%+.1f"), g("K24", "%+.1f"), g("K96", "%+.1f"), g("sharp", "%.1f"), g("wflick", "%.3f")))
    ref = r.get("ref")
    if not ref: return
    for n in ("main", "O", "S", "M", "V", "A"):
        a = r.get(n)
        if not a: continue
        p1 = [a["D" + f] / ref["D" + f] for f in ("8", "24", "96")]
        p2 = [a[k] / ref[k] for k in ("FF", "ST", "LV")]
        p3 = [a["L" + f] - ref["L" + f] for f in ("8", "24", "96")]
        w3 = [a["W" + f] - ref["W" + f] for f in ("8", "24", "96")]
        print("%s vs ref: P1 D %s %s | P2 FF %.2fx %s, ST %.2fx %s, LV %.2fx %s (gaps %+.2f, %+.3f, %+.3f) | P3 mean Y %s %s (head-window note %s)" % (
            n, "/".join("%.2fx" % x for x in p1), "PASS" if min(p1) >= 0.95 else "MISS",
            p2[0], "pass" if p2[0] <= 1.05 else "MISS", p2[1], "pass" if p2[1] <= 1.05 else "MISS", p2[2], "pass" if p2[2] <= 1.05 else "MISS",
            a["FF"] - ref["FF"], a["ST"] - ref["ST"], a["LV"] - ref["LV"],
            "/".join("%+.1f" % x for x in p3), "PASS" if max(abs(x) for x in p3) <= 2.0 else "MISS", "/".join("%+.1f" % x for x in w3)))

seeds = [(d, read(d)) for d in sys.argv[1:]]
for d, r in seeds:
    show("== " + d, r)
if len(seeds) > 1:
    mean = {}
    for n in ("ref", "main", "O", "S", "M", "V", "A"):
        rows = [r[n] for _, r in seeds if n in r]
        if len(rows) == len(seeds):
            mean[n] = {k: sum(x[k] for x in rows) / len(rows) for k in rows[0] if all(isinstance(x.get(k), (int, float)) for x in rows)}
    show("== mean over %d seeds" % len(seeds), mean)
