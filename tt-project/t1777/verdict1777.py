#!/usr/bin/env python3
"""Task 1777: the verdict of RULE-1777.txt as READ-1777.txt reads it. No device, reads files only.
usage: verdict1777.py > /home/smarton/fasth3/data/stream-2p2/VERDICT.md   (last line VERDICT_END holds|does not hold|unread)"""
import json, re, sys

D = "/home/smarton/fasth3/data"
T22 = D + "/stream-2p2/measures/em-b1777/TABLE.md"
T32 = D + "/stream-3p2/measures/em-b1771/TABLE.md"
EQ = {"as": D + "/console-lines/eq35/m", "a32": D + "/stream-3p2/eq/m", "a22": D + "/stream-2p2/eq/m"}
BG = {"as": D + "/stream-2p2/measures/em-b1777/frames/bg", "a32": D + "/stream-3p2/measures/em-b1771/frames/bg",
      "a22": D + "/stream-2p2/measures/em-b1777/frames/bg"}
MODE = {"as": "em-ex4fl-10-f4-eu", "a32": "em-ex4fl-10-f3r2-2p", "a22": "em-ex4fl-10-f2r2-2p"}
SEEDS = (44, 42, 43)


def table_rows(path, want):
    """{seed: {figure: value}} of the per-seed rows whose clip cell starts with `want` ('as served:' or 'arm:')."""
    out, head = {}, None
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError:
        return out
    for l in lines:
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if l.startswith("| seed | clip | A text"):
            head = c
            continue
        if not head or len(c) != len(head) or not c[1].startswith(want):
            continue
        r = dict(zip(head, c))
        nums = lambda s: [float(x) for x in re.findall(r"-?\d+\.\d+|-?\d+", s)]
        try:
            off = nums(r["B1 offset f0 / f8 / f24 / f120"])
            soft = nums(r["B2 soft f8 / f24"])
            out[int(c[0])] = {
                "text flicker, as delivered": float(r["A text"]), "leaves flicker, as delivered": float(r["A leaves"]),
                "largest luma offset": max(off, key=abs), "sharpness f8": soft[0], "sharpness f24": soft[1],
                "last-frame offset": nums(r["B3 last frame offset"])[0], "PSNR to the last picture, dB": nums(r["last frame PSNR"])[0],
                "seconds": r.get("seconds"), "load1": r.get("load1")}
        except (KeyError, IndexError, ValueError):
            pass
    return out


def eqfig(arm, s):
    n, d, o = "%s-s%d" % (MODE[arm], s), EQ[arm], {}
    try:
        j = json.load(open("%s/%s-eq-method.json" % (d, n)))
        o["text flicker, equal encode"], o["leaves flicker, equal encode"] = j[0]["static_text"], j[0]["static_leaves"]
    except Exception:
        pass
    for v, k in (("dl", "pulse, as delivered"), ("eq", "pulse, equal encode")):
        try:
            for l in open("%s/%s-%s-pulse.jsonl" % (d, n, v)):
                r = json.loads(l)
                if r.get("name") == n:
                    o[k] = abs(r["still"]["amp"])
        except Exception:
            pass
    return o


def bgfig(arm, s):
    try:
        r = json.loads(open("%s/one-%s-s%d.jsonl" % (BG[arm], MODE[arm], s)).read().strip().splitlines()[-1])
        return {"background swim_mean": r["swim_mean"], "_p95": r.get("swim_p95"), "_cam": r.get("cam_px")} if r.get("valid") else {}
    except Exception:
        return {}


# figure, direction (-1 lower is better, +1 higher is better, 0 smaller size is better), print format
FIGS = [("text flicker, as delivered", -1, "%.2f"), ("text flicker, equal encode", -1, "%.3f"),
        ("leaves flicker, as delivered", -1, "%.2f"), ("leaves flicker, equal encode", -1, "%.3f"),
        ("pulse, as delivered", -1, "%.3f"), ("pulse, equal encode", -1, "%.3f"),
        ("largest luma offset", 0, "%.2f"), ("sharpness f8", 1, "%.2f"), ("sharpness f24", 1, "%.2f"),
        ("last-frame offset", 0, "%.2f"), ("PSNR to the last picture, dB", 1, "%.1f"), ("background swim_mean", -1, "%.3f")]


def main():
    t = {"as": table_rows(T22, "as served:"), "a22": table_rows(T22, "arm:"), "a32": table_rows(T32, "arm:")}
    v = {a: {s: dict(t[a].get(s, {}), **eqfig(a, s), **bgfig(a, s)) for s in SEEDS} for a in MODE}
    worse = lambda d, new, old: (new - old) * -d if d else abs(new) - abs(old)   # > 0: new is worse than old
    miss, unread = [], []
    print("# Task 1777: 2 small + 2 full against one pass 4 as served, by RULE-1777.txt (READ-1777.txt)\n")
    print("luma lines are read on raw clips; the serving host corrects them for users (its host step lifts ErosMax turbo clips that start from a picture: the serving project's note ef44cc1f011300cf, data)\n")
    print("Seeds 44 / 42 / 43. Spread: largest minus smallest of the as-served figure over the three seeds.\n")
    print("| figure | as served | 3 small + 2 full | 2 small + 2 full | as-served spread | 2 + 2 against as served | 2 + 2 against 3 + 2 |")
    print("|---|---|---|---|---|---|---|")
    for name, d, fmt in FIGS:
        cell = lambda a: " / ".join("-" if v[a][s].get(name) is None else fmt % v[a][s][name] for s in SEEDS)
        ases = [v["as"][s].get(name) for s in SEEDS]
        if None in ases or None in [v["a22"][s].get(name) for s in SEEDS]:
            unread.append(name)
            print("| %s | %s | %s | %s | - | unread | - |" % (name, cell("as"), cell("a32"), cell("a22")))
            continue
        key = (lambda x: abs(x)) if d == 0 else (lambda x: x)
        spread = max(map(key, ases)) - min(map(key, ases))
        res, vs32 = [], []
        for s in SEEDS:
            w = worse(d, v["a22"][s][name], v["as"][s][name])
            # 1e-9: values printed to 2 or 3 decimals, a float residue is no miss
            r = "better" if w < -1e-9 else "level" if w <= 1e-9 else "within spread" if w <= spread + 1e-9 else "MISS"
            res.append(r)
            if r == "MISS":
                miss.append("%s on seed %d (%s against %s, spread %s)" % (name, s, fmt % v["a22"][s][name], fmt % v["as"][s][name], fmt % spread))
            o = v["a32"][s].get(name)
            vs32.append("-" if o is None else ("%+" + fmt[1:]) % (v["a22"][s][name] - o))
        print("| %s | %s | %s | %s | %s | %s | %s |" % (name, cell("as"), cell("a32"), cell("a22"), fmt % spread, " / ".join(res), " / ".join(vs32)))
    print()
    for a, lab in (("as", "as served"), ("a32", "3 small + 2 full"), ("a22", "2 small + 2 full")):
        print("- background of %s: swim_p95 %s, camera %s px a frame" % (lab, " / ".join(str(v[a][s].get("_p95", "-")) for s in SEEDS),
                                                                    " / ".join(str(v[a][s].get("_cam", "-")) for s in SEEDS)))
    print()
    if unread:
        print("unread figures: " + "; ".join(unread))
    for m in miss:
        print("MISS: " + m)
    print("VERDICT_END " + ("unread" if unread else "does not hold" if miss else "holds"))


main()
