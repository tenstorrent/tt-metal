"""means1603.py [<folder of look-<tok>.txt>]: three-seed means of the look rows per shape (task 1603).

Reads look-<tok>.txt of seeds 42, 43 (task 1603) and 44 (task 1584) for the four shapes and prints, per shape, each
row's per-seed ON/OFF values, the three-seed means and the line's read on the means, as the first-written lines put it
(RULE-port-add-1526.txt, a text cell; not rewritten here): line 1 ON <= 1.03 x OFF on each window, line 3 ON not
higher than OFF, line 8 hitch ON <= 1.25 x OFF and kept_min ON not lower than OFF by over 0.02, background bgstab
ratio_own at most 1.10 on the mean of the valid seeds and no seed outside. Stdlib only; prints JSON with --json.
"""
import json
import re
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "/home/smarton/fasth3/private/flash/text-rung-shapes")
SHAPES = [
    ("s14-1344x768", "14 s 1344x768", "mos-n345-f6-t-s%d"),
    ("s14-768x1344", "14 s 768x1344", "mos-z768x1344-n345-f6-t-s%d"),
    ("s15-768x1344", "15 s 768x1344", "mos-z768x1344-n362-f6-t-s%d"),
    ("s15-1536x672", "15 s 1536x672", "mos-z1536x672-n362-f6-t-s%d"),
    ("s10-1536x672", "10 s 1536x672", "mos-z1536x672-n243-f6-t-s%d"),  # rung 73728, folder t1603-mp4/w10
]
SEEDS = (42, 43, 44)
ROWS = [  # key, start of the row's name in look-<tok>.txt
    ("text", "1 FLICKER static_text"),
    ("leaves", "1 FLICKER static_leaves"),
    ("still", "1 beside: static_still"),
    ("pulse", "2 PULSE"),
    ("held", "3 HELD FRAMES"),
    ("hitch", "8 PAN hitch"),
    ("kept", "8 PAN background kept_min"),
    ("bg", "BACKGROUND ratio_own"),
    ("valid", "bgstab valid flag"),
    ("swim", "swim px a frame"),
    ("cam", "camera px a frame"),
    ("sfrac", "static_frac"),
]


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


def read(tok):
    p = D / ("look-%s.txt" % tok)
    if not p.exists():
        return None
    out = {}
    for ln in p.read_text().splitlines():
        c = [x.strip() for x in ln.split("|")]
        if len(c) < 5:
            continue
        for k, start in ROWS:
            if c[0].startswith(start):
                out[k] = {"on": num(c[1]), "off": num(c[2]), "on_s": c[1], "off_s": c[2], "read": c[4][:60]}
    m = re.search(r"luma PSNR ON against OFF ([\d.]+) dB, PCC of the frames ([\d.]+)", p.read_text())
    if m:
        out["psnr"], out["pcc"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"start noise of ON and OFF: (\w+)", p.read_text())
    out["noise"] = m.group(1) if m else "?"
    return out


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def f(x, n=3):
    return "n/a" if x is None else ("%.*f" % (n, x))


res = {}
for cell, name, pat in SHAPES:
    per = {s: read(pat % s) for s in SEEDS}
    have = [s for s in SEEDS if per[s]]
    if not have:
        continue  # a shape this folder has no look file of
    r = {"name": name, "seeds": have, "rows": {}, "lines": {}}
    for k, _ in ROWS:
        if k in ("valid", "pulse"):
            continue
        on = [per[s].get(k, {}).get("on") for s in have]
        off = [per[s].get(k, {}).get("off") for s in have]
        r["rows"][k] = {"on": on, "off": off, "on_mean": mean(on), "off_mean": mean(off)}
    R = r["rows"]
    L = r["lines"]
    full = len(have) == 3
    for k in ("text", "leaves"):
        a, b = R[k]["on_mean"], R[k]["off_mean"]
        L["1 " + k] = None if a is None or not b else {"ratio": a / b, "hold": a <= 1.03 * b}
    a, b = R["held"]["on_mean"], R["held"]["off_mean"]
    L["3 held"] = None if a is None else {"diff": a - b, "hold": a <= b}
    a, b = R["hitch"]["on_mean"], R["hitch"]["off_mean"]
    L["8 hitch"] = None if a is None or not b else {"ratio": a / b, "hold": a <= 1.25 * b}
    a, b = R["kept"]["on_mean"], R["kept"]["off_mean"]
    L["8 kept_min"] = None if a is None else {"diff": a - b, "hold": a >= b - 0.02}
    val = [s for s in have if per[s].get("valid", {}).get("on_s") == "valid" and per[s].get("valid", {}).get("off_s") == "valid"]
    # a seed the tool cannot measure in either arm (n/a: no textured static background) is unmeasured, not outside
    unmeas = [s for s in have if per[s].get("valid", {}).get("read", "").startswith("n/a")]
    outside = [s for s in have if s not in unmeas and not per[s].get("valid", {}).get("read", "").startswith("not outside")]
    bgm = mean([per[s]["bg"]["on"] for s in val if "bg" in per[s]])
    L["background"] = None if bgm is None else {"ratio_own_mean": bgm, "valid_seeds": val, "outside_seeds": outside, "unmeasured_seeds": unmeas,
                                               "hold": bgm <= 1.10 and not outside and len(val) >= 2}
    r["pulse"] = [per[s].get("pulse", {}).get("on_s") for s in have]
    r["first_pass"] = {s: (per[s].get("psnr"), per[s].get("pcc"), per[s].get("noise")) for s in have}
    r["full"] = full
    miss = [k for k, v in L.items() if v and not v["hold"]]
    r["numbers"] = "three seeds missing" if not full else ("hold" if not miss else "miss: " + ", ".join(miss))
    res[cell] = r

if "--json" in sys.argv:
    print(json.dumps(res, indent=1))
    sys.exit(0)
for cell, r in res.items():
    R, L = r["rows"], r["lines"]
    print("%s (cell %s), seeds %s: ON / OFF per seed, then the three-seed mean" % (r["name"], cell, ", ".join(map(str, r["seeds"]))))
    for k, lab, n in (("text", "1 flicker static_text", 3), ("leaves", "1 flicker static_leaves", 3), ("still", "1 beside static_still", 3), ("held", "3 held frames %", 1),
                      ("hitch", "8 pan hitch max/median", 3), ("kept", "8 background kept_min", 3), ("bg", "background bgstab ratio_own", 3), ("swim", "swim px a frame", 3),
                      ("cam", "camera px a frame", 2), ("sfrac", "static_frac", 3)):
        x = R[k]
        seeds = "  ".join("%s/%s" % (f(a, n), f(b, n)) if k != "bg" else f(a, n) for a, b in zip(x["on"], x["off"]))
        m = "%s/%s" % (f(x["on_mean"], n), f(x["off_mean"], n)) if k != "bg" else f(x["on_mean"], n)
        key = {"text": "1 text", "leaves": "1 leaves", "held": "3 held", "hitch": "8 hitch", "kept": "8 kept_min", "bg": "background"}.get(k)
        v = L.get(key) if key else None
        rd = ""
        if v:
            q = "x%.3f" % v["ratio"] if "ratio" in v else ("%+.3f" % v["diff"] if "diff" in v else "valid seeds %s, outside %s, not measurable %s" % (v["valid_seeds"], v["outside_seeds"] or "none", v["unmeasured_seeds"] or "none"))
            rd = "  %s (%s)" % ("HOLD" if v["hold"] else "MISS", q)
        print(" %-28s %-52s mean %-16s%s" % (lab, seeds, m, rd))
    print(" 2 pulse: %s" % ", ".join(str(x) for x in r["pulse"]))
    print(" first pass (decides nothing): " + "; ".join("seed %d PSNR %s dB PCC %s noise %s" % (s, v[0], v[1], v[2]) for s, v in r["first_pass"].items()))
    print(" numbers on three-seed means: %s\n" % r["numbers"])
