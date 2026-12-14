#!/usr/bin/env python3
"""Task 1839: compact tables from the box reads (rows-box1839/, crops1839/).

sum1839.py bright|flick|bg|crops [DIR]
"""
import glob
import json
import os
import statistics as st
import sys

D = "/home/smarton/fasth3/data/flash-4step-twothirds"
R = D + "/rows-box1839"


def f(x, n=2):
    return "-" if x is None else ("%." + str(n) + "f") % x


def bright():
    b = json.load(open(R + "/bright.json"))
    print("seeds", b["seeds"], "console seeds", b.get("console_seeds"))
    for k in ("twin", "arm", "six", "console"):
        s = b["sets"][k]
        print("set %-7s n %d mean %s sd %s min %s max %s" % (k, s["n"], f(s["mean"]), f(s["sd"]), f(s["min"]), f(s["max"])))
    for k in ("paired_arm_minus_twin", "paired_arm_minus_six", "paired_twin_minus_six"):
        p = b[k]
        per = p.get("per_seed")
        per = [round(v, 1) for v in (per.values() if isinstance(per, dict) else per)]
        print("%s n %d mean %s sd %s se %s per seed %s" % (k, p["n"], f(p["mean"]), f(p["sd"]), f(p["se"]), per))
    print("conditions", b["conditions"])
    print("verdict:", b["verdict"], "| at or above Console:", b["at_or_above_console"])
    for k, a in b["at"].items():
        print("at frames %-7s %s" % (k, {i: round(v, 1) for i, v in a.items()}))
    for k in ("twin", "arm", "six", "console"):
        ys = [round(c["y_24_240"], 1) for n, c in sorted(b["clips"].items()) if n.startswith(k + " ")]
        print("per clip %-7s %s" % (k, ys))
    seen = set()
    for n, c in sorted(b["clips"].items()):
        key = (n.split()[0],) + tuple(str(c.get(q)) for q in ("w", "h", "pix_fmt", "fps", "color_range", "colorspace", "color_primaries", "color_trc", "frames"))
        if key not in seen:
            seen.add(key)
            print("format", key, "ymin-ymax", c.get("ymin"), c.get("ymax"))


def flick():
    rows = [json.load(open(p)) for p in sorted(glob.glob(R + "/flick-s*.json"))]
    ro, rf, under, sixr = [], [], 0, []
    for r in rows:
        o, fi = r["own"], r["fine"]
        ra = o["arm"] / o["twin"]
        ro.append(ra)
        sixr.append(o["arm"] / o["six"])
        fr = [a / t for a, t in zip(fi["arm"], fi["twin"])]
        rf.append(fr)
        u = o["arm"] <= o["console"]
        under += u
        fu = [a <= c for a, c in zip(fi["arm"], fi["console"])]
        print("s%d own twin %.4f arm %.4f six %.4f console %.4f | arm/twin %.2f arm/six %.2f arm<=console %s twin<=console %s | arm on twin mask %.3f | fine arm/twin %.2f %.2f arm %s twin %s console %s arm<=console %s" % (
            r["seed"], o["twin"], o["arm"], o["six"], o["console"], ra, o["arm"] / o["six"], u, o["twin"] <= o["console"], o["arm_on_twin_mask"],
            fr[0], fr[1], [round(v, 3) for v in fi["arm"]], [round(v, 3) for v in fi["twin"]], [round(v, 3) for v in fi["console"]], fu))
    if rows:
        print("own arm/twin: mean %.2f min %.2f max %.2f; arm/six mean %.2f; arm at or under Console on %d of %d" % (st.mean(ro), min(ro), max(ro), st.mean(sixr), under, len(rows)))
        for i in (0, 1):
            v = [x[i] for x in rf]
            print("fine window %d arm/twin: mean %.2f min %.2f max %.2f" % (i + 1, st.mean(v), min(v), max(v)))
        for k in ("twin", "arm", "six", "console"):
            v = [r["own"][k] for r in rows]
            print("own %-7s mean %.4f sd %.4f min %.4f max %.4f" % (k, st.mean(v), st.pstdev(v), min(v), max(v)))


def bg():
    groups = {}
    for p in sorted(glob.glob(R + "/bg-*.jsonl")):
        if p.endswith("bg-miss.jsonl"):
            continue
        for l in open(p):
            if not l.strip():
                continue
            r = json.loads(l)
            d, a = r.get("dense", {}), r.get("arm", {})
            g = os.path.basename(p).split("-")[1]
            groups.setdefault(g, []).append(r.get("ratio_own"))
            print("%-30s ratio_own %s ratio_mean %s static %% dense %s arm %s cam px dense %s arm %s valid %s crop %s" % (
                r["label"], f(r.get("ratio_own")), f(r.get("ratio_mean")), f(100 * d.get("static_frac", 0), 1), f(100 * a.get("static_frac", 0), 1),
                f(d.get("cam_px"), 3), f(a.get("cam_px"), 3), r.get("valid"), r.get("crop")))
    for g, v in sorted(groups.items()):
        v = [x for x in v if x is not None]
        if v:
            print("group %s n %d ratio_own mean %.2f min %.2f max %.2f over 1.10: %d" % (g, len(v), st.mean(v), min(v), max(v), sum(x > 1.10 for x in v)))


def crops():
    for p in sorted(glob.glob(D + "/crops1839/*.json")):
        c = json.load(open(p))
        l, s = c["left_after_shift_out"], c["shift_px"]
        print("%-40s crop %s shift px twin %s/%s arm %s/%s | left vs frame 24 twin %s arm %s (x%s) | frame to frame twin %s arm %s (x%s)" % (
            os.path.basename(p)[:-5], c["crop"], f(s["twin"]["mean_abs"]), f(s["twin"]["max_abs"], 0), f(s["arm"]["mean_abs"]), f(s["arm"]["max_abs"], 0),
            f(l["twin"]["against_frame_24"]), f(l["arm"]["against_frame_24"]), f(c["arm_over_twin_against_frame_24"]),
            f(l["twin"]["frame_to_frame"]), f(l["arm"]["frame_to_frame"]), f(c["arm_over_twin_frame_to_frame"])))


if __name__ == "__main__":
    {"bright": bright, "flick": flick, "bg": bg, "crops": crops}[sys.argv[1]]()
