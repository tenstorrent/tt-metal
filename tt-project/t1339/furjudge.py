#!/usr/bin/env python3
"""Task 1339: task 1315's blur arms on the fur window (the blur rule of 06:25 PST 12-05, LINE-0625.txt).

Reads the fur-window rows (pffur/, made by rereadfur.sh with the chat's perframe.py at
BOX=100,330,320,240 MARGIN=16), the flicker of task 1333's MARGIN=16 rows (pf16/, not re-measured)
and the device seconds of TABLE-BLUR.txt section 2. Writes nothing: prints.

  furjudge.py table     Console's row, then every arm raw and sharpened, pass or miss per frame
  furjudge.py byframe   the fur row at frames 0, 1, 2, 4, 8, 12, 16, 24 of the named arms and Console
  furjudge.py seeds     per-seed raw rows at frames 8 / 24 / 120 of the named arms
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t1333"))
from rejudge import ARMS, CHAT, R, SEEDS, SERVED, arm_rows, mean, read_pf, seconds  # noqa: E402

LINE = {8: 2.09, 24: 2.15, 120: 2.01}  # Console's fur row 2.39 / 2.45 / 2.31 less 0.3
FLICKER_STEP = 0.03
JF = (8, 24, 120)
BYFRAME = (0, 1, 2, 4, 8, 12, 16, 24)
NAMED = [("v1t", "sv"), ("v1t", "2p4"), ("v1t", "r3"), ("q7a", "sv"), ("q7ah", "p30")]
MORE_CHAT = [("oe", "chat clip: old Eros, web path"), ("my", "chat clip: Mystic"),
             ("hf", "chat clip: HyperFlow"), ("lx", "chat clip: our LightX2V")]


def fur(stem, suffix=""):
    """Three-seed mean of the fur-window detail per frame, or None."""
    rows = arm_rows("pffur", stem, suffix)
    if len(rows) != len(SEEDS):
        return None
    return {f: mean([r[1][f] for r in rows]) for f in rows[0][1] if all(f in r[1] for r in rows)}


def flick16(stem, suffix=""):
    """Still-pixel flicker of task 1333's MARGIN=16 whole-frame row (three-seed mean), or None."""
    rows = arm_rows("pf16", stem, suffix)
    return mean([r[2] for r in rows]) if len(rows) == len(SEEDS) else None


def verdict(det):
    return "".join("P" if round(det[f], 2) >= LINE[f] - 1e-9 else "m" for f in JF)


def table():
    secs = seconds()
    c = fur("ttc")
    print("Console LightX2V (ttc-s44/42/43), fur window: frame 0 %.2f, frames 8/24/120 %.2f / %.2f / %.2f"
          % (c[0], c[8], c[24], c[120]))
    for s, det, _ in arm_rows("pffur", "ttc"):
        print("  seed %s: %.2f / %.2f / %.2f" % (s, det[8], det[24], det[120]))
    print("line: %.2f / %.2f / %.2f at frames 8 / 24 / 120 (Console's row less 0.3)" % (LINE[8], LINE[24], LINE[120]))
    head = "%-10s %4s  %4s %4s %4s %s %6s | %4s %4s %4s %s | %-17s %6s  %s" % (
        "arm", "f0", "f8", "f24", "f120", "raw", "lift", "f8", "f24", "f120", "shp", "flicker vs served", "dn+dec", "result")
    best = {}
    for group in ("old Eros", "ErosMax"):
        print()
        print("-- %s: raw export | sharpened export (a measure) | flicker (task 1333) | seconds --" % group)
        print(head)
        base = fur("%s-ex4fl-10-%s" % SERVED[group])
        bfl = flick16("%s-ex4fl-10-%s" % SERVED[group])
        for g, label, arm, what in ARMS:
            if g != group:
                continue
            stem = "%s-ex4fl-10-%s" % (label, arm)
            raw, shp, fl = fur(stem), fur(stem, ".sharp"), flick16(stem)
            if not raw or not shp or fl is None:
                print("%-10s no fur row" % (label + " " + arm))
                continue
            vr, vs = verdict(raw), verdict(shp)
            lift = mean([raw[f] - base[f] for f in JF])
            is_base = (label, arm) == SERVED[group]
            over = (not is_base) and (fl / bfl - 1.0) >= FLICKER_STEP
            if vr == "PPP":
                res = "miss: flicker over served" if over else "numbers reached: the crop look decides"
            elif vs == "PPP":
                res = "miss (reaches the line only with the sharpen)"
            else:
                res = "miss"
            flt = "%.3f   served   " % fl if is_base else "%.3f %+5.1f%%%s" % (fl, (fl / bfl - 1) * 100, " over" if over else "     ")
            sec = secs.get((label, arm), (None, None))[0]
            print("%-10s %4.2f  %4.2f %4.2f %4.2f %s %+6.2f | %4.2f %4.2f %4.2f %s | %s %6s  %s; %s" % (
                label + " " + arm, raw[0], raw[8], raw[24], raw[120], vr, lift, shp[8], shp[24], shp[120], vs, flt,
                "%.2f" % sec if sec is not None else "-", res, what))
            if not is_base and (group not in best or lift > best[group][1]):
                best[group] = (label + " " + arm, lift, raw, sec, fl / bfl - 1)
        for stem, what in CHAT + MORE_CHAT:
            if (group == "old Eros") != (stem in ("soe", "oe4", "oe")):
                continue
            raw = fur(stem)
            if raw:
                print("%-10s %4.2f  %4.2f %4.2f %4.2f %s        | %s (not an arm of task 1315; its own export)" % (
                    stem, raw[0], raw[8], raw[24], raw[120], verdict(raw), what))
    print()
    for group in ("old Eros", "ErosMax"):
        b = fur("%s-ex4fl-10-%s" % SERVED[group])
        if group not in best:
            print("%s: rows not read yet" % group)
            continue
        n, lift, raw, sec, dfl = best[group]
        print("%s: served %.2f / %.2f / %.2f; largest lift %s at %.2f / %.2f / %.2f (%+.2f mean of the three frames, "
              "flicker %+.1f%%, %s s); short of the line by %.2f / %.2f / %.2f"
              % (group, b[8], b[24], b[120], n, raw[8], raw[24], raw[120], lift, dfl * 100,
                 "%.2f" % sec if sec is not None else "-", LINE[8] - raw[8], LINE[24] - raw[24], LINE[120] - raw[120]))


def byframe():
    print("%-22s" % "raw export, fur window" + " ".join("%5d" % f for f in BYFRAME))
    rows = [("Console mean", fur("ttc"))]
    rows += [("Console seed %s" % s, det) for s, det, _ in arm_rows("pffur", "ttc")]
    names = dict(((label, arm), what) for _, label, arm, what in ARMS)
    for label, arm in NAMED:
        rows.append(("%s %s" % (label, arm), fur("%s-ex4fl-10-%s" % (label, arm))))
    for name, det in rows:
        if det:
            print("%-22s" % name + " ".join("%5.2f" % det[f] for f in BYFRAME))
    print("arms: " + "; ".join("%s %s = %s" % (label, arm, names[(label, arm)]) for label, arm in NAMED))


def seeds():
    for label, arm in [("ttc", "")] + NAMED:
        stem = "ttc" if label == "ttc" else "%s-ex4fl-10-%s" % (label, arm)
        for suffix in ("",) if label == "ttc" else ("", ".sharp"):
            rows = arm_rows("pffur", stem, suffix)
            print("%-9s %-6s " % ((label + " " + arm).strip(), suffix.strip(".") or "raw") + "  ".join(
                "s%s %.2f/%.2f/%.2f" % (s, det[8], det[24], det[120]) for s, det, _ in rows))


if __name__ == "__main__":
    {"table": table, "byframe": byframe, "seeds": seeds}[sys.argv[1] if len(sys.argv) > 1 else "table"]()
