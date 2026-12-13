#!/usr/bin/env python3
"""task 1758: the table of the wider scorer trial from out/{cpu-run1,tt-run1,tt-run2}.json (model-free).
  table1758.py [--write]   prints the table; --write also puts it in /home/smarton/fasth3/data/scorer-wide/table.txt
                           and tt-project/t1758/table.txt
The header line follows the order's rule (message id 5239): every dimension inside the pull request's tolerance on all
four clips -> the device backend may score wide sweeps and first reads; else the miss is named and scoring stays on CPU."""
import glob
import json
import os
import re
import sys

O = "/home/smarton/fasth3/data/scorer-wide"
K = os.path.dirname(os.path.abspath(__file__))
DIMS = ["subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness", "dynamic_degree"]
SHORT = {"subject_consistency": "subject", "background_consistency": "background", "imaging_quality": "imaging",
         "motion_smoothness": "motion", "dynamic_degree": "dynamic"}
TOL = {"subject_consistency": 0.003, "background_consistency": 0.004, "motion_smoothness": 0.002, "dynamic_degree": 0.0, "imaging_quality": 0.002}
CLIPS = {
    "a": "camera motion: Flash stock, 6 forwards, text, seed 44, 1344x768, 243 frames, rendered on yyz2-c21u08 (task 1700): fl1700a-stock-mos-n243-fx-t-s44-raw.mp4",
    "b": "start picture: LightX2V as served, 4 forwards, hedgehog start picture, seed 44, 1344x768, 243 frames, yyz2-c21u08 (task 1712): t1712lx-served-lex4s-n243-f4-a-s44.mp4",
    "c": "first+last: Flash as served, 6 forwards, first+last pictures, seed 44, 1344x768, 243 frames, yyz2-c21u08 (task 1712): t1712fl-served-ex4s-n243-f6-e-s44.mp4",
    "d": "Console: TT Console LightX2V, text, seed 44, as delivered (1344x768, 243 frames; task 1745's set): ttc-lx-mos-t-s44.mp4",
}
# our own CPU VBench (fasth3-score, VBench 0.1.5) where on record; b and c: scored on task 1712's crf-17 encode of the
# same frames, not on this export file
OURS = {
    "a": {"subject_consistency": 0.8515, "background_consistency": 0.9204, "imaging_quality": 0.6986, "motion_smoothness": 0.9858, "dynamic_degree": 1.0},
    "b": {"subject_consistency": 0.9792, "background_consistency": 0.9819, "imaging_quality": 0.7862},
    "c": {"subject_consistency": 0.9739, "background_consistency": 0.9849, "imaging_quality": 0.7826},
    "d": {"subject_consistency": 0.8965, "background_consistency": 0.9176, "imaging_quality": 0.6527, "motion_smoothness": 0.9851, "dynamic_degree": 1.0},
}
try:
    with open(os.path.join(K, "ours.json")) as fh:
        for t, dd in json.load(fh).items():
            OURS.setdefault(t, {}).update(dd)
except OSError:
    pass


def load(name):
    p = os.path.join(O, "out", name)
    if not os.path.exists(p):
        return {"clips": {}, "calls": []}
    with open(p) as fh:
        return json.load(fh)


def val(rec, tag, d):
    c = rec["clips"].get(tag)
    return None if not c else c["dims"].get(d, {}).get("value")


def f(x, n=6):
    return "-" if x is None else "%.*f" % (n, x)


def sub(a, b):
    return None if a is None or b is None else a - b


def main():
    cpu, t1, t2 = load("cpu-run1.json"), load("tt-run1.json"), load("tt-run2.json")
    out, misses, missing = [], [], []
    rows = []
    for tag in "abcd":
        for d in DIMS:
            c, a, b = val(cpu, tag, d), val(t1, tag, d), val(t2, tag, d)
            d1, d2, rr = sub(a, c), sub(b, c), sub(b, a)
            if c is None or a is None or b is None:
                state = "no value"
                missing.append("%s %s (%s)" % (tag, SHORT[d], ", ".join(n for n, x in (("CPU", c), ("device run 1", a), ("device run 2", b)) if x is None)))
            else:
                worst = max(abs(d1), abs(d2))
                state = "inside" if worst <= TOL[d] + 1e-12 else "OUTSIDE"
                if state == "OUTSIDE":
                    misses.append("clip %s %s: device minus CPU %+.6f (run 1) %+.6f (run 2) against a tolerance of %s" % (tag, SHORT[d], d1, d2, TOL[d]))
            rows.append(" | ".join([tag, SHORT[d], f(c), f(a), f(b), "-" if d1 is None else "%+.6f" % d1, "-" if d2 is None else "%+.6f" % d2,
                                    "-" if rr is None else "%+.1e" % rr, str(TOL[d]), state, f(OURS.get(tag, {}).get(d), 6)]))
    if missing:
        head = "NOT COMPLETE: no value for %s. No reading yet: our scoring stays on CPU." % "; ".join(missing)
    elif misses:
        head = "OUTSIDE the pull request's tolerance: %s. Our scoring stays on CPU." % "; ".join(misses)
    else:
        head = ("device backend: wide sweeps and first reads; CPU scoring: any line within 0.002 of its bar and every figure on a page against Console "
                "(all 5 dimensions inside the pull request's tolerance on all four clips, device run 1 and run 2)")
    out.append(head)
    out.append("")
    out.append("Wider trial of the VBench scorer of https://github.com/tenstorrent/tt-metal/pull/68772 (head c75cccda0748, code unchanged), task 1758.")
    out.append("Both backends on yyz2-c21u08; device backend on the pull-request head's build (key 70b419353142) staged in /mnt/raid/smarton/fasth3-c21u08/t1758.")
    for tag in "abcd":
        out.append("clip %s = %s" % (tag, CLIPS[tag]))
    out.append("")
    out.append("clip | dimension | CPU | device run 1 | device run 2 | run 1 - CPU | run 2 - CPU | run 2 - run 1 | tolerance | inside? | our own CPU VBench")
    out.extend(rows)
    out.append("our own CPU VBench: fasth3-score (VBench 0.1.5); for b and c it was scored on task 1712's crf-17 encode of the same frames, not on this export file.")
    out.append("")
    out.append("Seconds a clip (the scorer's own; metric seconds from its timings, wall = the whole score() call; residue = wall - sum of the five)")
    out.append("backend run | clip | nth clip of its process | wall s | subject | background | imaging | motion | dynamic | residue s | 1-min load start-end")
    for name, rec in (("CPU 1", cpu), ("device 1", t1), ("device 2", t2)):
        for tag in "abcd":
            c = rec["clips"].get(tag)
            if not c:
                out.append("%s | %s | not run" % (name, tag))
                continue
            ms = [c["dims"].get(d, {}).get("metric_s") for d in DIMS]
            res = c["wall_s"] - sum(x or 0.0 for x in ms)
            out.append(" | ".join([name, tag, str(c.get("nth_in_process")), "%.1f" % c["wall_s"]] + ["-" if x is None else "%.1f" % x for x in ms]
                                  + ["%.1f" % res, "%.1f-%.1f" % (c.get("load1_start", -1), c.get("load1_end", -1))])
                       + ("" if c.get("mode") == "one call" else " | " + str(c.get("mode"))))
    out.append("")
    out.append("Processes (model loads apart; reconcile: process wall = loads + clips + rest, rest = imports, mesh open, checkpoints)")
    out.append("backend run | pid | start | clips | process wall s | load wall s (by dimension) | clips wall s | rest s | close s | mesh | threads | torch | ended")
    for name, rec in (("CPU 1", cpu), ("device 1", t1), ("device 2", t2)):
        for c in rec["calls"]:
            cw = sum(rec["clips"][t]["wall_s"] for t in c.get("clips", []) if t in rec["clips"] and rec["clips"][t].get("pid") == c.get("pid"))
            lw = c.get("load_wall_s")
            rest = None if lw is None or c.get("wall_s") is None else c["wall_s"] - lw - cw
            lb = c.get("load_wall_by_dim", {})
            out.append(" | ".join([name, str(c.get("pid")), str(c.get("start")), ",".join(c.get("clips", [])) or "-", f(c.get("wall_s"), 1),
                                   "%s (%s)" % (f(lw, 1), " ".join("%s %.1f" % (SHORT[d], lb[d]) for d in DIMS if d in lb)), "%.1f" % cw, f(rest, 1),
                                   f(c.get("close_s"), 1), json.dumps(c.get("mesh", "-")), str(c.get("torch_threads", "-")), str(c.get("torch", "-")),
                                   "stopped: %s" % c["stopped"] if c.get("stopped") else ("FAILED: %s" % c["failed"].strip().splitlines()[-1][:200] if c.get("failed") else "done")]))
    for name, rec in (("device run 1", t1), ("device run 2", t2)):
        n = len([c for c in rec["calls"] if c.get("clips")])
        if n > 1:
            out.append("%s was split over %d processes (a job stopped on time and was sent again)." % (name, n))
    # box seconds of each device job, from the chain's logs
    js = []
    for p in sorted(glob.glob(os.path.join(K, "chain", "tt*-*.log"))):
        with open(p, errors="replace") as fh:
            m = re.findall(r"ended rc (\d+) after (\d+) s", fh.read())
        if m:
            js.append("%s: rc %s, %s s" % (os.path.basename(p)[:-4], m[-1][0], m[-1][1]))
    if js:
        out.append("Device jobs on the box (whole job, lock held): " + "; ".join(js))
    # dynamic degree: the flow magnitudes behind it
    out.append("")
    out.append("Dynamic degree, the flow magnitudes behind it (pairs of frames): clip | n | CPU min..max | largest |device run 1 - CPU| | largest |run 2 - run 1|")
    for tag in "abcd":
        fc = (cpu["clips"].get(tag) or {}).get("flow_magnitudes")
        f1 = (t1["clips"].get(tag) or {}).get("flow_magnitudes")
        f2 = (t2["clips"].get(tag) or {}).get("flow_magnitudes")
        if not fc:
            out.append("%s | no CPU magnitudes" % tag)
            continue
        d1 = "-" if not f1 or len(f1) != len(fc) else "%.4f" % max(abs(x - y) for x, y in zip(f1, fc))
        d2 = "-" if not f1 or not f2 or len(f1) != len(f2) else "%.4f" % max(abs(x - y) for x, y in zip(f1, f2))
        # VBench's rule (dynamic_degree.py): a pair counts when its magnitude is over 6.0 * min(h, w) / 256 (18.0 at
        # 768), and the clip scores 1 when round(4 * n / 16) pairs count (20 of 80)
        thr, need = 6.0 * 768 / 256.0, round(4 * len(fc) / 16.0)
        over = " / ".join("-" if not f else str(sum(x > thr for x in f)) for f in (fc, f1, f2))
        out.append("%s | %d | %.3f..%.3f | %s | %s | pairs over %.1f, CPU / device 1 / device 2: %s (1.0 needs %d)"
                   % (tag, len(fc), min(fc), max(fc), d1, d2, thr, over, need))
    text = "\n".join(out) + "\n"
    sys.stdout.write(text)
    if "--write" in sys.argv:
        for p in (os.path.join(O, "table.txt"), os.path.join(K, "table.txt")):
            with open(p + ".tmp", "w") as fh:
                fh.write(text)
            os.replace(p + ".tmp", p)
    return 0 if not missing else 3


if __name__ == "__main__":
    sys.exit(main())
