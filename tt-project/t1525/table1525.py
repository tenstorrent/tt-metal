#!/usr/bin/env python3
"""table1525.py: the per-seed table of task 1525 from the files the post step wrote. No measure is made here.
Reads post-sc1/tmp/bg.jsonl (the tool on the mp4 export, the reading RULE-1509 was written on), tmp/bg-y.jsonl (the same
tool on the lossless frames' luma), SAME.txt, check/flow.json (frame-by-frame reading, when there), vb/*.log (VBench rows,
when there) and the clip records; applies RULE-1509 with SCENE-1525's readings as written and prints the table as text.
  table1525.py <post dir> <out dir of the renders>  > TABLE.txt
"""
import glob
import json
import os
import statistics as st
import sys

POST, OUT = sys.argv[1], sys.argv[2]
SEEDS = (43, 44, 45)
ARMS = {"O": "flashob1", "S": "flashsb1", "O2": "flasho2b1"}
BG_M, SW_M = 0.004, 0.10


def rows(name):
    p = os.path.join(POST, "tmp", name)
    return {r["label"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def vb(arm, seed):
    p = os.path.join(POST, "vb", "flash%s-sc1s-n243-f6-t-s%d.log" % (arm, seed))
    if os.path.exists(p):
        for line in open(p, errors="replace"):
            if line.startswith("VB "):
                return json.loads(line[3:])
    return None


def counts(r):
    return bool(r and r["valid"] and r["dense"]["valid"] and r["arm"]["valid"] and min(r["dense"]["cam_px"], r["arm"]["cam_px"]) >= 0.5
                and max(r["dense"]["cam_px"], r["arm"]["cam_px"]) <= 3 * min(r["dense"]["cam_px"], r["arm"]["cam_px"]))


def verdict(per):
    """per: seed -> (dS, d2, rS, r2) on the decision seeds; RULE-1509's three verdicts as written."""
    if len(per) < 2:
        return "NOT DECIDED (the scene does not count: under 2 seeds read valid)"
    if any(v[0] is None for v in per.values()):
        return None
    if all(dS < d2 - BG_M and rS > r2 + SW_M for dS, d2, rS, r2 in per.values()):
        return "THE DEFAULTS ARE THE CAUSE"
    if all(dS >= d2 - BG_M and rS <= r2 + SW_M for dS, d2, rS, r2 in per.values()) and any(d2 < -BG_M or r2 > 1 + SW_M for _, d2, _, r2 in per.values()):
        return "SCENE DIVERGENCE"
    return "NOT DECIDED"


def main():
    ex, yp = rows("bg.jsonl"), rows("bg-y.jsonl")
    fp = os.path.join(POST, "check", "flow.json")
    flow = json.load(open(fp)) if os.path.exists(fp) else {}
    w = print
    w("Task 1525: HyperFlow Flash, text request, 10 s 1344x768, 243 frames, 6 forwards; a brick wall with posters under a slow sideways pan")
    w("Arms from the same start noise per seed: O = every speed default off (dense); S = speed defaults on; O2 = a second dense render (padded lengths)")
    w("")
    w("1. Swim ratio against O (ratio_own of t990/bgstab.py; frame pairs 12 apart, 58 pairs a clip)")
    w("%-5s %-8s | %-21s | %-21s | %-17s | %-13s | %s" % ("seed", "arm", "mp4 export (rule)", "lossless luma", "median of pairs", "pairs > 1 px", "static share O/arm"))
    for s in SEEDS:
        for a in ("S", "O2"):
            k = "s%d-%svO" % (s, a)
            e, y = ex.get(k), yp.get(k)
            med = ["%.3f" % (st.median(r["arm"]["series"]) / st.median(r["dense"]["series"])) if r else "-" for r in (e, y)]
            big = ["%d" % sum(v > 1 for v in r["arm"]["series"]) if r else "-" for r in (e, y)]
            w("%-5d %-8s | %-21s | %-21s | %-17s | %-13s | %s" % (
                s, a + " / O",
                "%.3f (%.3f / %.3f)" % (e["ratio_own"], e["arm"]["own"]["swim_mean"], e["dense"]["swim_mean"]) if e else "-",
                "%.3f (%.3f / %.3f)" % (y["ratio_own"], y["arm"]["own"]["swim_mean"], y["dense"]["swim_mean"]) if y else "-",
                " / ".join(med), " / ".join(big),
                "%.3f / %.3f%s" % (e["dense"]["static_frac"], e["arm"]["static_frac"], "" if counts(e) else "  (does not count)") if e else "-"))
    w("   in brackets: swim of the arm / of O, px a frame. median of pairs, pairs > 1 px: export / lossless luma; an extra reading, not a verdict.")
    if flow:
        w("")
        w("2. Frame-by-frame reading (t1525/flow1525.py: flow from each frame to the next, camera fitted and taken out; an extra reading, not a verdict)")
        w("%-5s %-8s | %-28s | %s" % ("seed", "arm", "ratio (arm / O, px a frame)", "frames 180-226 (arm / O)"))
        for s in SEEDS:
            o = flow.get("O%d" % s)
            for a, lab in (("S", "S%d" % s), ("O2", "O2%d" % s)):
                f = flow.get(lab)
                if o and f:
                    mo, mf = st.mean(o["swim1"]), st.mean(f["swim1"])
                    to, tf = st.mean(o["swim1"][179:226]), st.mean(f["swim1"][179:226])
                    w("%-5d %-8s | %-28s | %.3f (%.3f / %.3f)" % (s, a + " / O", "%.3f (%.3f / %.3f)" % (mf / mo, mf, mo), tf / to, tf, to))
    w("")
    w("3. VBench (fasth3-score; background_consistency decides, the two others are read only)")
    per = {"export": {}, "lossless": {}}
    have_vb = True
    for s in SEEDS:
        v = {a: vb(a, s) for a in ARMS}
        have_vb &= all(v.values())
        dS = v["S"]["background_consistency"] - v["O"]["background_consistency"] if v["S"] and v["O"] else None
        d2 = v["O2"]["background_consistency"] - v["O"]["background_consistency"] if v["O2"] and v["O"] else None
        for a in ARMS:
            w("%-5d %-3s %s" % (s, a, "background %.4f  subject %.4f  imaging %.4f" % (v[a]["background_consistency"], v[a]["subject_consistency"], v[a]["imaging_quality"]) if v[a] else "not scored yet"))
        for name, tab in (("export", ex), ("lossless", yp)):
            rs, r2 = tab.get("s%d-SvO" % s), tab.get("s%d-O2vO" % s)
            if counts(rs) and counts(r2):
                per[name][s] = (dS, d2, rs["ratio_own"], r2["ratio_own"])
    w("")
    w("4. RULE-1509 by seed (margins: background 0.004, swim 0.10), on the export reading, the lossless-luma reading beside it")
    for s in SEEDS:
        for name in ("export", "lossless"):
            if s not in per[name]:
                w("%-5d %-9s not a decision seed (a swim row does not read valid)" % (s, name))
                continue
            dS, d2, rS, r2 = per[name][s]
            bgleg = "background rows not scored yet" if dS is None else "dS %+.4f, d2 %+.4f: dS %s d2 - 0.004" % (dS, d2, "<" if dS < d2 - BG_M else ">=")
            w("%-5d %-9s rS %.3f, r2 %.3f: rS %s r2 + 0.10; O2 against O %s the swim margin; %s" % (
                s, name, rS, r2, ">" if rS > r2 + SW_M else "<=", "over" if r2 > 1 + SW_M else "inside", bgleg))
    w("")
    for name in ("export", "lossless"):
        v = verdict(per[name])
        if v is None:
            prs = list(per[name].values())
            scored = [r for r in prs if r[0] is not None]
            no_cause = any(rS <= r2 + SW_M for _, _, rS, r2 in prs) or any(dS >= d2 - BG_M for dS, d2, _, _ in scored)
            no_div = any(rS > r2 + SW_M for _, _, rS, r2 in prs) or any(dS < d2 - BG_M for dS, d2, _, _ in scored)
            if no_cause and no_div:
                w("VERDICT by RULE-1509 (%s reading): NOT DECIDED (fixed by the %d of %d decision seeds whose background rows are scored: the row still missing cannot change it)" % (name, len(scored), len(per[name])))
                continue
            sw_cause = all(rS > r2 + SW_M for _, _, rS, r2 in per[name].values())
            sw_div = all(rS <= r2 + SW_M for _, _, rS, r2 in per[name].values())
            v = "waits on the VBench background rows; swim legs alone: %s" % (
                "the cause leg holds at every seed" if sw_cause else "the cause leg fails at every seed (S is no further from O than O2 is), so the verdict is SCENE DIVERGENCE or NOT DECIDED" if sw_div else "the seeds disagree, so the verdict is NOT DECIDED whatever the background rows read")
        w("VERDICT by RULE-1509 (%s reading): %s" % (name, v))
    w("Sheet's rule for S against O (its own line, not a verdict of RULE-1509; outside when ratio_own - 1 is over 0.3 or S keeps under 0.7 of O's static share):")
    for s in SEEDS:
        for a in ("S", "O2"):
            e = ex.get("s%d-%svO" % (s, a))
            if e:
                out = e["ratio_own"] - 1 > 0.3 or e["arm"]["static_frac"] < 0.7 * e["dense"]["static_frac"]
                w("  seed %d %-2s against O: %s (ratio_own %.3f)" % (s, a, "outside" if out else "inside", e["ratio_own"]))
    w("")
    w("5. Do the renders differ at all (lossless frames)")
    p = os.path.join(POST, "SAME.txt")
    if os.path.exists(p):
        for line in open(p):
            w("  " + line.rstrip())
    w("")
    w("6. Seconds per clip on the device box (the render call, from the clip records; each job's warm-up clip left out)")
    for a, d in ARMS.items():
        got = []
        for s in SEEDS:
            f = glob.glob(os.path.join(OUT, d, "flash%s-sc1s-n243-f6-t-s%d.json" % (a, s)))
            if f:
                j = json.load(open(f[0]))
                got.append("seed %d %.2f s (job %s)" % (s, j["call_s"], j["job"]))
        w("  %-2s %s" % (a, "; ".join(got)))


main()
