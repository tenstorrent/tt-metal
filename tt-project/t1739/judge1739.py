#!/usr/bin/env python3
"""judge1739.py: prints the figures the verdicts of task 1739 need, from measure files only (no clip is opened).
Line C against TT Console LightX2V: seeds 42-44 are task 1745's files (console-lines/measures), seeds 45-47 this
task's (measures/console). Reading as t1745/table1745.py c_line: ratio_own over 1.10 worse, under 0.91 better, else
level; mean static_frac under 0.7 of Console's is worse. Given per seed and on the mean of the seeds that read."""
import glob, json, os, statistics

D = "/home/smarton/fasth3/data/t1739"; M = D + "/measures"; K5 = "/home/smarton/fasth3/data/console-lines/measures"


def rows(p):
    out = []
    try:
        with open(p) as f:
            for l in f:
                if l.strip():
                    out.append(json.loads(l))
    except (OSError, ValueError):
        pass
    return out


def rd(x):
    return "worse" if x > 1.10 else ("better" if x < 0.91 else "level")


def line(r):
    a = r.get("arm") or {}; d = r.get("dense") or {}
    if not r.get("valid") or r.get("ratio_own") is None:
        return None, "does not read (valid %s, camera %s / %s px a frame, static_frac %s / %s, still area %s / %s)" % (
            r.get("valid"), a.get("cam_px"), d.get("cam_px"), a.get("static_frac"), d.get("static_frac"), a.get("mask_frac"), d.get("mask_frac"))
    return r["ratio_own"], "ratio_own %.3f %s | static_frac %s against %s | camera %s / %s px a frame | swim %s against %s" % (
        r["ratio_own"], rd(r["ratio_own"]), a.get("static_frac"), d.get("static_frac"), a.get("cam_px"), d.get("cam_px"),
        (a.get("own") or {}).get("swim_mean", a.get("swim_mean")), d.get("swim_mean"))


print("== line C against TT Console LightX2V (the row's clip over Console's clip of the same prompt and seed)")
# name, label at seeds 42-44 (task 1745), label at seeds 45-47 (this task)
for name, l5, l9 in (("HyperFlow 8 text", "hft", "hft"), ("LightX2V text", "lxt", "lxt"),
                     ("Flash text as served (42-44: task 1712's clips)", "flt", "stockt"),
                     ("Flash text stock twin (42-44: task 1736's clips)", "stockt", "stockt"),
                     ("Flash text arm sol5d1", "sol5d1t", "sol5d1t")):
    print("  " + name)
    ok, sa, sd, over, no = [], [], [], [], []
    for s in range(42, 48):
        p = "%s/bg-%s-vs-ttc-s%d.jsonl" % ((K5, l5, s) if s <= 44 else (M + "/console", l9, s))
        src = "t1745" if s <= 44 else "t1739"
        r = rows(p)
        if not r:
            print("    s%d no file [%s]" % (s, src)); no.append(s); continue
        x, txt = line(r[0])
        print("    s%d %s [%s]" % (s, txt, src))
        if x is None:
            no.append(s); continue
        ok.append((s, x)); sa.append((r[0].get("arm") or {}).get("static_frac") or 0); sd.append((r[0].get("dense") or {}).get("static_frac") or 0)
        if x > 1.5:
            over.append(s)
    if ok:
        v = [x for _, x in ok]; mean = statistics.mean(v); reading = rd(mean)
        if statistics.mean(sd) and statistics.mean(sa) < 0.7 * statistics.mean(sd):
            reading = "worse (static_frac)"
        per = {k: sum(1 for x in v if rd(x) == k) for k in ("better", "level", "worse")}
        print("    -> %d of 6 seeds read (not: %s); mean %.2f %s; median %.2f; per seed %s; static_frac mean %.3f against Console's %.3f; seeds over 1.5: %s" % (
            len(ok), no or "none", mean, reading, statistics.median(v), per, statistics.mean(sa), statistics.mean(sd), over or "none"))
    else:
        print("    -> no seed reads")
    for s in (44,):
        r = rows("%s/console/bg-%s-vs-ttc-s%d.jsonl" % (M, l9, s))
        if r:
            print("    cross-check, this task's seed-%d clip: %s" % (s, line(r[0])[1]))

print("== background: the arm over its stock twin of the same noise (bgstab pairs, stock as the reference)")
for s in range(42, 48):
    for src, p in (("t1745", "%s/bg-sol5d1t-vs-stockt-s%d.jsonl" % (K5, s)), ("t1739", "%s/console/bg-sol5d1t-vs-stockt-s%d.jsonl" % (M, s))):
        for r in rows(p):
            print("  s%d %s [%s]" % (s, line(r)[1], src))

print("== line C by the rule's own reference (this task's HyperFlow 8 text clip of the same seed)")
for lab in ("flt", "lxt"):
    for r in rows("%s/bg-%s.jsonl" % (M, lab)):
        print("  %s %s" % (r.get("label"), line(r)[1]))

print("== the clip's own still area (bgstab --one): swim_mean, p95, camera, still area")
for p in sorted(glob.glob(M + "/bg-one-*-t-s4*.jsonl")):
    for r in rows(p):
        print("  %-12s valid %s swim %s p95 %s cam %s px mask %s" % (os.path.basename(p)[7:-6], r.get("valid"), r.get("swim_mean"), r.get("swim_p95"), r.get("cam_px"), r.get("mask_frac")))

print("== PSNR / PCC of the arm against its stock twin (full frames)")
for r in rows(M + "/psnr-fa-vs-fl.jsonl"):
    print("  " + json.dumps(r))

print("== VBench (fasth3-score on a Beanfield CPU host)")
for p in sorted(glob.glob(D + "/vb/*.log")):
    try:
        for l in open(p, errors="replace"):
            if l.startswith("VB "):
                v = json.loads(l[3:])
                print("  %-40s subject %.4f background %.4f imaging %.4f" % (v.get("tag"), v.get("subject_consistency", float("nan")), v.get("background_consistency", float("nan")), v.get("imaging_quality", float("nan"))))
    except (OSError, ValueError):
        print("  %s unreadable" % os.path.basename(p))

print("== seconds per clip as rendered (timed clips; never a served speed for the arm)")
for m in ("hf", "lx", "fl", "fa"):
    for r in rows("%s/outB/%s/results.jsonl" % (D, m)):
        if not r.get("clip") or r.get("warm_up_clip") or r.get("call_s") is None:
            continue
        mk = r.get("marks") or {}
        den = round(mk.get("denoising:end", 0) - mk.get("denoising:start", 0), 3) if mk else None
        print("  %-36s %.3f s (denoise %s) | rows %s padded %s bucket %s | sol %s | load1 %.1f | tree %s" % (
            r["clip"], r["call_s"], den, r.get("rows"), r.get("padded"), r.get("bucket"), r.get("sol_schedule"),
            (r.get("host") or {}).get("load1") or -1, str(r.get("overlay_commit"))[:12]))

print("== pairs folder")
for p in sorted(glob.glob(D + "/pairs/*.mp4")):
    print("  %s %d bytes" % (p, os.path.getsize(p)))
for n in ("chainF/DONE", "chainF/REFL_DONE", "chainF/REFL_FAILED", "chainF/FAILED", "chainF/STOPPED", "SCOREF_RC"):
    p = D + "/" + n
    print("  %s: %s" % (n, open(p).read().strip()[:120] if os.path.exists(p) else "absent"))
