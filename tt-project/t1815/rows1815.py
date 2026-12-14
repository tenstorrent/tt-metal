#!/usr/bin/env python3
"""t1815 rows: formats only (stdlib). Part 1: seconds per clip from the job's records.
rows1815.py seconds OUT_DIR  -> prints the seconds lines; the other parts are added by rows1815b.py"""
import json, os, statistics as st, sys

LT = "t1815-served"
KINDS = (("text", "st1s-n243-f4-t-s%d-d3"), ("first+last", "ex4s-n243-f4-e-s%d-d3"))
SEEDS = (42, 43, 44)
TARGET = 8.0


def rec(d, tok):
    return json.load(open(os.path.join(d, "%s-%s.json" % (LT, tok))))


def split(r):
    m, fs, se = r["marks"], r["forward_start_t"], r["step_t"]
    fw = [round(e - s, 3) for s, e in zip(fs, se)]
    gaps = [round(fs[i + 1] - se[i], 3) for i in range(len(fs) - 1)]
    p = {
        "call": r["call_s"],
        "forwards": fw,
        "encode": round(m["encoder:end"] - m["encoder:start"], 3),
        "setup": round(fs[0] - m["denoising:start"], 3),
        "between": gaps,
        "after": round(m["denoising:end"] - se[-1], 3),
        "audio": round(m["audio:end"] - m["audio:start"], 3),
        "decode": round(m["vae:end"] - m["vae:start"], 3),
        "pre": round(m["denoising:start"] - m["encoder:end"], 3),
    }
    dp = r.get("decode_profile") or {}
    p["decode_device"] = round(dp.get("device", 0), 3)
    p["decode_join"] = round(dp.get("readback", 0) + dp.get("blend", 0) + dp.get("stitch", 0), 3)
    known = sum(fw) + p["encode"] + p["setup"] + sum(gaps) + p["after"] + p["audio"] + p["decode"] + p["pre"]
    p["other"] = round(p["call"] - known, 3)
    p["load1"] = round(r["host"]["load1"], 1)
    p["padded"], p["rows"] = r["padded"], r["rows"]
    p["stages"] = [(s[1], s[3]) for s in r["sdpa_stages"]]
    p["dense"] = r.get("sol_dense_set")
    p["ok"] = bool(r.get("sdpa_arm_ok")) and bool(r.get("sol_dense_ok")) and not r.get("warm_up_clip")
    p["lowres"] = r.get("lowres_clip")
    p["packed"] = r.get("packed")
    p["export"] = r.get("export_s")
    return p


def seconds(d):
    out, L = {}, []
    for kind, pat in KINDS:
        for arm, suf in (("twin", ""), ("arm", "-r")):
            ps = [split(rec(d, pat % s + suf)) for s in SEEDS]
            out[kind, arm] = ps
            for s, p in zip(SEEDS, ps):
                f = " ".join("%.2f" % x for x in p["forwards"])
                L.append(
                    "%s | %s s%d | %.2f s (to 8.0: %+.2f) | forwards %s = %.2f | encode %.2f before %.2f set-up %.2f between %s | after %.2f audio %.2f | video decode %.2f (device %.2f, readback + joining %.2f) | other %+.2f | padded %s | stages (padded rows, steps) %s | all dense %s | load1 %.1f | checks ok %s"
                    % (arm, kind, s, p["call"], p["call"] - TARGET, f, sum(p["forwards"]), p["encode"], p["pre"], p["setup"],
                       "+".join("%.2f" % g for g in p["between"]), p["after"], p["audio"], p["decode"], p["decode_device"], p["decode_join"],
                       p["other"], p["padded"], p["stages"], all(p["dense"] or [False]), p["load1"], p["ok"]))
    S = []
    for kind, _ in KINDS:
        t, a = out[kind, "twin"], out[kind, "arm"]
        mt, ma = st.median(p["call"] for p in t), st.median(p["call"] for p in a)
        S.append("%s | twin %s median %.2f s (to 8.0: %+.2f) | arm %s median %.2f s (to 8.0: %+.2f) | saved %.2f s (per seed %s) | load1 twin %s arm %s"
                 % (kind, " ".join("%.2f" % p["call"] for p in t), mt, mt - TARGET, " ".join("%.2f" % p["call"] for p in a), ma, ma - TARGET, mt - ma,
                    " ".join("%.2f" % (x["call"] - y["call"]) for x, y in zip(t, a)),
                    "-".join("%.1f" % v for v in (min(p["load1"] for p in t), max(p["load1"] for p in t))),
                    "-".join("%.1f" % v for v in (min(p["load1"] for p in a), max(p["load1"] for p in a)))))
        for arm, ps in (("twin", t), ("arm", a)):
            mean = lambda k: sum(p[k] for p in ps) / len(ps)
            n = len(ps[0]["forwards"])
            full = [sum(p["forwards"][1:]) / (n - 1) for p in ps]
            first = [p["forwards"][0] for p in ps]
            mf, m1 = sum(full) / 3, sum(first) / 3
            btw = sum(sum(p["between"]) for p in ps) / 3
            parts = m1 + (n - 1) * mf + mean("encode") + mean("pre") + mean("setup") + btw + mean("after") + mean("audio") + mean("decode")
            S.append("reconcile %s | %s (mean of 3 clips, seconds): first forward %.3f + full-size forwards %d x %.3f = %.3f + encode %.3f + before the loop %.3f + set-up %.3f + between forwards %.3f + after the last forward %.3f + audio decode %.3f + video decode %.3f = %.3f | whole clip %.3f | residue %+.3f (time between the marks)"
                     % (arm, kind, m1, n - 1, mf, (n - 1) * mf, mean("encode"), mean("pre"), mean("setup"), btw, mean("after"), mean("audio"), mean("decode"), parts, mean("call"), mean("call") - parts))
    return out, L, S


if __name__ == "__main__" and sys.argv[1] == "seconds":
    o, L, S = seconds(sys.argv[2])
    print("\n".join(L)); print("\n".join(S))


# ---- part 2: picture rows from the box's reads (reads.json of read1815.py, bg.jsonl of bgstab.py) ----
CONSOLE_TEXT = {42: 0.0367, 43: 0.0282, 44: None}  # Console LightX2V, st1, crf 23, still-area flicker (own mask)
CONSOLE_FL = {42: (0.1459, 0.1386), 43: (0.1482, 0.1675), 44: (0.1833, 0.1482)}  # ex4: sign text, leaves
SIX_FL = {42: (0.0523, 0.0404), 43: (0.0635, 0.115), 44: (0.0522, 0.0961)}  # 6-step dense, task 1801's fine.json (other box)
FOUR_FL_1801 = {42: (0.0685, 0.0959), 43: (0.0667, 0.0821), 44: (0.0628, 0.088)}
F6 = "/home/smarton/fasth3/data/flash-4step/rows/flicker-st1s-n243-f4-t-s%d-d3-crf23.json"
RAW = "luma lines are read on raw clips; the serving host corrects them for users"
OWN = "the arm is our own lever (first forward at two-thirds size), off everywhere, not on Flash's card"


def f1(v, n=1):
    return " ".join(("%+." + str(n) + "f") % x for x in v)


def yn(b):
    return "yes" if b else "no"


def six_text(seed):
    try:
        return json.load(open(F6 % seed))["base"]["on_own_mask"]
    except Exception:
        return None


def pictures(reads, bg):
    R, L, T = json.load(open(reads)), [], {}
    L.append("== luma, arm minus twin, grey levels, frames 0-12 then 24 and 120 (%s; %s) ==" % (RAW, OWN))
    for kind, _ in KINDS:
        dips = []
        for s in SEEDS:
            r = R["%s s%d" % (kind, s)]
            d = [a - t for a, t in zip(r["arm_export"]["gray"], r["twin_export"]["gray"])]
            dips.append(d[:13])
            L.append("luma arm - twin | %s s%d | frames 0-12: %s | frame 24: %+.1f | frame 120: %+.1f" % (kind, s, f1(d[:13]), d[13], d[14]))
            if "picture" in r:
                pm = r["picture"]["mean"]
                L.append("luma against the start picture (%.1f) | %s s%d | twin frames 0-12: %s | arm frames 0-12: %s"
                         % (pm, kind, s, f1([x - pm for x in r["twin_export"]["gray"][:13]]), f1([x - pm for x in r["arm_export"]["gray"][:13]])))
        m = [sum(x[i] for x in dips) / 3 for i in range(13)]
        w = min(range(13), key=lambda i: m[i])
        L.append("luma arm - twin | %s mean of the 3 seeds | frames 0-12: %s | lowest %+.1f at frame %d | largest of any seed and frame: %+.1f"
                 % (kind, f1(m), m[w], w, min((v for x in dips for v in x), key=lambda v: -abs(v))))
        T[kind, "dip"] = (m, w, dips)
    L.append("== still-area flicker, grey levels, on crf-23 copies (one encode for all), beside Console LightX2V on the same clip ==")
    for s in SEEDS:
        r = R["text s%d" % s]
        b, a = r["flt_crf23"]["base"], r["flt_crf23"]["arm"]
        c, six = CONSOLE_TEXT[s], six_text(s)
        L.append("flicker text s%d | twin %.4f | arm %.4f (on the twin's still area %.4f) | arm / twin %.2f | 6-step dense %s (task 1801's clip, other box), arm / 6-step %s | Console %s | at or under Console: twin %s, arm %s"
                 % (s, b["on_own_mask"], a["on_own_mask"], a["on_base_mask"], a["on_own_mask"] / b["on_own_mask"],
                    "%.4f" % six if six else "none on record", "%.2f" % (a["on_own_mask"] / six) if six else "-",
                    "%.4f" % c if c else "none on record", yn(b["on_own_mask"] <= c) if c else "-", yn(a["on_own_mask"] <= c) if c else "-"))
        T["text", "flt", s] = (b["on_own_mask"], a["on_own_mask"], c, six)
    for s in SEEDS:
        r = R["first+last s%d" % s]
        t, a = r["fine_crf23"]["twin"], r["fine_crf23"]["arm"]
        c, six = CONSOLE_FL[s], SIX_FL[s]
        L.append("flicker first+last s%d (sign text, leaves) | twin %.4f, %.4f | arm %.4f, %.4f | arm / twin %.2f, %.2f | 6-step dense %.4f, %.4f (task 1801's clip, other box), arm / 6-step %.2f, %.2f | Console %.4f, %.4f | at or under Console: twin %s, %s; arm %s, %s | still-area measure twin %.4f arm %.4f"
                 % (s, t[0], t[1], a[0], a[1], a[0] / t[0], a[1] / t[1], six[0], six[1], a[0] / six[0], a[1] / six[1], c[0], c[1],
                    yn(t[0] <= c[0]), yn(t[1] <= c[1]), yn(a[0] <= c[0]), yn(a[1] <= c[1]),
                    r["flt_crf23"]["base"]["on_own_mask"], r["flt_crf23"]["arm"]["on_own_mask"]))
        T["first+last", "flt", s] = (t, a, c, six)
    L.append("== detail at frames 0, 8, 24 on the exports: hair scale (3x3 Laplacian) and edge scale (gradient at half size), arm / twin ==")
    for kind, _ in KINDS:
        rat = {"hair": [], "edge": []}
        for s in SEEDS:
            r = R["%s s%d" % (kind, s)]
            t, a = r["twin_export"], r["arm_export"]
            hr = [x / y for x, y in zip(a["hair"], t["hair"])]
            er = [x / y for x, y in zip(a["edge"], t["edge"])]
            rat["hair"].append(hr); rat["edge"].append(er)
            line = "detail %s s%d | hair twin %s arm %s, arm / twin %s | edge twin %s arm %s, arm / twin %s" % (
                kind, s, " ".join("%.2f" % x for x in t["hair"]), " ".join("%.2f" % x for x in a["hair"]), " ".join("%.2f" % x for x in hr),
                " ".join("%.2f" % x for x in t["edge"]), " ".join("%.2f" % x for x in a["edge"]), " ".join("%.2f" % x for x in er))
            if "picture" in r:
                p = r["picture"]
                line += " | against the start picture (hair %.2f, edge %.2f): hair twin %s arm %s, edge twin %s arm %s" % (
                    p["hair"], p["edge"], " ".join("%.2f" % (x / p["hair"]) for x in t["hair"]), " ".join("%.2f" % (x / p["hair"]) for x in a["hair"]),
                    " ".join("%.2f" % (x / p["edge"]) for x in t["edge"]), " ".join("%.2f" % (x / p["edge"]) for x in a["edge"]))
            L.append(line)
        T[kind, "detail"] = {k: [sum(x[i] for x in v) / 3 for i in range(3)] for k, v in rat.items()}
    L.append("== background stability (tt-project/t990/bgstab.py), arm against twin; judged ratio_own <= 1.10 where static_frac >= 10 % ==")
    T["bg"] = []
    if bg and os.path.exists(bg):
        for ln in open(bg):
            b = json.loads(ln)
            ro = b.get("ratio_own")
            sfs = [x.get("static_frac") for x in (b.get("dense") or {}, b.get("arm") or {}) if x.get("static_frac") is not None]
            sf = min(sfs) if sfs else b.get("static_frac")
            cam = [(b.get(k) or {}).get("cam_px") for k in ("dense", "arm")]
            sfp = sf * 100 if sf is not None and sf <= 1 else sf
            judged = sfp is not None and sfp >= 10 and ro is not None
            L.append("background %s | ratio_own %s | static_frac %s %% | %s" % (
                b["label"], "%.2f" % ro if ro is not None else "-", "%.1f" % sfp if sfp is not None else "-",
                ("within 1.10: " + yn(ro <= 1.10)) if judged else "not judged (too little still background)")
                + (" | camera motion px, twin %.3f arm %.3f" % tuple(cam) if None not in cam else ""))
            T["bg"].append((b["label"], ro, sfp, judged))
    else:
        L.append("background: not read")
    L.append("== correction try, offline (rule committed before any clip, tt-project/t1815/RULE.txt: after the correction every frame 0-12 of the arm within 1.0 grey level of the raw twin) ==")
    L.append("Flash's own serving rule is not known (no answer to note bbce8f8b289e47d7 yet); tried: the frame-0 fit the serving host uses for HyperFlow and LightX2V (luma fit of frame 0 on the start picture, inverted on every frame). It needs a start picture, so on text clips it has nothing to fit: there the clip stays as it is.")
    for kind, _ in KINDS:
        for s in SEEDS:
            r = R["%s s%d" % (kind, s)]
            t, a = r["twin_export"], r["arm_export"]
            before = [x - y for x, y in zip(a["gray"][:13], t["gray"][:13])]
            if "gray_corr" in a:
                after = [x - y for x, y in zip(a["gray_corr"], t["gray"][:13])]
                like = [x - y for x, y in zip(a["gray_corr"], t["gray_corr"])]
                extra = " | fit a %.4f b %+.2f | both corrected, arm - twin: %s" % (a["fit0"][0], a["fit0"][1], f1(like))
            else:
                after, extra = before, " | no start picture: nothing to fit, after = before"
            ok = all(abs(x) <= 1.0 for x in after)
            orc = [x - y for x, y in zip(a["gray_corr_twin0"], t["gray"][:13])]
            L.append("correction %s s%d | before: %s | after: %s | flattened: %s%s | best any constant gain + offset could do (fitted on the twin's frame 0, not available to serving): %s, flattened: %s"
                     % (kind, s, f1(before), f1(after), yn(ok), extra, f1(orc), yn(all(abs(x) <= 1.0 for x in orc))))
            T[kind, "corr", s] = (ok, max(abs(x) for x in before), max(abs(x) for x in after), all(abs(x) <= 1.0 for x in orc))
    return L, T


def trade(sec, T):
    PJ, HOW = projection(sec)
    L = ["== the trade in one table (Flash, card's 4-step grid, every forward dense, 10 s 1344x768, seeds 42-44; %s) ==" % OWN,
         "kind | seconds twin -> arm (saved; arm over 8.0 s) | head dip, arm - twin, mean of 3 seeds, frames 0-12 | flicker arm / twin; under Console | detail arm / twin at 0, 8, 24 (hair; edge) | correction flattens the dip"]
    for kind, _ in KINDS:
        t = st.median(p["call"] for p in sec[kind, "twin"]); a = st.median(p["call"] for p in sec[kind, "arm"])
        m, w, dips = T[kind, "dip"]
        if kind == "text":
            fl = [T[kind, "flt", s] for s in SEEDS]
            flt = "%s; arm under Console: %s" % (" ".join("%.2f" % (x[1] / x[0]) for x in fl), " ".join(yn(x[1] <= x[2]) if x[2] else "-" for x in fl))
        else:
            fl = [T[kind, "flt", s] for s in SEEDS]
            flt = "sign text %s, leaves %s; arm under Console: %s" % (
                " ".join("%.2f" % (x[1][0] / x[0][0]) for x in fl), " ".join("%.2f" % (x[1][1] / x[0][1]) for x in fl),
                " ".join(yn(x[1][0] <= x[2][0] and x[1][1] <= x[2][1]) for x in fl))
        d = T[kind, "detail"]
        c = [T[kind, "corr", s] for s in SEEDS]
        L.append("%s | %.2f -> %.2f (%.2f; %+.2f) | %s (lowest %+.1f at frame %d) | %s | %s; %s | %s (largest gap before %.1f, after %.1f)"
                 % (kind, t, a, t - a, a - TARGET, f1(m), m[w], w, flt, " ".join("%.2f" % x for x in d["hair"]), " ".join("%.2f" % x for x in d["edge"]),
                    " ".join(yn(x[0]) for x in c), max(x[1] for x in c), max(x[2] for x in c)))
        L += PJ[kind]
    L.append(RAW)
    return L + ["== how the projection rows are made (not measured) =="] + HOW


# ---- part 3: the exact cuts of Table 1 of FLASH-LEFT.md on top of each path, as a projection (message 5585) ----
# Corrected 20:10 PST 12-13 (coordinator update of 20:08 PST): the figures of tasks 1811 (run 7156) and 1812 replace
# Table 1's estimates. The first projection (19:43 PST) is kept in projection.replaced.txt.
T1_FWD = (0.04, 0.13)   # in the forwards, text, 4 full-size forwards: rows 1-4 0.04-0.10 (task 1811), row 6 0-0.03; rows 5, 11-13: 0
T1_CLIP = (0.01, 0.04)  # once a clip: row 7 decode (0.007 measured by task 1812 + the kernel fold, likely 0.03); row 8: 0
T1_CLIP_CEIL = 0.15     # row 7 at its ceiling: fold 0.10 (estimate) + frame skip 0.007 (measured) + host prep and blend 0.04
T1_KEY = (0.155, 0.16)  # row 9: the kept keyframe encode, measured and on ltx-rt (task 1812, 232250cdd29c), repeated pictures only
T1_CEIL_FWD = 0.30      # what the ceilings add in the forwards: rows 1-4 0.33 at their ceilings (task 1811), row 6 0.03, row 14 0.07
T1_CEIL_QRY = 0.47      # row 15 at its ceiling, first + last only, in the forwards (estimate, exactness not on record)
FL_MORE = 1.05          # first + last: about 5 % more on the forward cuts
ROWS_RATIO = {"text": 33536 / 73728.0, "first+last": 36864 / 77824.0}  # padded rows of the small forward / full


def projection(sec):
    """-> {kind: [lines]}, how-lines. Nothing here is measured but the 'measured' seconds."""
    out, how = {}, []
    for kind, _ in KINDS:
        tw, ar = sec[kind, "twin"], sec[kind, "arm"]
        full = st.median(st.mean(p["forwards"]) for p in tw)
        small = st.median(p["forwards"][0] for p in ar)
        r = small / full
        k = (3 + r) / 4
        q = ROWS_RATIO[kind]
        m = 1.0 if kind == "text" else FL_MORE
        L = []
        for name, ps, sc in (("4-step dense", tw, 1.0), ("first forward at two-thirds size", ar, k)):
            t = st.median(p["call"] for p in ps)
            lo, hi = T1_FWD[0] * m * sc + T1_CLIP[0], T1_FWD[1] * m * sc + T1_CLIP[1]
            if kind == "text":
                ceil = (T1_FWD[1] + T1_CEIL_FWD) * sc + T1_CLIP_CEIL
                L.append("projection, not measured (corrected 20:10 PST) | %s, %s: measured %.2f s -> likely %.2f-%.2f s | at every ceiling %.2f s | against 8.0 s: %+.2f to %+.2f, at every ceiling %+.2f"
                         % (kind, name, t, t - hi, t - lo, t - ceil, t - hi - TARGET, t - lo - TARGET, t - ceil - TARGET))
            else:
                ceil = ((T1_FWD[1] + T1_CEIL_FWD) * m + T1_CEIL_QRY) * sc + T1_CLIP_CEIL + T1_KEY[1]
                L.append("projection, not measured (corrected 20:10 PST) | %s, %s: measured %.2f s -> likely %.2f-%.2f s with new pictures, %.2f-%.2f s with a repeated picture (the kept keyframe encode counts only then) | at every ceiling %.2f s (a repeated picture) | against 8.0 s: %+.2f to %+.2f with new pictures, %+.2f to %+.2f with a repeated picture, at every ceiling %+.2f"
                         % (kind, name, t, t - hi, t - lo, t - hi - T1_KEY[1], t - lo - T1_KEY[0], t - ceil,
                            t - hi - TARGET, t - lo - TARGET, t - hi - T1_KEY[1] - TARGET, t - lo - T1_KEY[0] - TARGET, t - ceil - TARGET))
        out[kind] = L
        how.append("scale, %s: the small first forward takes %.2f s against %.2f s for a full one (%.2f; its padded rows are %.3f of the full length and the attention work their square, %.2f), "
                   "so the cuts that are time inside the forwards (rows 1-6 and 11-15) count as 3 full forwards + %.2f of one = %.2f of Table 1's 4-forward figure (%.2f-%.2f by the two bounds); the cuts paid once a clip (rows 7-9) are taken whole"
                   % (kind, small, full, r, q, q * q, r, k, (3 + q * q) / 4, (3 + q) / 4))
    how = [h.replace("rows 1-6 and 11-15", "rows 1-4, 6, 14 and 15").replace("(rows 7-9)", "(rows 7 and 9)") for h in how]
    how += [
        "cuts used, text, seconds a clip at 4 full-size forwards (likely | at its ceiling | source): "
        "row 1 max pass 0.02 | 0.10-0.12 | measured, task 1811 (the pass's fixed cost 24-31 ms a forward; skipping the pass saves 123 ms a forward but is not exact, so it is not in); "
        "row 2 K-wait relay 0.01-0.05 | 0.10-0.12 | bucket measured, task 1811 (wait K 30.2 ms a forward), the likely figure an estimate, not built; "
        "row 3 state in L1 0-0.06 | 0.06 | estimate; row 4 per-chunk set-up 0.03 | 0.03 | measured, task 1690 (built byte-equal, not on ltx-rt); "
        "rows 1-4 together 0.04-0.10 likely (task 1811: about 11 ms a forward expected) | 0.33 (83 ms a forward); "
        "rows 5 and 8 set-up and AdaLN tables 0 | 0 | measured, task 1811 (no table write is paid on the 4-step grid); "
        "row 6 prologue and epilogue on a chip's own rows 0-0.03 | 0.03 | estimate from the zones of task 1637; "
        "row 7 decode 0.01-0.04 | 0.15 | frame skip 0.007 and clamp fold 0.000 measured, task 1812; the fold of the small ops in the kernel 0.03-0.10 an estimate, not built; "
        "rows 11, 12, 13: 0 | 0 | settled by records (task 1811: row 11 is the same program already, rows 12 and 13 change the frames, so they are not exact); "
        "row 14 fused norm 0 | 0.07 | estimate. Sum on text: 0.05-0.17 s likely, 0.58 s at every ceiling (the first projection had 0.35-0.65 and 1.09).",
        "first + last adds: about 5 % on the forward cuts; row 9 kept keyframe encode 0.16 s, measured and on ltx-rt (task 1812, commit 232250cdd29c: 0.159-0.165 -> 0.005-0.006 s), "
        "only when the request repeats its pictures; at the ceilings row 15 (clean rows as queries, up to 0.47 s, an estimate whose exactness is not on record). "
        "Row 10 (the prompt encode beside the picture encode) is in no row: task 1812 reads it as at most 0.16 s on a request with a new prompt and a new picture, not built, and the medians are clips with the prompt already encoded.",
        "replaced: the first projection (19:43 PST, Table 1's estimates) said text 9.11-9.41 s (8.67 at every ceiling) for 4-step dense and 8.04-8.32 s (7.67) with the two-thirds first forward; "
        "first + last 9.84-10.15 s new pictures, 9.66-9.99 s repeated (8.73) and 8.77-9.06 s, 8.59-8.90 s (7.82). Kept in projection.replaced.txt.",
        "not known: the arm pays about 0.11 s more before the loop on first + last than its twin; whether the kept keyframe encode takes that too is not measured.",
    ]
    return out, how


if __name__ == "__main__" and sys.argv[1] == "projection":
    o, L, S = seconds(sys.argv[2])
    pj, how = projection(o)
    print("\n".join(pj["text"] + pj["first+last"] + how))


if __name__ == "__main__" and sys.argv[1] == "all":
    o, L, S = seconds(sys.argv[2])
    P, T = pictures(sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    print("\n".join(trade(o, T)))
    print("== seconds (job t1815a1-024749 on yyz2-d30u08; target 8.0 s) ==")
    print("\n".join(S)); print("\n".join(L)); print("\n".join(P))
    if len(sys.argv) > 5 and os.path.exists(sys.argv[5]):
        print("== first + last, seeds 42 and 43: the windows over the clip (tt-project/t1815/fl42.py on the crf-23 copies) ==")
        print("how: per 24-frame block the same still-pixel flicker; and the mean |frame - frame 24| of the window, which says "
              "whether the window's content moves (a still window stays near 1-3 grey levels)")
        print(open(sys.argv[5]).read().rstrip())
