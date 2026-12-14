#!/usr/bin/env python3
"""Task 1840: the picture rows of Flash 4-step dense with the max pass skipped, arm against its twin from the same noise.

rows1840.py ROWS_DIR LOOKS_DIR OUT_DIR
  ROWS_DIR   psnr.json, reads-<text|firstlast>-<seed>.json, bg.jsonl (box1840.sh's), and look.json when the look
             sheets have been looked at: {"text s42": "same" | "changed: <what>", ...}
  LOOKS_DIR  looks.json
  OUT_DIR    rows.txt (every line), notes.txt (the ROWS lines for `ttp note`), table2.txt (the row for Table 2 of
             FLASH-LEFT.md), verdict.json

The rule (RULE.txt, written before the clips): 'same picture' when, per clip pair, every frame pair has PSNR >= 40 dB
on the luma plane of the lossless exports and the look at frames 8, 24, 120 and 230 with 2x crops shows no difference.
"""
import json
import os
import sys

RAW = "luma lines are read on raw clips; the serving host corrects them for users"
# Console LightX2V on the same clip and encode (crf 23): tt-project/t1815/rows1815.py's figures
CONSOLE_TEXT = {42: 0.0367, 43: 0.0282, 44: None}  # st1, still-area flicker (own mask)
CONSOLE_FL = {42: (0.1459, 0.1386), 43: (0.1482, 0.1675), 44: (0.1833, 0.1482)}  # ex4: sign text, leaves
KINDS = (("text", "text", "st1s-n243-f4-t-s%d-d3"), ("first+last", "firstlast", "ex4s-n243-f4-e-s%d-d3"))
SEEDS = (42, 43, 44)
BAR = 40.0


def yn(b):
    return "yes" if b else "NO"


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def main(rows_dir, looks_dir, out_dir):
    ps = load(os.path.join(rows_dir, "psnr.json"))
    lk = load(os.path.join(looks_dir, "looks.json"))
    look = load(os.path.join(rows_dir, "look.json"))
    bg = {}
    p = os.path.join(rows_dir, "bg.jsonl")
    if os.path.exists(p):
        for ln in open(p):
            if ln.strip():
                b = json.loads(ln)
                bg[b["label"]] = b
    L, N, V, missing = [RAW, ""], [], {}, []
    L.append("== arm (max pass skipped, define 8194) against twin (define 2), same noise, lossless yuv420p exports, luma plane, 243 frames ==")
    for kind, short, pat in KINDS:
        for s in SEEDS:
            key = "%s s%d" % (kind, s)
            r = ps.get(key)
            if not r:
                missing.append("psnr " + key)
                continue
            for k in ("psnr_min", "psnr_mean", "psnr_median", "psnr_chroma_min"):  # None: every frame pair bit-equal
                if r.get(k) is None:
                    r[k] = float("inf")
            if r.get("psnr_min_frame") is None:
                r["psnr_min_frame"] = -1
            L.append("psnr %s | lowest frame %.2f dB (frame %d) | mean %.2f | median %.2f | chroma lowest %.2f | PCC clip %.6f, lowest frame %.6f | mean |diff| %.3f grey levels, max %d | pixels that differ %.1f %%, by over 2 levels %.2f %% | frames bit-equal %d of %d | at 0/8/24/120: %s"
                     % (key, r["psnr_min"], r["psnr_min_frame"], r["psnr_mean"], r["psnr_median"], r["psnr_chroma_min"], r["pcc_clip"], r["pcc_min"],
                        r["mean_abs"], r["max_abs"], 100 * r["share_differ"], 100 * r["share_over2"], r["exact_frames"], r["frames"],
                        ", ".join("%.1f" % v if v is not None else "equal" for v in (r["psnr_at"].values() if isinstance(r["psnr_at"], dict) else r["psnr_at"]))))
        for c in ("twin repeat", "arm repeat"):
            r = ps.get("%s s42 %s" % (kind, c))
            if r:
                L.append("control %s s42 %s (the cold job's clip against the picture job's, same arm) | lowest frame %s dB | frames bit-equal %d of %d | mean |diff| %.3f"
                         % (kind, c, "%.2f" % r["psnr_min"] if r["psnr_min"] is not None else "equal", r["exact_frames"], r["frames"], r["mean_abs"]))
            else:
                missing.append("control %s %s" % (kind, c))
    L.append("")
    L.append("== still-area flicker, grey levels, crf-23 copies (as Console's figure is read); two scales: the still area (lowest tenth of the frame by change) and the fine windows (192 px: sign text, leaves on the hedgehog scene) ==")
    rd = {}
    for kind, short, pat in KINDS:
        for s in SEEDS:
            key = "%s s%d" % (kind, s)
            r = load(os.path.join(rows_dir, "reads-%s-%d.json" % (short, s))).get(key)
            if not r:
                missing.append("reads " + key)
                continue
            rd[key] = r
            t, a = r["flt_crf23"]["base"], r["flt_crf23"]["arm"]
            ft, fa = r["fine_crf23"]["twin"], r["fine_crf23"]["arm"]
            if kind == "text":
                c = CONSOLE_TEXT[s]
                L.append("flicker %s | still area: arm %.4f / twin %.4f / Console %s | arm / twin %.3f | at or under Console: twin %s, arm %s | fine windows: arm %.4f, %.4f / twin %.4f, %.4f | arm / twin %.3f, %.3f (no Console figure for these on the text scene)"
                         % (key, a["on_own_mask"], t["on_own_mask"], "%.4f" % c if c else "none on record", a["on_own_mask"] / t["on_own_mask"],
                            yn(t["on_own_mask"] <= c) if c else "-", yn(a["on_own_mask"] <= c) if c else "-", fa[0], fa[1], ft[0], ft[1], fa[0] / ft[0], fa[1] / ft[1]))
                r["_flt"] = "%.4f / %.4f / %s" % (a["on_own_mask"], t["on_own_mask"], "%.4f" % c if c else "none")
                r["_ratio"] = [a["on_own_mask"] / t["on_own_mask"], fa[0] / ft[0], fa[1] / ft[1]]
                r["_console"] = (a["on_own_mask"] <= c) if c else None
            else:
                c = CONSOLE_FL[s]
                L.append("flicker %s | sign text: arm %.4f / twin %.4f / Console %.4f | leaves: arm %.4f / twin %.4f / Console %.4f | arm / twin %.3f, %.3f | at or under Console: twin %s, %s, arm %s, %s | still area: arm %.4f / twin %.4f, arm / twin %.3f (no Console figure on this scale)"
                         % (key, fa[0], ft[0], c[0], fa[1], ft[1], c[1], fa[0] / ft[0], fa[1] / ft[1], yn(ft[0] <= c[0]), yn(ft[1] <= c[1]), yn(fa[0] <= c[0]), yn(fa[1] <= c[1]),
                            a["on_own_mask"], t["on_own_mask"], a["on_own_mask"] / t["on_own_mask"]))
                r["_flt"] = "sign text %.4f / %.4f / %.4f, leaves %.4f / %.4f / %.4f" % (fa[0], ft[0], c[0], fa[1], ft[1], c[1])
                r["_ratio"] = [a["on_own_mask"] / t["on_own_mask"], fa[0] / ft[0], fa[1] / ft[1]]
                r["_console"] = fa[0] <= c[0] and fa[1] <= c[1]
    L.append("")
    L.append("== background stability (bgstab.py, task 990's), arm against twin; pass at ratio_own <= 1.10 where the still background is at least 10 % of the frame ==")
    for kind, short, pat in KINDS:
        for s in SEEDS:
            key = "%s s%d" % (kind, s)
            b = bg.get(pat % s)
            if not b:
                missing.append("background " + key)
                continue
            ro, rm = b.get("ratio_own"), b.get("ratio_mean")
            sfs = [x.get("static_frac") for x in (b.get("dense") or {}, b.get("arm") or {}) if x.get("static_frac") is not None]
            sf = min(sfs) if sfs else b.get("static_frac")
            sfp = sf * 100 if sf is not None and sf <= 1 else sf
            judged = sfp is not None and sfp >= 10 and ro is not None
            L.append("background %s | ratio_own %s | ratio on the twin's mask %s | still background %s %% | %s"
                     % (key, "%.3f" % ro if ro is not None else "-", "%.3f" % rm if rm is not None else "-", "%.1f" % sfp if sfp is not None else "-",
                        ("within 1.10: " + yn(ro <= 1.10)) if judged else "not judged (too little still background)"))
            bg[key] = (ro, judged)
    L.append("")
    L.append("== luma at frames 0, 8, 24, 120, grey levels, raw exports (%s) ==" % RAW)
    for key, r in rd.items():
        t, a = r["twin_export"], r["arm_export"]
        ix = [t["idx"].index(i) for i in (0, 8, 24, 120) if i in t["idx"]]
        tl, al = [t["gray"][i] for i in ix], [a["gray"][i] for i in ix]
        ln = "luma %s | twin %s | arm %s | arm - twin %s" % (key, ", ".join("%.2f" % v for v in tl), ", ".join("%.2f" % v for v in al),
                                                              ", ".join("%+.2f" % (y - x) for x, y in zip(tl, al)))
        if "picture" in r:
            pm = r["picture"]["mean"]
            ln += " | start picture %.2f: twin - picture %s, arm - picture %s" % (pm, ", ".join("%+.2f" % (v - pm) for v in tl), ", ".join("%+.2f" % (v - pm) for v in al))
        L.append(ln)
        r["_luma"] = max(abs(y - x) for x, y in zip(tl, al))
    L.append("")
    L.append("== detail at frames 0, 8, 24 on the exports: hair scale (3x3 Laplacian) and edge scale (gradient at half size), arm / twin ==")
    for key, r in rd.items():
        t, a = r["twin_export"], r["arm_export"]
        ln = "detail %s | hair twin %s, arm %s, arm / twin %s | edge twin %s, arm %s, arm / twin %s" % (
            key, ", ".join("%.3f" % v for v in t["hair"]), ", ".join("%.3f" % v for v in a["hair"]), ", ".join("%.3f" % (y / x) for x, y in zip(t["hair"], a["hair"])),
            ", ".join("%.3f" % v for v in t["edge"]), ", ".join("%.3f" % v for v in a["edge"]), ", ".join("%.3f" % (y / x) for x, y in zip(t["edge"], a["edge"])))
        if "picture" in r:
            ln += " | start picture hair %.3f, edge %.3f" % (r["picture"]["hair"], r["picture"]["edge"])
        L.append(ln)
        r["_detail"] = [min(y / x for x, y in zip(t[k], a[k])) for k in ("hair", "edge")] + [max(y / x for x, y in zip(t[k], a[k])) for k in ("hair", "edge")]
    L.append("")
    L.append("== the look: frames 8, 24, 120, 230, twin | arm | difference x 8, full frame and the window that differs most at 2x (looks/full-*.jpg, looks/crop-*.jpg) ==")
    for key, r in lk.items():
        L.append("look %s | window at %s | per frame PSNR full / window: %s | %s" % (
            key, tuple(r["window_xy"]), ", ".join("f%s %.1f / %.1f" % (i, v["psnr"], v["psnr_window"]) if v["psnr"] is not None else "f%s equal" % i for i, v in r["frames"].items()),
            look.get(key, "look: pending")))
    L.append("")
    L.append("== verdict by the rule (RULE.txt): lowest frame PSNR >= %.0f dB on every clip pair and no difference at the look ==" % BAR)
    for kind, short, pat in KINDS:
        rows = []
        for s in SEEDS:
            key = "%s s%d" % (kind, s)
            r, d = ps.get(key), rd.get(key)
            if not r:
                continue
            lo = look.get(key, "pending")
            first = r["psnr_min"] >= BAR
            b = bg.get(key)
            rows.append((s, r["psnr_min"], first, lo, b))
            N.append("ROWS flash skip-max picture: %s %d: PSNR %.1f dB (lowest frame; mean %.1f, PCC %.5f) | flicker %s | background %s | look: %s"
                     % (kind, s, r["psnr_min"], r["psnr_mean"], r["pcc_clip"], d["_flt"] if d else "not read",
                        ("%.2f" % b[0] + ("" if b[1] else " (not judged)")) if isinstance(b, tuple) and b[0] is not None else "not read", lo))
        if rows:
            first = all(x[2] for x in rows)
            seen = all(x[3].startswith("same") for x in rows)
            pend = any(x[3] == "pending" for x in rows)
            v = "same picture" if first and seen else ("changed picture" if not pend or not first else "pending the look")
            V[kind] = {"verdict": v, "psnr_min": [x[1] for x in rows], "first_pass": first, "look": [x[3] for x in rows],
                       "background": [x[4][0] if isinstance(x[4], tuple) else None for x in rows]}
            L.append("verdict %s: %s | lowest frame PSNR by seed %s dB (first pass %s) | look %s" % (
                kind, v, ", ".join("%.1f" % x[1] for x in rows), "met" if first else "MISSED, reported and not dropped", "; ".join("s%d %s" % (x[0], x[3]) for x in rows)))
    if missing:
        L.append("")
        L.append("missing: " + "; ".join(missing))
    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "rows.txt"), "w").write("\n".join(L) + "\n")
    open(os.path.join(out_dir, "notes.txt"), "w").write("\n".join(N) + "\n")
    json.dump({"verdict": V, "missing": missing,
               "reads": {k: {x: r[x] for x in ("_flt", "_ratio", "_console", "_luma", "_detail") if x in r} for k, r in rd.items()}},
              open(os.path.join(out_dir, "verdict.json"), "w"), indent=1)
    print("\n".join(L))
    print("ROWS1840 DONE missing %d" % len(missing))


if __name__ == "__main__":
    main(*sys.argv[1:4])
