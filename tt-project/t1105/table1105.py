#!/usr/bin/env python3
"""t1105 table, page and cell reports, read by /home/smarton/fasth3/private/fine-noise/two-pass-seeds/RULE.txt (written
11:46 PST 12-01 before any clip; remark 11:58 PST, addition 12:10 PST). Reads only what m1105.py and the jobs wrote.

  table1105.py vblist <W>   the VBench list of a size (chosen arm and dddd on the same scenes and seeds) -> measures/vb-<W>.list
  table1105.py write        TABLE.txt, index.html, README.txt in the give folder and report-cell-<W>.txt beside this file

The look is by hand (an AI on stills): look-<W>.txt beside this file, first line `verdict: no artifact` or
`verdict: artifact: <what>`; without it the cell reads 'the look: not done'.
"""
import html
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m1105 as M  # noqa: E402

SEEDS = {"4": (42, 1, 2, 3, 4), "a": (6, 1, 2, 3, 4), "x": (42, 1, 2, 3, 4)}
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
LATENT = {1344: "48x84", 1024: "48x64"}
SCALE = {(1344, "arm"): "0.5", (1344, "up"): "0.6667 (2/3)", (1024, "arm"): "0.625 (5/8)", (1024, "up"): "0.75"}
UPFILE = "/home/smarton/fasth3/data/t1104/ref/upscaler.safetensors"
LANDED = "131ab76fe28ea8fa19f000f41df68ad349704898"
NEWTIP = "2c54fa19e0ee180289df918657bcdc39161b0286"  # what ltx-rt holds since 13:57 PST 12-01 (task 1106 landed)
TARGET = 3.7
# task 1104's shimmer table (/home/smarton/fasth3/data/t1104/measures/shimmer-table.txt): device, host, bicubic, anchor
# task 1106's shimmer table (/home/smarton/fasth3/data/t1106/measures/shimmer-table.txt, 13:34 PST 12-01): its job 990 rendered
# P4-640-S2-learned as one request at 1024x768 on the same head: device upscaler, two calls with the host upscaler
T1106 = {"4": ("0.017 / 0.007", "0.018 / 0.007"), "a": ("0.117 / 0.185", "0.110 / 0.147")}
LIKE_T = {1344: "another first-pass size and one request in place of two calls: not like for like",
          1024: "the same first-pass size 640x480 and seed; one request with the device upscaler here, two calls with the host upscaler there"}
T1104 = {"4": ("0.012 / 0.007", "0.011 / 0.008", "0.011 / 0.004", "0.023 / 0.023"), "a": ("0.153 / 0.160", "0.126 / 0.156", "0.192 / 0.218", "0.153 / 0.175")}


def mean3(xs):
    return round(statistics.mean(xs), 3)


def vbench():
    out, d = {}, f"{M.OUT}/vb"
    for p in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        for line in open(f"{d}/{p}", errors="replace"):
            if line.startswith("VB "):
                try:
                    out[p[:-4]] = json.loads(line[3:])
                except ValueError:
                    pass
    return out


def bgread(r):
    """Task 1094's reading (tt-project/t1101/m1101.py): outside, counts, why, ratio_own, static share ratio."""
    d, a = r.get("dense") or {}, r.get("arm") or {}
    if not (r.get("valid") and d.get("valid") and a.get("valid")):
        return None, False, "bgstab gave no valid pair", None, None
    ro = r.get("ratio_own")
    sf = round(a["static_frac"] / d["static_frac"], 2) if d.get("static_frac") else None
    cams = (d["cam_px"], a["cam_px"])
    why = ""
    if min(cams) < 0.5:
        why = f"camera {cams[0]} / {cams[1]} px a frame (dddd / arm), under 0.5"
    elif max(cams) > 3 * min(cams):
        why = f"cameras {cams[0]} / {cams[1]} px a frame differ over 3x"
    outside = (ro is not None and ro - 1 > 0.5) or (sf is not None and sf < 0.7)
    return outside, not why, why, ro, sf


def bg_of(name):
    rows = M.load(f"{M.OUT}/bg/{name}.jsonl")
    return rows[-1] if rows else None


class Cell:
    def __init__(self, width):
        self.w = width
        rows = M.kept()
        self.kinds = (*M.ARMS[width], "d4")
        self.recs = {k: {(r["case"], r["seed"]): r for r in rows.values() if r["width"] == width and r["arm"] == k} for k in self.kinds}
        self.meas = {m["id"]: m for m in M.load(f"{M.OUT}/measures.jsonl")}
        self.first = {m["id"]: m for m in M.load(f"{M.OUT}/first.jsonl")}
        self.snd = {m["id"]: m for m in M.load(f"{M.OUT}/sound.jsonl")}
        self.vb = vbench()
        p = f"{M.OUT}/ref-{width}.json"
        self.ref = json.load(open(p)) if os.path.exists(p) else {}
        self.chosen = self.ref.get("arm")
        self.times = {k: M.time_of(list(self.recs[k].values())) for k in self.kinds}
        p = f"{HERE}/look-{width}.txt"
        self.look = open(p).read().strip() if os.path.exists(p) else ""
        self.any = any(self.recs.values())

    def p90(self, k, case, seed):
        m = self.meas.get(M.name_of(self.w, k, case, seed))
        return M.p90(m) if m else None

    def detail(self, k, case, seed):
        m = self.meas.get(M.name_of(self.w, k, case, seed))
        return float(m["full"]["detail"]) if m else None

    def fits(self, k):
        t = self.times.get(k)
        return None if not t else t["median"] <= M.LIMIT[self.w]

    def scene(self, k, case):
        """The rule's reading of one scene for arm kind k beside dddd."""
        both = [s for s in SEEDS[case] if self.p90(k, case, s) and self.p90("d4", case, s)]
        dall = [s for s in SEEDS[case] if self.p90("d4", case, s)]
        out = {"seeds": both, "n": len(both), "rows": [], "full": len(both) == 5}
        if not both:
            return out
        md = tuple(mean3([self.p90("d4", case, s)[i] for s in (dall if len(dall) == 5 else both)]) for i in (0, 1))
        ma = tuple(mean3([self.p90(k, case, s)[i] for s in both]) for i in (0, 1))
        seed_fail, worst = False, None
        for s in both:
            a, d = self.p90(k, case, s), self.p90("d4", case, s)
            notes, fail = [], False
            for i, nm in enumerate(("whole frame", "window")):
                same, mean = a[i] > 1.10 * d[i] + 1e-9, a[i] > 1.10 * md[i] + 1e-9
                if same or mean:
                    fail = True
                    which = "dddd's same seed and its scene mean" if same and mean else (
                        "dddd's same seed (under 1.10x its scene mean: the stricter reading decides)" if same
                        else "dddd's scene mean (under 1.10x its same seed: the stricter reading decides)")
                    notes.append(f"OVER 1.10x {which} on the {nm}")
                elif abs(a[i] - 1.10 * d[i]) <= 0.001 or abs(a[i] - 1.10 * md[i]) <= 0.001:
                    notes.append(f"at the 1.10x line on the {nm}")
            ratio = tuple(round(a[i] / d[i], 2) if d[i] else None for i in (0, 1))
            top = max(x for x in ratio if x is not None) if any(x is not None for x in ratio) else 0
            if worst is None or top > worst[1]:
                worst = (s, top, ratio)
            seed_fail = seed_fail or fail
            out["rows"].append({"seed": s, "a": a, "d": d, "ratio": ratio, "fail": fail, "note": "; ".join(notes) or "ok"})
        mean_ok = all(ma[i] <= md[i] for i in (0, 1))
        line = [nm for i, nm in enumerate(("whole frame", "window")) if abs(ma[i] - md[i]) <= 0.001]
        da = [self.detail(k, case, s) for s in both]
        dd = [self.detail("d4", case, s) for s in both]
        out.update({"mean_a": ma, "mean_d": md, "mean_ok": mean_ok, "at_line": line, "seed_fail": seed_fail, "worst": worst,
                    "keeps": (mean_ok and not seed_fail) if out["full"] else None,
                    "clearly": all(ma[i] <= 0.85 * md[i] + 1e-9 for i in (0, 1)),
                    "detail": (round(statistics.mean(da), 2), round(statistics.mean(dd), 2)),
                    "soft_ok": statistics.mean(da) >= 0.95 * statistics.mean(dd)})
        return out

    def background(self, k):
        rows = []
        for case in M.SCENE:
            for s in SEEDS[case]:
                if (case, s) in self.recs[k] and (case, s) in self.recs["d4"]:
                    r = bg_of(M.name_of(self.w, k, case, s))
                    rows.append((case, s, r, bgread(r) if r else (None, False, "not measured", None, None)))
        return rows

    def vbmeans(self, k):
        """Means over the (scene, seed) pairs both kinds are scored on."""
        keys = [(c, s) for c in M.SCENE for s in SEEDS[c]
                if all(all(d in self.vb.get(M.name_of(self.w, kk, c, s), {}) for d in DIMS) for kk in (k, "d4"))]
        if not keys:
            return None
        get = lambda kk: {d: statistics.mean(self.vb[M.name_of(self.w, kk, c, s)][d] for c, s in keys) for d in DIMS}  # noqa: E731
        a, d = get(k), get("d4")
        worse = [dim for dim in DIMS if a[dim] < 0.99 * d[dim]]
        return {"n": len(keys), "arm": a, "dddd": d, "worse": worse}


def fmt2(p):
    return f"{p[0]:.3f} / {p[1]:.3f}"


def settings(width, k):
    return (f"request: num_inference_steps=5, MINIMAX_H3_SAMPLER=lcm, MINIMAX_H3_LOWRES_STEPS=4, MINIMAX_H3_LOWRES_SCALE={SCALE[(width, k)]}, "
            f"MINIMAX_H3_REFINE_STEPS=2, MINIMAX_H3_LOWRES_UPSCALE=learned (MINIMAX_H3_REFINE_DENOISE unset = 0.3), width {width}, height 768, "
            f"243 frames, start + last frame, sound on. At model load: MINIMAX_H3_LOWRES_UPSCALER=<the upscaler file> (here {UPFILE}, "
            f"the workflow's minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors), H3_SOL_ATTN=0 (dense), MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160")


def commits_of(c, kinds=None):
    rs = [r for k in (kinds or c.kinds) for r in c.recs[k].values()]
    return sorted({r["commit"][:12] for r in rs}), sorted({str(r["job"]) for r in rs})


def cell_lines(c):
    w, L = c.w, []
    com, jobs = commits_of(c)
    L.append(f"CELL {w}x768 (latent {LATENT[w]}), limit {M.LIMIT[w]} s; written {M.stamp()}")
    L.append(f"  rendered from commit {', '.join(com)}: {M.HEAD_IS[w]}{'' if w == 1344 else ' (task 1104 landed ' + LANDED[:12] + ')'}, blx04 job {', '.join(jobs)}; "
             f"arm and dddd in the same job, one request a clip.")
    L.append("  attention: every row dense (H3_SOL_ATTN=0 at model load). export: x264 veryfast crf 17, no sharpen, from the job's "
             "lossless frames; every number below is measured on that export.")
    L.append("  rows:")
    for k in c.kinds:
        n = len(c.recs[k])
        if k == "d4":
            L.append(f"    dddd                 {n} clips; 4 dense forwards at full size, one pass (num_inference_steps=5, nothing else): what streams render now")
        else:
            mark = " [the chosen arm: the 5 seeds]" if k == c.chosen else " [reference pair only]"
            L.append(f"    {M.label(w, k):<20} {n} clips{mark}; first pass {M.FIRST[(w, k)]}, 4 lcm forwards; learned upscaler on the device; second pass 2 lcm forwards")
    if c.ref:
        L.append(f"  choice ({c.ref.get('at')}, rule addition point 3): " + (f"{M.label(w, c.chosen)}: {c.ref.get('why')}" if c.chosen else f"no arm qualifies: {c.ref.get('why')}"))
    L.append("")
    L.append(f"  TIME of one request, steady clips (warm-ups and clips with cache misses left out), by stage; limit {M.LIMIT[w]} s")
    for k in c.kinds:
        t = c.times[k]
        if not t:
            L.append(f"    {M.label(w, k)}: no steady clip")
            continue
        word = "" if k == "d4" else ("FITS: " if t["median"] <= M.LIMIT[w] else f"OVER by {t['median'] - M.LIMIT[w]:.2f} s: ")
        L.append(f"    {M.label(w, k)}: {word}{M.time_line(t)}")
        e = t["each"]
        setup = []
        for nm, xs in (("first pass", e["_first"]), ("second pass", e["_second"])):
            if len(xs) > 1:
                setup.append(f"{nm} first forward {xs[0] - statistics.mean(xs[1:]):+.2f} s over its later ones")
        L.append(f"      median {t['median']:.2f}, mean {t['mean']:.3f}, {t['n']} clips; the parts sum to the mean within {abs(t['sum_check']):.3f} s; "
                 f"set-up: {'; '.join(setup)}; host load {min(x or 0 for x in t['load1']):.0f} to {max(x or 0 for x in t['load1']):.0f}")
    L.append("")
    L.append("  SHIMMER shimmer_p90, whole frame / window (the worst tenth of the frame pairs; lower is steadier)")
    for case, scene in M.SCENE.items():
        x, y, ww, hh = M.WINDOWS[(w, case)]
        any_row = False
        for k in M.ARMS[w]:
            sc = c.scene(k, case)
            if not sc["n"]:
                continue
            if not any_row:
                L.append(f"    {scene} (window x {x} y {y}, {ww}x{hh})")
                any_row = True
            for r in sc["rows"]:
                rec = c.recs[k][(case, r["seed"])]
                L.append(f"      seed {r['seed']:<3} {M.label(w, k):<18} {fmt2(r['a'])}   dddd {fmt2(r['d'])}   {r['ratio'][0]}x / {r['ratio'][1]}x   "
                         f"{r['note']}   [dense; job {rec['job']}, commit {rec['commit'][:12]}]")
            if k == c.chosen or sc["n"] > 1:
                if sc["full"]:
                    line = f" (at the line on the {' and '.join(sc['at_line'])})" if sc["at_line"] else ""
                    L.append(f"      mean of 5 {M.label(w, k):<17} {fmt2(sc['mean_a'])}   dddd {fmt2(sc['mean_d'])}   at or under dddd on both: {'yes' if sc['mean_ok'] else 'NO'}{line}; "
                             f"worst seed {sc['worst'][0]} ({sc['worst'][2][0]}x / {sc['worst'][2][1]}x); a seed over 1.10x: {'YES' if sc['seed_fail'] else 'none'}")
                    L.append(f"      -> {scene}: {'KEEPS the gain' if sc['keeps'] else 'does NOT keep the gain'}; clearly steadier (mean at or under 0.85x on both): {'yes' if sc['clearly'] else 'no'}")
                else:
                    L.append(f"      {M.label(w, k)}: {sc['n']} of 5 seeds of both kinds: 'keeps the gain' cannot be read (mean of those {fmt2(sc['mean_a'])} beside dddd {fmt2(sc['mean_d'])})")
        if not any_row:
            L.append(f"    {scene}: not run")
        t11 = M.T1101[w].get(case)
        if t11:
            rs = 42 if case == "4" else 6
            L.append(f"      beside: task #1101, {M.T1101[w]['recipe']}, TWO calls with the upscaler on the host CPU, one seed "
                     f"({rs}): {fmt2(t11[0])} beside its dddd {fmt2(t11[1])}")
            dn = c.p90("d4", case, rs)
            if dn:
                gaps = [f"dddd here {fmt2(dn)} against its dddd {fmt2(t11[1])} (the same recipe, size and seed: {dn[0] / t11[1][0]:.2f}x / {dn[1] / t11[1][1]:.2f}x)"]
                for k in M.ARMS[w]:
                    an = c.p90(k, case, rs)
                    if an:
                        gaps.append(f"{M.label(w, k)} here {fmt2(an)} against its arm {fmt2(t11[0])} ({an[0] / t11[0][0]:.2f}x / {an[1] / t11[0][1]:.2f}x; "
                                    f"{LIKE_T[w]})")
                L.append("        gap to it: " + "; ".join(gaps))
            if w == 1024 and case in T1106:
                L.append(f"      beside: task #1106's blx04 job 990 (13:34 PST 12-01), the same arm as one request on the same head 1e65a37d3ef8, seed {rs}: "
                         f"{T1106[case][0]} (its two-call clip with the host upscaler {T1106[case][1]})")
            if w == 1344 and case in T1104:
                L.append(f"      beside: task #1104 (11:35 PST 12-01), 8 + 3 forwards with an 896x512 first pass, one request, seed {rs}: device upscaler {T1104[case][0]}, "
                         f"host upscaler {T1104[case][1]}, bicubic {T1104[case][2]}, its one-pass anchor {T1104[case][3]}")
    L.append("")
    L.append("  DETAIL (shimmer.py's detail, whole frame; 'not softer' = the arm's scene mean at or over 0.95x dddd's)")
    for k in M.ARMS[w]:
        for case, scene in M.SCENE.items():
            sc = c.scene(k, case)
            if sc["n"]:
                L.append(f"    {scene:<9} {M.label(w, k):<18} {sc['detail'][0]} beside dddd {sc['detail'][1]} ({sc['detail'][0] / sc['detail'][1]:.2f}x, {sc['n']} seeds): "
                         f"{'not softer' if sc['soft_ok'] else 'SOFTER'}")
    L.append("")
    L.append("  BACKGROUND (tt-project/t990/bgstab.py on each pair; outside = own-mask ratio over 1.5 or static share under 0.7x dddd's)")
    for k in M.ARMS[w]:
        for case, s, r, (outside, counts, why, ro, sf) in c.background(k):
            if outside is None:
                L.append(f"    {M.SCENE[case]:<9} seed {s:<3} {M.label(w, k):<18} {why}")
                continue
            d, a = r["dense"], r["arm"]
            word = "OUTSIDE" if outside else "inside"
            tail = word if counts else f"background not judged ({why}); weaker reading: {word}"
            L.append(f"    {M.SCENE[case]:<9} seed {s:<3} {M.label(w, k):<18} swim {a['swim_mean']} px beside dddd's {d['swim_mean']} (own-mask ratio {ro}), "
                     f"static share {a['static_frac']} beside {d['static_frac']} ({sf}x): {tail}")
    L.append("")
    L.append("  FIRST PASS (the arm against dddd of the same seed: two different recipes, low by design; reported, never a drop)")
    for k in M.ARMS[w]:
        fs = [c.first[n] for n in (M.name_of(w, k, cs, s) for cs in M.SCENE for s in SEEDS[cs]) if n in c.first]
        if fs:
            ps, pc, sc_ = [f["psnr_luma_db"] for f in fs], [f["pcc_luma"] for f in fs], [f["sound_cosine"] for f in fs]
            L.append(f"    {M.label(w, k):<18} {len(fs)} pairs: PSNR {min(ps):.1f} to {max(ps):.1f} dB (mean {statistics.mean(ps):.1f}), PCC {min(pc):.3f} to {max(pc):.3f}, "
                     f"sound cosine {min(sc_):.3f} to {max(sc_):.3f}")
    L.append("  SOUND by its own quality (integrated loudness, true peak, share of samples at full scale)")
    for k in c.kinds:
        ss = [c.snd[n] for n in (M.name_of(w, k, cs, s) for cs in M.SCENE for s in SEEDS[cs]) if n in c.snd]
        if ss:
            lu = [s["lufs"] for s in ss]
            L.append(f"    {M.label(w, k):<18} {len(ss)} clips: {min(lu):.1f} to {max(lu):.1f} LUFS (mean {statistics.mean(lu):.1f}), true peak at most {max(s['true_peak_dbfs'] for s in ss):.1f} dBFS, "
                     f"full-scale share at most {max(s['full_scale_share'] for s in ss):.5f}")
    for k in M.ARMS[w]:
        named = []
        for cs in M.SCENE:
            for s in SEEDS[cs]:
                a, d = c.snd.get(M.name_of(w, k, cs, s)), c.snd.get(M.name_of(w, "d4", cs, s))
                if a and d and (abs(a["lufs"] - d["lufs"]) > 3 or a["full_scale_share"] > d["full_scale_share"]):
                    named.append(f"{M.SCENE[cs]} seed {s}: {a['lufs']} LUFS beside {d['lufs']}, full-scale share {a['full_scale_share']} beside {d['full_scale_share']}")
        L.append(f"    {M.label(w, k)}: " + ("NAMED (over 3 dB off dddd's or clips more): " + "; ".join(named) if named else "no clip over 3 dB off dddd's level, none clips more"))
    L.append("")
    L.append("  VBENCH (subject_consistency, background_consistency, imaging_quality through fasth3-score; worse = the arm's cell mean lower by over 1% on any)")
    vbk = c.chosen or M.ARMS[w][0]
    vm = c.vbmeans(vbk)
    if vm:
        L.append(f"    {vm['n']} pairs scored: {M.label(w, vbk)} " + ", ".join(f"{d} {vm['arm'][d]:.4f}" for d in DIMS))
        L.append(f"    {'':<17}dddd " + ", ".join(f"{d} {vm['dddd'][d]:.4f}" for d in DIMS))
        L.append("    -> " + ("WORSE on " + ", ".join(vm["worse"]) if vm["worse"] else "not worse than dddd") + ("" if vm["n"] >= 15 else f" ({vm['n']} pairs, not the whole cell)"))
    else:
        L.append("    VBench not run")
    L.append("")
    L.append("  THE LOOK (by an AI on stills and frame crops, not on the playing clip)")
    L.extend("    " + ln for ln in (c.look.splitlines() if c.look else ["the look: not done"]))
    L.append("")
    L.extend(verdict(c))
    return L


def verdict(c):
    w, L, k = c.w, [], c.chosen
    L.append(f"  VERDICT {w}x768, by the rule written first")
    if not k:
        why = (c.ref.get('why') or 'stop condition: no reference measure yet').rstrip('.')
        L.append(f"    {why[0].upper() + why[1:]}. The numbers above are the proposal's.")
        c.words = {"servable": False}
        return L
    t = c.times[k]
    fits = c.fits(k)
    L.append(f"    arm read: {M.label(w, k)} (first pass {M.FIRST[(w, k)]})")
    L.append(f"    fits: {'YES' if fits else 'NO'} ({t['median']:.2f} s against {M.LIMIT[w]} s" + ("" if fits else f", over by {t['median'] - M.LIMIT[w]:.2f} s") + f"; dddd {c.times['d4']['median']:.2f} s)" if t and c.times["d4"] else "    fits: no steady clip")
    scs = {case: c.scene(k, case) for case in M.SCENE}
    keeps_all = all(sc.get("keeps") for sc in scs.values())
    keeps_word = "YES" if keeps_all else ("NO" if any(sc.get("keeps") is False for sc in scs.values()) else "cannot be read (a scene has fewer than 5 seeds of both kinds)")
    parts = []
    for case, sc in scs.items():
        if not sc["n"]:
            parts.append(f"{M.SCENE[case]} not run")
        elif not sc["full"]:
            parts.append(f"{M.SCENE[case]} {sc['n']} of 5 seeds, cannot be read")
        else:
            parts.append(f"{M.SCENE[case]} {'yes' if sc['keeps'] else 'NO'} (mean {fmt2(sc['mean_a'])} beside {fmt2(sc['mean_d'])}; worst seed {sc['worst'][0]} at {sc['worst'][2][0]}x / {sc['worst'][2][1]}x)")
    L.append(f"    keeps the gain: {keeps_word}: " + "; ".join(parts))
    L.append("    clearly steadier: " + "; ".join(f"{M.SCENE[cs]} {'yes' if sc.get('clearly') else 'no'}" for cs, sc in scs.items() if sc["n"]))
    soft = [M.SCENE[cs] for cs, sc in scs.items() if sc["n"] and not sc["soft_ok"]]
    L.append("    not softer (detail number; the stills are under THE LOOK): " + ("yes on every scene" if not soft else "NO: softer on " + ", ".join(soft)))
    bg = c.background(k)
    out = [f"{M.SCENE[cs]} seed {s}" for cs, s, r, rd in bg if rd[0]]
    nj = [1 for cs, s, r, rd in bg if rd[0] is not None and not rd[1]]
    L.append(f"    background not swimming: {'yes' if bg and not out else ('NO: outside on ' + ', '.join(out) if out else 'not measured')}"
             f" ({len(bg)} pairs, {len(nj)} of them 'not judged' and read by the weaker reading)")
    vm = c.vbmeans(k)
    vb_ok = bool(vm) and not vm["worse"]
    L.append("    VBench not worse than dddd: " + ("VBench not run" if not vm else ("yes" if vb_ok else "NO: " + ", ".join(vm["worse"])) + f" ({vm['n']} pairs)"))
    first = c.look.splitlines()[0].strip().lower() if c.look else ""
    look_ok = first.startswith("verdict: no artifact")
    L.append("    no artifact on the look: " + ("the look: not done" if not c.look else c.look.splitlines()[0].split(":", 1)[1].strip()))
    serv = bool(fits and keeps_all and bg and not out and not soft and vb_ok and look_ok)
    c.words = {"fits": fits, "keeps": keeps_all, "keeps_word": keeps_word, "servable": serv, "vb": vm, "look_ok": look_ok, "soft": soft, "bg_out": out, "scenes": scs}
    L.append(f"    servable (all of the above): {'YES, as a proposal: the open condition is the look of the user at the pairs; nothing changes in serving' if serv else 'NO'}")
    L.append(f"    settings of this arm: {settings(w, k)}")
    return L


def gap_lines(cells):
    L = ["GAP to the 3.7 s target for the 10 s clip (one request, steady, no mp4 export)"]
    for c in cells:
        for k in c.kinds:
            t = c.times.get(k)
            if t:
                L.append(f"  {c.w}x768 {M.label(c.w, k):<18} {t['median']:.2f} s: {t['median'] - TARGET:+.2f} s to 3.7 s")
    c = cells[0]
    t = c.times.get(c.chosen or "arm") or c.times.get("arm")
    d = c.times.get("d4")
    if t and d:
        p, e = t["parts"], t["each"]
        L.append(f"  cuts measured here at {c.w}x768 ({M.label(c.w, c.chosen or 'arm')} against dddd): {d['median'] - t['median']:+.2f} s a clip "
                 f"(dddd's 4 full-size forwards {d['parts']['first pass']:.2f} s against first pass {p['first pass']:.2f} + upscaler {p['upscaler']:.2f} + second pass {p['second pass']:.2f} s)")
        u = c.times.get("up")
        if u and c.times.get("arm"):
            L.append(f"  first pass 672x384 in place of 896x512: {u['median'] - c.times['arm']['median']:.2f} s a clip (measured here)")
        L.append("  open cuts, seconds a clip:")
        if len(e["_second"]) > 1:
            L.append(f"    second pass's first forward over its second: {e['_second'][0] - e['_second'][1]:.2f} s (measured here; set-up of the full-size stage)")
        if len(e["_first"]) > 1:
            L.append(f"    first pass's first forward over its later ones: {e['_first'][0] - statistics.mean(e['_first'][1:]):.2f} s (measured here)")
        L.append(f"    host joining in the video decode: {p['decode joining']:.2f} s of the decode's {p['decode device'] + p['decode joining'] + p['decode other']:.2f} s (measured here; the device part is {p['decode device']:.2f} s)")
        L.append("    a sparse (Sol) forward in place of a dense one in the second pass: about 0.9 s (estimate from Lddd + overlap 32 at 8.95 s, task #1098, against "
                 "sized Ldds + overlap 32 at about 8.0 s, user correction 2074); not run here, its shimmer is unknown")
        floor = p["second pass"] + p["decode device"] + p["decode joining"] + p["decode other"]
        L.append(f"  the gap left: the two dense full-size forwards ({p['second pass']:.2f} s) and the video decode alone are {floor:.2f} s: "
                 f"no dense two-pass reaches 3.7 s at {c.w}x768; with the two set-up cuts and the sparse forward above taken (an estimate, none run) the clip would be about "
                 f"{t['median'] - (e['_second'][0] - e['_second'][1] if len(e['_second']) > 1 else 0) - (e['_first'][0] - statistics.mean(e['_first'][1:]) if len(e['_first']) > 1 else 0) - 0.9:.1f} s, "
                 f"{t['median'] - (e['_second'][0] - e['_second'][1] if len(e['_second']) > 1 else 0) - (e['_first'][0] - statistics.mean(e['_first'][1:]) if len(e['_first']) > 1 else 0) - 0.9 - TARGET:.1f} s over the target.")
    L.append("  earlier clip times, for scale: today's stream clip 9.3 s at 1344x768 and about 7 s at 1024x768 (message id 2165); dddd as a stream clip 9.97 s / 7.40 s "
             "(task #1086), 10.28 s / 7.26 s (task #1098); Lddd + overlap 32 8.95 s / 6.49 s (task #1098); task #1101's device stages for the two-call recipe 8.13 s / 6.99 s.")
    return L


STATIC = """MODEL CARD (https://huggingface.co/TenStrip/10Eros-Max, the card page read again 12:40 PST 12-01 through a fetch tool; the
workflow's own values are task #1094's reading, /home/smarton/fasth3/private/fine-noise/two-pass/TABLE.txt, not read again)
  the card, v1.0: "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2."
                  "First pass MP resolution around 0.4-0.6 will produce better quality."
                  "Using an upscale pass like in the workflows is still optimal but single pass is better than the beta7 version."
                  Not on the card: CFG, the shift for v1.0, the upscaler file's name, the second pass's denoise and steps (these
                  are the linked workflow's: lcm, "simple" at shift 12 video / 3 audio, no CFG, 8 forwards; the 2D latent
                  upscaler file; 3 lcm forwards "linear_quadratic" at denoise 0.3; target 1344x768; first pass 0.3 MP).
  same here       lcm sampler; "simple" schedule at shift 12 video / 3 audio and no CFG in the first pass; "linear_quadratic" at
                  denoise 0.3 in the second pass; the workflow's 2D latent upscaler file; sound from the first pass.
  differs (new in this task and task #1101)
                  first pass 4 forwards in place of the card's 8-12 (the workflow's 8);
                  second pass 2 forwards in place of the workflow's 3 (0.861111, 0.536111, 0);
                  first-pass size at 1344x768: 672x384 (0.26 MP) or 896x512 (0.46 MP) in place of the workflow's 736x416
                  (0.31 MP): the request has one scale for both sides, and from latent 48x84 it gives only 24x42, 32x56 or 40x70,
                  so 736x416 (latent 26x46) cannot be asked for as one request (on task #1104's landing the device upscaler
                  also refused 26 rows; task #1106's landing lifted that); 0.26 MP is under the card's 0.4-0.6 MP;
                  first-pass size at 1024x768: 640x480 (0.31 MP), the workflow's own scale 5/8, on task #1106's head with the
                  row fix (parity passed; landed on ltx-rt 13:57 PST 12-01); also under the card's 0.4-0.6 MP;
                  the upscaler runs on the device inside the one request (task #1104's port), not as a ComfyUI node on the host;
                  target 1024x768 beside the card's 1344x768.
  differs (as task #1094's table, restated)
                  BlockSparseAttention / VSA sparsity in the first pass: CUDA only, and the workflow's own note says bypassing
                  it is better on ErosMax v1: every forward dense here. Our Sol is another scheme: not an arm.
                  the 3D-conv upscaler file does not load without new code: not an arm.
                  start image: our pipeline's own start + last frame job at each pass's size.
                  noise draw order is diffusers': no bit parity with ComfyUI.
                  no RTX Video Super Resolution 1.3x and no film grain 0.005 after the decode.
                  file: Mystic 0.25 (v1tm025.safetensors), what we serve; the card's Turbo file was run with this recipe by
                  task #1037 on 11-30: no gain.

ONE REQUEST AGAINST TWO CALLS (task #1101's driver tt-project/t1101/drive_t1101.py beside the request's low-size path in
models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py at the rendered commits; read on the host CPU, nothing run)
  same            the prompt text, no CFG, both step lists (below), the lcm noise between first-pass steps (generator seed+1,
                  same shapes), the LANCZOS resize of the start and last frame to the low size, the latent normalisation
                  around the upscaler, sound from the first pass.
  first pass      (1) noise: the request draws frame-conditioning, video and sound noise once at FULL size from
                  Generator(seed) and gives the low-size pass the low frequencies of that video noise (an FFT crop,
                  lowres_noise_rows); the driver's first call draws all three straight at the low size. Same seed, another
                  noise: video, conditioning and sound.
                  (2) prompt tokens: with a start and last frame the prompt carries image tokens, and their count follows
                  the frame size. The request encodes the prompt once with the FULL-size frames and reuses those tokens
                  in the low-size pass; the driver's first call encodes with the low-size frames. (Text-only jobs: equal.)
  second pass     re-noise from Generator(seed+1000) and lcm noise from seed+1001 in the request; the driver's second call
                  uses seed and seed+1 again. Same formula and step list.
  so              it is more than another noise draw: the low-size pass also sees the full-size frames' image tokens.
                  Which of the two the ComfyUI workflow does for the image tokens was not read. A change that would make
                  the request equal to the two-call driver: draw the low-size noise directly, encode the prompt a second
                  time with the low-size frames for the first pass, reuse seed / seed+1 in the second pass: about 30-40
                  lines in the pipeline (an estimate from reading; not built, not ordered). Whether the difference costs
                  the gain is what the 5-seed means above measure; the one-seed gaps to task #1101 are in each scene's
                  'beside' lines.

SOURCES
  The recipe is the community ComfyUI workflow's and the 10Eros-Max card's as task #1094 read them (fine-noise/two-pass/
  TABLE.txt, SIGMAS.txt, ENHANCER.txt; tt-project/t1094/NOTES.md); the card page was read again today (above), the workflow
  file was not. Step lists: computed with our pipeline's own functions at the rendered commit and compared with task #1101's
  list, which was computed with ComfyUI's scheduler functions at commit 3b9177116cf537d4b31b5d09662743767dc60fa6
  (tt-project/t1105/sigmas1105.py; equal: first pass video 1.0, 0.972973, 0.923077, 0.8, 0; audio 1.0, 0.9, 0.75, 0.5, 0;
  second pass video 0.861111, 0.536111, 0; audio 0.607843, 0.224158, 0). The upscaler network is task #1104's port of the
  file's own module (its parity job 951 passed). No paper is in scope. Vendor claims used: none (the card's lines above are
  quoted as its words; none was relied on).
"""


def landed_lines():
    """Update of 13:45 PST, item 3: the two reference arm clips of each size again on the commit ltx-rt holds now."""
    old = M.kept()
    new = {r["name"]: r for r in M.load(f"{M.R}/out-landed/results.jsonl") if r.get("kept")}
    snd = {}
    p = f"{HERE}/landed1105.results"
    for ln in (open(p).read().splitlines() if os.path.exists(p) else []):
        if " sound samples: " in ln:
            n, v = ln.split(" sound samples: ")
            snd[n.strip()] = v.strip()
    L = ["ON THE LANDED COMMIT (update of 13:45 PST: are the clips the same on what ltx-rt holds now?)",
         f"  ltx-rt holds {NEWTIP[:12]} since 13:57 PST 12-01 (task #1106 landed). Above task #1104's landing {LANDED[:12]} it has three commits:",
         "  069ae7806ea3 and 1e65a37d3ef8 (the row fix) and 2c54fa19e0ee (the upscaler module without a dtype path nothing reached, its",
         "  output read back by the mesh composer: 50 lines of latent_upscaler_minimax_h3.py).",
         f"  Commit of each row: every 1344x768 row {LANDED[:12]} (job 983), every 1024x768 row 1e65a37d3ef8 (job 995). Neither is the tip,",
         "  so the two reference arm clips of each size were rendered again on the tip: same request, seeds and frames. Compared are",
         "  the raw decoded frames (crc32 over all 243) and the sound's samples:"]
    for w in (1344, 1024):
        for case, seed in M.REF:
            n = M.name_of(w, "arm", case, seed)
            a, b = old.get(n), new.get(n)
            if not a or not b:
                L.append(f"    {n}: not rendered again yet")
                continue
            same = a.get("crc32") == b.get("crc32")
            L.append(f"    {n}: frames {'BYTE-EQUAL' if same else 'NOT byte-equal'} (crc32 {a.get('crc32')} on {a['commit'][:12]}, {b.get('crc32')} on "
                     f"{b['commit'][:12]}, job {b['job']}{' (the id the broker gave after 999)' if b['job'] == '000' else ''}); sound {snd.get(n, 'not compared')}; time there {b['render_s']:.2f} s"
                     + (" (not steady: " + str(b["not_steady"]) + ")" if b.get("not_steady") else ""))
    return L


BIC_ROWS = {
    1024: ("task #1102's clip: ONE request, 640x480 first pass, 4 + 2 forwards, bicubic upscale in the request", "0.022 / 0.005",
           "its table; the first clip of its size; its second-pass sigmas are not on record", "P4-640-S2-learned", "0.017 / 0.007", "0.028 / 0.017",
           "whole frame 0.77x, window 1.40x"),
    1344: ("task #1101's P4-896-S2-plain: TWO calls, 896x512 first pass, 4 + 2 forwards, bicubic on the host", "0.016 / 0.006",
           "its table", "P4-896-S2-learned", "0.014 / 0.008", "0.028 / 0.025", "whole frame 0.88x, window 1.33x"),
}


def bicubic_lines():
    import bic1105 as B
    L = ["BICUBIC BESIDE LEARNED, hedgehog seed 42 (coordinator update of 15:17 PST 12-01; the bicubic clips are earlier tasks' clips:",
         "nothing was rendered for this)"]
    for w, (left, pl, src, arm, pa, pd, x) in BIC_ROWS.items():
        have = os.path.exists(f"{M.GIVE}/{B.pair_name(w)}")
        L.append(f"  {w}x768  {B.pair_name(w)} (and .1280.mp4){'' if have else '  [NOT BUILT]'}")
        L.append(f"    left:  {left}: shimmer_p90 {pl} ({src})")
        L.append(f"    right: this task's {arm}, one request, learned upscaler on the device: {pa}; dddd {pd}")
        L.append(f"    learned against bicubic: {x}; both under dddd on both numbers")
    L += ["  Same export, size, seed, frames, prompt and shimmer window on both sides; every row dense. The sides differ in more than the",
          "  upscale kind where named (two calls against one request; task #1102's sigmas). No one-request bicubic clip of this recipe",
          "  exists at 1344x768, and none with a 672x384 first pass (the 5-seed arm).",
          "  Earlier records of the bicubic kind (task #1101's table, two calls): hedgehog detail 12.76 against 8.34 for the learned clip at",
          "  1024x768 and 11.78 against 7.59 at 1344x768; a ghost outline on its bicubic alley clips, none on the learned ones.",
          "  No measure of this task was built or checked for a repainted background: these pairs are for the look."]
    return L


def landed_word(w):
    """One sentence for the report: the two reference arm clips of a size on the commit ltx-rt holds now."""
    old = M.kept()
    new = {r["name"]: r for r in M.load(f"{M.R}/out-landed/results.jsonl") if r.get("kept")}
    p = f"{HERE}/landed1105.results"
    txt = open(p).read() if os.path.exists(p) else ""
    names = [M.name_of(w, "arm", case, seed) for case, seed in M.REF]
    head = f"On the commit ltx-rt holds now ({NEWTIP[:12]}: task #1106 landed 13:57 PST, and the upscaler module changed after these rows' commit) "
    if any(n not in new or n not in old for n in names):
        return head + "the two reference arm clips are not rendered again yet (the job waits its turn on blx04)."
    diff = [n for n in names if old[n].get("crc32") != new[n].get("crc32") or f"{n} sound samples: same" not in txt]
    return head + "the two reference arm clips, rendered again, are " + ("byte-equal, frames and sound." if not diff else "NOT byte-equal: " + ", ".join(diff) + ".")


def table():
    cells = [c for c in (Cell(1344), Cell(1024)) if c.any]
    L = ["TABLE of task #1105: the short two-pass recipe (4 first-pass forwards, learned latent upscale on the device, 2 second-pass",
         "forwards) as ONE request, beside dddd (what streams render now); Mystic 0.25, 10 s with sound, start + last frame, blx04",
         f"Written {M.stamp()} by tt-project/t1105/table1105.py. Rule, written before any clip: RULE.txt in this folder.",
         "Numbers are measured by programs on the exported clips; the look is by an AI on stills. No person has looked yet:",
         "the open condition is the user's look at pairs/ (dddd left, the arm right). Nothing changes in serving or in any default.",
         "export: x264 veryfast crf 17, no sharpen (the served stream recipe), from lossless frames; arms are compared only at the",
         "same pixel size, length, seed, frames, prompt, attention mode (dense on every row) and export.",
         "Prompt on every clip: the case's clean video half (tt-project/t1094/cases.json), never the reference-sheet prompt.", ""]
    body = []
    for c in cells:
        body.extend(cell_lines(c))
        body.append("")
    head = ["SUMMARY"]
    for c in cells:
        wd = getattr(c, "words", {})
        k = c.chosen
        if k and c.times.get(k):
            head.append(f"  {c.w}x768: {M.label(c.w, k)}: fits {'yes' if wd.get('fits') else 'NO'} ({c.times[k]['median']:.2f} s against {M.LIMIT[c.w]} s; dddd {c.times['d4']['median']:.2f} s); "
                        f"keeps the gain: {wd.get('keeps_word', 'not read')}; servable by the rule: {'yes (a proposal)' if wd.get('servable') else 'NO'}")
        else:
            why = (c.ref.get('why') or 'no reference measure yet').rstrip('.')
            why = why[len('stop condition: '):] if why.lower().startswith('stop condition: ') else why
            t = {k: v['median'] for k, v in c.times.items() if v}
            ts = "; ".join(f"{M.label(c.w, k)} {v:.2f} s" for k, v in t.items())
            head.append(f"  {c.w}x768: stop condition, no arm qualifies ({why}){f' [limit {M.LIMIT[c.w]} s; {ts}]' if ts else ''}")
    for w in (1344, 1024):
        if w not in [c.w for c in cells]:
            head.append(f"  {w}x768: not run yet")
    head.append("")
    nd = f"{HERE}/notdone.txt"
    tail = gap_lines(cells) + [""] + landed_lines() + [""] + bicubic_lines() + [""] + STATIC.splitlines() + ["", "NOT DONE"] + (
        ["  " + ln for ln in open(nd).read().strip().splitlines()] if os.path.exists(nd) else ["  (list not written yet)"])
    text = "\n".join(L + head + body + tail) + "\n"
    open(f"{M.GIVE}/TABLE.txt.part", "w").write(text)
    os.replace(f"{M.GIVE}/TABLE.txt.part", f"{M.GIVE}/TABLE.txt")
    for c in cells:
        report(c)
    page(cells)
    print(f"{M.stamp()} TABLE.txt {len(text.splitlines())} lines, cells {[c.w for c in cells]}", flush=True)


def report(c):
    """The short text for the user (ttp notify) of one size."""
    w, k, wd = c.w, c.chosen, getattr(c, "words", {})
    com, jobs = commits_of(c)
    L = [f"Shimmer fix, short two-pass as ONE request with the upscaler on the device (task #1105): the {w}x768 table ({M.stamp()}; blx04 job {', '.join(jobs)}, "
         f"commit {', '.join(com)}, {M.HEAD_IS[w]}; Mystic 0.25, 10 s with sound, every forward dense; export x264 veryfast crf 17, no sharpen)."]
    if not k or not c.times.get(k):
        why = (c.ref.get('why') or 'stop condition: no arm qualifies').rstrip('.')
        L.append(f"{why[0].upper() + why[1:]}.")
    else:
        t, d = c.times[k], c.times["d4"]
        L.append(f"By the rule written first: {M.label(w, k)} (first pass {M.FIRST[(w, k)]}) "
                 f"{'FITS' if wd.get('fits') else 'does NOT fit'} ({t['median']:.2f} s against {M.LIMIT[w]} s; dddd {d['median']:.2f} s), "
                 f"keeps the shimmer gain: {wd.get('keeps_word', 'not read')}; servable by the rule: {'YES, as a proposal' if wd.get('servable') else 'NO'}.")
        L.append(f"Time by stage: {M.time_line(t)}")
        L.append("shimmer_p90 whole frame / window, mean of 5 seeds (lower is steadier):")
        for case, sc in wd.get("scenes", {}).items():
            if sc["n"] and sc["full"]:
                L.append(f"  {M.SCENE[case]}: {fmt2(sc['mean_a'])} beside dddd {fmt2(sc['mean_d'])} ({sc['mean_a'][0] / sc['mean_d'][0]:.2f}x / {sc['mean_a'][1] / sc['mean_d'][1]:.2f}x); "
                         f"worst seed {sc['worst'][0]} at {sc['worst'][2][0]}x / {sc['worst'][2][1]}x; {'keeps' if sc['keeps'] else 'does NOT keep'}"
                         f"{', clearly steadier' if sc['clearly'] else ''}")
            elif sc["n"]:
                r = sc["rows"][0]
                L.append(f"  {M.SCENE[case]}: {sc['n']} of 5 seeds (seed {r['seed']}: {fmt2(r['a'])} beside dddd {fmt2(r['d'])}): cannot be read")
            else:
                L.append(f"  {M.SCENE[case]}: not run")
        vm = wd.get("vb")
        bg = c.background(k)
        L.append("Background: " + ("OUTSIDE on " + ", ".join(wd["bg_out"]) if wd.get("bg_out") else f"no pair outside ({len(bg)} pairs)") + ". Detail: "
                 + ("softer on " + ", ".join(wd["soft"]) if wd.get("soft") else "not softer") + ". VBench: "
                 + ("not run" if not vm else ("worse on " + ", ".join(vm["worse"]) if vm["worse"] else f"not worse than dddd ({vm['n']} of 15 pairs{'' if vm['n'] >= 15 else ' scored so far, the rest follows in the table'})")) + ".")
        L.append("The look (an AI on stills and crops, not on the playing clip): " + (c.look.splitlines()[0].split(":", 1)[1].strip() if c.look else "not done") + ".")
        L.append(f"Settings: {settings(w, k)}.")
    extra = f"{HERE}/report-extra-{w}.txt"
    if os.path.exists(extra):
        L.append(open(extra).read().strip())
    L.append(landed_word(w))
    L.append(f"Pairs to play (dddd left, the arm right): {M.GIVE}/index.html ; table: {M.GIVE}/TABLE.txt . Your look at the pairs is the open condition; nothing changes in serving.")
    open(f"{M.REP}/report-cell-{w}.txt", "w").write("\n".join(L) + "\n")


def page(cells):
    e = html.escape
    H = ["<!doctype html><meta charset=utf-8><title>task 1105: short two-pass as one request beside dddd</title>",
         "<style>body{font:14px sans-serif;margin:20px;max-width:1320px}video{width:1280px;max-width:100%;background:#000}"
         "img{max-width:100%}h2{margin-top:36px}td,th{padding:2px 10px;text-align:left}.s{color:#555}</style>",
         "<h1>Short two-pass as ONE request with the upscaler on the device, beside dddd (task #1105)</h1>",
         f"<p>Each pair: <b>dddd left</b> (what streams render now), <b>the arm right</b>, same scene, seed, frames and prompt, labelled in the picture. "
         f"Mystic 0.25, 10 s with sound, every forward dense. Export x264 veryfast crf 17, no sharpen. The pair files are 1280 px wide; "
         f"each clip alone at full size is linked under its pair. Numbers: <a href=TABLE.txt>TABLE.txt</a>; rule written first: <a href=RULE.txt>RULE.txt</a>. "
         f"Page written {e(M.stamp())}. Measures are by programs, the look by an AI on stills: your look at these pairs is the open condition.</p>"]
    for c in cells:
        w = c.w
        H.append(f"<h2>{w}x768</h2>")
        for case, scene in M.SCENE.items():
            for s in SEEDS[case]:
                for k in M.ARMS[w]:
                    a, d = M.name_of(w, k, case, s), M.name_of(w, "d4", case, s)
                    pair = f"pairs/{a}.dddd-left.arm-right.1280.mp4"
                    if not os.path.exists(f"{M.GIVE}/{pair}"):
                        continue
                    pa, pd = c.p90(k, case, s), c.p90("d4", case, s)
                    num = f"shimmer_p90 whole frame / window: arm {fmt2(pa)}, dddd {fmt2(pd)}" if pa and pd else ""
                    H.append(f"<h3>{e(scene)} seed {s}: dddd | {e(M.label(w, k))}</h3><p class=s>{e(num)}</p>")
                    H.append(f"<video controls preload=none src=\"{pair}\"></video>")
                    links = [f"<a href=\"pairs/{a}.dddd-left.arm-right.mp4\">pair at full size</a>", f"<a href=\"clips/{d}.mp4\">dddd alone</a>", f"<a href=\"clips/{a}.mp4\">arm alone</a>"]
                    sd = f"for-the-page/{scene}-s{s}-{w}"
                    for nm in sorted(os.listdir(f"{M.GIVE}/{sd}")) if os.path.isdir(f"{M.GIVE}/{sd}") else []:
                        if nm.startswith(a + "."):
                            links.append(f"<a href=\"{sd}/{nm}\">{e(nm[len(a) + 1:])}</a>")
                    H.append("<p>" + " | ".join(links) + "</p>")
    import bic1105 as B
    H.append("<h2>Bicubic upscale beside the learned upscaler, hedgehog seed 42</h2>")
    H.append("<p class=s>Bicubic left (an earlier task's clip, nothing rendered for it), learned right (this task). Same export, size, seed, frames and prompt.</p>")
    for w, (left, pl, src, arm, pa, pd, x) in BIC_ROWS.items():
        if not os.path.exists(f"{M.GIVE}/{B.pair_name(w, True)}"):
            continue
        H.append(f"<h3>{w}x768: bicubic | {e(arm)}</h3><p class=s>{e(f'left: {left}: shimmer_p90 {pl} ({src}); right: {pa}; dddd {pd}')}</p>")
        H.append(f"<video controls preload=none src=\"{B.pair_name(w, True)}\"></video>")
        H.append(f"<p><a href=\"{B.pair_name(w)}\">pair at full size</a> | <a href=\"clips/{B.BIC[w][1]}.mp4\">bicubic alone</a> | <a href=\"clips/{B.BIC[w][2]}.mp4\">learned alone</a></p>")
    open(f"{M.GIVE}/index.html.part", "w").write("\n".join(H) + "\n")
    os.replace(f"{M.GIVE}/index.html.part", f"{M.GIVE}/index.html")
    R = ["Task #1105: the short two-pass recipe as ONE request with the learned latent upscaler on the device, beside dddd.",
         "", "index.html       the pairs to play, by size, scene and seed (dddd left, the arm right)",
         "TABLE.txt        every number, the verdict by the rule, the request settings, what was not done",
         "RULE.txt         the pass/miss rule, written before any clip was rendered; dated additions only",
         "pairs/           <arm clip>.dddd-left.arm-right.mp4 (full size) and .1280.mp4 (1280 px wide), labelled, with the arm's sound;",
         "                 <arm clip>.bicubic-left.learned-right.mp4: hedgehog seed 42, an earlier task's bicubic clip beside the learned one",
         "clips/           every clip alone (x264 veryfast crf 17, no sharpen, aac), playable on its own",
         "for-the-page/    stills per scene, seed and size: whole frames (dddd above the arm), the shimmer window, the alley's",
         "                 ghost crops (frames 120-200), full-size frames 80 and 160",
         "", "Names: d4-<width>-c<case>-s<seed> = dddd; p4s2l<first-pass width>-<width>-c<case>-s<seed> = the arm (4 first-pass",
         "forwards, 2 second-pass forwards, learned upscaler). Cases: 4 = hedgehog, a = alley, x = ex1. bicubic-...: the earlier tasks' clips.",
         f"Written {M.stamp()}."]
    open(f"{M.GIVE}/README.txt", "w").write("\n".join(R) + "\n")


def vblist(width):
    c = Cell(width)
    k = c.chosen or M.ARMS[width][0]
    os.makedirs(f"{M.OUT}/vb", exist_ok=True)
    rows = []
    for case in M.SCENE:
        for s in SEEDS[case]:
            names = [M.name_of(width, kk, case, s) for kk in (k, "d4")]
            if all(os.path.exists(f"{M.EXP}/{n}.mp4") for n in names):
                rows += [f"{M.EXP}/{n}.mp4 {n} {','.join(DIMS)} {M.OUT}/vb/{n}.log" for n in names]
    open(f"{M.OUT}/vb-{width}.list", "w").write("\n".join(rows) + "\n")
    print(f"{M.OUT}/vb-{width}.list {len(rows)} rows", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "vblist":
        vblist(int(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "write":
        table()
    else:
        raise SystemExit(__doc__)
