#!/usr/bin/env python3
"""Task 1756: the per-seed tables and the rule lines (NOTES.md, 03:46 PST) from the files the chain brought back.

  table1756.py <data dir> <man|woman>... [--json out.json]

Reads <data>/out/<pic>-<v1t|card>/{results,measures}.jsonl, <data>/read/pic-<pic>-<file>.jsonl, <data>/read/bg-<pic>.jsonl
and <data>/vbench/<pic>-<file>-<name>.log (`VB {json}`). A file that is not there yet leaves its lines `open`.
"""
import json
import re
import sys
from pathlib import Path

LINE = "the quick delivery arrives on tuesday morning before the market opens".split()
BAR, TWIN = 0.68, 13.06
SECS = ("encoder", "vae_encode", "denoising", "audio", "vae")
SEEDS = (42, 43, 44)
COMBO = {("pier", "va"): "pier-male", ("pier", "vb"): "pier-female", ("man", "va"): "man-male", ("man", "vb"): "man-female", ("woman", "vb"): "woman-female", ("woman", "va"): "woman-male"}
VKEY = {"va": "sA", "vb": "sB"}


def rows(p):
    try:
        return [json.loads(l) for l in open(p) if l.strip()]
    except OSError:
        return None


def by_name(p, timed=False):
    rs = rows(p)
    if rs is None:
        return None
    if timed:
        rs = [r for r in rs if r.get("event") is None and "total_s" in r and not r.get("warm_up")]
    return {r["name"]: r for r in rs if "name" in r}


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def f(x, n=2):
    return "-" if x is None else ("%." + str(n) + "f") % x


def in_order(text):
    """How many of the line's words are found in order in the text (longest common subsequence)."""
    t = re.sub(r"[^a-z' ]", " ", (text or "").lower()).split()
    prev = [0] * (len(t) + 1)
    for w in LINE:
        cur = [0]
        for j, x in enumerate(t):
            cur.append(prev[j] + 1 if x == w else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1], len(t)


def vb(data, pic, file, name):
    o = {}
    try:
        for l in open(Path(data) / "vbench" / ("%s-%s-%s.log" % (pic, file, name))):
            if l.startswith("VB "):
                o.update({k: v for k, v in json.loads(l[3:]).items() if isinstance(v, (int, float))})
    except OSError:
        pass
    return o


def split(rs):
    o = {"steps": mean([sum(r.get("steps_s") or []) for r in rs]), "n": len((rs[0].get("steps_s") or []))}
    for k in SECS:
        o[k] = mean([(r.get("sections") or {}).get(k, 0) for r in rs])
    o["setup"] = o["denoising"] - o["steps"]
    o["rest"] = mean([r["total_s"] for r in rs]) - sum(o[k] for k in SECS)
    return o


def picture(data, pic, verdict):
    P = {x: by_name(Path(data) / "read" / ("pic-%s-%s.jsonl" % (pic, x))) for x in ("v1t", "card")}
    B = by_name(Path(data) / "read" / ("bg-%s.jsonl" % pic))
    arms = ("anc", "va", "vb")
    if not P["v1t"] or not P["card"]:
        print("\npicture rows of the %s's picture: not read yet" % pic)
        return
    print("\n### picture, %s's picture (card / v1t per seed 42, 43, 44)" % pic)
    print("| arm | frame 0 r to picture | still flicker | window left | window right | luma 0/8/24/120 card-v1t (worst) | sharpness 0/8/24/120 card/v1t (lowest) | last frame r, offset card-v1t |")
    print("|---|---|---|---|---|---|---|---|")
    miss, wrong = [], []
    for a in arms:
        cells = {k: [] for k in ("r0", "sf", "wl", "wr")}
        worst_l, low_s, last = 0.0, 9.0, []
        for k, key in (("sf", "still_flicker"), ("wl", "wl"), ("wr", "wr")):
            cv = [P["card"].get("%s-s%d" % (a, s), {}).get(key) for s in SEEDS]
            vv = [P["v1t"].get("%s-s%d" % (a, s), {}).get(key) for s in SEEDS]
            cells[k] = " ".join("%s/%s" % (f(c, 3), f(v, 3)) for c, v in zip(cv, vv))
            if None in cv or None in vv:
                miss.append("P-A %s %s open" % (a, k))
                continue
            mc, mv = mean(cv), mean(vv)
            for s, c, v in zip(SEEDS, cv, vv):
                if c > 1.03 * v and not (c <= 0.15 and mc <= 1.03 * mv):
                    miss.append("P-A %s %s s%d %.3f over 1.03 x %.3f" % (a, k, s, c, v))
        for s in SEEDS:
            n = "%s-s%d" % (a, s)
            c, v = P["card"].get(n), P["v1t"].get(n)
            if not c or not v:
                miss.append("P-B %s open" % n)
                continue
            cells["r0"].append("%s/%s" % (f(c["r0"], 3), f(v["r0"], 3)))
            if min(c["r0"], v["r0"]) < 0.9:
                wrong.append("%s frame 0 r %.3f / %.3f" % (n, c["r0"], v["r0"]))
            for fr in ("0", "8", "24", "120"):
                d = c["luma"].get(fr, 0) - v["luma"].get(fr, 0)
                worst_l = d if abs(d) > abs(worst_l) else worst_l
                if abs(d) > 2.0:
                    miss.append("P-B1 %s f%s luma %+.2f" % (n, fr, d))
                cs = c["soft"].get(fr, c["detail"].get(fr))
                vs = v["soft"].get(fr, v["detail"].get(fr))
                if cs is not None and vs:
                    low_s = min(low_s, cs / vs)
                    if cs < 0.90 * vs:
                        miss.append("P-B2 %s f%s sharpness %.3f under 0.90 x %.3f" % (n, fr, cs, vs))
            if v["r_last"] >= 0.9:
                d = c["last_off"] - v["last_off"]
                last.append("%s/%s %+.2f" % (f(c["r_last"], 2), f(v["r_last"], 2), d))
                if abs(d) > 2.0:
                    miss.append("P-B3 %s last-frame offset %+.2f" % (n, d))
            else:
                last.append("%s/%s not read" % (f(c["r_last"], 2), f(v["r_last"], 2)))
        print("| %s | %s | %s | %s | %s | %+.2f | %.3f | %s |" % (a, " ".join(cells["r0"]), cells["sf"], cells["wl"], cells["wr"], worst_l, low_s, "; ".join(last)))
    print("\n| arm | background: ratio_own per seed | mean | static share card/v1t | camera px card/v1t | valid |")
    print("|---|---|---|---|---|---|")
    for a in arms:
        rs = [(B or {}).get("%s-s%d" % (a, s)) for s in SEEDS]
        if None in rs:
            miss.append("P-C %s open" % a)
            continue
        ok = [r for r in rs if r.get("valid") and r.get("ratio_own") is not None]
        m = mean([r["ratio_own"] for r in ok])
        sc, sv = mean([r.get("card_static") for r in rs]), mean([r.get("v1t_static") for r in rs])
        print("| %s | %s | %s | %s/%s | %s/%s | %s |" % (a, " ".join(f(r.get("ratio_own"), 3) for r in rs), f(m, 3), f(sc, 3), f(sv, 3),
              f(mean([r.get("card_cam") for r in rs]), 2), f(mean([r.get("v1t_cam") for r in rs]), 2),
              " ".join(("yes" if r.get("valid") else "no: %s" % r.get("why")) for r in rs)))
        if ok and m > 1.10:
            miss.append("P-C %s ratio_own mean %.3f over 1.10" % (a, m))
        if sc is not None and sv and sc < 0.7 * sv:
            miss.append("P-C %s static share %.3f under 0.7 x %.3f" % (a, sc, sv))
    print("\n| arm | VBench imaging card / v1t (seeds; mean) | motion smoothness card / v1t (seeds; mean) |")
    print("|---|---|---|")
    for a in arms:
        out = []
        for dim in ("imaging_quality", "motion_smoothness"):
            cv = [vb(data, pic, "card", "%s-s%d" % (a, s)).get(dim) for s in SEEDS]
            vv = [vb(data, pic, "v1t", "%s-s%d" % (a, s)).get(dim) for s in SEEDS]
            out.append("%s; %s / %s; %s" % (" ".join(f(x, 4) for x in cv), f(mean(cv), 4), " ".join(f(x, 4) for x in vv), f(mean(vv), 4)))
            if None in cv or None in vv:
                miss.append("P-D %s %s open" % (a, dim))
            elif mean(cv) < mean(vv) - (max(vv) - min(vv)):
                miss.append("P-D %s %s %.4f under %.4f - %.4f" % (a, dim, mean(cv), mean(vv), max(vv) - min(vv)))
        print("| %s | %s | %s |" % (a, out[0], out[1]))
    verdict["picture-" + pic] = {"miss": miss, "wrong_picture": wrong}
    print("\npicture lines, %s's picture: %s%s" % (pic, "hold (P-E, the stills, is read by eye)" if not miss else "; ".join(miss),
          ("; PICTURE NOT PROVEN: " + "; ".join(wrong)) if wrong else ""))


def sound(data, pic, verdict):
    P = {x: by_name(Path(data) / "read" / ("pic-%s-%s.jsonl" % (pic, x))) for x in ("v1t", "card")}
    if not P["v1t"] or not P["card"]:
        return
    print("\n### the sound's own quality, %s's picture (card / v1t, mean of 3 seeds)" % pic)
    print("| arm | RMS dBFS | peak | clipped share | noise floor dBFS |")
    print("|---|---|---|---|---|")
    miss = []
    for a in ("anc", "va", "vb"):
        g = {}
        for x in ("card", "v1t"):
            ss = [P[x].get("%s-s%d" % (a, s), {}).get("sound") for s in SEEDS]
            ss = [s for s in ss if s]
            g[x] = {k: mean([s[k] for s in ss]) for k in ("rms_db", "peak", "clipped", "floor_db")} if ss else None
            if ss:
                g[x]["clip_max"] = max(s["clipped"] for s in ss)
        if not g["card"] or not g["v1t"]:
            miss.append("Q %s open" % a)
            continue
        print("| %s | %s / %s | %s / %s | %s / %s | %s / %s |" % (a, f(g["card"]["rms_db"], 1), f(g["v1t"]["rms_db"], 1), f(g["card"]["peak"], 3), f(g["v1t"]["peak"], 3),
              f(g["card"]["clipped"], 5), f(g["v1t"]["clipped"], 5), f(g["card"]["floor_db"], 1), f(g["v1t"]["floor_db"], 1)))
        if g["card"]["clip_max"] > 0.01 and g["v1t"]["clip_max"] <= 0.01:
            miss.append("Q %s clipped share %.4f only with the card file" % (a, g["card"]["clip_max"]))
        if a != "anc" and g["card"]["floor_db"] > g["v1t"]["floor_db"] + 6:
            miss.append("Q %s noise floor %.1f dB over v1t's %.1f by more than 6" % (a, g["card"]["floor_db"], g["v1t"]["floor_db"]))
    verdict["sound-" + pic] = {"miss": miss}
    print("sound's own quality, %s's picture: %s" % (pic, "no card-only fault" if not miss else "; ".join(miss)))


def main():
    a = sys.argv[1:]
    out = None
    if "--json" in a:
        i = a.index("--json")
        out = a[i + 1]
        del a[i : i + 2]
    data, pics = a[0], a[1:]
    verdict = {}
    for pic in pics:
        R = {x: by_name(Path(data) / "out" / ("%s-%s" % (pic, x)) / "results.jsonl", True) for x in ("v1t", "card")}
        M = {x: by_name(Path(data) / "out" / ("%s-%s" % (pic, x)) / "measures.jsonl") for x in ("v1t", "card")}
        if not R["v1t"] or not R["card"]:
            print("## %s's picture: no result rows yet" % pic)
            continue
        print("## %s's picture" % pic)
        print("\n### voice and line (seeds 42 / 43 / 44)")
        print("| combination | file | similarity to the voice given | mean | at 0.68 | to the other voice | line words in order of 11 | WER | words said |")
        print("|---|---|---|---|---|---|---|---|---|")
        for v in ("va", "vb"):
            combo = COMBO[(pic, v)]
            g = {}
            for x in ("v1t", "card"):
                ms = [(M[x] or {}).get("%s-s%d" % (v, s)) for s in SEEDS]
                if None in ms:
                    g[x] = None
                    print("| %s | %s | not measured yet | | | | | | |" % (combo, x))
                    continue
                sim = [m.get(VKEY[v]) for m in ms]
                oth = [m.get("sB" if v == "va" else "sA") for m in ms]
                wo = [in_order(m.get("text")) for m in ms]
                g[x] = {"sim": sim, "mean": mean(sim), "at": sum(1 for s in sim if s is not None and s >= BAR), "words": [w[0] for w in wo]}
                print("| %s | %s | %s | %s | %d of 3 | %s | %s | %s | %s |" % (combo, x, " / ".join(f(s, 3) for s in sim), f(g[x]["mean"], 3), g[x]["at"],
                      " / ".join(f(s, 3) for s in oth), " / ".join(str(w[0]) for w in wo), " / ".join(f(m.get("wer_line")) for m in ms), " / ".join(str(w[1]) for w in wo)))
            if g.get("v1t") and g.get("card") and None not in g["card"]["sim"] + g["v1t"]["sim"]:
                c, t = g["card"], g["v1t"]
                V = (c["at"] >= 2 or c["mean"] - t["mean"] >= 0.10) and c["mean"] >= t["mean"] - 0.05
                W = min(c["words"]) >= 10
                verdict[combo] = {"V": V, "W": W, "card": [round(s, 3) for s in c["sim"]], "v1t": [round(s, 3) for s in t["sim"]], "card_mean": round(c["mean"], 3),
                                  "v1t_mean": round(t["mean"], 3), "card_at_bar": c["at"], "v1t_at_bar": t["at"], "card_words": c["words"], "v1t_words": t["words"]}
            else:
                verdict[combo] = {"V": None, "W": None}
        ns = {}
        for x in ("v1t", "card"):
            ms = [(M[x] or {}).get("anc-s%d" % s) for s in SEEDS]
            if None not in ms:
                ns[x] = "sA %s, sB %s, words said %s" % (" / ".join(f(m.get("sA"), 2) for m in ms), " / ".join(f(m.get("sB"), 2) for m in ms), " / ".join(str(in_order(m.get("text"))[1]) for m in ms))
        if ns:
            print("\nno sound reference (not judged): " + "; ".join("%s: %s" % kv for kv in ns.items()))
        print("\n### seconds a clip (total_s, one job; seeds 42 / 43 / 44)")
        print("| arm | card | v1t | card - v1t (mean) | card mean - 13.06 twin |")
        print("|---|---|---|---|---|")
        allc, allv = [], []
        for arm in ("anc", "va", "vb"):
            c = [R["card"].get("%s-s%d" % (arm, s), {}).get("total_s") for s in SEEDS]
            t = [R["v1t"].get("%s-s%d" % (arm, s), {}).get("total_s") for s in SEEDS]
            allc += c
            allv += t
            d = None if mean(c) is None or mean(t) is None else mean(c) - mean(t)
            print("| %s | %s | %s | %s | %s |" % (arm, " / ".join(f(x) for x in c), " / ".join(f(x) for x in t), "-" if d is None else "%+.2f" % d, "-" if mean(c) is None else "%+.2f" % (mean(c) - TWIN)))
        S = {"complete": None not in allc + allv}
        if mean(allc) is not None and mean(allv) is not None:
            S.update(card=round(mean(allc), 3), v1t=round(mean(allv), 3), diff=round(mean(allc) - mean(allv), 3), n=[len([x for x in allc if x is not None]), len([x for x in allv if x is not None])])
            for x in ("card", "v1t"):
                new = [R[x].get(n, {}).get("total_s") for n in ("va-s42", "vb-s42")]
                again = [R[x].get("%s-s%d" % (v, s), {}).get("total_s") for v in ("va", "vb") for s in (43, 44)]
                S[x + "_new_voice"], S[x + "_same_voice"] = (round(mean(new), 3) if mean(new) is not None else None), (round(mean(again), 3) if mean(again) is not None else None)
                S[x + "_nosound"] = mean([R[x].get("anc-s%d" % s, {}).get("total_s") for s in SEEDS])
                rs = [R[x][n] for n in R[x] if not n.startswith("anc")]
                if rs:
                    sp = split(rs)
                    print("%s, clips with a voice: %d steps x %.3f = %.2f s + set-up %.2f + prompt encode %.2f + picture encode %.2f + sound %.2f + decode %.2f + residue %.2f (in no stage's timer) = %.2f s" % (
                        x, sp["n"], sp["steps"] / max(1, sp["n"]), sp["steps"], sp["setup"], sp["encoder"], sp["vae_encode"], sp["audio"], sp["vae"], sp["rest"], mean([r["total_s"] for r in rs])))
            S["hold"] = S["complete"] and S["diff"] <= 0.2
            print("all timed clips: card %.2f s, v1t %.2f s, card - v1t %+.2f s (line 0.2): %s; a new voice card %s / v1t %s, the same voice again card %s / v1t %s; against the 13.06 s twin: card with the same voice again %s (line 0.5)" % (
                S["card"], S["v1t"], S["diff"], "holds" if S["hold"] else ("misses" if S["complete"] else "open, clips missing"), f(S["card_new_voice"]), f(S["v1t_new_voice"]), f(S["card_same_voice"]), f(S["v1t_same_voice"]),
                "-" if S["card_same_voice"] is None else "%+.2f" % (S["card_same_voice"] - TWIN)))
        verdict["seconds-" + pic] = S
        picture(data, pic, verdict)
        sound(data, pic, verdict)
        print()
    print("VERDICT " + json.dumps(verdict))
    if out:
        Path(out).write_text(json.dumps(verdict, indent=1) + "\n")


if __name__ == "__main__":
    main()
