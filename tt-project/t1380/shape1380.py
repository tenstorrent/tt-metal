"""shape1380.py <shape> [--json]   (task #1380, rule addition M3 of 19:08 PST 12-05)

The table of one further shape (st31, st4, ero4): tree request against text-only prompt from the same noise, seeds
42, 43, 44, and the reading by M3 of /home/smarton/fasth3/private/blur-textonly/RULE-TEXTONLY.txt. Reads only what
post1380b.sh wrote under /home/smarton/fasth3/private/blur-textonly/<shape> and the clip records of the job;
TT Console's row is its start-picture row measured in .../t10. Background classes and the crop look are AI looks
and are written by hand into <shape>/LOOK.txt (shown at the end when there).
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table1380 as T  # noqa: E402

BT = "/home/smarton/fasth3/private/blur-textonly"
OUT = "/home/smarton/fasth3/data/t1380/out/ero"
SHAPES = {"st31": ("ero-ex4fl-10-f3r1e", "ErosMax v1t, first+last frame (stream), 3 small + 1 full Euler", True),
          "st4": ("ero-ex4fl-10-f4e", "ErosMax v1t, first+last frame (stream) as served: one pass, 4 Euler forwards", True),
          "ero4": ("ero-ex4s-10-f4r3l", "ErosMax v1t, start picture, 4 small + 3 full LCM", False)}
SEEDS, FR = (42, 43, 44), (0, 8, 24, 120)


def noise_key(r):
    return json.dumps([r.get("noise_sha256"), r.get("lowres_noise_sha256"), [h.get("noise") for h in r.get("handoff") or []],
                       [x.get("generator") for x in r.get("lcm_steps") or []], [k.get("rows") for k in r.get("keyframe_encode") or []]], sort_keys=True)  # fmt: skip


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if len(v) == len(SEEDS) else None


def f(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def vb(p):
    if not os.path.exists(p):
        return None
    m = re.search(r'"dynamic_degree":\s*([\d.]+)', open(p).read())
    return float(m.group(1)) if m else None


def main():
    shape = sys.argv[1]
    stem, what, stream = SHAPES[shape]
    R, C = f"{BT}/{shape}", f"{BT}/t10"
    rows4 = {}
    if os.path.exists(f"{R}/rows.jsonl"):
        for line in open(f"{R}/rows.jsonl"):
            d = json.loads(line)
            rows4[d["name"]] = d
    head, mot = T.jload(f"{R}/headdrop.json") or {}, T.jload(f"{R}/motion2.json") or {}
    G = {}
    for arm in ("tree", "text", "console"):
        for s in SEEDS:
            n, base = (f"ttc-s{s}", C) if arm == "console" else (f"{stem}-{arm}-s{s}", R)
            x = "" if arm == "console" else "-raw"
            rec = T.jload(f"{OUT}/{n}.json") if arm != "console" else None
            bg = T.jload(f"{base}/bgkept/{n}{x}.json")
            hd = (head if arm != "console" else T.jload(f"{C}/headdrop.json") or {}).get(n)
            G[arm, s] = {"pf": T.perframe(base, "pf-fur", n + x), "chest": T.perframe(base, "pf-chest", n + x),
                         "first": T.first(base, n + x), "dark": T.dark(base, n + x), "bg": bg and bg.get("kept_min"),
                         "rec": rec, "head": hd, "mot": mot.get(n), "r4": rows4.get(n + "-raw"),
                         "dd": vb(f"{base}/vb/{n}.dd.log")}  # fmt: skip
    L = []
    P = L.append
    P(f"SHAPE {shape}: {what}; hedgehog ex4, 10 s 1344x768, seeds 42/43/44; tree request (picture in prompt) against text-only prompt, same noise")
    jobs = sorted({str(G[a, s]["rec"].get("job")) for a in ("tree", "text") for s in SEEDS if G[a, s]["rec"] and G[a, s]["rec"].get("job")})
    eq = {s: bool(G["tree", s]["rec"] and G["text", s]["rec"]) and noise_key(G["tree", s]["rec"]) == noise_key(G["text", s]["rec"]) for s in SEEDS}
    lat = {s: bool(G["tree", s]["rec"] and G["text", s]["rec"]) and G["tree", s]["rec"].get("latent_sha256") != G["text", s]["rec"].get("latent_sha256") for s in SEEDS}
    P("equal noise (every draw's sha256, low-res draws, hand-off noise, LCM generator states, keyframe rows): "
      + " ".join(f"s{s} {'yes' if eq[s] else 'NO'}" for s in SEEDS) + "; latents differ: " + " ".join(f"s{s} {'yes' if lat[s] else 'NO'}" for s in SEEDS)
      + (f"; blx04 job {', '.join(jobs)}" if jobs else ""))
    for arm in ("tree", "text"):
        r = G[arm, 42]["rec"] or {}
        p = (r.get("prompt") or [{}])[0]
        w = {s: (G[arm, s]["rec"] or {}).get("warnings") for s in SEEDS}
        P(f"  {arm}: prompt encode asked {p.get('asked')} ran {p.get('ran')}, pictures in prompt {p.get('pictures_in_prompt')}, rows {p.get('rows')}, "
          f"pictures sent {r.get('pictures')}; forwards {r.get('ran_forwards')}; warnings " + " ".join(f"s{s} {'none' if w[s] == [] else w[s]}" for s in SEEDS))

    def col(arm, fn):
        v = [fn(G[arm, s]) if G[arm, s] else None for s in SEEDS]
        return v, mean(v)

    def row(label, fn, n=2, arms=("tree", "text", "console")):
        cells = {}
        for arm in arms:
            try:
                v, m = col(arm, fn)
            except (TypeError, KeyError, AttributeError, IndexError):
                v, m = [None] * 3, None
            cells[arm] = m
            L.append(f"  {label:26s} {arm:8s} " + " ".join(f"{f(x, n):>7s}" for x in v) + f"  mean {f(m, n):>7s}")
        return cells

    P(f"  {'row':26s} {'arm':8s} " + " ".join(f"{'s' + str(s):>7s}" for s in SEEDS) + "  (console = TT Console's start-picture clips)")
    det = {fr: row(f"head detail f{fr}", lambda g, fr=fr: g["pf"]["detail"].get(fr)) for fr in FR}
    che = {fr: row(f"chest detail f{fr}", lambda g, fr=fr: g["chest"]["detail"].get(fr)) for fr in (8, 24, 120)}
    flf = row("fur flicker", lambda g: g["pf"]["flicker"])
    flt = row("sign-text flicker", lambda g: g["first"]["text"])
    fll = row("leaves flicker", lambda g: g["first"]["leaves"])
    bgk = row("bg kept_min", lambda g: g["bg"], 3)
    ds = row("frame 0 fit slope", lambda g: g["dark"][0][0], 3)
    do = row("frame 0 fit offset", lambda g: g["dark"][0][1], 1)
    lum = {fr: row(f"head luma f{fr}", lambda g, fr=fr: g["pf"]["luma"].get(fr), 1) for fr in (8, 24, 120)}
    row("head drop D px (export)", lambda g: float(g["head"]["D"]), 0)
    row("ducks (D >= 3 px)", lambda g: float(bool(g["head"]["ducks"])), 0)
    row("corr whole f120", lambda g: g["mot"]["corr"]["120"], 3, ("tree", "text"))
    row("corr whole f239", lambda g: g["mot"]["corr"]["239"], 3, ("tree", "text"))
    row("corr head f120", lambda g: g["mot"]["corr_head"]["120"], 3, ("tree", "text"))
    row("corr head f239", lambda g: g["mot"]["corr_head"]["239"], 3, ("tree", "text"))
    row("frame-to-frame change", lambda g: g["mot"]["mean_abs_diff"], 2, ("tree", "text"))
    row("dynamic_degree", lambda g: g["dd"], 2, ("tree", "text"))
    lp = row("last_psnr dB", lambda g: g["r4"]["last_psnr"], 2, ("tree", "text"))
    ll = row("last_luma", lambda g: g["r4"]["last_luma"], 1, ("tree", "text"))
    sec = row("seconds per clip", lambda g: g["rec"]["render_s"] if g["rec"]["timed"] else None, 2, ("tree", "text"))
    for arm in ("tree", "text"):
        t = [G[arm, s]["rec"]["render_s"] for s in SEEDS[1:] if G[arm, s]["rec"] and G[arm, s]["rec"].get("timed")]
        sec[arm] = sum(t) / len(t) if t else None
    P(f"  seconds per clip, timed clips only (seeds 43, 44; a recipe's first clip of an arm is not timed): tree {f(sec['tree'])} text {f(sec['text'])}")

    ok = all(eq.values()) and all(G[a, s]["pf"] for a in ("tree", "text") for s in SEEDS)
    V = {}
    P("Reading by M3 (text-only against the shape's tree request, three-seed means)")
    if not ok:
        P("  CANNOT BE DECIDED: a clip or a measure is missing, or the noise of a pair differs")
    else:
        rel = lambda c: c["text"] / c["tree"] - 1  # noqa: E731
        V["flicker"] = rel(flf) < 0.03 and rel(flt) < 0.03 and rel(fll) < 0.03
        P(f"  flicker: fur {f(flf['text'])} against {f(flf['tree'])} ({rel(flf) * 100:+.1f}%), sign text {f(flt['text'])} against {f(flt['tree'])} "
          f"({rel(flt) * 100:+.1f}%), leaves {f(fll['text'])} against {f(fll['tree'])} ({rel(fll) * 100:+.1f}%) -> {'HOLDS' if V['flicker'] else 'FAILS'} (each under +3%)")
        V["background"] = bgk["text"] is not None and bgk["tree"] is not None and bgk["text"] > bgk["tree"] - 0.005
        P(f"  background: kept_min {f(bgk['text'], 3)} against {f(bgk['tree'], 3)} -> {'HOLDS' if V['background'] else 'FAILS'} (not lower; the class by look is in LOOK.txt)")
        d0 = det[0]["text"] - det[0]["tree"]
        V["frame 0"] = abs(d0) <= 0.1 and abs(ds["text"] - ds["tree"]) <= 0.02 and abs(do["text"] - do["tree"]) <= 2
        P(f"  frame 0: head detail {f(det[0]['text'])} against {f(det[0]['tree'])} ({d0:+.2f}, within 0.1); fit {f(ds['text'], 3)} {do['text']:+.1f} against "
          f"{f(ds['tree'], 3)} {do['tree']:+.1f} (slope within 0.02, offset within 2) -> {'HOLDS' if V['frame 0'] else 'FAILS'}")
        dif = {fr: det[fr]["text"] - det[fr]["tree"] for fr in (8, 24, 120)}
        V["fur"] = all(v > -0.3 for v in dif.values())
        P("  fur (head window, frames 8/24/120): text-only less tree " + ", ".join(f"{dif[fr]:+.2f}" for fr in (8, 24, 120))
          + f" -> {'HOLDS' if V['fur'] else 'FAILS'} (none lower by 0.3 or more); +0.3 gain at one or more: {'yes' if any(v >= 0.3 for v in dif.values()) else 'no'}")
        P("    text-only " + " / ".join(f(det[fr]["text"]) for fr in (8, 24, 120)) + ", tree " + " / ".join(f(det[fr]["tree"]) for fr in (8, 24, 120))
          + ", TT Console (start picture) " + " / ".join(f(det[fr]["console"]) for fr in (8, 24, 120)) + "; chest fur text-only less tree "
          + ", ".join(f"{che[fr]['text'] - che[fr]['tree']:+.2f}" for fr in (8, 24, 120)))
        if stream:
            V["last frame"] = lp["text"] is not None and lp["text"] >= lp["tree"] - 0.5 and abs(ll["text"]) <= abs(ll["tree"]) + 2
            P(f"  last frame (stream): last_psnr {f(lp['text'])} against {f(lp['tree'])} dB (not lower by more than 0.5), last_luma {ll['text']:+.1f} against "
              f"{ll['tree']:+.1f} (not further from 0 by more than 2) -> {'HOLDS' if V['last frame'] else 'FAILS'}")
        P(f"  M3 for {shape}: text-only {'HOLDS' if all(V.values()) else 'MISSES'} on the measured lines"
          + ("" if all(V.values()) else " (" + ", ".join(k for k, v in V.items() if not v) + ")") + "; the background class by look can still turn it: LOOK.txt")
    if os.path.exists(f"{R}/LOOK.txt"):
        P("LOOK.txt (AI looks, stills only):")
        L.extend("  " + x.rstrip() for x in open(f"{R}/LOOK.txt").read().splitlines()[:30])
    if "--json" in sys.argv:
        print(json.dumps({"shape": shape, "equal_noise": eq, "lines": V, "seconds": sec}))
    else:
        print("\n".join(L))


main()
