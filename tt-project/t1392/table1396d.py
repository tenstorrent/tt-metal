#!/usr/bin/env python3
"""table1396d.py <job out dir> <results dir>: the rows of arm l75 (task #1396 part D, blx04 job 232).

Arm l75 = blx04 job 175's full-file recipe (Mystic 0.25 on the full ErosMax file, LightX2V v1.3 adapter, 4 small + 3 full
LCM, learned upscale, tree request) with the adapter at 0.75. Reads the job's clip records and post1396d.sh's measures;
prints the record checks of RULE-L75.txt (which clips count), the rows per seed, and lines a, c, d, e, f by the numbers
in reading 1 (served Mystic, tree request) and reading 2 (served Mystic, text-only prompt). The looks of lines a and b
are not in here. The limits are the rule file's own numbers. CPU only, python -I.
"""
import json, pathlib, re, sys, time

SRC, R = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
J175 = pathlib.Path("/home/smarton/fasth3/data/t1386/out/v1nm025lx")                # job 175's records (read only)
F175 = pathlib.Path("/home/smarton/fasth3/private/blur-textonly/mystic-fullfile")   # job 175's measures (read only)
ENV = {"H3_SOL_DENSE_JOB": "1", "MINIMAX_H3_LOWRES_STEPS": "4", "MINIMAX_H3_LOWRES_SCALE": "2/3",
       "MINIMAX_H3_REFINE_STEPS": "3", "MINIMAX_H3_LOWRES_UPSCALE": "learned", "MINIMAX_H3_SAMPLER": "lcm"}
NOISE = {42: "8373e3a61427c5c3", 43: "43ac775f2b95f8c3", 44: "3cf73970d8b8d41b"}
SEEDS = (42, 43, 44); FR = (8, 24, 120)
A = {42: 0.59, 43: 0.57, 44: 0.78}
# reading 1: served Mystic, tree request. reading 2: served Mystic, text-only prompt (job 156). Limits as RULE-L75.txt has them.
C = {1: ((1.06, 1.46, 2.06), (1.03, 1.42, 2.00)), 2: ((1.34, 1.48, 1.65), (1.30, 1.44, 1.60))}   # (reference, misses at or under)
D_HEAD = {1: (5.01, 5.16), 2: (1.86, 1.92)}                                                       # (reference, misses at or over)
D_WHOLE1 = (2.85, 2.94)
E_REF = {1: 2, 2: 2}                                                                              # misses on 3 seeds
F_HEAD = {1: ((-5.6, -5.8, -22.4), (-7.6, -7.8, -24.4)), 2: ((-5.7, -5.9, -5.1), (-7.7, -7.9, -7.1))}  # (reference, misses under)
F_WHOLE1 = ((-4.0, -4.3, 1.0), (-6.0, -6.3, -1.0))


def jl(p):
    try:
        t = pathlib.Path(p).read_text().strip()
    except OSError:
        return None
    for s in (t, t.splitlines()[-1] if t else ""):
        try:
            return json.loads(s)
        except ValueError:
            pass
    return None


def pf(p):
    none = {"flicker": None, "detail": [None] * 3, "luma": [None] * 3}
    try:
        t = pathlib.Path(p).read_text()
    except OSError:
        return none
    m = re.search(r"flicker\s+([\d.]+)", t); rows = {}
    for key in ("frame", "detail", "luma"):
        g = re.search(r"^\s*%s\s*:\s*(.*)$" % key, t, re.M)
        rows[key] = [float(x) for x in g.group(1).split()] if g else []
    at = lambda key, f: dict(zip(rows["frame"], rows[key])).get(float(f))
    return {"flicker": float(m.group(1)) if m else None, "detail": [at("detail", f) for f in FR], "luma": [at("luma", f) for f in FR]}


def first(p):
    try:
        m = re.search(r"static text\s+([\d.]+)\s+leaves\s+([\d.]+)", pathlib.Path(p).read_text())
    except OSError:
        m = None
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


mean = lambda xs: None if not xs or any(x is None for x in xs) else sum(xs) / len(xs)
f2 = lambda x, n=2: "-" if x is None else ("%." + str(n) + "f") % x
sl = lambda xs, n=2: " / ".join(f2(x, n) for x in xs)
r2 = lambda x, n=2: None if x is None else round(x, n)     # a mean is judged as it is printed
P = print


def check(s, r, old):
    """why a clip does not count (RULE-L75.txt: the keys, 4 + 3 forwards, LCM, job 175's first-draw video noise); [] = it counts"""
    bad = []
    if (r.get("request_env") or {}) != ENV:
        bad.append("request keys differ: %s" % json.dumps(r.get("request_env"), sort_keys=True))
    n = ((r.get("noise_sha256") or [{}])[0] or {}).get("video") or ""
    if not n or not (n.startswith(NOISE[s]) or NOISE[s].startswith(n)):
        bad.append("first-draw video noise %s, job 175's %s" % (n or "none", NOISE[s]))
    if (r.get("lowres_forwards"), r.get("refine_forwards")) != (4, 3):
        bad.append("forwards %s small + %s full" % (r.get("lowres_forwards"), r.get("refine_forwards")))
    if not (r.get("sampler") == r.get("sampler_small") == r.get("sampler_refine") == "lcm"):
        bad.append("sampler %s / %s / %s" % (r.get("sampler"), r.get("sampler_small"), r.get("sampler_refine")))
    if r.get("error"):
        bad.append("error %s" % str(r["error"])[:120])
    return bad


def beside(r, old):
    """fields that should equal job 175's record of the same seed (not part of the counting rule; named when they differ)"""
    out = []
    for k in ("upscale", "lowres_latent", "step_cache_default", "prompt_arm", "video_sigmas", "refine_video_sigmas", "frames", "size", "sampler_log"):
        if k in old and r.get(k) != old.get(k):
            out.append("%s %s (job 175: %s)" % (k, json.dumps(r.get(k))[:80], json.dumps(old.get(k))[:80]))
    a, b = (([d.get("video") for d in (x.get("noise_sha256") or [])]) for x in (r, old))
    if a != b:
        out.append("later noise draws differ from job 175's: %s (job 175: %s)" % (a, b))
    return out


hd = jl(R / "headdrop.json") or {}; hd175 = jl(F175 / "headdrop.json") or {}
clips = {}
for c in sorted((R / "clips").glob("*-raw.mp4")):
    n = c.name[:-len("-raw.mp4")]; m = re.search(r"-s(4[234])(?=-|$)", n)
    if not m:
        continue
    s = int(m.group(1)); rec = jl(SRC / (n + ".json")) or {}; old = jl(J175 / ("v1nm025lx-ex4s-10-f4-2p-s%d.json" % s)) or {}
    clips[s] = {"name": n, "rec": rec, "old": old, "bad": check(s, rec, old) if rec else ["no record"], "beside": beside(rec, old) if rec else [],
                "bg": jl(R / "bgkept" / (n + "-raw.json")) or {}, "fur": pf(R / "pf-fur" / (n + "-raw.txt")), "m16": pf(R / "pf-m16" / (n + "-raw.txt")),
                "first": first(R / "first" / (n + "-raw.txt")), "hd": hd.get(n) or {}}
one = {s: {"bg": jl(F175 / "bgkept" / ("lxf-ex4s-10-f4-2p-tree-s%d-raw.json" % s)) or {}, "fur": pf(F175 / "pf-fur" / ("lxf-ex4s-10-f4-2p-tree-s%d-raw.txt" % s)),
           "m16": pf(F175 / "pf-m16" / ("lxf-ex4s-10-f4-2p-tree-s%d-raw.txt" % s)), "first": first(F175 / "first" / ("lxf-ex4s-10-f4-2p-tree-s%d-raw.txt" % s)),
           "hd": hd175.get("lxf-ex4s-10-f4-2p-tree-s%d" % s) or {}, "rec": jl(J175 / ("v1nm025lx-ex4s-10-f4-2p-s%d.json" % s)) or {}} for s in SEEDS}
text = {s: pf(R / "pf-m16-served-text" / ("mys-ex4s-10-f8r3l-text-s%d-raw.txt" % s)) for s in SEEDS}

P("TABLE of task 1396 part D (arm l75: the full-file recipe with the LightX2V adapter at 0.75), written " + time.strftime("%Y-%m-%d %H:%M %Z"))
P("clips: blx04 job 232 (%s); hedgehog ex4, 10 s (243 frames) 1344x768, tree request, seeds 42 / 43 / 44, job 175's noise." % SRC)
P("rule: /home/smarton/fasth3/private/blur-textonly/mystic-fullfile/RULE-L75.txt. raw export = x264 veryfast crf 17 mbtree=0 from lossless frames.")
P("tools: /home/smarton/chat-run bgkept.py, perframe.py (head = BOX=100,330,320,240 MARGIN=16; whole = MARGIN=16, no BOX; flicker = its still-pixel")
P("flicker), first.py (sign-text and leaves flicker), t1380/headdrop1380.py (D = head drop in px in frames 1..8; ducks = D >= 3).")
P("")
def lines(p):   # a .jsonl file: one JSON document a line
    out = []
    try:
        for x in pathlib.Path(p).read_text().splitlines():
            try:
                out.append(json.loads(x))
            except ValueError:
                pass
    except OSError:
        pass
    return out


setup, old_setup = lines(SRC / "setup.jsonl"), lines(J175 / "setup.jsonl")
ld = next((x for x in setup if x and x.get("kind") == "load"), {}); ol = next((x for x in old_setup if x and x.get("kind") == "load"), {})
P("LOAD: lora_strength %s, leaf %s (%s), load %s s (job 175: leaf %s, %s s)" % (
    ld.get("lora_strength"), (ld.get("transformer_cache") or [{}])[0].get("subfolder"), (ld.get("transformer_cache") or [{}])[0].get("cache"), ld.get("load_s"),
    (ol.get("transformer_cache") or [{}])[0].get("subfolder"), ol.get("load_s")))
sw, osw = ld.get("switches") or {}, ol.get("switches") or {}
strip = lambda d: {k: v for k, v in d.items() if not k.startswith(("T1386_", "T1392_"))}
dif = sorted(k for k in set(strip(sw)) | set(strip(osw)) if strip(sw).get(k) != strip(osw).get(k))
P("  switches against job 175's (the T1386_/T1392_ driver names left out): %s" % ("equal" if not dif else "; ".join("%s %s (job 175: %s)" % (k, sw.get(k), osw.get(k)) for k in dif)))
for k in ("adapter", "model_path", "applied", "video_shift", "audio_shift", "sol_preset", "lowres_defaults", "dynamic_length", "step_cache_serves", "task"):
    if ld.get(k) != ol.get(k):
        P("  load record %s: %s (job 175: %s)" % (k, json.dumps(ld.get(k))[:120], json.dumps(ol.get(k))[:120]))
P("  host at load: %s (job 175: %s)" % (json.dumps(ld.get("host")), json.dumps(ol.get("host"))))
P("")
P("RECORD CHECKS (a clip counts only with the rule's keys, 4 + 3 forwards, LCM and job 175's first-draw video noise):")
for s in SEEDS:
    c = clips.get(s)
    if not c:
        P("  s%d: NO CLIP" % s); continue
    r = c["rec"]
    P("  s%d %s: %s; first-draw noise %s; forwards %s small + %s full; sampler %s; render %s s (clips before it in the process: %s; host load1 %s); warnings %s" % (
        s, c["name"], "COUNTS" if not c["bad"] else "LEFT OUT: " + "; ".join(c["bad"]), ((r.get("noise_sha256") or [{}])[0] or {}).get("video"),
        r.get("lowres_forwards"), r.get("refine_forwards"), "; ".join(r.get("sampler_log") or []) or r.get("sampler"), f2(r.get("render_s")),
        r.get("arm_renders_before_in_process"), (r.get("host") or {}).get("load1"), "; ".join(r.get("warnings") or []) or "none"))
    for b in c["beside"]:
        P("      differs from job 175's record: " + b)
    if r.get("step_s"):
        P("      step_s %s sections_s %s" % (r.get("step_s"), json.dumps(r.get("sections_s"))))
count = [s for s in SEEDS if s in clips and not clips[s]["bad"]]
P("  clips that count: %d of 3 (%s)" % (len(count), ", ".join("s%d" % s for s in count) or "none"))
P("")
P("ROWS per seed (l75 = this arm; 1.0 = job 175's tree-request clips, the same recipe with the adapter at 1.0)")
P("  %-34s %-5s %7s %7s %7s  %s" % ("row", "arm", "s42", "s43", "s44", "mean"))


def row(name, arm, get, n=2):
    xs = [get(s) for s in SEEDS]
    P("  %-34s %-5s %7s %7s %7s  %s" % (name, arm, *(f2(x, n) for x in xs), f2(mean(xs), n)))


L = lambda s: clips.get(s) or {"bg": {}, "fur": pf("/nonexistent"), "m16": pf("/nonexistent"), "first": (None, None), "hd": {}, "rec": {}}
for name, n, get in [("bg kept_min", 3, lambda d: d["bg"].get("kept_min"))] + [
        ("head fur f%d" % f, 2, (lambda i: lambda d: d["fur"]["detail"][i])(i)) for i, f in enumerate(FR)] + [
        ("head flicker", 2, lambda d: d["fur"]["flicker"]), ("whole-frame flicker", 2, lambda d: d["m16"]["flicker"])] + [
        ("head luma f%d" % f, 1, (lambda i: lambda d: d["fur"]["luma"][i])(i)) for i, f in enumerate(FR)] + [
        ("whole-frame luma f%d" % f, 1, (lambda i: lambda d: d["m16"]["luma"][i])(i)) for i, f in enumerate(FR)] + [
        ("whole-frame detail f%d" % f, 2, (lambda i: lambda d: d["m16"]["detail"][i])(i)) for i, f in enumerate(FR)] + [
        ("sign-text flicker", 2, lambda d: d["first"][0]), ("leaves flicker", 2, lambda d: d["first"][1]),
        ("head drop D (px, frames 1..8)", 0, lambda d: d["hd"].get("D")), ("seconds a clip (render_s)", 2, lambda d: d["rec"].get("render_s"))]:
    row(name, "l75", lambda s: get(L(s)), n); row(name, "1.0", lambda s: get(one[s]), n)
for i, f in enumerate(FR):
    row("whole-frame luma f%d" % f, "text", lambda s: text[s]["luma"][i], 1)
row("whole-frame flicker", "text", lambda s: text[s]["flicker"])
P("  (text = the three served Mystic text-only clips of job 156, whole frame, measured in this post)")
P("  ducks (D >= 3 px): l75 %s; 1.0 %s" % (
    " ".join("s%d %s" % (s, {True: "yes", False: "no"}.get(L(s)["hd"].get("ducks"), "-")) for s in SEEDS),
    " ".join("s%d %s" % (s, {True: "yes", False: "no"}.get(one[s]["hd"].get("ducks"), "-")) for s in SEEDS)))
P("")
if len(count) < 3:
    P("LINES: fewer than 3 clips that count (%d): no 3-seed mean, no line holds (RULE-L75.txt)." % len(count))
    sys.exit(0)
cs = [clips[s] for s in SEEDS]
kept = [c["bg"].get("kept_min") for c in cs]
fur = [r2(mean([c["fur"]["detail"][i] for c in cs])) for i in range(3)]
flh, flw = r2(mean([c["fur"]["flicker"] for c in cs])), r2(mean([c["m16"]["flicker"] for c in cs]))
luh = [r2(mean([c["fur"]["luma"][i] for c in cs]), 1) for i in range(3)]; luw = [r2(mean([c["m16"]["luma"][i] for c in cs]), 1) for i in range(3)]
ducks = [s for s, c in zip(SEEDS, cs) if c["hd"].get("ducks")]; und = [s for s, c in zip(SEEDS, cs) if c["hd"].get("ducks") is None or c["hd"].get("undecided")]
tfl = r2(mean([text[s]["flicker"] for s in SEEDS])); tlu = [r2(mean([text[s]["luma"][i] for s in SEEDS]), 1) for i in range(3)]
ok = lambda b: "HOLDS" if b else "MISSES"
known = lambda xs: all(x is not None for x in xs)
P("LINES by the numbers (the looks of lines a and b are apart; d and f hold only on both windows)")
a = [k is not None and k >= A[s] for k, s in zip(kept, SEEDS)]
P("  a  kept_min %s against 0.59 / 0.57 / 0.78 -> the number part %s (%d of 3); no clip REPAINTED is an AI look on the strips" % (sl(kept, 3), ok(all(a)), sum(a)))
P("  b  the sign readable at 50% and 100%: an AI look on look/sign-s*-f0-121-242.jpg, not in this table")
for rd, title in ((1, "READING 1 (reference: served Mystic, tree request)"), (2, "READING 2 (reference: served Mystic, text-only prompt, job 156)")):
    P("  " + title)
    ref, lim = C[rd]; miss = [f for f, x, y in zip(FR, fur, lim) if x is None or x <= y]
    P("    c  head fur mean f8/f24/f120 %s against %s; misses at or under %s -> %s%s" % (
        sl(fur), sl(ref), sl(lim), ok(not miss), " (at frame %s)" % ", ".join(map(str, miss)) if miss else ""))
    href, hlim = D_HEAD[rd]; wref, wlim = D_WHOLE1 if rd == 1 else (tfl, None if tfl is None else round(tfl * 1.03, 2))
    dh = flh is not None and flh < hlim; dw = flw is not None and wlim is not None and flw < wlim
    P("    d  flicker head %s against %s (misses at or over %s) -> %s; whole frame %s against %s (misses at or over %s) -> %s; line d %s" % (
        f2(flh), f2(href), f2(hlim), ok(dh), f2(flw), f2(wref), f2(wlim), ok(dw), ok(dh and dw)))
    P("    e  head duck on %d seeds (%s)%s against %d of the reference; misses on 3 -> %s" % (
        len(ducks), ", ".join("s%d" % s for s in ducks) or "none", "; undecided: %s" % und if und else "", E_REF[rd], ok(len(ducks) < 3 and not und)))
    href, hlim = F_HEAD[rd]; wref, wlim = F_WHOLE1 if rd == 1 else (tlu, [None if x is None else round(x - 2.0, 1) for x in tlu])
    fh = known(luh) and all(x >= y for x, y in zip(luh, hlim)); fw = known(luw) and known(wlim) and all(x >= y for x, y in zip(luw, wlim))
    P("    f  luma f8/f24/f120 head %s against %s (misses under %s) -> %s; whole frame %s against %s (misses under %s) -> %s; line f %s" % (
        sl(luh, 1), sl(href, 1), sl(hlim, 1), ok(fh), sl(luw, 1), sl(wref, 1), sl(wlim, 1), ok(fw), ok(fh and fw)))
P("")
P("BRIGHTNESS ROW: whole-frame luma at frame 120 against the picture, 3-seed mean: l75 %s; served Mystic +1.0; the 1.0 recipe (job 175) %s (rule: -4.4);" % (
    f2(luw[2], 1), f2(mean([one[s]["m16"]["luma"][2] for s in SEEDS]), 1)))
P("  served Mystic text-only %s. Reading 1's line f holds on the whole frame at frame 120 only at or above -1.0." % f2(tlu[2], 1))
P("HEAD FUR beside: l75 %s; the 1.0 recipe %s; served Mystic %s; served text-only %s; TT Console 2.39 / 2.45 / 2.31." % (
    sl(fur), sl([mean([one[s]["fur"]["detail"][i] for s in SEEDS]) for i in range(3)]), sl(C[1][0]), sl(C[2][0])))
order = sorted(cs, key=lambda c: c["rec"].get("arm_renders_before_in_process") if c["rec"].get("arm_renders_before_in_process") is not None else 99)
P("SECONDS A CLIP: first clip of the job %s: %s s; the others %s s; beside 13.96 s (served Mystic), 14.6 / 14.9 / 14.2 s (served text-only), 11.1 to 11.3 s (job 175)." % (
    order[0]["name"], f2(order[0]["rec"].get("render_s")), sl([c["rec"].get("render_s") for c in order[1:]])))
