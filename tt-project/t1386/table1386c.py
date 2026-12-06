#!/usr/bin/env python3
"""table1386c.py <job out dir> <results dir>: the table of step 1c (task #1392, in task #1386's folder).

Served Mystic (v1tm025), text-only prompt, hedgehog ex4 10 s 1344x768, the clips of blx04 job 197 (unit mys1c):
base, H (first latent held), S4 (4 small steps), SE (Euler small pass, LCM refine), seed 44 and seed 42 as control.
Reads the clip records of the job and post1386c.sh's measures; prints the rows and the numbers' reading by the dated
addition of 2026-12-05 21:47 PST to RULE-MYSTIC-TEXTONLY.txt. A look is not in here. CPU only, python -I.
"""
import json, pathlib, re, sys, time

SRC, R = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
OLD = pathlib.Path("/home/smarton/fasth3/data/t1380/out/mys")            # job 156, task #1380 (read only)
OLDM = pathlib.Path("/home/smarton/fasth3/private/blur-textonly/mystic")  # its measures (task #1386 step 1)
ARMS = [("base", "ex4s-10-f8r3l-text-s%d"), ("H", "ex4s-10-f8r3l-text-s%d-h"), ("S4", "ex4s-10-f4r3l-text-s%d"),
        ("SE", "ex4s-10-f8r3l-text-s%d-e")]
LINE = {44: 0.78, 42: 0.59}


def jl(p):
    try:
        t = pathlib.Path(p).read_text().strip()
    except OSError:
        return None
    for s in (t, t.splitlines()[-1] if t else ""):   # a clip record is one JSON document; a tool's output ends with a JSON line
        try:
            return json.loads(s)
        except ValueError:
            pass
    return None


def pf(p):
    try:
        t = pathlib.Path(p).read_text()
    except OSError:
        return None
    m = re.search(r"flicker\s+([\d.]+)", t); rows = {}
    for key in ("frame", "detail", "luma"):
        g = re.search(r"^\s*%s\s*:\s*(.*)$" % key, t, re.M)
        rows[key] = [float(x) for x in g.group(1).split()] if g else []
    at = lambda key, f: dict(zip(rows["frame"], rows[key])).get(float(f))
    return {"flicker": float(m.group(1)) if m else None, "detail": [at("detail", f) for f in (8, 24, 120)],
            "luma": [at("luma", f) for f in (8, 24, 120)]}


def first(p):
    try:
        m = re.search(r"static text\s+([\d.]+)\s+leaves\s+([\d.]+)", pathlib.Path(p).read_text())
    except OSError:
        m = None
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def get(name, src=SRC, res=R, pre="mys1c-"):
    n = pre + name; rec = jl(src / (n + ".json"))
    if rec is None and not (res / "bgkept" / (n + "-raw.json")).exists():
        return None
    return {"n": n, "rec": rec or {}, "bg": jl(res / "bgkept" / (n + "-raw.json")) or {},
            "pf": pf(res / "pf-fur" / (n + "-raw.txt")) or {"flicker": None, "detail": [None] * 3, "luma": [None] * 3},
            "first": first(res / "first" / (n + "-raw.txt")), "sw": jl(res / "swap" / (n + ".txt")) or {}}


f2 = lambda x, n=2: "-" if x is None else ("%." + str(n) + "f") % x
pct = lambda a, b: None if a is None or b in (None, 0) else (a / b - 1) * 100
fp = lambda x: "-" if x is None else "%+.1f%%" % x
P = print
P("TABLE of task 1392 step 1c (seed 44's sign swap on served Mystic, text-only prompt), written " + time.strftime("%Y-%m-%d %H:%M %Z"))
P("served Mystic v1tm025, start picture as VAE keyframe only (text-only prompt), 8 small + 3 full LCM as served, hedgehog ex4, 10 s (243 frames) 1344x768;")
P("clips: blx04 job 197 of task 1392 (%s), one model load. base = as served; H = MINIMAX_H3_FIRST_LATENT_HOLD=1;" % SRC)
P("S4 = 4 small steps; SE = Euler small pass, LCM refine. Skipped, no switch: the keyframe's noise level.")
P("raw export = x264 veryfast crf 17 mbtree=0 from lossless frames (measure1345.py export --arms raw). Tools: /home/smarton/chat-run bgkept.py,")
P("perframe.py (head fur window BOX=100,330,320,240 MARGIN=16; its flicker = still-pixel flicker in that window), first.py (sign-text flicker), tt-project/t1386/swap1386.py.")
G = {}
for s in (44, 42):
    old = get("ex4s-10-f8r3l-text-s%d" % s, OLD, OLDM, "mys-")
    P("")
    P("seed %d (line of the rule file for this seed: kept_min %.2f)" % (s, LINE[s]))
    P("  %-5s %-8s %-9s %-10s %-10s %-9s %-18s %-8s %-9s %-7s %s" % ("arm", "kept_min", "at frame", "sign<0.95", "kept<0.78", "sign_min", "fur f8/f24/f120", "flicker", "sign-text", "s/clip", "forwards, sampler"))
    rows = [("job156", old)] + [(a, get(t % s)) for a, t in ARMS]
    for a, g in rows:
        if g is None:
            P("  %-5s not rendered" % a); continue
        G[a, s] = g; r, sw = g["rec"], g["sw"]
        P("  %-5s %-8s %-9s %-10s %-10s %-9s %-18s %-8s %-9s %-7s %s" % (
            a, f2(g["bg"].get("kept_min"), 3), sw.get("kept_min_frame", "-"), sw.get("sign_ncc_under_0.95", "-"), sw.get("kept_under_0.78", "-"),
            f2(sw.get("sign_ncc_min"), 3), " / ".join(f2(x) for x in g["pf"]["detail"]), f2(g["pf"]["flicker"]), f2(g["first"][0]),
            f2(r.get("render_s")), "%s, %s" % (r.get("ran_forwards", "-"), "; ".join(r.get("sampler_log") or []) or "-")))
    b = G.get(("base", s)); o = G.get(("job156", s))
    if b and o:
        rb, ro = b["rec"], o["rec"]
        P("  base against job 156's clip: frames crc32 %s / %s (%s); latent sha256 %s / %s; noise draws equal: %s; low-res draws equal: %s" % (
            rb.get("crc32"), ro.get("crc32"), "same" if rb.get("crc32") == ro.get("crc32") else "DIFFERENT", rb.get("latent_sha256"), ro.get("latent_sha256"),
            rb.get("noise_sha256") == ro.get("noise_sha256"), rb.get("lowres_noise_sha256") == ro.get("lowres_noise_sha256")))
    for a, _ in ARMS:
        g = G.get((a, s))
        if not g:
            continue
        r = g["rec"]; n0 = (r.get("noise_sha256") or [{}])[0]; rb = (b or g)["rec"]
        env = {k: v for k, v in (r.get("request_env") or {}).items() if (rb.get("request_env") or {}).get(k) != v}
        P("  %-5s first draw video %s keyframe %s; noise draws equal to base: %s; request keys that differ from base: %s; refine sampler %s; luma f8/f24/f120 %s" % (
            a, str(n0.get("video"))[:12], str(n0.get("keyframe"))[:12], r.get("noise_sha256") == rb.get("noise_sha256"), json.dumps(env) if env else "none",
            r.get("refine_sampler_env", "-"), " / ".join(f2(x, 1) for x in g["pf"]["luma"])))
        P("        upscale log %s; small steps s %s; warnings: %s%s" % (
            json.dumps(r.get("upscale_log")), json.dumps(r.get("step_s")), "; ".join(r.get("warnings") or []) or "none", "; ERROR " + r["error"] if r.get("error") else ""))

P("")
P("READING of the numbers by the rule addition of 2026-12-05 21:47 PST (a change counts from 3%; a look is not in here)")
verdict = {}
b = G.get(("base", 44))
for a in ("H", "S4", "SE"):
    g = G.get((a, 44))
    if not g or not b:
        P("  %-3s seed 44: not rendered -> no reading" % a); continue
    k, kb = g["bg"].get("kept_min"), b["bg"].get("kept_min")
    if k is None or kb is None:
        P("  %-3s seed 44: kept_min missing -> no reading" % a); continue
    fur = [pct(x, y) for x, y in zip(g["pf"]["detail"], b["pf"]["detail"])]; fl = pct(g["pf"]["flicker"], b["pf"]["flicker"])
    fur_ok = all(x is not None and x > -3.0 for x in fur); fl_ok = fl is not None and fl < 3.0
    void = bool(g["rec"].get("warnings") or g["rec"].get("error"))
    if void:
        v = "VOID? (warnings in the record: read them)"
    elif k >= LINE[44] and fur_ok and fl_ok:
        v = "HOLDS"
    elif k >= LINE[44]:
        v = "reaches the line, fur or flicker worse"
    elif pct(k, kb) >= 3.0:
        v = "raises, does not hold"
    else:
        v = "does not hold"
    verdict[a] = v
    c = ""
    g2, b2 = G.get((a, 42)), G.get(("base", 42)) or G.get(("job156", 42))
    if g2 and b2 and g2["bg"].get("kept_min") is not None and b2["bg"].get("kept_min") is not None:
        d = pct(g2["bg"]["kept_min"], b2["bg"]["kept_min"])
        c = "; seed 42 control kept_min %.3f against %.3f (%s)%s" % (g2["bg"]["kept_min"], b2["bg"]["kept_min"], fp(d), ", LOWERS the control" if d <= -3.0 else "")
    P("  %-3s seed 44: kept_min %.3f against base %.3f (%s), line 0.78; fur f8/f24/f120 %s; flicker %s; sign under ncc 0.95 from frame %s (base %s) -> %s%s" % (
        a, k, kb, fp(pct(k, kb)), " / ".join(fp(x) for x in fur), fp(fl), g["sw"].get("sign_ncc_under_0.95", "-"), b["sw"].get("sign_ncc_under_0.95", "-"), v, c))
h = verdict.get("H") == "HOLDS"; sm = [a for a in ("S4", "SE") if verdict.get(a) == "HOLDS"]
if verdict:
    P("  what decides it, by the numbers: " + ("the keyframe strength (H holds, no S arm does)" if h and not sm else "the first small steps (%s holds, H does not)" % " and ".join(sm) if sm and not h
      else "both (H and %s hold)" % " and ".join(sm) if h and sm else "neither arm holds"))
P("TT Console LightX2V row (task 1372's files, same tools): kept_min 0.64 / 0.62 / 0.84 (seeds 42 / 43 / 44); head fur f8/f24/f120 mean 2.39 / 2.45 / 2.31; fur flicker 2.07.")
