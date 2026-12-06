#!/usr/bin/env python3
"""table1392b.py <job out dir> <results dir>: the rows of the Mystic author's arm (task #1392 part B, blx04 job 212).

Reads the clip records of the job and post1392b.sh's measures; prints per arm (the clip name without its seed) the rows
and the lines A1-A4 of RULE-AUTHOR.txt by the numbers, beside served Mystic text-only (job 156) and TT Console.
AU4 decides no line; a look is not in here. CPU only, python -I.
"""
import json, pathlib, re, sys, time

SRC, R = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
OLD = pathlib.Path("/home/smarton/fasth3/data/t1380/out/mys")    # job 156, task #1380 (read only)
A1 = (1.64, 1.78, 1.95); A2 = {42: 0.59, 43: 0.57, 44: 0.78}; A3 = (1.86, 1.56, 0.93); A4 = -5.1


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


def same_noise(a, b):
    a, b = ((r.get("noise_sha256") or [{}])[0].get("video") for r in (a, b))
    if not a or not b:
        return "?"
    k = min(len(a), len(b)); return "equal" if a[:k] == b[:k] else "differs"


arms = {}
for c in sorted((R / "clips").glob("*-raw.mp4")):
    n = c.name[:-len("-raw.mp4")]; m = re.search(r"-s(4[234])(?=-|$)", n)
    if not m:
        continue
    s = int(m.group(1))
    arms.setdefault(n.replace(m.group(0), "", 1), {})[s] = {
        "rec": jl(SRC / (n + ".json")) or {}, "old": jl(OLD / ("mys-ex4s-10-f8r3l-text-s%d.json" % s)) or {},
        "bg": jl(R / "bgkept" / (n + "-raw.json")) or {},
        "pf": pf(R / "pf-fur" / (n + "-raw.txt")) or {"flicker": None, "detail": [None] * 3, "luma": [None] * 3},
        "first": first(R / "first" / (n + "-raw.txt"))}
mean = lambda xs: None if not xs or any(x is None for x in xs) else sum(xs) / len(xs)
f2 = lambda x, n=2: "-" if x is None else ("%." + str(n) + "f") % x
sl = lambda xs, n=2: " / ".join(f2(x, n) for x in xs)
P = print
P("TABLE of task 1392 part B (the Mystic author's setup as a reference arm), written " + time.strftime("%Y-%m-%d %H:%M %Z"))
P("clips: blx04 job 212 (%s): bf16 base H3 + LightX2V v1.3 at 0.75 + Mystic V5 at 1.0, one pass; hedgehog ex4, 10 s 1344x768, text-only prompt." % SRC)
P("differences from the author's workflow: LightX2V v1.3 for v0.1; the bf16 base for the pruned int8 base; 1344x768 for 832x1216; a start picture as")
P("VAE keyframe with a text-only prompt; the tree's sampler and step grid for res_multistep/simple (the records' sampler log below).")
P("raw export = x264 veryfast crf 17 mbtree=0 from lossless frames. Tools: /home/smarton/chat-run bgkept.py, perframe.py (head fur window")
P("BOX=100,330,320,240 MARGIN=16; its flicker = still-pixel flicker in that window), first.py (sign-text and leaves flicker).")
for arm, g in sorted(arms.items()):
    P(""); P("arm %s (%d clips)" % (arm, len(g)))
    P("  seed kept_min fur f8/f24/f120    luma f8/f24/f120   flicker sign-text leaves s/clip forwards noise-vs-served  sampler | warnings")
    for s, c in sorted(g.items()):
        r = c["rec"]
        P("  %-4d %-8s %-18s %-18s %-7s %-9s %-6s %-6s %-8s %-17s %s | %s%s" % (
            s, f2(c["bg"].get("kept_min"), 3), sl(c["pf"]["detail"]), sl(c["pf"]["luma"], 1), f2(c["pf"]["flicker"]), f2(c["first"][0]), f2(c["first"][1]),
            f2(r.get("render_s")), r.get("ran_forwards", "-"), same_noise(r, c["old"]), "; ".join(r.get("sampler_log") or []) or "-",
            "; ".join(r.get("warnings") or []) or "none", "; ERROR " + str(r["error"]) if r.get("error") else ""))
    if sorted(g) != [42, 43, 44]:
        P("  not all three seeds: no lines"); continue
    cs = [g[s] for s in (42, 43, 44)]
    fur = [mean([c["pf"]["detail"][i] for c in cs]) for i in range(3)]; kept = [c["bg"].get("kept_min") for c in cs]
    fl = [mean([c["pf"]["flicker"] for c in cs]), mean([c["first"][0] for c in cs]), mean([c["first"][1] for c in cs])]
    lu = mean([c["pf"]["luma"][2] for c in cs])
    a1 = [f for f, x, y in zip((8, 24, 120), fur, A1) if x is not None and x >= y]
    P("  A1 head fur mean f8/f24/f120 %s against the line %s (served text-only 1.34 / 1.48 / 1.65; TT Console 2.39 / 2.45 / 2.31) -> %s" % (
        sl(fur), sl(A1), "MET at frame " + ", ".join(map(str, a1)) if a1 else "NOT MET at any frame"))
    a2 = [k is not None and k >= A2[s] for k, s in zip(kept, (42, 43, 44))]
    P("  A2 kept_min %s against 0.59 / 0.57 / 0.78 (TT Console 0.64 / 0.62 / 0.84) -> %s" % (sl(kept, 3), "HOLDS" if all(a2) else "MISSES (%d of 3 seeds)" % sum(a2)))
    a3 = [x is not None and x <= y * 1.03 for x, y in zip(fl, A3)]
    P("  A3 flicker fur / sign text / leaves %s against served text-only %s (TT Console 2.07 / 0.82 / 0.47) -> %s" % (sl(fl), sl(A3), "HOLDS" if all(a3) else "MISSES"))
    P("  A4 head luma at frame 120 %s against served text-only -5.1 and TT Console -3.1 -> %s" % (f2(lu, 1), "-" if lu is None else "HOLDS" if lu >= A4 - 2 else "MISSES"))
    P("  seconds a clip %s (served Mystic text-only 14.6 / 14.9 / 14.2; a job's first clip is cold)" % sl([c["rec"].get("render_s") for c in cs], 1))
P("")
P("AU4 decides no line (RULE-AUTHOR.txt). End condition after the first job: A1 not met at any frame on arm AU -> no further job.")
