"""Task 1422, the ladder rows of RULE-addendum-ladder.txt: the low-step file v1t at 8 LCM (K8), 8 Euler (E8) and
12 LCM (K12) forwards beside S and F (4 forwards), 5 and 50, same clip, same start noise.

  python -I ladder1422.py            writes R/ladder/LADDER.txt and R/ladder/ladder.json, prints LADDER.txt

Reads only what post1422.sh and ladder1422.sh wrote (the measures of table1422.py, R/ladder/pulse.jsonl,
R/ladder/diffmean-s<seed>.txt) and the clip records. CPU only, no frame is opened here. The lines L1-L5 are the
addendum's; a number of this file is quoted only after the diff-mean stills and the 2x crops show the same thing.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script's folder off the path
import table1422 as T  # noqa: E402

R, D = T.R, T.D
T.ARMS.update(K8=("srv", "f8-lc", "v1t 8 forwards LCM"), E8=("srv", "f8-eu", "v1t 8 forwards Euler"),
              K12=("srv", "f12-lc", "v1t 12 forwards LCM"))
ORDER = ("S", "F", "5", "K8", "E8", "K12", "50")
LAD = ("K8", "E8", "K12")
SEEDS = (44, 42, 43)
LINE_S = 8.0  # message id 3131: 8.0 s or less on the device for the 10 s clip


def pulse_rows():
    return T.jl(f"{R}/ladder/pulse.jsonl", "name")


def diffmean(seed):
    """look1422.py mean output -> {clip name: {'sign': v, 'leaves': v}}"""
    out, p = {}, f"{R}/ladder/diffmean-s{seed}.txt"
    if os.path.exists(p):
        for line in open(p):
            w = line.split()
            if "-diff.mp4" in line and "sign" in w and "leaves" in w:
                out[w[0].replace("-diff.mp4", "")] = {"sign": float(w[w.index("sign") + 1]),
                                                      "leaves": float(w[w.index("leaves") + 1])}
    return out


def first_flags():
    """clip name -> why its seconds are not warm: first clip of its process, or first of its count of forwards in it"""
    out = {}
    for lab in ("srv", "v1n", "off"):
        p = f"{D}/out/{lab}/renders.jsonl"
        if not os.path.exists(p):
            continue
        seen_job, seen_block = set(), set()
        for line in open(p):
            line = line.strip()
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            job, block = r.get("job"), (r.get("job"), r.get("kind"), r.get("seconds"), r.get("forwards"), r.get("arm") == "2e")
            why = []
            if job not in seen_job:
                why.append("first clip of its process")
            elif block not in seen_block:
                why.append("first clip of its block")
            seen_job.add(job)
            seen_block.add(block)
            if why and r.get("name") not in out:
                out[r["name"]] = why[0]
    return out


def timing(c):
    st = c.get("steps") or []
    if len(st) >= 3:
        rest = sorted(st[1:])
        fwd = rest[len(rest) // 2]
        return {"forward_s": round(fwd, 3), "setup_s": round(st[0] - fwd, 3)}
    return {}


def share(s, a, f):
    """share of the gap from S to arm 50 that the arm closes"""
    if None in (s, a, f) or abs(s - f) < 1e-9:
        return None
    return (s - a) / (s - f)


def pct(v):
    return "n/a" if v is None else "%.0f%%" % (100 * v)


def lines(c, s, f):
    """L1-L5 of one ladder clip against S and arm 50 of its seed -> ({line: bool or None}, [text])"""
    ok, txt = {}, []
    if c.get("noise") != s.get("noise"):
        return {"noise": False}, ["start noise differs from S's of this seed: not compared"]
    # L1 sign and leaves flicker each not above arm 50's by more than 3%
    part = []
    hold = True
    for w in ("sign_fl", "leaves_fl"):
        a, b, base = c.get(w), f.get(w), s.get(w)
        if None in (a, b, base):
            hold = None
            part.append(f"{w[:-3]} n/a")
            continue
        h = a <= b * 1.03
        hold = hold and h if hold is not None else None
        part.append(f"{w[:-3]} {a:.2f} (S {base:.2f}, 50 {b:.2f}; gap closed {pct(share(base, a, b))})")
    ok["L1"] = hold
    txt.append("L1 flicker " + ("bought back" if hold else "n/a" if hold is None else "NOT bought back") + ": " + "; ".join(part))
    # L2 luma no further from the start picture than arm 50's by more than 1.0 grey level
    part, hold = [], True
    for fr in (8, 24, 120):
        a, b, base = c.get(f"luma{fr}"), f.get(f"luma{fr}"), s.get(f"luma{fr}")
        if None in (a, b, base):
            hold = None
            part.append(f"f{fr} n/a")
            continue
        h = abs(a) - abs(b) <= 1.0
        hold = hold and h if hold is not None else None
        part.append(f"f{fr} {a:+.2f} (S {base:+.2f}, 50 {b:+.2f}; gap closed {pct(share(abs(base), abs(a), abs(b)))})")
    ok["L2"] = hold
    txt.append("L2 luma " + ("bought back" if hold else "n/a" if hold is None else "NOT bought back") + ": " + "; ".join(part))
    # L3 pulse: still px amp, bought back at <= arm 50's + 0.03
    a, b, base = c.get("pulse_amp"), f.get("pulse_amp"), s.get("pulse_amp")
    if None in (a, b, base):
        ok["L3"] = None
        txt.append("L3 pulse n/a")
    else:
        ok["L3"] = a <= b + 0.03
        txt.append("L3 pulse " + ("bought back" if ok["L3"] else "NOT bought back")
                   + f": still px amp {a:+.3f} (S {base:+.3f}, 50 {b:+.3f}; gap closed {pct(share(base, a, b))})")
    # L4 kept_min not under S's (the look part of L4 is done on the sheets, by eye)
    a, base = c.get("kept_min"), s.get("kept_min")
    ok["L4"] = None if None in (a, base) else a >= base
    txt.append("L4 kept_min " + ("n/a" if ok["L4"] is None else ("holds" if ok["L4"] else "MISSES") + f": {a:.3f} (S {base:.3f})")
               + "; the look at frames 0-8, 116-128 and the last 8 is on the sheets")
    # L5 cost
    r = c.get("render_s")
    if r is not None:
        txt.append(f"L5 cost: {r:.1f} s a clip" + (f" ({c['cold']}, not a warm number)" if c.get("cold") else " warm")
                   + f", {r - LINE_S:+.1f} s against the {LINE_S:.1f} s line; S of this seed {s.get('render_s')} s"
                   + (f" ({s['cold']})" if s.get("cold") else ""))
    return ok, txt


def v(c, k, fmt="%.2f"):
    x = c.get(k)
    return "  -  " if x is None else fmt % x


def main():
    heads = json.load(open(f"{R}/headdrop.json")) if os.path.exists(f"{R}/headdrop.json") else {}
    rows4 = T.jl(f"{R}/rows.jsonl", "name")
    extra = T.jl(f"{R}/extra.jsonl", "clip")
    pulse = pulse_rows()
    cold = first_flags()
    out = ["ROWS fast-vs-full erosmax ladder (task #1422, rule addendum RULE-addendum-ladder.txt; 10 s 1344x768 first+last-frame"
           " stream clip, hedgehog ex4, same start noise per seed, blx04, raw export)",
           "arms: S one pass 4 Euler as served; F fast 3 small + 1 refine; 5 five full-size Euler; K8 8 LCM; E8 8 Euler; K12 12 LCM"
           " (all low-step file v1t); 50 full-steps file v1n at 49 Euler forwards",
           "fur detail is printed with the mark 'rewards grain': it is no sharpness verdict", ""]
    data, verdict = {}, {a: {} for a in LAD}
    for seed in SEEDS:
        dm = diffmean(seed)
        cl = {}
        for arm in ORDER:
            n = T.name(arm, seed)
            c = T.clip(n, heads, rows4, extra)
            if not c:
                continue
            p = pulse.get(n)
            if p and p.get("still"):
                c.update(pulse_amp=p["still"]["amp"], pulse_F=p["still"]["F"], pulse_R=p["still"]["R"],
                         pulse_sign_amp=p["sign"]["amp"], still_pct=p.get("still_pct"))
            if n in dm:
                c.update(dm_sign=dm[n]["sign"], dm_leaves=dm[n]["leaves"])
            if n in cold:
                c["cold"] = cold[n]
            c.update(timing(c))
            rec = f"{D}/out/{n.split('-')[0]}/{n}.json"
            if os.path.exists(rec):
                r = json.load(open(rec))
                c.update(video_sigmas=r.get("video_sigmas"), sampler=r.get("sampler"), sampler_log=r.get("sampler_log"),
                         forwards=r.get("forwards"), warnings=r.get("warnings"), cache_misses=r.get("program_cache_misses"))
            cl[arm] = c
        if not any(a in cl for a in LAD) and not os.environ.get("T1422_LADDER_ALL"):  # T1422_LADDER_ALL=1: a test before the ladder clips exist
            continue
        data[seed] = cl
        out.append(f"seed {seed}")
        out.append("  arm  flicker fur/sign/leaves   luma 8/24/120          kept    pulse amp (F)    fur detail 8/24/120 (rewards grain)"
                   "  diff-mean sign/leaves  s a clip  s a forward  set-up  decode")
        for arm in ORDER:
            c = cl.get(arm)
            if not c:
                continue
            out.append(f"  {arm:<4} {v(c, 'fur_fl')}/{v(c, 'sign_fl')}/{v(c, 'leaves_fl')}   "
                       f"{v(c, 'luma8', '%+.2f')}/{v(c, 'luma24', '%+.2f')}/{v(c, 'luma120', '%+.2f')}   {v(c, 'kept_min', '%.3f')}   "
                       f"{v(c, 'pulse_amp', '%+.3f')} ({v(c, 'pulse_F', '%.3f')})   {v(c, 'det8')}/{v(c, 'det24')}/{v(c, 'det120')}"
                       f"                 {v(c, 'dm_sign')}/{v(c, 'dm_leaves')}        {v(c, 'render_s', '%.1f')}    "
                       f"{v(c, 'forward_s', '%.3f')}    {v(c, 'setup_s', '%+.2f')}   {v(c, 'decode_s', '%.2f')}"
                       + (f"   [{c['cold']}]" if c.get("cold") else ""))
        s, f = cl.get("S"), cl.get("50")
        for arm in LAD:
            c = cl.get(arm)
            if not c:
                continue
            out.append(f"  {arm} ({T.ARMS[arm][2]}): sampler {c.get('sampler')}, grid {c.get('video_sigmas')}")
            if c.get("sampler_log"):
                out.append(f"    sampler log: {str(c['sampler_log'])[:300]}")
            if c.get("warnings"):
                out.append(f"    warnings: {str(c['warnings'])[:300]}")
            out.append("    other columns: last frame %s dB (S %s, 50 %s), start/end flash %s/%s (S %s/%s), join %s (S %s), head dip %s px (S %s),"
                       " grain crawl %s (S %s)" % tuple(
                           v(x, k, "%.2f").strip() for x, k in (
                               (c, "last_psnr"), (s or {}, "last_psnr"), (f or {}, "last_psnr"), (c, "start_flash"), (c, "end_flash"),
                               (s or {}, "start_flash"), (s or {}, "end_flash"), (c, "join"), (s or {}, "join"), (c, "head_D"),
                               (s or {}, "head_D"), (c, "grain_crawl"), (s or {}, "grain_crawl"))))
            if not s or not f:
                out.append("    S or arm 50 of this seed is missing: no lines")
                continue
            ok, txt = lines(c, s, f)
            verdict[arm][seed] = ok
            out.extend("    " + t for t in txt)
        out.append("")
    out.append("both seeds 44 and 42 (a line holds only if it holds on both):")
    for arm in LAD:
        got = [verdict[arm].get(sd) for sd in (44, 42)]
        if None in got:
            out.append(f"  {arm}: not on both seeds yet")
            continue
        part = []
        for ln in ("L1", "L2", "L3", "L4"):
            vals = [g.get(ln) for g in got]
            part.append(f"{ln} " + ("n/a" if None in vals else "holds" if all(vals) else "misses"))
        warm = [data[sd][arm]["render_s"] for sd in SEEDS if sd in data and arm in data[sd]
                and data[sd][arm].get("render_s") is not None and not data[sd][arm].get("cold")]
        part.append("L5 warm s a clip " + ("none yet (every clip was a first of its process or block)" if not warm
                                           else "%.1f (n=%d), %+.1f s against the %.1f s line" % (
                                               sum(warm) / len(warm), len(warm), sum(warm) / len(warm) - LINE_S, LINE_S)))
        out.append(f"  {arm}: " + "; ".join(part))
    os.makedirs(f"{R}/ladder", exist_ok=True)
    with open(f"{R}/ladder/ladder.json", "w") as fh:
        json.dump({"clips": {str(k): val for k, val in data.items()},
                   "lines": {a: {str(k): val for k, val in d.items()} for a, d in verdict.items()}}, fh, indent=1, default=str)
    with open(f"{R}/ladder/LADDER.txt", "w") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
