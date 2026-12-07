#!/usr/bin/env python3
"""t1442: the rows of the adapter arms on the ErosMax 50-step file beside the served arm, from post1442.sh's files.

  table1442.py     prints TABLE.txt and writes ROWS-<arm>.txt, VERDICT.txt and table.json under
                   /home/smarton/fasth3/private/eros-adapters

Arms (ErosMax 10 s = 243 frames, 1344x768, first+last-picture stream request, hedgehog ex4, the same start noise per seed):
  S   served low-step file (v1t), 4 Euler forwards, one pass          task 1422's clip, read in place
  50  50-step file (v1n) alone, 49 forwards ('dense')                 task 1422's clip, read in place
  L   v1n + LightX2V x1.0, 4 forwards, the four speed defaults on     this task
  Lo  v1n + LightX2V x1.0, 4 forwards, the four speed defaults off    this task
  H   v1n + HyperFlow x1.0, 8 forwards, dense attention               this task
The per-clip columns are task 1422's (table1422.clip) so both tasks' clips are read by one code; the thin-line, dip,
pulse and pair rows are added here. The lines of /home/smarton/fasth3/private/eros-adapters/RULE.txt are checked on
three-seed means; R7 (the look) is not decided here.
"""
import json, os, re, statistics, sys

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1422")
import table1422 as t  # noqa: E402

R = "/home/smarton/fasth3/private/eros-adapters"
D = "/home/smarton/fasth3/data/t1442"
R22 = "/home/smarton/fasth3/private/fast-vs-full"
D22 = "/home/smarton/fasth3/data/t1422"
SEEDS = (44, 42, 43)
ARMS = {  # label, forwards, title, results folder, data folder, decode tile overlap
    "S": ("srv", 4, "served low-step file (v1t), 4 forwards, one pass, as served", R22, D22, 32),
    "50": ("v1n", 49, "50-step file (v1n) alone, 49 forwards", R22, D22, 32),
    "L": ("L", 4, "v1n + LightX2V x1.0, 4 forwards, four speed defaults on", R, D, 32),
    "Lo": ("Lo", 4, "v1n + LightX2V x1.0, 4 forwards, four speed defaults off", R, D, 64),
    "H": ("H", 8, "v1n + HyperFlow x1.0, 8 forwards, dense attention", R, D, 64),
}
MINE = ("L", "Lo", "H")
TARGET = 8.0
SERVED = 10.18  # S, one pass of 4 as served, warm (task 1422: 9.87 / 10.48 s)
PULSE_REF = 0.12  # the pulse rule's P1 line for ErosMax (/home/smarton/fasth3/private/pulse/RULE.txt)


def name(arm, seed):
    lab, fw = ARMS[arm][0], ARMS[arm][1]
    return f"{lab}-ex4fl-10-f{fw}-eu-s{seed}"


def jl(p, key):
    out = {}
    if os.path.exists(p):
        for line in open(p):
            line = line.strip()
            if line.startswith("{"):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if key in r:
                    out[r[key]] = r
    return out


def load_json(p, default):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return default


_fam = {}


def family(res):
    if res not in _fam:
        _fam[res] = (load_json(f"{res}/headdrop.json", {}), jl(f"{res}/rows.jsonl", "name"), jl(f"{res}/extra.jsonl", "clip"))
    return _fam[res]


def crisp_row(rec, win):
    """t1422/crispsum1422.py's row: band c at frame 0, mean of all, mean of the stillest third, frames 8, 24, 120."""
    d = rec.get("win", {}).get(win)
    if not d:
        return None
    v = [float(x) if x is not None else float("nan") for x in d["c"]]
    mo = d["motion"][1:]
    still = sorted(range(len(mo)), key=lambda i: mo[i])[: len(mo) // 3]
    ok = [x for x in v[1:] if x == x]
    st = [v[i + 1] for i in still if i + 1 < len(v) and v[i + 1] == v[i + 1]]
    f = lambda i: v[i] if i < len(v) and v[i] == v[i] else None  # noqa: E731
    return {"f0": f(0), "all": sum(ok) / len(ok) if ok else None, "still": sum(st) / len(st) if st else None,
            "f8": f(8), "f24": f(24), "f120": f(120)}


def dips(seed, win):
    out = {}
    p = f"{R}/series/dip-s{seed}-{win}.txt"
    if os.path.exists(p):
        for line in open(p):
            m = re.match(r"^(\S+)\s+frames \d+ mean c ([\d.]+)\s+deepest dip ([-+]?[\d.]+) %", line)
            if m:
                out[m.group(1)] = float(m.group(3))
    return out


def clip(arm, seed):
    lab, fw, _title, res, dat, ov = ARMS[arm]
    n = name(arm, seed)
    t.R, t.D = res, dat
    heads, rows4, extra = family(res)
    c = t.clip(n, heads, rows4, extra)
    if not c:
        return {}
    c["name"], c["overlap"] = n, ov
    rec = load_json(f"{dat}/out/{lab}/{n}.json", {})
    c["leaf"] = ",".join(str(x) for x in rec.get("leaf", [])) or None
    c["decode_profile"] = rec.get("decode_profile")
    c["host"] = rec.get("host")
    cr = jl(f"{R}/crisp.jsonl", "label").get(n)
    for w in ("eyes", "quill"):
        r = crisp_row(cr, w) if cr else None
        for k in ("f8", "f24", "f120", "still"):
            c[f"{w}_{k}"] = round(r[k], 3) if r and r[k] is not None else None
    for w in ("eyes", "head"):
        c[f"dip_{w}"] = dips(seed, w).get(n)
    hd = jl(f"{R}/series/hd-s{seed}.jsonl", "name").get(n)
    c["Dll_own"] = hd["own"]["D"] if hd and "own" in hd else None
    pr = jl(f"{R}/pulse/s{seed}-rows.jsonl", "name").get(n)
    if pr:
        s = pr.get("still", {})
        c.update(p_amp=s.get("amp"), p_R=s.get("R"), p_F=s.get("F"), p_period=s.get("period"), p_still=pr.get("still_pct"))
        for blk in ("sign", "fur"):
            b = pr.get(blk) or {}
            c[f"p_{blk}_F"], c[f"p_{blk}_amp"] = b.get("F"), b.get("amp")
    ph = jl(f"{R}/pulse/s{seed}-held.jsonl", "name").get(n)
    if ph:
        c["heldW"] = (ph.get("W") or {}).get("held")
        c["heldM"] = (ph.get("M") or {}).get("held")
    if arm in MINE:
        pairs = jl(f"{R}/pairs.jsonl", "label")
        for ref in ("50", "S"):
            p = pairs.get(f"{lab}-vs-{ref}-s{seed}")
            c[f"psnr_{ref}"], c[f"pcc_{ref}"] = (p.get("psnr"), p.get("pcc")) if p else (None, None)
    return c


def mean(vals):
    return t.mean(vals)


def fmt(v, w=7):
    if isinstance(v, str):
        return v[:w].rjust(w)
    return t.fmt(v, w)


MY_BLOCKS = [
    ("thin lines, band c of crisp.py v2 (lines 4-6 px wide; 1.00 = the start picture): eyes and quills at 8 / 24 / 120, the stillest third",
     [("eyes_f8", "eyes8"), ("eyes_f24", "eyes24"), ("eyes_f120", "eye120"), ("eyes_still", "eyestil"),
      ("quill_f8", "quil8"), ("quill_f24", "quil24"), ("quill_f120", "qui120"), ("quill_still", "quistil")]),
    ("the dip (head drop D in frames 1-8, px, on the export | on lossless frames; deepest dip of band c, %, eyes and head windows)",
     [("head_D", "D"), ("head_Dll", "Dlossl"), ("Dll_own", "Dll.own"), ("dip_eyes", "dipeyes"), ("dip_head", "diphead")]),
    ("pulse and held steps, task 1432's tool (pulse1432.py.used; still mask shared by the seed's clips): amp, R, F; sign-text F; held share W / M, %",
     [("p_amp", "amp"), ("p_R", "R"), ("p_F", "F"), ("p_period", "period"), ("p_sign_F", "signF"), ("p_sign_amp", "signamp"),
      ("p_still", "still%"), ("heldW", "heldW"), ("heldM", "heldM")]),
    ("first pass against the same-noise clips (PSNR dB / PCC against the 49-forward clip and against S)",
     [("psnr_50", "dB.50"), ("pcc_50", "pcc.50"), ("psnr_S", "dB.S"), ("pcc_S", "pcc.S")]),
]


def block(out, title, cols, table, arms, seeds):
    out.append(title)
    out.append("  " + "arm".ljust(4) + "seed".rjust(5) + "".join(h.rjust(8) for _, h in cols))
    for a in arms:
        got = [s for s in seeds if table.get((a, s))]
        for s in got:
            out.append("  " + a.ljust(4) + str(s).rjust(5) + "".join(" " + fmt(table[(a, s)].get(k)) for k, _ in cols))
        if len(got) > 1:
            out.append("  " + a.ljust(4) + f"mean{len(got)}".rjust(5)
                       + "".join(" " + fmt(mean([table[(a, s)].get(k) for s in got])) for k, _ in cols))
    out.append("")


def m3(table, arm, key, seeds):
    """mean of a column over the seeds both the arm and S have"""
    return mean([table[(arm, s)].get(key) for s in seeds if table.get((arm, s))])


def verdict(table, arm):
    """RULE.txt R1-R6 on the means over the seeds the arm has (S over the same seeds). Returns (lines, misses, seeds)."""
    seeds = [s for s in SEEDS if table.get((arm, s)) and table.get(("S", s))]
    if not seeds:
        return [f"  {arm}: no clip yet"], None, seeds
    A = lambda k: m3(table, arm, k, seeds)  # noqa: E731
    S = lambda k: m3(table, "S", k, seeds)  # noqa: E731
    each = lambda a, k: "/".join(fmt(table[(a, s)].get(k), 1).strip() for s in seeds)  # noqa: E731
    lines, miss = [], []

    def line(rule, text, ok):
        mark = "holds" if ok else "MISS" if ok is False else "not read"
        lines.append(f"  {rule:<3}{mark:<9}{text}")
        if ok is False:
            miss.append(rule)
        elif ok is None:
            miss.append(rule + "?")

    def cmp(rule, label, k, test, what):
        a, s = A(k), S(k)
        ok = None if a is None or s is None else test(a, s)
        line(rule, f"{label}: {arm} {fmt(a, 1).strip()} ({each(arm, k)}) against S {fmt(s, 1).strip()} ({each('S', k)}); {what}", ok)

    for k, lab in (("sign_fl", "sign-text flicker"), ("leaves_fl", "leaves flicker")):
        cmp("R1", lab, k, lambda a, s: a <= 0.70 * s, "needs at least 30 % under S")
    cmp("R2", "pulse amp", "p_amp", lambda a, s: a <= 0.60 * s, "needs at most 0.6 of S")
    for k, lab in (("eyes_f8", "eyes band c f8"), ("eyes_f24", "eyes band c f24"), ("eyes_f120", "eyes band c f120"),
                   ("quill_f8", "quills band c f8"), ("quill_f24", "quills band c f24"), ("quill_f120", "quills band c f120"),
                   ("det8", "fur detail f8 (rewards grain)"), ("det24", "fur detail f24 (rewards grain)"),
                   ("det120", "fur detail f120 (rewards grain)")):
        cmp("R3", lab, k, lambda a, s: a >= 0.97 * s, "not more than 3 % under S")
    for f in (0, 8, 24, 120):
        cmp("R4", f"luma against the start picture f{f}", f"luma{f}", lambda a, s: abs(a) <= abs(s) + 1.0,
            "not more than 1 grey level further off than S")
    cmp("R5", "kept_min", "kept_min", lambda a, s: a >= s - 0.05, "not more than 0.05 under S (repaint: by eye)")
    cmp("R6", "head dip D, export", "head_D", lambda a, s: a <= s, "not deeper than S")
    cmp("R6", "head dip D, lossless frames", "Dll_own", lambda a, s: a <= s, "not deeper than S")
    lines.append("  R7 by eye   2x crops (crops/s<seed>-*.jpg) and diff videos (clips/*-diff.mp4): not decided by this table")
    a, s = A("p_amp"), S("p_amp")
    if a is not None and s is not None:
        p1 = "removed" if a <= PULSE_REF else "part fix" if a <= 0.5 * s else "not fixed"
        lines.append(f"  side row, the pulse rule's P1 (at or under +{PULSE_REF:.2f} = removed; at or under half of S = part fix): "
                     f"amp {a:+.3f} against S {s:+.3f}: {p1}")
    return lines, miss, seeds


def times(out):
    """Device seconds of each clip of ours with the stage split; warm = not the first clip of its process (job)."""
    rows = {}
    out.append("device seconds per clip (blx04, 4x8 mesh; 10 s = 243 frames, 1344x768; each line: the clip = forwards x the median "
               "forward + set-up (denoise section minus that) + prompt encode + picture encode + audio + decode + residue)")
    out.append("  warm = not the first clip of its process; decode 'steady' = the third decode of a process or later; "
               "leaf = adapter weights read from disk or converted and written by this process")
    for arm in MINE:
        lab, fw = ARMS[arm][0], ARMS[arm][1]
        p = f"{D}/out/{lab}/renders.jsonl"
        if not os.path.exists(p):
            continue
        seen, timed = {}, {}
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "render_s" not in r or r.get("error"):
                continue
            job = r.get("job")
            idx = seen.get(job, 0)
            seen[job] = idx + 1
            tidx = timed.get(job, 0)  # place among the timed clips of the process (the warm-up clip is not one)
            if not r.get("warmup"):
                timed[job] = tidx + 1
            st = r.get("step_s") or []
            sec = r.get("sections_s") or {}
            med = statistics.median(st) if st else None
            den = sec.get("denoising")
            setup = den - med * len(st) if den is not None and med is not None else None
            parts = [sec.get(k) for k in ("encoder", "vae_encode", "audio", "vae")]
            residue = r["render_s"] - sum(x for x in [den, *parts] if x is not None)
            dp = r.get("decode_profile") or {}
            row = {"arm": arm, "name": r["name"], "job": job, "index": idx, "warm": idx > 0, "warmup": bool(r.get("warmup")),
                   "render_s": r["render_s"], "forward_s": med, "forwards": len(st), "setup_s": setup, "encoder_s": parts[0],
                   "vae_encode_s": parts[1], "audio_s": parts[2], "decode_s": parts[3], "residue_s": round(residue, 3),
                   "decode_device_s": dp.get("device"), "decode_blend_s": dp.get("blend"), "decode_steady": idx >= 2,
                   "leaf": ",".join(str(x) for x in r.get("leaf", [])), "load1": (r.get("host") or {}).get("load1"),
                   "first_forward_s": st[0] if st else None,
                   "tail_s": round(den - sum(st), 3) if den is not None and st else None}
            # addenda A5 and A7: steady = a timed clip after the first timed clip of its process; a stall no forward or
            # stage explains (a forward over 1.5x the median, over 0.5 s after the last forward) is named
            row["steady"] = bool(not row["warmup"] and tidx >= 1)
            stall = [f"forward {i + 1} took {x:.2f} s" for i, x in enumerate(st) if i > 0 and med and x > 1.5 * med]
            if row["tail_s"] is not None and row["tail_s"] > 0.5:
                stall.append(f"{row['tail_s']:.2f} s after the last forward")
            row["stall"] = "; ".join(stall)
            rows.setdefault(arm, []).append(row)
            f2 = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
            out.append(f"  {arm:<3}{r['name']:<28} job {job} #{idx + 1} {'warm' if row['warm'] else 'cold'}"
                       f"{' (warm-up clip, not kept)' if row['warmup'] else ''}: {r['render_s']:.2f} s = {len(st)} x {f2(med)}"
                       f" + set-up {f2(setup)} + prompt {f2(parts[0])} + picture {f2(parts[1])} + audio {f2(parts[2])}"
                       f" + decode {f2(parts[3])} (device {f2(dp.get('device'))}, joining {f2(dp.get('blend'))}"
                       f"{'' if row['decode_steady'] else ', not steady'}) + residue {residue:.2f}; leaf {row['leaf']};"
                       f" host load {f2(row['load1'])}"
                       f"{'; steady' if row['steady'] else ''}{'; STALL: ' + row['stall'] if row['stall'] else ''}")
    out.append("")
    summ = {}
    for arm in MINE:
        warm = [r for r in rows.get(arm, []) if r["warm"] and not r["warmup"]]
        if not warm:
            continue
        steady = [r for r in warm if r["steady"]] or warm
        clean = [r for r in steady if not r["stall"]] or steady
        w = mean([r["render_s"] for r in clean])
        sm = mean([r["render_s"] for r in steady])
        fwd = mean([r["forward_s"] for r in warm])
        dec = mean([r["decode_s"] for r in warm if r["decode_steady"]]) or mean([r["decode_s"] for r in warm])
        stalls = [f"{r['name']}: {r['stall']} ({r['render_s']:.2f} s)" for r in warm if r["stall"]]
        summ[arm] = {"warm_clip_s": w, "steady_mean_s": sm, "forward_s": fwd, "decode_s": dec, "clips": len(clean),
                     "steady_clips": len(steady), "stalls": stalls, "vs_served_s": round(w - SERVED, 2),
                     "leaf_written": sum("written" in r["leaf"] for r in warm), "gap_s": round(w - TARGET, 2)}
        out.append(f"  {arm}: warm clip {w:.2f} s (the {len(clean)} steady clip(s) with no stall; steady mean {sm:.2f} s over "
                   f"{len(steady)}; {summ[arm]['leaf_written']} of the timed clips from a process that wrote the leaf), "
                   f"{fwd:.2f} s a forward x {ARMS[arm][1]}, decode {dec:.2f} s; gap to {TARGET:.1f} s: {w - TARGET:+.2f} s; "
                   f"against one pass of 4 as served ({SERVED:.2f} s): {w - SERVED:+.2f} s")
        for x in stalls:
            out.append(f"      stall, named and left out of the warm clip (addendum A7): {x}")
    out.append("  S (task 1422, same tree, speed defaults as served): warm clip 10.18 s (9.87 / 10.48), 1.89 s a forward; "
               "O (S with the four off): 12.63 / 13.45 s; the 50-step file alone at 49 forwards: 134.5 s or more")
    out.append("")
    return rows, summ


def main():
    table = {}
    for a in ARMS:
        for s in SEEDS:
            c = clip(a, s)
            if c:
                table[(a, s)] = c
    arms = [a for a in ARMS if any(table.get((a, s)) for s in SEEDS)]
    out = ["t1442: the ErosMax 50-step file (v1n) under the LightX2V (4 forwards) and HyperFlow (8 forwards) step adapters, beside the "
           "served low-step file (S) and the 50-step file alone at 49 forwards (50)",
           "request: first + last picture stream clip, hedgehog ex4, 10 s = 243 frames, 1344x768, blx04 (Blackhole galaxy, 4x8 mesh), "
           "seeds 44 / 42 / 43, the same start noise per seed in every arm",
           "tree: ltx-rt 74d30a3909cd for every arm (S and 50 are task 1422's clips, read in place); build worktree t1140-land "
           "at e73131f2687c; measure scripts as named in each block",
           t.EXPORT, ""]
    out.append("arms")
    for a in ARMS:
        have = [s for s in SEEDS if table.get((a, s))]
        out.append(f"  {a:<3}{ARMS[a][2]}; decode tile overlap {ARMS[a][5]}; seeds read: {', '.join(map(str, have)) or 'none yet'}")
    out.append("")
    out.append("start noise (sha256 of the video draw, first 12): the arm's against S's")
    for s in SEEDS:
        ref = (table.get(("S", s)) or {}).get("noise")
        parts = []
        for a in arms:
            n = (table.get((a, s)) or {}).get("noise")
            if n:
                parts.append(f"{a} {str(n)[:12]}{'' if a == 'S' else ' same' if n == ref else ' DIFFERENT'}")
        out.append(f"  seed {s}: " + "; ".join(parts))
    out.append("")
    for title, cols in list(t.BLOCKS[:5]) + MY_BLOCKS + list(t.BLOCKS[5:]):
        block(out, title, cols, table, arms, SEEDS)
    rows, summ = times(out)
    out.append("RULE.txt (sha256 11f8399d75c9...), each arm against S on the means over the seeds read; R8 is the time row above")
    verdicts = {}
    for a in MINE:
        lines, miss, seeds = verdict(table, a)
        if miss is None:
            head = f"{a}: no clip yet"
        else:
            hard = [m for m in miss if not m.endswith("?")]
            soft = [m for m in miss if m.endswith("?")]
            state = ("misses " + ", ".join(sorted(set(hard)))) if hard else "holds R1-R6 on the rows" if not soft else "rows incomplete"
            if soft:
                state += "; not read: " + ", ".join(sorted(set(soft)))
            head = f"{a} ({ARMS[a][2]}), seeds {', '.join(map(str, seeds))}{'' if len(seeds) == 3 else ' (NOT all three)'}: {state}"
            if a in summ:
                head += (f"; warm clip {summ[a]['warm_clip_s']:.2f} s, {summ[a]['gap_s']:+.2f} s to {TARGET:.1f} s, "
                         f"{summ[a]['vs_served_s']:+.2f} s against one pass of 4 as served")
        verdicts[a] = {"head": head, "lines": lines, "miss": miss, "seeds": seeds}
        out.append(head)
        out.extend(lines)
        out.append("")
    text = "\n".join(out) + "\n"
    sys.stdout.write(text)
    # per-arm rows file and the verdict file
    for a in MINE:
        if not any(table.get((a, s)) for s in SEEDS):
            continue
        o = [f"ROWS eros-adapters {a}: {ARMS[a][2]}", out[1], out[2], t.EXPORT, ""]
        for title, cols in list(t.BLOCKS[:5]) + MY_BLOCKS:
            block(o, title, cols, table, ["S", "50", a], SEEDS)
        o.append(verdicts[a]["head"])
        o.extend(verdicts[a]["lines"])
        if a in summ:
            o.append("")
            o.append(f"warm clip {summ[a]['warm_clip_s']:.2f} s on the device ({summ[a]['forward_s']:.2f} s a forward x {ARMS[a][1]}, "
                     f"decode {summ[a]['decode_s']:.2f} s; steady mean {summ[a]['steady_mean_s']:.2f} s over "
                     f"{summ[a]['steady_clips']}); S {SERVED:.2f} s; target {TARGET:.1f} s")
            o.extend("stall left out of the warm clip (addendum A7): " + x for x in summ[a]["stalls"])
        with open(f"{R}/ROWS-{a}.txt.tmp", "w") as f:
            f.write("\n".join(o) + "\n")
        os.replace(f"{R}/ROWS-{a}.txt.tmp", f"{R}/ROWS-{a}.txt")
    with open(f"{R}/VERDICT.txt.tmp", "w") as f:
        for a in MINE:
            f.write(verdicts[a]["head"] + "\n" + "\n".join(verdicts[a]["lines"]) + "\n\n")
    os.replace(f"{R}/VERDICT.txt.tmp", f"{R}/VERDICT.txt")
    with open(f"{R}/table.json.tmp", "w") as f:
        json.dump({"clips": {f"{a}:{s}": c for (a, s), c in table.items()}, "times": rows, "warm": summ,
                   "verdicts": verdicts}, f, indent=1, default=str)
    os.replace(f"{R}/table.json.tmp", f"{R}/table.json")


if __name__ == "__main__":
    main()
