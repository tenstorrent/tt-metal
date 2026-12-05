#!/usr/bin/env python3
"""table1352.py: the rows of task 1352 as one text table on stdout, read from the files post1352.sh wrote.

Reads /home/smarton/fasth3/private/blur-mystic-1352/{fs-m16,fs-first,pf-fur,pf-fur-as,pf-m16,first}/<clip>.txt, fs-common.jsonl,
fs-bg/rows.jsonl, rows.jsonl, pairs.jsonl, bg/rows.jsonl, sound/runs.jsonl, vb/*.log and the job records. The arithmetic is
that of RULE-MYSTIC-ADD-3.txt (flicker source, seconds line), RULE-MYSTIC-ADD-1.txt (pass line) and RULE-MYSTIC.txt (second
view) of task 1334; the looks (line c, line 5, the frames 0-11 sheets) are not in this file.
"""
import ast
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path

R = Path("/home/smarton/fasth3/private/blur-mystic-1352")
SRC = Path("/home/smarton/fasth3/data/t1352/out/v1tm025")
C34 = Path("/home/smarton/fasth3/data/t1334/out/v1tm025")
OLD = Path("/home/smarton/fasth3/data/t1302/out/v1tm025")
CHAT = Path("/home/smarton/chat-run")
SEEDS = (44, 42, 43)
BOX = "100,330,320,240"
COLS = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 48, 120)
FUR_LINE = {8: 2.09, 24: 2.15, 120: 2.01}  # RULE-MYSTIC-ADD-1.txt line a
WHOLE_LINE = {8: 1.20, 24: 1.32, 120: 1.22}  # RULE-MYSTIC.txt line 1
SECONDS_LINE = 14.10  # RULE-MYSTIC-ADD-3.txt: no more seconds than 8 + 3 (13.96 s steady in job 750)
P = "v1tm025-ex4s-10"
ARMS = {
    "K": ("ttc-s%d", "Console LightX2V"),
    "C": (P + "-f8-2p-s%d", "C  8+3 LCM, refine from 0.3 (served)"),
    "a": (P + "-f4-2p-s%d", "a-4p3  4 small + 3 full"),
    "b": (P + "-f8d40-2p-s%d", "b-refine04  8+3, refine from 0.4"),
    "c": (P + "-f8d50-2p-s%d", "c-refine05  8+3, refine from 0.5"),
    "dm": (P + "-f8-2m-s%d", "d-euler-small  8+3, Euler small pass"),
    "dr": (P + "-f8d25-2p-s%d", "d-refine025  8+3, refine from 0.25"),
    "e": (P + "-f8-2e-s%d", "e-euler-both  8+3, Euler both passes"),
    "D": (P + "-f8-eu-s%d", "D  one pass, 8 Euler forwards (dense)"),
}
NEW = ("a", "b", "c", "dm", "dr", "e")
KEYS = {  # what the request sends on top of the served two-pass keys
    "a": "MINIMAX_H3_LOWRES_STEPS=4", "b": "MINIMAX_H3_REFINE_DENOISE=0.4", "c": "MINIMAX_H3_REFINE_DENOISE=0.5",
    "dm": "no request key: the small pass's sampler alone is the driver's (arm 2m)", "dr": "MINIMAX_H3_REFINE_DENOISE=0.25",
    "e": "MINIMAX_H3_SAMPLER=euler",
}
# task 1334's TABLE.txt, per seed 44, 42, 43: fur window f8, f24, f120 and the whole-frame flicker (MARGIN 16)
T1334 = {"C": {44: (1.05, 1.33, 2.21, 2.26), 42: (0.94, 1.31, 1.86, 3.07), 43: (1.19, 1.73, 2.12, 3.21)},
         "D": {44: (0.86, 0.69, 1.06, 1.04), 42: (0.84, 1.06, 1.30, 2.39), 43: (0.95, 1.26, 1.59, 2.28)}}


def name(arm, seed, sharp=False):
    n = ARMS[arm][0] % seed
    if arm == "D" and seed == 44:
        n = P + "-1344x768-f8-eu-s44"
    return n + (".sharp" if sharp else "")


def record(arm, seed, tag=""):
    folder = SRC if arm in NEW else (OLD if (arm == "D" and seed == 44) else C34)
    p = folder / (name(arm, seed) + tag + ".json")
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def asdict(x):
    if isinstance(x, str):
        try:
            x = ast.literal_eval(x)
        except (ValueError, SyntaxError):
            return {}
    return x if isinstance(x, dict) else {}


def pf(folder, clip):
    p = R / folder / (clip + ".txt")
    if not p.exists():
        return None
    out = {}
    for line in p.read_text().splitlines():
        m = re.search(r"still\s+(\d+)%\s+flicker\s+([\d.]+)", line)
        if m:
            out["still"], out["flicker"] = int(m.group(1)), float(m.group(2))
        for key in ("detail", "luma"):
            if line.strip().startswith(key):
                out[key] = dict(zip(COLS, [float(x) for x in line.split(":", 1)[1].split()]))
    return out if "detail" in out else None


def first(clip, folder="first"):
    p = R / folder / (clip + ".txt")
    if not p.exists():
        return None
    m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", p.read_text())
    return {"text": float(m.group(1)), "leaves": float(m.group(2))} if m else None


def jsonl(p):
    if not Path(p).exists():
        return []
    out = []
    for line in Path(p).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def f2(x, w=6, d=2):
    return " " * (w - 1) + "-" if x is None else f"{x:{w}.{d}f}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def reach(m, line):
    return {t: (m[t] is not None and round(m[t], 2) >= v) for t, v in line.items()}


def words(ok):
    return " ".join(f"f{t} {'reaches' if v else 'MISS'}" for t, v in ok.items())


# ---- section 0: where the flicker is made ----
STAGES = ("S", "U", "C", "D")
PARTS = ("small pass", "upscaler", "refine")


def stage_clip(view, lab, seed):
    return f"{lab}-s{seed}" + ("-t512" if (view == "t512" and lab != "S") else "")


def split(v):  # v: flicker of S, U, C, D -> E and the three shares
    if any(v.get(k) is None for k in STAGES):
        return None, None
    e = v["C"] - v["D"]
    if abs(e) < 1e-6:
        return e, None
    return e, ((v["S"] - v["D"]) / e, (v["U"] - v["S"]) / e, (v["C"] - v["U"]) / e)


def largest(sh):
    return None if not sh else PARTS[max(range(3), key=lambda i: sh[i])]


def flicker_source():
    print("\n== 0. WHERE THE FLICKER IS MADE (RULE-MYSTIC-ADD-3.txt): still-pixel flicker of each stage's decode, same noise per seed")
    print("S = the 8+3 clip's small pass decoded (896x512, resized up); U = the learned upscaler's output decoded before the refine's noise;")
    print("C = the 8+3 clip as served; D = one pass, 8 Euler forwards, dense. 'through 512p' = U, C, D scaled to 896x512 and back (bicubic), so")
    print("every stage is read at the small pass's resolution; S is the same file in both views. Export of every row: x264 veryfast crf 17 mbtree=0, raw.")
    usable = {}
    for s in SEEDS:
        c, b, sl = record("C", s), record("b", s), None
        try:
            sl = json.loads((SRC / f"{P}-f8-sl-s{s}.json").read_text())
        except (OSError, ValueError):
            pass
        ch = asdict((c or {}).get("small_latent")).get("sha256")
        bh = asdict((b or {}).get("small_latent")).get("sha256")
        ks = asdict((sl or {}).get("kept_small"))
        usable[s] = bool(ch and bh and ch == bh)
        uw = "is C's hand-off" if usable[s] else "NOT usable (no record or another small pass)"
        print(f"  s{s}: small-pass latent of C {ch} / of the U clip (b-refine04) {bh} -> U {uw}"
              f" | S decode: kept rows {ks if ks else (sl or {}).get('kept_error', 'no record')}"
              + (f" | U decode {b.get('u_decode_s')} s, from {b.get('u_latent')}" if b and b.get("u_decode_s") is not None else (f" | U: {b.get('u_error')}" if b and b.get("u_error") else "")))
    result = {}
    for view, title in (("t512", "through 512p (the rows the read is made on)"), ("native", "native (C, U, D as rendered; S resized up)")):
        print(f"\n  -- {title}: perframe.py whole-frame flicker MARGIN=16 on each clip's own still set (still share %)")
        print(f"  {'seed':>6}" + "".join(f"{k:>14}" for k in STAGES) + f"{'E=C-D':>8}   shares of E: small pass / upscaler / refine")
        per, vals = {}, {k: [] for k in STAGES}
        for s in SEEDS:
            v, st = {}, {}
            for k in STAGES:
                r = pf("fs-m16", stage_clip(view, k, s))
                if k == "U" and not usable[s]:
                    r = None
                v[k], st[k] = (r or {}).get("flicker"), (r or {}).get("still")
            e, sh = split(v)
            per[s] = sh
            for k in STAGES:
                vals[k].append(v[k])
            print(f"  {'s' + str(s):>6}" + "".join(f"{f2(v[k], 8)} ({st[k] if st[k] is not None else '-':>2}%)" for k in STAGES) + f"{f2(e, 8)}   "
                  + (" / ".join(f"{x * 100:+.0f}%" for x in sh) + f"  largest: {largest(sh)}" if sh else "-")
                  + ("  [a still share under 5%: unreadable]" if any(x is not None and x < 5 for x in st.values()) else ""))
        full = [i for i in range(len(SEEDS)) if all(vals[k][i] is not None for k in STAGES)]
        m = {k: mean([vals[k][i] for i in full]) for k in STAGES}
        e, sh = split(m)
        print(f"  {'mean ' + str(len(full)):>6}" + "".join(f"{f2(m[k], 8)}      " for k in STAGES) + f"{f2(e, 8)}   "
              + (" / ".join(f"{x * 100:+.0f}%" for x in sh) + f"  largest: {largest(sh)}" if sh else "-"))
        result[view] = (m, e, sh, per, len(full))
        # first.py's windows on the same clips
        rows = {k: [first(stage_clip(view, k, s), "fs-first") for s in SEEDS] for k in STAGES}
        if any(any(v) for v in rows.values()):
            print("  first.py sign-text / leaves windows, 3-seed mean: " + "  ".join(
                f"{k} {f2(mean([r['text'] for r in rows[k] if r]), 5)}/{f2(mean([r['leaves'] for r in rows[k] if r]), 5)}" for k in STAGES))
        # view 3: one still set for the four clips of a seed
        com = {r["key"]: r for r in jsonl(R / "fs-common.jsonl")}
        cv = {k: [] for k in STAGES}
        got = []
        for s in SEEDS:
            r = com.get(f"{view}-s{s}-SUCD")
            if r and r.get("common") and usable[s]:
                got.append((s, r))
                for k in STAGES:
                    cv[k].append(r["common"].get(k))
        if got:
            mc = {k: mean(cv[k]) for k in STAGES}
            ec, shc = split(mc)
            print("  one still set for the four clips (this task's measure; share of the frame " + ", ".join(f"s{s} {r['common_share'] * 100:.0f}%" for s, r in got) + "): "
                  + "  ".join(f"{k} {mc[k]:.2f}" for k in STAGES) + f"  E {ec:.2f}  shares "
                  + (" / ".join(f"{x * 100:+.0f}%" for x in shc) + f"  largest: {largest(shc)}" if shc else "-"))
            print("     per seed: " + "; ".join(f"s{s} " + " ".join(f"{k} {r['common'][k]:.2f}" for k in STAGES) for s, r in got))
            result[view + "-common"] = shc
        # swim against D
        bg = {r["label"]: r for r in jsonl(R / "fs-bg/rows.jsonl")}
        line = []
        for k in ("S", "U", "C"):
            v = [(bg.get(f"{view}-{k}-s{s}") or {}) for s in SEEDS]
            a = [(r.get("arm") or {}).get("swim_mean") for r in v]
            d = [(r.get("dense") or {}).get("swim_mean") for r in v]
            if any(x is not None for x in a):
                line.append(f"{k} {f2(mean(a), 5, 3)} (D {f2(mean(d), 5, 3)}; " + " ".join(f"s{s} {f2(x, 5, 3)}" for s, x in zip(SEEDS, a)) + ")")
        if line:
            print("  swim_mean against D of the seed (t990/bgstab.py, D's mask on both): " + "  ".join(line))
    # the read
    m, e, sh, per, n = result["t512"]
    print("\n  READ (rule: three-seed mean, through-512p rows; the stage with the largest share; every stage at 1/3 or more is named):")
    if n < 3 or sh is None:
        print(f"  not yet: {n} of 3 seeds have S, U, C and D")
        return None
    if e < 0.15:
        mn, en, _, _, _ = result["native"]
        up = (mn["U"] - mn["D"]) / en if en else None
        print(f"  E on the through-512p rows is {e:.2f} (< 0.15): the extra flicker is above the small pass's resolution. Native rows: E {en:.2f}; up to the upscaler's output"
              f" {up * 100:+.0f}% of it, the refine {(1 - up) * 100:+.0f}%." if up is not None else f"  E {e:.2f} and no native split")
        return "upscaler+refine"
    big = largest(sh)
    named = [PARTS[i] for i in range(3) if sh[i] >= 1 / 3]
    differ = [s for s in SEEDS if per.get(s) and largest(per[s]) != big]
    com = result.get("t512-common")
    rough = len(differ) >= 2 or (com is not None and largest(com) != big)
    print(f"  E = C - D = {e:.2f} grey levels; small pass {sh[0] * 100:+.0f}%, upscaler {sh[1] * 100:+.0f}%, refine {sh[2] * 100:+.0f}% -> made in the {big.upper()}"
          + (f" (at 1/3 or more: {', '.join(named)})" if len(named) > 1 else "")
          + (f" | ROUGH: per seed the largest differs on {differ}" + (f", the one-still-set view names the {largest(com)}" if com is not None and largest(com) != big else "") if rough else " | per seed and on the one-still-set view the same stage"))
    fourth = {"small pass": "d-euler-small (8+3 with the Euler step in the small pass)", "refine": "d-refine025 (the refine's start one notch under 0.3)",
              "upscaler": "none: neither extra arm tests the upscaler (both are extras)"}[big]
    print(f"  the fourth arm by this read: {fourth}")
    return big


def detail_block(title, folder, frames, line, arms, sharp_too=True, served=False):
    print(f"\n== {title}")
    head = "".join(f"{'f' + str(t):>6}" for t in frames)
    print(f"{'arm':48}{'seed':>5}{head}  flicker still%")
    means = {}
    for arm in arms:
        for sharp in (False, True) if (sharp_too and arm != "K") else (False,):
            rows, asr = [], []
            for s in SEEDS:
                r = pf(folder, name(arm, s, sharp))
                if not r:
                    continue
                rows.append(r)
                label = ARMS[arm][1] + (" +sharpen" if sharp else "")
                print(f"{label:48}{s:>5}" + "".join(f2(r["detail"].get(t)) for t in frames) + f"  {f2(r.get('flicker'))} {r.get('still', 0):>5}")
                a = pf("pf-fur-as", name(arm, s) + "-as8") if (served and not sharp) else None
                if a:
                    asr.append(a)
                    print(f"{'    as served (tone lift, pin, 8-frame fade)':48}{s:>5}" + "".join(f2(a["detail"].get(t)) for t in frames) + f"  {f2(a.get('flicker'))} {a.get('still', 0):>5}")
            if rows:
                m = {t: mean([r["detail"].get(t) for r in rows]) for t in frames}
                means[(arm, sharp)] = (m, len(rows))
                print(f"{'  mean of ' + str(len(rows)) + (' (sharpened)' if sharp else ''):48}{'':>5}" + "".join(f2(m[t]) for t in frames)
                      + f"  {f2(mean([r.get('flicker') for r in rows]))}")
            if asr:
                print(f"{'  mean of ' + str(len(asr)) + ' as served (reported, never judged)':48}{'':>5}" + "".join(f2(mean([r['detail'].get(t) for r in asr])) for t in frames))
    if line:
        print(f"{'  pass line':48}{'':>5}" + "".join(f2(line.get(t)) for t in frames))
    return means


def steady_parts(r):
    st, n1 = r.get("step_s") or [], r.get("lowres_forwards") or 0
    out = []
    for tag, part in (("small", st[:n1]), ("full", st[n1:])):
        if len(part) >= 2:
            steady = statistics.median(part[1:])
            out.append((tag, len(part), steady, part[0] - steady))
    return out


def main():
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M PST"], capture_output=True, text=True, env={"TZ": "America/Los_Angeles"}).stdout.strip()
    print(f"TABLE of task 1352 (Mystic 0.25 start picture two passes: where the flicker is made, and arms against the soft first second), written {now}")
    print("clips: 10 s 1344x768 24 fps, hedgehog ex4 start picture, the same start noise per seed in every arm (task 1334's kept clips are C and D);")
    print("export x264 veryfast crf 17 mbtree=0 from lossless frames, raw; '+sharpen' is the same export with -vf unsharp=5:5:0.5:5:5:0 (a measure, never a pass);")
    print("'as served' is task 1345's export of the same frames (serving's tone lift, pin and 8-frame fade): reported under the raw row, never judged.")
    for t in ("perframe.py", "first.py"):
        print(f"tool {CHAT / t} sha256 {sha(CHAT / t)}")
    print(f"start picture {CHAT / 'chili/ex4-first.jpg'} (cover-cropped to 1344x768 by the tools); fur window BOX={BOX}, MARGIN=16")
    print(f"rules: {R / 'RULE-MYSTIC-ADD-3.txt'} (this task), /home/smarton/fasth3/private/blur-mystic/RULE-MYSTIC-ADD-1.txt (pass line), RULE-MYSTIC.txt (second view)")
    jobs = sorted({str(r.get("host", {}).get("job") if isinstance(r.get("host"), dict) else "") for a in NEW for s in SEEDS for r in [record(a, s)] if r} - {"", "None"})
    marks = [m for m in ("done", "stopped") if (SRC / m).exists()]
    print(f"this task's job folder {SRC}: end mark {marks or 'none yet'}" + (f"; jobs {jobs}" if jobs else ""))

    big = flicker_source()

    arms = ("K", "C") + NEW + ("D",)
    fur = detail_block(f"1. FUR WINDOW (pass line, addition line a): perframe.py detail, BOX={BOX} MARGIN=16, against the start picture's window",
                       "pf-fur", (0, 2, 4, 8, 12, 24, 120), FUR_LINE, arms, served=True)
    print("the chat's rows on this window (3 seeds, f8 / f24 / f120): Console 2.39 / 2.45 / 2.31; Mystic 1.21 / 1.36 / 1.96;")
    print("ErosMax two passes 8+3 1.48 / 1.85 / 2.63; ErosMax first+last 4+3 1.48 / 1.90 / 1.90. flicker here is inside the window (not judged).")
    whole = detail_block("2. WHOLE FRAME, 16-pixel border out (second view, RULE-MYSTIC line 1): perframe.py detail, MARGIN=16",
                         "pf-m16", (0, 8, 24, 120), WHOLE_LINE, arms, sharp_too=False)

    print("\n== 3. CONTROL CHECK: C and D re-exported and re-read by this task against task 1334's TABLE.txt (fur f8/f24/f120 and whole-frame flicker; within 0.02)")
    worst = 0.0
    for arm in ("C", "D"):
        for s in SEEDS:
            a, b = pf("pf-fur", name(arm, s)), pf("pf-m16", name(arm, s))
            if not (a and b):
                continue
            got = (a["detail"][8], a["detail"][24], a["detail"][120], b["flicker"])
            d = max(abs(x - y) for x, y in zip(got, T1334[arm][s]))
            worst = max(worst, d)
            print(f"   {arm} s{s}: here " + "/".join(f"{x:.2f}" for x in got) + " | task 1334 " + "/".join(f"{x:.2f}" for x in T1334[arm][s]) + f" | largest difference {d:.2f}")
    print(f"   largest difference {worst:.2f}: " + ("the control reads as task 1334 had it" if worst <= 0.02 + 1e-9 else "ABOVE 0.02: the figures of this table are used for both"))

    print("\n== 5. FLICKER (line 2 / addition d: each figure not above C's by 3% or more), 3-seed mean; raw export")
    print(f"{'arm':48}{'perframe':>9}{'text':>7}{'leaves':>7}   per seed (perframe / text / leaves)")
    flick = {}
    for arm in arms:
        per = []
        for s in SEEDS:
            p, f = pf("pf-m16", name(arm, s)), first(name(arm, s))
            if p and f:
                per.append((s, p["flicker"], f["text"], f["leaves"]))
        if per:
            flick[arm] = tuple(mean([x[i] for x in per]) for i in (1, 2, 3)) + (len(per),)
            print(f"{ARMS[arm][1]:48}{flick[arm][0]:9.3f}{flick[arm][1]:7.3f}{flick[arm][2]:7.3f}   " + "  ".join(f"s{s} {a:.2f}/{b:.2f}/{c:.2f}" for s, a, b, c in per))

    print("\n== 6. LUMA (line 3: 3-seed mean of perframe.py luma, MARGIN=16, within 2.0 grey levels of C's), frames 0 / 8 / 24 / 120")
    luma = {}
    for arm in arms:
        rows = [p for p in (pf("pf-m16", name(arm, s)) for s in SEEDS) if p and "luma" in p]
        if rows:
            luma[arm] = {t: mean([r["luma"].get(t) for r in rows]) for t in (0, 8, 24, 120)}
            print(f"{ARMS[arm][1]:48}" + "".join(f2(luma[arm][t], 7, 1) for t in (0, 8, 24, 120)))

    rows = {r["name"]: r for r in jsonl(R / "rows.jsonl")}
    print("\n== 7. HEAD ROW (line 4) and POSE at frames 1-2 (addition e): head window (240,328,224,208), whole-pixel match within 24 px")
    print("D = largest drop (px) over frames 1-8 (duck at 3 or more); pose12 = larger head move (px) at frames 1 and 2 (jump at 3 or more)")
    head = {}
    for arm in arms:
        per = [(s, rows[name(arm, s)]["head"]) for s in SEEDS if name(arm, s) in rows]
        if per:
            head[arm] = {"D": {s: h["D"] for s, h in per}, "pose": {s: h["pose12"] for s, h in per}}
            print(f"{ARMS[arm][1]:48} D " + " ".join(f"s{s} {h['D']}" for s, h in per) + f" mean {mean([h['D'] for _, h in per]):.2f}"
                  + " | pose12 " + " ".join(f"s{s} {h['pose12']:.1f}" for s, h in per)
                  + f" | jumps {sum(1 for _, h in per if h['pose12'] >= 3)} of {len(per)}"
                  + " | move f1-f8 " + "; ".join(f"s{s} " + ",".join(f"{m:.0f}" for m in h["move"][1:9]) for s, h in per))

    print("\n== 8. SOUND saved before export (line 6: no run of 3 or more samples at full scale in one channel)")
    sound = {}
    for r in jsonl(R / "sound/runs.jsonl"):
        runs = [c["longest_run"] for c in r.get(">=1.0", [])]
        sound[Path(r["file"]).name.replace(".aud.npy", "")] = max(runs) if runs else 0
    for arm in ("C",) + NEW:
        per = [(s, sound[name(arm, s)]) for s in SEEDS if name(arm, s) in sound]
        if per:
            print(f"{ARMS[arm][1]:48} longest run at full scale: " + " ".join(f"s{s} {v}" for s, v in per))

    print(f"\n== 9. SECONDS per clip on the device box (blx04; the pipeline call, no load). Line: steady mean at or under {SECONDS_LINE:.2f} s (8+3's 13.96 s in job 750).")
    print("steady = the block's clips after its first; a-4p3 ran an untimed warm-up clip first, so its three count. Reconcile: forwards + stages against the clip.")
    secs = {}
    for arm in ("C",) + NEW:
        recs = [(s, r) for s in SEEDS for r in [record(arm, s)] if r and r.get("render_s") is not None]
        if not recs:
            continue
        warm = arm == "C" or record(arm, 44, "-w") is not None
        # the U decode ran inside the pipeline call's decode hook, so render_s holds it: taken off here (the rule: outside the timed parts)
        net = lambda r: r["render_s"] - (r.get("u_decode_s") or 0.0)  # noqa: E731
        steady = [net(r) for s, r in recs] if warm else [net(r) for s, r in recs if s != 44]
        secs[arm] = (mean(steady), len(steady))
        if any(r.get("u_decode_s") is not None for _, r in recs):
            print(f"{ARMS[arm][1]:48} as timed (the U decode inside the call) " + " ".join(f"s{s} {r['render_s']:.2f}" for s, r in recs)
                  + "; the U decode " + " ".join(f"s{s} {r.get('u_decode_s')}" for s, r in recs) + " s is taken off below")
        print(f"{ARMS[arm][1]:48} render_s " + " ".join(f"s{s} {net(r):.2f}" for s, r in recs)
              + (f" | steady mean {secs[arm][0]:.2f} s over {len(steady)} clips" if steady else " | no steady clip")
              + (f" ({secs[arm][0] - 13.96:+.2f} s against 8+3) {'at or under the line' if secs[arm][0] <= SECONDS_LINE else 'OVER the line'}" if steady and arm != "C" else ""))
        s, r = recs[-1]
        sec = {k: v for k, v in asdict(r.get("sections_s")).items() if isinstance(v, (int, float))}
        known = sum(sec.values())
        fw = sum(n * st + up for _, n, st, up in steady_parts(r))
        print(f"   s{s}: " + "; ".join(f"{tag} {n} x {st:.3f} + set-up {up:.3f}" for tag, n, st, up in steady_parts(r)) + f" = {fw:.2f} s of forwards; stages "
              + ", ".join(f"{k} {v:.2f}" for k, v in sec.items()) + f"; stages sum {known:.2f} against the clip's {r['render_s']:.2f} (residue {r['render_s'] - known:.2f} s: the call's host work outside the stages)"
              + (f"; U decode {r['u_decode_s']} s, inside this clip's vae stage and render_s, taken off in the steady mean" if r.get("u_decode_s") is not None else ""))
        print(f"   refine sigmas {r.get('refine_video_sigmas')} | sampler {r.get('sampler')} {str(r.get('sampler_log'))[:70]} | small forwards {r.get('lowres_forwards')} | warnings {str(r.get('warnings'))[:80]}")

    pairs = jsonl(R / "pairs.jsonl")
    if pairs:
        print("\n== 10. PSNR / PCC (luma, export against export): each arm against C of the seed; Cd = one pass dense against C")
        print("   " + "  ".join(f"{p['label']} {p['psnr']:.1f} dB {p['pcc']:.3f}" for p in pairs))
        print("   playable pairs (base left, arm right): " + str(R / "pairs"))

    bg = {r["label"]: r for r in jsonl(R / "bg/rows.jsonl")}
    swim = {}
    if bg:
        print("\n== 11. BACKGROUND STABILITY (t990/bgstab.py; arm against the dense one-pass clip of the same seed; swim_mean / swim_p95 / warp_err)")
        for arm in ("C",) + NEW:
            per = [(s, bg[name(arm, s)]) for s in SEEDS if name(arm, s) in bg]
            if not per:
                continue
            swim[arm] = mean([(r.get("arm") or {}).get("swim_mean") for _, r in per])
            print(f"   {ARMS[arm][1]:48} swim_mean 3-seed {f2(swim[arm], 6, 3)} | " + "  ".join(
                f"s{s} dense {(r.get('dense') or {}).get('swim_mean')} arm {(r.get('arm') or {}).get('swim_mean')} / {(r.get('arm') or {}).get('swim_p95')} / {(r.get('arm') or {}).get('warp_err')}" for s, r in per))

    vb = {}
    for p in sorted((R / "vb").glob("*.log")):
        for line in p.read_text().splitlines():
            if line.startswith("VB "):
                try:
                    v = json.loads(line[3:])
                    vb[v.get("tag", p.stem)] = v
                except ValueError:
                    pass
    if vb:
        print("\n== 12. VBENCH (subject_consistency / background_consistency / imaging_quality), raw export")
        for arm in ("D", "C") + NEW:
            per = [(s, vb[name(arm, s)]) for s in SEEDS if name(arm, s) in vb]
            if per:
                keys = ("subject_consistency", "background_consistency", "imaging_quality")
                print(f"   {ARMS[arm][1]:48} n={len(per)} mean " + " / ".join(f"{mean([v.get(k) for _, v in per]):.4f}" for k in keys)
                      + " | " + "  ".join(f"s{s} " + "/".join(f"{v.get(k, 0):.3f}" for k in keys) for s, v in per))

    print("\n== VERDICT ARITHMETIC (looks not included: addition line c, rule line 5, the frames 0-11 sheets)")
    for arm in ("C",) + NEW:
        if (arm, False) not in fur:
            print(f"{ARMS[arm][1]}: no clips")
            continue
        m, n = fur[(arm, False)]
        raw = reach(m, FUR_LINE)
        ok_all = [all(raw.values())]
        out = [f"{ARMS[arm][1]} (n={n}{'' if n == 3 else ', NOT JUDGED: fewer than three seeds'})" + (f" | request: {KEYS[arm]}" if arm in KEYS else "")]
        out.append(f"  a fur line raw: {words(raw)} ({'/'.join(f'{m[t]:.2f}' for t in FUR_LINE)} against 2.09/2.15/2.01; C's " + ("/".join(f"{fur[('C', False)][0][t]:.2f}" for t in FUR_LINE) if ("C", False) in fur else "-") + ")")
        if (arm, True) in fur:
            ms = fur[(arm, True)][0]
            sh = reach(ms, FUR_LINE)
            out.append(f"  b with the sharpen: {words(sh)} ({'/'.join(f'{ms[t]:.2f}' for t in FUR_LINE)})"
                       + (" -> reaches the line with the sharpen only = MISS" if all(sh.values()) and not all(raw.values()) else ""))
        if arm in flick and "C" in flick:
            ok = [flick[arm][i] < flick["C"][i] * 1.03 or arm == "C" for i in range(3)]
            ok_all.append(all(ok))
            out.append("  d flicker against C: " + " ".join(f"{k} {flick[arm][i]:.3f} vs {flick['C'][i]:.3f} ({(flick[arm][i] / flick['C'][i] - 1) * 100:+.0f}%) {'ok' if ok[i] else 'MISS'}" for i, k in enumerate(("perframe", "text", "leaves"))))
        if arm in head:
            j = [s for s, v in head[arm]["pose"].items() if v >= 3]
            ok_all.append(not j)
            out.append(f"  e pose jump at frames 1-2 (head window, 3 px): seeds {j or 'none'} ({len(j)} of {len(head[arm]['pose'])}); the frames 0-11 sheets are the look")
        if arm in luma and "C" in luma:
            dl = {t: luma[arm][t] - luma["C"][t] for t in (0, 8, 24, 120)}
            ok_all.append(all(abs(v) <= 2.0 for v in dl.values()))
            out.append("  f luma against C: " + " ".join(f"f{t} {dl[t]:+.1f}" for t in dl) + (" ok" if ok_all[-1] else " MISS"))
        if arm in head and "C" in head:
            duck = [s for s in head[arm]["D"] if head[arm]["D"][s] >= 3 and head["C"]["D"].get(s, 0) < 3]
            md, mc = mean(list(head[arm]["D"].values())), mean(list(head["C"]["D"].values()))
            ok_all.append(not duck and md <= mc + 1)
            out.append(f"  f head row: ducks where C does not on seeds {duck or 'none'}; mean D {md:.2f} against C's {mc:.2f} {'ok' if ok_all[-1] else 'MISS'}")
        snd = [sound.get(name(arm, s)) for s in SEEDS]
        if any(v is not None for v in snd):
            ok_all.append(all(v is not None and v < 3 for v in snd))
            out.append(f"  f sound: longest run at full scale per seed {snd} {'ok' if ok_all[-1] else 'MISS or not read'}")
        if arm in secs and arm != "C" and secs[arm][0] is None:
            out.append("  seconds: no steady clip (the block's first clip only), not judged")
        elif arm in secs and arm != "C":
            out.append(f"  seconds: steady mean {secs[arm][0]:.2f} s over {secs[arm][1]} clips against the line {SECONDS_LINE:.2f} -> {'no more than 8+3' if secs[arm][0] <= SECONDS_LINE else 'MORE than 8+3'}")
        if arm in swim and "C" in swim and arm != "C":
            out.append(f"  background: swim_mean {swim[arm]:.3f} against C's {swim['C']:.3f} (dense is the base of both)")
        if (arm, False) in whole:
            mw = whole[(arm, False)][0]
            out.append(f"  second view (RULE-MYSTIC line 1, whole frame border out): {words(reach(mw, WHOLE_LINE))} ({'/'.join(f'{mw[t]:.2f}' for t in WHOLE_LINE)} against 1.20/1.32/1.22)")
        if arm != "C":
            out.append(f"  ARITHMETIC of a, d, e, f: {'all hold (the looks still decide c)' if all(ok_all) and n == 3 else 'MISS' if n == 3 else 'not judged'}"
                       + ("; cannot be asked for with request keys alone" if arm == "dm" else ""))
        print("\n".join(out))
    if big:
        print(f"\nflicker source by section 0: {big}")


if __name__ == "__main__":
    main()
