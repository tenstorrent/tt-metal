#!/usr/bin/env python
"""t1399: the rows of both arms (raw and as served) and TT Console from the measure outputs, and RULE-ASSERVED applied.
usage: table.py A_DIR > TABLE.txt   (A_DIR holds pf-head/, pf-whole/, first/, bgkept/, export.jsonl)"""
import json, re, sys

A = sys.argv[1]
SEEDS = (42, 43, 44)
FR = (8, 24, 120)
ARMS = {  # label -> (file name pattern, export of the row)
    "recipe raw":       ("lxf-ex4s-10-f4-2p-tree-s{}-raw", "raw: x264 veryfast crf 17 of the lossless frames, no other step"),
    "recipe as served": ("lxf-ex4s-10-f4-2p-tree-s{}-asserved", "as served: serving's steps at 66e8fd30c"),
    "text raw":         ("mys-ex4s-10-f8r3l-text-s{}-raw", "raw: x264 veryfast crf 17 of the lossless frames, no other step"),
    "text as served":   ("mys-ex4s-10-f8r3l-text-s{}-asserved", "as served: serving's steps at 66e8fd30c"),
    "TT Console":       ("ttc-s{}", "TT Console's own file as downloaded (its own export, not ours)"),
}


def pf(folder, name):
    t = open(f"{A}/{folder}/{name}.txt").read().splitlines()
    head = re.search(r"frames (\d+) still (\d+)% flicker ([\d.]+)", t[0])
    row = {k.strip(): v.split() for k, v in (line.split(":", 1) for line in t[1:4])}
    fr = [int(x) for x in row["frame"]]
    return {"frames": int(head[1]), "still": int(head[2]), "flicker": float(head[3]),
            "detail": dict(zip(fr, map(float, row["detail"]))), "luma": dict(zip(fr, map(float, row["luma"])))}


def first(name):
    t = open(f"{A}/first/{name}.txt").read()
    m = re.search(r"static text ([\d.]+) leaves ([\d.]+)", t)
    return float(m[1]), float(m[2])


def kept(name):
    return json.loads(open(f"{A}/bgkept/{name}.txt").read().strip().splitlines()[-1])["kept_min"]


D = {}
for arm, (pat, _) in ARMS.items():
    for s in SEEDS:
        n = pat.format(s)
        h, w = pf("pf-head", n), pf("pf-whole", n)
        txt, lv = first(n)
        D[arm, s] = {"head": h, "whole": w, "text": txt, "leaves": lv, "kept": kept(n)}

mean = lambda xs: sum(xs) / len(xs)
out = []
p = out.append


def line(title, get, fmt):
    p(title)
    for arm in ARMS:
        v = [get(D[arm, s]) for s in SEEDS]
        p(f"  {arm:<17} " + "  ".join(format(x, fmt).rjust(6) for x in v) + "   mean " + format(mean(v), fmt).rjust(6))


p("t1399 TABLE: Mystic full-file recipe at adapter strength 1.0, raw and as served, beside served Mystic text-only and TT Console")
p("hedgehog ex4 start picture, 10 s (243 frames, 24 fps) 1344x768, seeds 42 / 43 / 44 / mean; CPU read of clips on disk, nothing rendered")
p("")
p("arms and exports (every row below names its arm; arms are compared only under the same export, BOX and MARGIN):")
for arm, (pat, exp) in ARMS.items():
    p(f"  {arm:<17} {pat.format('4{2,3,4}')}.mp4   {exp}")
p("  recipe = v1nm025 (Mystic 0.25 on the full ErosMax file) + LightX2V v1.3 merged at 1.0, 4 small + 3 full LCM forwards,")
p("           learned upscale, tree request; blx04 job 175 (task 1386). text = served Mystic text-only (v1tm025, 8 + 3 LCM")
p("           forwards); blx04 job 156 (task 1380).")
p("measures (read only, /home/smarton/chat-run, python -I): perframe.py with BOX=100,330,320,240 MARGIN=16 (head window) and with")
p("  MARGIN=16 alone (whole frame), picture chili/ex4-first.jpg; first.py (sign text, leaves); bgkept.py (kept_min).")
p("  luma = mean (frame - picture) luma on still pixels, grey levels; detail = Laplacian variance as a share of the picture's;")
p("  flicker = mean |frame step| on still pixels, frames 24 to the end.")
p("")
try:
    st = json.load(open(f"{A}/serving-steps.json"))
    p("serving's steps for mode " + st["mode"] + " (ltx-server " + st["commit"] + ", run from its own code, not a copy):")
    p(f"  1. ToneHold: {st['tone_hold']} (least-squares luma fit: {st['luma_fit']}); one luma lift on the WHOLE clip = picture mean - frame 0 mean")
    p(f"     - calm-pixel drift of frames 1-{st['tone_hold_frames']}, capped at {st['tone_hold_cap']:g} levels, held from frame {st['tone_hold_frames']} to the end")
    p(f"  2. frame 0 pinned to the start picture, cosine fade over frames 1-{st['pin_handoff_frames'] - 1}, the {st['undo_sharpen']} unsharp taken out of the picture first")
    p(f"  3. ffmpeg -vf {st['vf']}")
    p("  4. " + " ".join(st["x264"][2:]))
    p("  lift held per clip (grey levels; picture mean - frame 0 mean, calm drift of frames 1-16):")
    for r in map(json.loads, open(f"{A}/export.jsonl")):
        p(f"    {r['out'].split('/')[-1]:<48} lift {r['tone_lift_held']:+d}   (off {r['tone_off']:+.2f}, drift {r['tone_drift']:+.2f})")
except FileNotFoundError:
    pass
p("")
for win, label in (("whole", "whole-frame"), ("head", "head-window")):
    for f in FR:
        line(f"{label} luma against the start picture, frame {f} (grey levels)", lambda d, f=f, win=win: d[win]["luma"][f], "+.1f")
p("")
for f in FR:
    line(f"head fur detail, frame {f} (share of the picture's)", lambda d, f=f: d["head"]["detail"][f], ".2f")
p("")
line("head-window (fur) flicker", lambda d: d["head"]["flicker"], ".2f")
line("whole-frame flicker", lambda d: d["whole"]["flicker"], ".2f")
line("sign-text flicker (first.py)", lambda d: d["text"], ".2f")
line("leaves flicker (first.py)", lambda d: d["leaves"], ".2f")
p("")
line("background kept (bgkept.py kept_min)", lambda d: d["kept"], ".3f")
line("still pixels, head window (%)", lambda d: d["head"]["still"], ".0f")
line("still pixels, whole frame (%)", lambda d: d["whole"]["still"], ".0f")
p("")

# RULE-ASSERVED: recipe as served against text as served
R, T = "recipe as served", "text as served"
p("RULE-ASSERVED applied (recipe as served against served text-only as served):")
ok_all = True
p("(a) luma at 8 / 24 / 120: within 2.0 levels of text-only's, or nearer the picture, on the mean and on >= 2 of 3 seeds")
for win, label in (("whole", "whole-frame"), ("head", "head-window")):
    for f in FR:
        r = [D[R, s][win]["luma"][f] for s in SEEDS]
        t = [D[T, s][win]["luma"][f] for s in SEEDS]
        cell = lambda a, b: abs(a - b) <= 2.0 + 1e-9 or abs(a) < abs(b)
        seeds_ok = sum(cell(a, b) for a, b in zip(r, t))
        m_ok = cell(mean(r), mean(t))
        ok = m_ok and seeds_ok >= 2
        ok_all &= ok
        p(f"    {label} frame {f:<3}: recipe {mean(r):+.2f} text {mean(t):+.2f}  gap {mean(r) - mean(t):+.2f}  mean {'pass' if m_ok else 'MISS'}, seeds {seeds_ok}/3 "
          f"({', '.join(f'{a - b:+.1f}' for a, b in zip(r, t))})  -> {'pass' if ok else 'MISS'}")
p("(b) head fur at 8 / 24 / 120 not lower than text-only's by more than 0.3 (3-seed mean)")
for f in FR:
    r, t = mean([D[R, s]["head"]["detail"][f] for s in SEEDS]), mean([D[T, s]["head"]["detail"][f] for s in SEEDS])
    ok = r >= t - 0.3 - 1e-9
    ok_all &= ok
    p(f"    frame {f:<3}: recipe {r:.2f} text {t:.2f}  gap {r - t:+.2f}  -> {'pass' if ok else 'MISS'}")
p("(c) head-window flicker and whole-frame flicker not higher than text-only's by 3% or more (3-seed mean)")
for win, label in (("head", "head-window"), ("whole", "whole-frame")):
    r, t = mean([D[R, s][win]["flicker"] for s in SEEDS]), mean([D[T, s][win]["flicker"] for s in SEEDS])
    ok = r < t * 1.03
    ok_all &= ok
    p(f"    {label}: recipe {r:.3f} text {t:.3f}  {100 * (r / t - 1):+.1f}%  -> {'pass' if ok else 'MISS'}")
p("    (both flickers are perframe.py's first-line figure; the rule file names first.py for them by mistake: first.py gives")
p("     the sign-text and leaves flicker, which the rule leaves out. Shown above for both arms.)")
p("")
p("VERDICT by RULE-ASSERVED: " + ("HOLDS" if ok_all else "MISSES"))
print("\n".join(out))
