#!/usr/bin/env python3
"""after1244.py: run AFTER task #1244's go check had said "none fits" (cpu1244.txt). It is not part of RULE-1244.txt and
judges nothing by it: no device job follows from it in this task. Two things, CPU only, on the same kept frames:
 1. (b3) "nearest kept reference", computed only, as input for a later task's rule: the references are the first
    picture and every fed-back frame that was far from all references when it came. A fed-back frame gets the full
    match to the reference that needs the smallest correction, if that correction is inside (a)'s cap (offset +-5,
    luma and colour gain 0.9 .. 1.1); else no tone match and the frame becomes one more reference. Then level 0.85.
    F1 and F2 are read on it as cpu1244.py reads them on the rule's candidates.
 2. a sheet of the pictures each candidate would feed (after the tone step and the levelling) for three ex6 frames.
usage: fasth3-cpu python after1244.py <out.json> <sheet.jpg>"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "cpu1244.py").read_text()
head = src[: src.index("\nb = chain(")]  # cpu1244.py's stubs, imports and helpers, as they ran; none of its chains
ns = {"__file__": str(HERE / "cpu1244.py"), "__name__": "cpu1244_head"}
exec(compile(head, "cpu1244.py", "exec"), ns)
d, CAP, tone, load, far, bands, E6, E4 = (ns[k] for k in ("d", "CAP", "tone", "load", "far", "bands", "E6", "E4"))
import numpy as np
from PIL import Image, ImageDraw


def need(rec):  # the largest of the three corrections, as a share of (a)'s cap
    return max(abs(rec["luma_offset"]) / CAP[0], abs(rec["luma_gain"] - 1) / (CAP[2] - 1), abs(rec["colour_gain"] - 1) / (CAP[2] - 1))


def b3(case, frames, kept=None, keep_pics=()):
    first = d.first_of(case)
    refs, rows, pics = [("first picture", first)], [], {}
    for i, p in enumerate(frames):
        x = load(p)
        t0 = tone(x)
        tries = []
        for label, ref in refs:
            pic, rec = d.match_tone(x, ref)
            tries.append((need(rec), label, pic, rec))
        n, label, pic, rec = min(tries, key=lambda t: t[0])
        if far(rec):
            pic, how = x, {"reset": True, "nearest": label, "need": round(n, 2), "would_need": rec}
            refs.append((f"frame ending clip {i + 1}", str(p)))
        else:
            how = {"reset": False, "ref": label, "need": round(n, 2), **rec}
        t = tone(pic)
        fed, lev = d.level_detail(pic, 0.85, first=first)
        row = {"frame": p.name, "ends_clip": i + 1, "as_fed_back": t0, "match": how, "after_tone": t, "f1_miss": bands(t, t0), "level": lev,
               "refs_tried": [(lab, round(nn, 2)) for nn, lab, _, _ in tries]}
        if kept is not None:
            want = load(kept[i])
            a, b = tone(fed), tone(want)
            row["f2"] = {"identical": bool(np.array_equal(fed, want)), "d_luma": a["luma"] - b["luma"], "spread": a["spread"] / b["spread"], "sat": a["sat"] / b["sat"]}
            row["f2_ok"] = abs(row["f2"]["d_luma"]) <= 1 and abs(row["f2"]["spread"] - 1) <= 0.01 and abs(row["f2"]["sat"] - 1) <= 0.01
        if i + 1 in keep_pics:
            pics[i + 1] = fed
        rows.append(row)
    return rows, pics


def show(title, rows, f2=False):
    print(f"\n{title}")
    for r in rows:
        t0, t, m = r["as_fed_back"], r["after_tone"], r["match"]
        did = (f"no match, new reference (nearest: {m['nearest']}, {m['need']:.2f} x the cap)" if m["reset"] else
               f"full match to {m['ref']} (off {m['luma_offset']:+.1f} k {m['luma_gain']:.2f} g {m['colour_gain']:.2f}, {m['need']:.2f} x the cap)")
        line = (f" ends clip {r['ends_clip']}: {did} -> luma {t['luma'] - t0['luma']:+.1f}, spread x{t['spread'] / t0['spread']:.2f}, sat x{t['sat'] / t0['sat']:.2f}, "
                f"under24 {t['dark'] - t0['dark']:+.1f}pt, over232 {t['bright'] - t0['bright']:+.1f}pt | F1 {'ok' if not r['f1_miss'] else 'MISS: ' + '; '.join(r['f1_miss'])}"
                f" | level gain {r['level']['gain']:.3f}")
        if f2:
            q = r["f2"]
            line += f" | F2 {'ok' if r['f2_ok'] else 'MISS'} ({'identical' if q['identical'] else 'luma %+.2f, spread x%.3f, sat x%.3f' % (q['d_luma'], q['spread'], q['sat'])})"
        print(line)


FB = [E6 / f"lxhc-ex6_a-k{k}.client.png" for k in range(1, 8)]
FC = [E6 / "lxhc-ex6_a-k1.client.png"] + [E6 / f"lxhc-ex6_mlev085-k{k}.client.png" for k in range(2, 8)]
FG = [E4 / "lxhc-a-k1.client.png"] + [E4 / f"lxhc-mlev085-k{k}.client.png" for k in range(2, 8)]
rb, pb = b3("ex6", FB, keep_pics=(2,))
rc, pc = b3("ex6", FC, keep_pics=(3, 7))
rg, _ = b3("ex4", FG, kept=[E4 / f"lxhc-mlev085-k{k}.start.png" for k in range(2, 9)])
print("(b3) nearest kept reference: computed after the go check, not a candidate of RULE-1244.txt, judged by no rule here")
show("ex6, fed-back frames of chain B (task 1226, as served)", rb)
show("ex6, fed-back frames of chain C (task 1226, the pick)", rc)
show("ex4, fed-back frames of task 1205's pick chain", rg, f2=True)
f1 = sum(1 for r in rb + rc if r["f1_miss"])
f2 = sum(1 for r in rg if not r["f2_ok"])
resets = sum(1 for r in rb + rc if r["match"]["reset"])
print(f"\n(b3): F1 misses on {f1} of {len(rb) + len(rc)} ex6 frames, F2 misses on {f2} of {len(rg)} ex4 frames; no match on {resets} of {len(rb) + len(rc)} ex6 frames, "
      f"on {sum(1 for r in rg if r['match']['reset'])} of {len(rg)} ex4 frames")

# the sheet: what each candidate would feed (tone step, then level 0.85), three ex6 frames
first = d.first_of("ex6")
CELL = (448, 256)


def fed(pic):
    return d.level_detail(pic, 0.85, first=first)[0]


def b2_pic(frames, upto):  # the rule's (b2), run through the chain to frame number `upto`
    ref = first
    for i, p in enumerate(frames[:upto]):
        x = load(p)
        pic, rec = d.match_tone(x, ref)
        if far(rec):
            pic, ref = x, str(p)
    return pic


cells = []
for label, frames, k, p3 in (("chain B, frame ending clip 2 (starts clip 3)", FB, 2, pb[2]), ("chain C, frame ending clip 3 (starts clip 4, soft)", FC, 3, pc[3]),
                             ("chain C, frame ending clip 7 (starts clip 8, soft)", FC, 7, pc[7])):
    x = load(frames[k - 1])
    cells.append([(label + ": as fed back", x), ("(0) full match, the pick", fed(d.match_tone(x, first)[0])), ("(a) capped match", fed(d.match_tone(x, first, cap=CAP)[0])),
                  ("(b2) reset when far", fed(b2_pic(frames, k))), ("(b3) nearest kept reference [after the check]", p3)])
sheet = Image.new("RGB", (CELL[0] * 5 + 4 * 4, (CELL[1] + 16) * 3 + 4 * 2), (32, 32, 32))
draw = ImageDraw.Draw(sheet)
for r, row in enumerate(cells):
    for c, (label, pic) in enumerate(row):
        x0, y0 = c * (CELL[0] + 4), r * (CELL[1] + 16 + 4)
        draw.text((x0 + 2, y0 + 2), label[:74], fill=(255, 255, 255))
        sheet.paste(Image.fromarray(pic).resize(CELL, Image.LANCZOS), (x0, y0 + 16))
if len(sys.argv) > 2:
    sheet.save(sys.argv[2], quality=92)
    print("sheet:", sys.argv[2], "(rows: the three frames; columns: as fed back, (0), (a), (b2), (b3); every picture after level 0.85 but the first column)")
if len(sys.argv) > 1:
    json.dump({"note": "after the go check; not a candidate of RULE-1244.txt", "ex6_B": rb, "ex6_C": rc, "ex4": rg,
               "f1_missed": f1, "ex6_frames": len(rb) + len(rc), "f2_missed": f2, "ex4_frames": len(rg), "ex6_no_match": resets}, open(sys.argv[1], "w"), indent=1)
