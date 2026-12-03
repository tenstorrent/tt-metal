#!/usr/bin/env python3
"""rows1244.py: the compact rows of task #1244's CPU step, from cpu1244.json (no picture is read here).
usage: python rows1244.py cpu1244.json > rows-1244.txt"""
import json, sys

r = json.load(open(sys.argv[1]))
NAMES = {"0": "(0) full match", "a": "(a) capped", "b2": "(b2) reset when far", "b1": "(b1) previous ref"}


def did(m):
    if m.get("reset"):
        w = m["would_need"]
        return "no match (full needs off %+.1f k %.2f g %.2f)" % (w["luma_offset"], w["luma_gain"], w["colour_gain"])
    return "off %+.1f k %.2f g %.2f%s" % (m["luma_offset"], m["luma_gain"], m["colour_gain"], " [clamped]" if m.get("capped") else "")


for key, title in (("ex6_B", "ex6, fed-back frames of chain B (task 1226, as served)"), ("ex6_C", "ex6, fed-back frames of chain C (task 1226, the pick)"),
                   ("ex4", "ex4, fed-back frames of task 1205's pick chain")):
    res = r[key]
    f = res["first"]
    print(f"{title}\nfirst picture: luma {f['luma']:.1f}, spread {f['spread']:.1f}, saturation {f['sat']:.1f}, under 24 {f['dark']:.1f}%, over 232 {f['bright']:.1f}%")
    print("ends clip | as fed back: luma spread sat under24 over232 | candidate | tone step | after it: luma, spread, sat, under24, over232 | F1" + (" | F2 against the pick's start picture" if key == "ex4" else ""))
    for row in res["rows"]:
        t0 = row["as_fed_back"]
        for name in ("0", "a", "b2", "b1"):
            c = row["cand"][name]
            t = c["after_tone"]
            line = (f"{row['ends_clip']} | {t0['luma']:.1f} {t0['spread']:.1f} {t0['sat']:.1f} {t0['dark']:.1f}% {t0['bright']:.1f}% | {NAMES[name]} | {did(c['match'])} | "
                    f"{t['luma'] - t0['luma']:+.1f}, x{t['spread'] / t0['spread']:.2f}, x{t['sat'] / t0['sat']:.2f}, {t['dark'] - t0['dark']:+.1f}pt, {t['bright'] - t0['bright']:+.1f}pt | "
                    f"{'ok' if not c['f1_miss'] else 'MISS: ' + '; '.join(c['f1_miss'])}")
            if key == "ex4":
                q = c["f2"]
                line += f" | {'ok' if c['f2_ok'] else 'MISS'} ({'identical' if q['identical'] else 'luma %+.2f, spread x%.3f, sat x%.3f' % (q['d_luma'], q['spread'], q['sat'])})"
            print(line)
    print()
print("GO CHECK (RULE-1244.txt section C): F1 on the 14 kept ex6 frames, F2 on the 7 kept ex4 frames")
for name in ("0", "a", "b2", "b1"):
    v = r["verdict"][name]
    print(f"{NAMES[name]}: F1 misses on {v['f1_missed_frames']} of {v['ex6_frames']}, F2 misses on {v['f2_missed_frames']} of {v['ex4_frames']}, fits {'YES' if v['fits'] else 'NO'}"
          + (f"; it clamps or resets on {v['ex6_clamped_or_reset']} of {v['ex6_frames']} ex6 frames" if name in ("a", "b2") else ""))
print("PICK:", r["pick"] or "none fits: no device job")
