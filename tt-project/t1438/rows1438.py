#!/usr/bin/env python
"""Task 1438: the rows of RULE.txt (held-ref) from the rows pulse1432.py held wrote. It judges nothing beyond the
first pass of R1 and the forward of R3; the verdict needs the frame sheets and the diff video (R2).

  rows1438.py HELD.jsonl OUT.txt [RANGES.txt]

HELD.jsonl holds one row per clip, named ref (the authors' code in float32 on a host CPU), twin (the device clip of
the same request and start noise) and x0-f1 .. x0-f4 (the reference's denoised estimate after each forward, decoded).
RANGES.txt gets one "A B" line per frame sheet: windows of 12 frames that cover the frames held in the fur window by
the twin or by the reference.
"""
import json
import sys

PRESENT, FREE, STILL, SPAN = 0.05, 0.02, 0.3, 12


def main(held, out, ranges=None):
    rows = {}
    for line in open(held):
        if line.startswith("{"):
            row = json.loads(line)
            rows[row["name"]] = row  # a later row of the same name replaces an earlier one
    names = [n for n in ["ref", "twin"] + [f"x0-f{k}" for k in range(1, 10)] if n in rows]
    text = ["name | frames | W held % | W mean step | M held % | M mean step | M held frames by t mod 4"]
    for n in names:
        r = rows[n]
        text.append(
            f"{n} | {r['frames']} | {100 * r['W']['held']:.1f} | {r['W']['mean_step']:.2f} | "
            f"{100 * r['M']['held']:.1f} | {r['M']['mean_step']:.2f} | {r['M']['mod4']}"
        )
    text.append("")
    for n in names:
        for w in "WM":
            text.append(f"{n} {w} held frames: {rows[n][w]['frames']}")
    first = "first pass: no ref row"
    if "ref" in rows and "twin" in rows:
        ref, twin = rows["ref"], rows["twin"]
        text.append("")
        for w in "WM":
            both = sorted(set(ref[w]["frames"]) & set(twin[w]["frames"]))
            text.append(
                f"{w}: held by both the reference and the twin: {len(both)} of the twin's {len(twin[w]['frames'])} "
                f"and of the reference's {len(ref[w]['frames'])}: {both}"
            )
        top = max(ref["W"]["held"], ref["M"]["held"])
        twin_present = max(twin["W"]["held"], twin["M"]["held"]) >= PRESENT
        if top >= PRESENT:
            first = "present"
        elif top <= FREE and twin_present:
            first = "free"
        else:
            first = "not decided"
        still = [f"{n} {w}" for n in ("ref", "twin") for w in "WM" if rows[n][w]["mean_step"] < STILL]
        first = (
            f"first pass (R1): {first}: reference W {100 * ref['W']['held']:.1f} %, M {100 * ref['M']['held']:.1f} %; "
            f"twin W {100 * twin['W']['held']:.1f} %, M {100 * twin['M']['held']:.1f} %"
            + (f"; too still to decide (mean step under {STILL}): {', '.join(still)}" if still else "")
        )
        text += ["", first, ""]
        measured = [k for k in range(1, 10) if f"x0-f{k}" in rows]
        for w in "WM":
            mine = set(ref[w]["frames"])
            enters = None
            for k in range(1, 10):
                if f"x0-f{k}" not in rows:
                    continue
                r = rows[f"x0-f{k}"][w]
                share = len(mine & set(r["frames"])) / len(mine) if mine else 0.0
                if enters is None and mine and share >= 0.5:
                    enters = k
                text.append(
                    f"R3 {w} after forward {k}: held {100 * r['held']:.1f} %, mean step {r['mean_step']:.2f}, "
                    f"{len(mine & set(r['frames']))} of the finished reference's {len(mine)} held frames"
                )
            if not measured:
                text.append(f"R3 {w}: no decode after a forward is measured yet")
            else:
                text.append(
                    f"R3 {w}: first forward with half or more of them: {enters if enters else 'none'} "
                    f"(measured after forwards {', '.join(str(k) for k in measured)})"
                )
        if ranges:
            frames = sorted(set(twin["M"]["frames"]) | set(ref["M"]["frames"]))
            spans, covered = [], 0
            for f in frames:
                if f < covered:
                    continue
                a = max(1, f - 2)
                b = min(int(ref["frames"]), int(twin["frames"]), a + SPAN)
                spans.append((a, b))
                covered = b
            with open(ranges, "w") as f:
                f.writelines(f"{a} {b}\n" for a, b in spans)
            best = max(spans, key=lambda s: sum(s[0] <= f < s[1] for f in twin["M"]["frames"])) if spans else None
            with open(ranges + ".best", "w") as f:  # the sheet of the forwards: the window with most of the twin's
                f.write(f"{best[0]} {best[1]}\n" if best else "")
    with open(out, "w") as f:
        f.write("\n".join(text) + "\n")
    print(first)


if __name__ == "__main__":
    main(*sys.argv[1:4])
