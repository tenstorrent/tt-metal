#!/usr/bin/env python3
"""ten1513.py   (task 1513; python -I through fasth3-cpu; CPU only; reads task 1430's 10 s clips, renders nothing)

Shown beside RULE-1513's rows, it decides nothing: this task's flicker measure (first1420.py's static measure on the
sign text and leaves windows) on task 1430's 10 s Mystic clips under the Euler step (served, SDPA HiFi2 alone, all three),
seeds 44, 42, 43, on frames 24-106 (the frames a 4 s clip has), 107-256 and 24-256. A 10 s clip is another clip than the
4 s one of the same seed; the rows only say when in the clip the 10 s arms part."""
import json, sys

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1513")
import table1513 as t  # noqa: E402

C = "/home/smarton/fasth3/private/sharp-chili/clips"
ARMS = (("served", "mys"), ("SDPA alone", "myssd"), ("all three", "mysacc"))
SPANS = (("24-106", 24, 107), ("107-256", 107, None), ("24-256", 24, None))


def main():
    out, res = [], {}
    out.append("Task 1430's 10 s Mystic clips (Euler, blx04, tree f0920c13c067), this task's flicker measure; % against the served clip of the same seed.")
    out.append("%-11s %-4s %-8s %8s %8s %8s %8s" % ("arm", "seed", "frames", "text", "leaves", "text %", "leaves %"))
    for s in (44, 42, 43):
        f = {}
        for lab, pre in ARMS:
            y = t.gray(f"{C}/{pre}-ex4-10-E-s{s}-raw.mp4")
            f[lab] = {sp: t.flick(y, lo, hi) for sp, lo, hi in SPANS}
            f[lab]["frames"] = int(len(y))
            del y
        for sp, _, _ in SPANS:
            for lab, _ in ARMS:
                a, b = f[lab][sp], f["served"][sp]
                out.append("%-11s %-4d %-8s %8.4f %8.4f %+8.1f %+8.1f" % (
                    lab, s, sp, a["text"], a["leaves"], 100 * (a["text"] / b["text"] - 1), 100 * (a["leaves"] / b["leaves"] - 1)))  # fmt: skip
        res[s] = f
    open(f"{t.P}/ROWS-1513-ten.txt", "w").write("\n".join(out) + "\n")
    json.dump(res, open(f"{t.P}/rows/ten1513.json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
