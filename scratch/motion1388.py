#!/usr/bin/env python3
"""Task 1388: the motion row of old Eros h3c against served (VBench dynamic_degree, seeds 42-51), from the score logs.

  motion1388.py count   number of scores in (0-20)
  motion1388.py note    the text of note `ROWS olderos-h3c-motion`
Reads only; stdlib only. The looks below are the worker's (run 5072, 06:15 PST 12-06) at the strips of
stills/framechange-h3c-s<seed>.png (frames 0 60 120 180 242, served on top).
"""
import glob
import json
import sys

G = "/home/smarton/fasth3/private/blur-olderos/twopass"
SEEDS = range(42, 52)
RULE = "VBench dynamic_degree, mean over the seeds, not lower than served's by more than 0.10"
SAME = (
    "same poses and positions in both arms at all five frames (hedgehog: arms out, hands to face, arms out again; "
    "rabbit: sits, turns, leans to the hose reel, stands with arms open), camera still in both, no less movement "
    "of subject or camera visible in h3c"
)
LOOKED = {43, 44, 46, 47, 48, 49, 50, 51}


def score(arm, seed):
    got = None
    for p in sorted(glob.glob(f"{G}/vb/q7a-ex4fl-10-{arm}-s{seed}-raw.dd*.log")):
        for line in open(p, errors="replace"):
            if line.startswith("VB "):
                try:
                    got = float(json.loads(line[3:])["dynamic_degree"])
                except (ValueError, KeyError):
                    pass
    return got


def main():
    sv = {s: score("sv", s) for s in SEEDS}
    h3 = {s: score("h3c", s) for s in SEEDS}
    n = sum(v is not None for v in list(sv.values()) + list(h3.values()))
    if sys.argv[1:] == ["count"]:
        print(n)
        return
    ks, kh = sum(v is not None for v in sv.values()), sum(v is not None for v in h3.values())
    ss, sh = sum(v for v in sv.values() if v is not None), sum(v for v in h3.values() if v is not None)
    both = [s for s in SEEDS if sv[s] is not None and h3[s] is not None]
    lo = (ss - (sh + 10 - kh)) / 10  # smallest drop still possible (missing h3c all 1, missing served all 0)
    hi = (ss + 10 - ks - sh) / 10  # largest drop still possible
    eps = 1e-9
    if n == 20:
        verdict = (
            f"the motion line {'HOLDS' if lo <= 0.10 + eps else 'is MISSED'}: served {ss / 10:.2f}, h3c "
            f"{sh / 10:.2f}, h3c lower by {lo:.2f} (allowed 0.10)"
        )
    elif lo > 0.10 + eps:
        verdict = (
            f"the motion line is MISSED, certain with {n} of 20 scores in: h3c is lower by at least {lo:.2f} "
            f"in the 10-seed mean whatever the missing scores are (allowed 0.10)"
        )
    elif hi <= 0.10 + eps:
        verdict = (
            f"the motion line HOLDS, certain with {n} of 20 scores in: h3c is lower by at most {hi:.2f} in the "
            f"10-seed mean whatever the missing scores are (allowed 0.10)"
        )
    else:
        verdict = (
            f"the motion line is NOT DECIDED with {n} of 20 scores in: in the 10-seed mean h3c ends lower by "
            f"{lo:.2f} to {hi:.2f} (allowed 0.10)"
        )
    f = lambda v: "-" if v is None else f"{v:.0f}"
    out = [
        f"ROWS olderos-h3c-motion: {verdict}. Rule line as written (RULE-H3C10): '{RULE}'. "
        "Old Eros (q7a) 10 s first+last 1344x768, raw export, same noise per seed; dynamic_degree is 0 or 1 per clip."
    ]
    out.append("seed: served | h3c: " + "; ".join(f"{s}: {f(sv[s])} | {f(h3[s])}" for s in SEEDS))
    out.append(
        f"sum: served {ss:.0f} of {ks} in, h3c {sh:.0f} of {kh} in"
        + (
            f"; over the {len(both)} seeds with both scores: served {sum(sv[s] for s in both) / len(both):.2f}, "
            f"h3c {sum(h3[s] for s in both) / len(both):.2f}"
            if both and n < 20
            else ""
        )
    )
    miss = [f"served {s}" for s in SEEDS if sv[s] is None] + [f"h3c {s}" for s in SEEDS if h3[s] is None]
    if miss:
        out.append("missing scores (still in the scoring line or not started): " + ", ".join(miss))
    out.append(
        "Frame change beside it (note ROWS olderos-h3c-framechange, 10-seed means, served | h3c | ratio): "
        "consecutive frames whole 1.645 | 1.518 | 0.92, head window 4.501 | 4.091 | 0.91; "
        "one second apart whole 8.096 | 7.747 | 0.96, head window 20.757 | 20.175 | 0.97."
    )
    drop = [s for s in both if sv[s] == 1 and h3[s] == 0]
    rise = [s for s in both if sv[s] == 0 and h3[s] == 1]
    out.append(
        f"Seeds from 1 (served) to 0 (h3c): {', '.join(map(str, drop)) or 'none'}; from 0 to 1: "
        f"{', '.join(map(str, rise)) or 'none'}."
    )
    if drop:
        seen = [s for s in drop if s in LOOKED]
        if seen:
            out.append(
                f"AI look (the worker's, not a person's) at frames 0, 60, 120, 180, 242 of seeds "
                f"{', '.join(map(str, seen))}: on each, {SAME}."
            )
        if set(drop) - LOOKED:
            out.append("not looked at yet: " + ", ".join(str(s) for s in drop if s not in LOOKED))
        out.append(
            "Pairs (served left, h3c right, same noise, labelled): "
            + ", ".join(f"{G}/pairs/q7a-ex4fl-10-s{s}-served-left-h3c-right-raw.mp4" for s in drop)
        )
        out.append("Strips (served on top): " + ", ".join(f"{G}/stills/framechange-h3c-s{s}.png" for s in drop))
    out.append(
        "How the score works (VBench's code): 1 when at least 20 of the 80 pairs of every third frame have a "
        "top-5% optical flow above 18 px; a clip near that line flips on a few percent less flow."
    )
    print("\n".join(out))


if __name__ == "__main__":
    main()
