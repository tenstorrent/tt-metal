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
ARMS = ("sv", "h3c")  # served, the 3-forward request
SEEDS = range(42, 52)
N = len(SEEDS)
TOTAL = len(ARMS) * N  # scores when all are in
LIMIT = 0.10  # the rule's allowed drop of h3c's mean over the seeds below served's
EPS = 1e-9  # float slack on the comparison with LIMIT
TAG = "VB "  # prefix of the score line in a log
ALLOWED = f"(allowed {LIMIT:.2f})"
RULE = f"VBench dynamic_degree, mean over the seeds, not lower than served's by more than {LIMIT:.2f}"
SAME = (
    "same poses and positions in both arms at all five frames (hedgehog: arms out, hands to face, arms out again; "
    "rabbit: sits, turns, leans to the hose reel, stands with arms open), camera still in both, no less movement "
    "of subject or camera visible in h3c"
)
LOOKED = {43, 44, 46, 47, 48, 49, 50, 51}
CLIPS = "Old Eros (q7a) 10 s first+last 1344x768, raw export, same noise per seed; dynamic_degree is 0 or 1 per clip."
FRAMECHANGE = (
    "Frame change beside it (note ROWS olderos-h3c-framechange, 10-seed means, served | h3c | ratio): "
    "consecutive frames whole 1.645 | 1.518 | 0.92, head window 4.501 | 4.091 | 0.91; "
    "one second apart whole 8.096 | 7.747 | 0.96, head window 20.757 | 20.175 | 0.97."
)
HOW = (
    "How the score works (VBench's code): 1 when at least 20 of the 80 pairs of every third frame have a "
    "top-5% optical flow above 18 px; a clip near that line flips on a few percent less flow."
)


def score(arm, seed):
    """The clip's dynamic_degree from the last score line of its logs; None when no log has one."""
    got = None
    for p in sorted(glob.glob(f"{G}/vb/q7a-ex4fl-10-{arm}-s{seed}-raw.dd*.log")):
        for line in open(p, errors="replace"):
            if line.startswith(TAG):
                try:
                    got = float(json.loads(line[len(TAG) :])["dynamic_degree"])
                except (ValueError, KeyError):
                    pass
    return got


def known(scores):
    return [v for v in scores.values() if v is not None]


def both_in(sv, h3):
    return [s for s in SEEDS if sv[s] is not None and h3[s] is not None]


def drop_bounds(sv, h3):
    """The smallest and the largest drop of h3c's mean below served's that the missing scores (0 or 1 each) allow."""
    ss, sh = sum(known(sv)), sum(known(h3))
    lo = (ss - (sh + N - len(known(h3)))) / N  # missing h3c all 1, missing served all 0
    hi = (ss + N - len(known(sv)) - sh) / N  # missing served all 1, missing h3c all 0
    return lo, hi


def motion_verdict(sv, h3):
    """The motion line holds when the drop is at most LIMIT; decided early when the bounds agree."""
    n = len(known(sv)) + len(known(h3))
    lo, hi = drop_bounds(sv, h3)
    if n == TOTAL:
        return (
            f"the motion line {'HOLDS' if lo <= LIMIT + EPS else 'is MISSED'}: served {sum(known(sv)) / N:.2f}, h3c "
            f"{sum(known(h3)) / N:.2f}, h3c lower by {lo:.2f} {ALLOWED}"
        )
    if lo > LIMIT + EPS:
        return (
            f"the motion line is MISSED, certain with {n} of {TOTAL} scores in: h3c is lower by at least {lo:.2f} "
            f"in the {N}-seed mean whatever the missing scores are {ALLOWED}"
        )
    if hi <= LIMIT + EPS:
        return (
            f"the motion line HOLDS, certain with {n} of {TOTAL} scores in: h3c is lower by at most {hi:.2f} in the "
            f"{N}-seed mean whatever the missing scores are {ALLOWED}"
        )
    return (
        f"the motion line is NOT DECIDED with {n} of {TOTAL} scores in: in the {N}-seed mean h3c ends lower by "
        f"{lo:.2f} to {hi:.2f} {ALLOWED}"
    )


def shown(v):
    return "-" if v is None else f"{v:.0f}"


def score_lines(sv, h3):
    """The scores per seed, their sums and the scores still missing."""
    both = both_in(sv, h3)
    sums = f"sum: served {sum(known(sv)):.0f} of {len(known(sv))} in, h3c {sum(known(h3)):.0f} of {len(known(h3))} in"
    if both and len(both) < N:
        sums += (
            f"; over the {len(both)} seeds with both scores: served {sum(sv[s] for s in both) / len(both):.2f}, "
            f"h3c {sum(h3[s] for s in both) / len(both):.2f}"
        )
    out = ["seed: served | h3c: " + "; ".join(f"{s}: {shown(sv[s])} | {shown(h3[s])}" for s in SEEDS), sums]
    miss = [f"served {s}" for s in SEEDS if sv[s] is None] + [f"h3c {s}" for s in SEEDS if h3[s] is None]
    if miss:
        out.append("missing scores (still in the scoring line or not started): " + ", ".join(miss))
    return out


def flip_lines(sv, h3):
    """The seeds whose score differs between the arms, the look at their strips and the files that show them."""
    both = both_in(sv, h3)
    drop = [s for s in both if sv[s] > h3[s]]
    rise = [s for s in both if sv[s] < h3[s]]
    out = [
        f"Seeds from 1 (served) to 0 (h3c): {', '.join(map(str, drop)) or 'none'}; from 0 to 1: "
        f"{', '.join(map(str, rise)) or 'none'}."
    ]
    if not drop:
        return out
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
    return out


def motion_note(sv, h3):
    head = f"ROWS olderos-h3c-motion: {motion_verdict(sv, h3)}. Rule line as written (RULE-H3C10): '{RULE}'. {CLIPS}"
    return "\n".join([head] + score_lines(sv, h3) + [FRAMECHANGE] + flip_lines(sv, h3) + [HOW])


def main():
    sv, h3 = ({s: score(arm, s) for s in SEEDS} for arm in ARMS)
    if sys.argv[1:] == ["count"]:
        print(len(known(sv)) + len(known(h3)))
    else:
        print(motion_note(sv, h3))


if __name__ == "__main__":
    main()
