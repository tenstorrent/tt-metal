#!/usr/bin/env python3
"""EQ-<arm>.txt for the sweep arms from the lane's crf 23 pass (eqlane1736.sh on yyz2-d35u02, message id 5201).
Same rows as eq1736.sh; stock and arm of a row both come from the lane's encodes. Also prints the cross-check
of the clips both hosts encoded (lane minus project host)."""
import json, os, sys
D = "/home/smarton/fasth3/data/flash-sol/post"
L = D + "/eq23-d35u02"
CASE = "ex4s-n243-fx-e"
SEEDS = (42, 43, 44)
HOST = ("crf 23 encodes: host yyz2-d35u02, ffmpeg 4.4.2-0ubuntu0.22.04.1, libx264 0.163.3060+git5db6aa6 (x264 core 163), "
        "the binary and library sha256-equal to the project host's; arm and stock both encoded there")


def m(path):
    j = json.load(open(path)); j = j[0] if isinstance(j, list) else j
    return j["static_text"], j["static_leaves"]


def p(path):
    return json.loads(open(path).readline())["still"]["amp"]


def name(label, s):
    return f"fl1736-{label}-{CASE}-s{s}"


def table(arm):
    pair = f"{D}/fl1736-{arm}-vs-fl1736-stock"
    rows = []
    for enc, mdir, pdir, suf in (("as delivered (crf 17)", pair + "/method", pair + "/pulse", "-raw.json"),
                                 ("re-encoded (crf 23)", L + "/method", L + "/pulse", ".json")):
        cells = {"flicker sign text": [], "flicker leaves": [], "pulse still amp": []}
        for s in SEEDS:
            a, k = name(arm, s), name("stock", s)
            (at, al), (kt, kl) = m(f"{mdir}/{a}{suf}"), m(f"{mdir}/{k}{suf}")
            cells["flicker sign text"].append(f"{at:.3f} / {kt:.3f}")
            cells["flicker leaves"].append(f"{al:.3f} / {kl:.3f}")
            cells["pulse still amp"].append(f"{p(f'{pdir}/{a}.jsonl'):.3f} / {p(f'{pdir}/{k}.jsonl'):.3f}")
        rows += [f"{n:<20} {enc:<24} {' | '.join(c)}" for n, c in cells.items()]
    head = [f"EQ fl1736-{arm} against fl1736-stock, first+last, arm / stock per seed 42 | 43 | 44",
            "as delivered = the raw export, libx264 veryfast crf 17; crf 23 = that clip re-encoded with the same line at crf 23",
            HOST]
    open(f"{D}/eq23/EQ-{arm}.txt", "w").write("\n".join(head + rows) + "\n")
    print(f"EQLANE_TAB {arm} written")


def cross():
    for f in sorted(os.listdir(L + "/method")):
        b = f"{D}/eq23/method/{f}"; n = f[:-5]
        if not os.path.exists(b) or not os.path.exists(f"{D}/eq23/pulse/{n}.jsonl"):
            continue
        (lt, ll), (bt, bl) = m(f"{L}/method/{f}"), m(b)
        lp, bp = p(f"{L}/pulse/{n}.jsonl"), p(f"{D}/eq23/pulse/{n}.jsonl")
        print(f"EQLANE_CROSS {n}: sign text {lt:.3f} lane {bt:.3f} host | leaves {ll:.3f} {bl:.3f} | pulse {lp:.3f} {bp:.3f}")


if __name__ == "__main__":
    cross()
    for arm in sys.argv[1:]:
        table(arm)
