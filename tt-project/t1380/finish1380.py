#!/usr/bin/env python3
"""Task 1380, the last step, model-free (run by finish1380.sh once post job t1380post3 ended 0).

check   exit 0 only when st31, st4 and ero4 each have 6 dynamic_degree scores, all 0.0, and the motion row and
        the reply to sulphur of each are posted (markers). That is the case message-final.md and
        handoff-done.json were written for; anything else exits 1 and a run words the hand-off.
answer  the dated addition to ANSWER.txt with the scores read from the logs, and its sha256. Safe to run twice.
"""
import datetime
import hashlib
import os
import re
import sys
import zoneinfo

BT = "/home/smarton/fasth3/private/blur-textonly"
PRE = {"st31": "ero-ex4fl-10-f3r1e", "st4": "ero-ex4fl-10-f4e", "ero4": "ero-ex4s-10-f4r3l"}
NAME = {"st31": "st31 (stream, 3 small + 1 full Euler)", "st4": "st4 (stream as served, 4 Euler)",
        "ero4": "ero4 (start picture, 4 small + 3 full)"}
SEEDS = (42, 43, 44)
HEAD = "MOTION SCORES OF THE FURTHER SHAPES"


def scores(shape):
    out = {}
    for arm in ("tree", "text"):
        out[arm] = []
        for s in SEEDS:
            p = f"{BT}/{shape}/vb/{PRE[shape]}-{arm}-s{s}.dd.log"
            v = None
            if os.path.exists(p):
                for line in open(p, errors="replace"):
                    if line.startswith("VB "):
                        m = re.search(r'"dynamic_degree":\s*([\d.]+)', line)
                        v = float(m.group(1)) if m else None
                        break
            out[arm].append(v)
    return out


def check():
    bad = []
    for shape in PRE:
        sc = scores(shape)
        vals = sc["tree"] + sc["text"]
        if any(v is None for v in vals):
            bad.append(f"{shape}: {sum(v is not None for v in vals)} of 6 scores")
        elif any(v != 0.0 for v in vals):
            bad.append(f"{shape}: a score is not 0 (tree {sc['tree']}, text-only {sc['text']}): the texts written "
                       "for the all-0 case do not fit")
        for m in ("motion-note.posted", "sulphur-note.posted"):
            if not os.path.exists(f"{BT}/{shape}/{m}"):
                bad.append(f"{shape}: {m} is missing (its note is not posted)")
    for b in bad:
        print(b)
    return 1 if bad else 0


def fmt(v):
    return " / ".join("%d" % x for x in v)


def answer():
    path = f"{BT}/ANSWER.txt"
    text = open(path).read()
    if HEAD in text:
        print("ANSWER.txt already has the addition")
    else:
        now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST %m-%d")
        rows = [("8 + 3 (job 127)", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])]
        cells = []
        for shape in PRE:
            sc = scores(shape)
            rows.append((NAME[shape], sc["tree"], sc["text"]))
            cells.append("%.2f against %.2f" % (sum(sc["text"]) / 3, sum(sc["tree"]) / 3))
        old = re.search(r"^  dynamic degree \(VBench\) +scoring at 20:30 PST.*$", text, re.M)
        if old:
            new = "  dynamic degree, text / tree".ljust(36) + cells[0].ljust(26) + cells[1].ljust(26) + cells[2]
            text = text.replace(old.group(0), new.rstrip())
        text = text.replace("being scored (floor check)", "0.33 (1 / 0 / 0)")
        add = [
            "",
            f"{HEAD} (added {now}; VBench dynamic_degree on the raw export, 0 or 1 a clip; M3 has no",
            "dynamic_degree line of its own, so the -0.10 line of M1(a) is read beside it)",
            "  shape                                    tree request 42/43/44   text-only 42/43/44   less tree   -0.10 line",
        ]
        for name, tree, txt in rows:
            d = sum(txt) / 3 - sum(tree) / 3
            add.append("  " + name.ljust(41) + fmt(tree).ljust(24) + fmt(txt).ljust(21) + ("%+.2f" % d).ljust(12)
                       + ("HOLDS" if d >= -0.10 else "MISSES"))
        add += [
            "  TT Console (its start-picture clips as delivered): 1 / 0 / 0, mean 0.33.",
            "Reading: the score is 0 for all 24 of our clips (two arms, four shapes, three seeds), so the line holds on every",
            "shape by the letter and the score cannot tell the arms apart; the looks (each shape's LOOK.txt, an AI's look,",
            "stills only) carry the motion reading: the prompted action is seen in both arms on every seed (st4 seed 43:",
            "partly, the same in both arms). Each shape's row went to sulphur as a reply to its note 225e7f3275c94fe1",
            "(markers <shape>/sulphur-note.posted).",
            "Scoring: exabox jobs 259324, 259326 and 259328 (3 to 5 clips a job, 23 min each) and blx04's places; jobs",
            "259280 and 259306 (18 and 16 clips at once) ran out of their time and their clips were resubmitted.",
            "",
        ]
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write(text.rstrip("\n") + "\n" + "\n".join(add))
        os.replace(tmp, path)
        print("ANSWER.txt: addition written")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    tmp = f"{BT}/ANSWER.sha256.tmp"
    with open(tmp, "w") as f:
        f.write(f"{h}  ANSWER.txt\n")
    os.replace(tmp, f"{BT}/ANSWER.sha256")
    print("ANSWER.txt sha256", h[:16])
    return 0


if __name__ == "__main__":
    sys.exit({"check": check, "answer": answer}[sys.argv[1]]())
