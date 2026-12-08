#!/usr/bin/env python3
"""rows1464.py [--vb DIR] [--out FILE] [--post] [--finish]: the VBench rows of the HyperFlow Flash port.

Task 1464, order o569. Arm S = the port as served, arm O = each speed default off (the dense arm), beside
the served 8-step HyperFlow and the author's branch. It reads the last `VB {json}` line of each clip's
<tag>.fast.log (only the last 1,500 bytes of a log), writes the table and builds the one note
`ROWS flash vbench port` (2 parts, each under 1,100 characters). It starts no scoring and no device job.

The rule, written at 17:40 PST 12-07 while every S and O log was still empty:
 - dimensions: subject consistency, background consistency, imaging quality;
 - two clips are compared only on the same scene and seed, a mean only with a mean over the same seeds;
 - "like": the difference is at most 0.004 either way (the spread between a reference clip and a device
   clip at 4 s); a larger one is told with its sign;
 - VBench part of the verdict (S not worse than dense): on each scene where O has a row,
   S - O >= -0.004 on each of the three dimensions.

--vb DIR   where the S and O logs are read from (the tests use stand-ins); the others always come from VB
--post     posts the note with `ttp note`, once (a marker file beside the table keeps a rerun from posting twice)
--finish   --post, then the done hand-off in $TTP_RESULT; only when all 8 S and O rows are in, else exit 1
Exit: 0 written (and posted or finished when asked); 1 with --finish: a row is missing, S is worse than dense
by the rule or S and O read like neither reference somewhere (the task wakes and a model judges it);
3 a note part is too long.
"""
import json
import os
import subprocess
import sys
import time

T = "/home/smarton/fasth3/tt-metal/tt-project"
VB = "/home/smarton/fasth3/data/t1445/post/vb"
OUT = VB + "/ROWS-flash-vbench-port.txt"
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
NAMES = ("Subject consistency", "Background consistency", "Imaging quality")
LIKE = 0.004
LIMIT = 1100
ODD = []  # scenes where S and O read like neither reference on a dimension: --finish leaves these to a model
SEEDS = (44, 42, 43)
SCENES = (("stream", "stream request", "ex4 start picture"), ("track", "tracking shot", "text"))
TAGS = {
    ("stream", "S"): {s: "flashS-ex4s-n243-f6-e-s%d" % s for s in SEEDS},
    ("stream", "O"): {44: "flashO-ex4s-n243-f6-e-s44"},
    ("stream", "served"): {44: "hffe5-ex4s-n243-S-e-s44", 42: "hffs1-ex4s-n243-S-e-s42", 43: "hffs1-ex4s-n243-S-e-s43"},
    ("stream", "author"): {s: "flashA-ex4s-n243-f6-e-s%d" % s for s in SEEDS},
    ("track", "S"): {s: "flashS-mos-n243-f6-t-s%d" % s for s in SEEDS},
    ("track", "O"): {44: "flashO-mos-n243-f6-t-s44"},
    ("track", "served"): {44: "hffm1-mos-n243-S-t-s44"},
    ("track", "author"): {44: "flashA-mos-n243-f6-t-s44"},
}
# the spec's numbers: a mean computed here must agree with them
SPEC = {("stream", "served"): (0.9739, 0.9842, 0.7859), ("stream", "author"): (0.9747, 0.9846, 0.7842)}


def vb_line(path):
    """the last VB row of a log, from its last 1,500 bytes; None when there is none"""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 1500))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return None
    for ln in reversed(text.splitlines()):
        if ln.startswith("VB {"):
            try:
                return json.loads(ln[3:])
            except ValueError:
                return None
    return None


def fast(d, tag):
    row = vb_line(os.path.join(d, tag + ".fast.log")) or {}
    try:
        v = tuple(float(row[k]) for k in DIMS)
    except (KeyError, TypeError, ValueError):
        return None
    # 4 decimals, as the note prints them: every mean and difference can be recomputed from the note's rows
    return tuple(round(x, 4) for x in v) if all(0.0 <= x <= 1.0 for x in v) else None


def smooth(d, tag):
    row = vb_line(os.path.join(d, tag + ".ms.log")) or {}
    try:
        return float(row["motion_smoothness"])
    except (KeyError, TypeError, ValueError):
        return None


def mean(rows):
    return tuple(round(sum(r[i] for r in rows) / len(rows), 4) for i in range(3))


def tri(v):
    return "%.4f / %.4f / %.4f" % v


def dtri(a, b):
    return "%+.4f / %+.4f / %+.4f" % tuple(round(x - y, 4) for x, y in zip(a, b))


def seeds_text(ss):
    return "seed %d only" % ss[0] if len(ss) == 1 else "mean of seeds " + ", ".join(str(s) for s in ss)


def load(vbdir):
    rows = {}  # (scene, arm) -> {seed: triple}
    for (scene, arm), tags in TAGS.items():
        d = vbdir if arm in ("S", "O") else VB
        rows[(scene, arm)] = {s: fast(d, t) for s, t in tags.items()}
    return rows


def missing(rows):
    return [TAGS[k][s] for k in TAGS if k[1] in ("S", "O") for s in TAGS[k] if rows[k][s] is None]


def phrase(i, scene_name, S, O, served, author):
    """one scene of a dimension's sentence: S and O (same seed) against served and against the author's"""
    arms = [(n, v) for n, v in (("S", S), ("O", O)) if v is not None]
    if not arms:
        return "%s, no row is in" % scene_name
    who = " and ".join(n for n, _ in arms)
    ds = [round(v[i] - served[i], 4) for _, v in arms]
    da = [round(v[i] - author[i], 4) for _, v in arms]
    ls, la = all(abs(x) <= LIKE for x in ds), all(abs(x) <= LIKE for x in da)
    nums = lambda d: " and ".join("%s %+.4f" % (n, x) for (n, _), x in zip(arms, d))
    big = lambda d: "%.4f" % max(abs(x) for x in d)
    if ls and la:
        return "%s, %s like served and the author's (within %s)" % (scene_name, who, big(ds + da))
    if ls:
        return "%s, %s like served (within %s), not like the author's (%s)" % (scene_name, who, big(ds), nums(da))
    if la:
        return "%s, %s like the author's (within %s), not like served (%s)" % (scene_name, who, big(da), nums(ds))
    ODD.append(scene_name)
    return "%s, %s like neither (%s against served, %s against the author's)" % (scene_name, who, nums(ds), nums(da))


def build(rows, vbdir):
    """-> (table text, [note part 1, part 2], facts)"""
    now = time.strftime("%H:%M PST %m-%d")
    miss = missing(rows)
    facts = {"missing": miss, "worse": [], "pairs": 0}
    tab = ["VBench rows of the HyperFlow Flash port, task 1464, order o569 (written %s by tt-project/t1464/rows1464.py)" % now,
           "S = the port as served, O = each speed default off (dense), served = the served 8-step HyperFlow, author = the author's branch.",
           "10 s clips, 243 frames, 1344x768; stream = stream request (ex4 start picture), track = tracking shot (text).",
           "", "%-7s %-7s %-5s %-8s %-11s %-8s %s" % ("scene", "arm", "seed", "subject", "background", "imaging", "log")]
    means = {}
    for scene, _, _ in SCENES:
        for arm in ("S", "O", "served", "author"):
            got = rows[(scene, arm)]
            for s in SEEDS:
                if s in got:
                    v = got[s]
                    tab.append("%-7s %-7s %-5d %s %s.fast.log" % (scene, arm, s, "%-8.4f %-11.4f %-8.4f" % v if v else "not in" + " " * 23, TAGS[(scene, arm)][s]))
            have = [s for s in SEEDS if got.get(s)]
            if len(have) > 1:
                means[(scene, arm)] = (have, mean([got[s] for s in have]))
                tab.append("%-7s %-7s %-5s %-8.4f %-11.4f %-8.4f %s" % ((scene, arm, "mean") + means[(scene, arm)][1] + (seeds_text(have),)))
    for k, want in SPEC.items():
        m = means.get(k)
        if not m or len(m[0]) != 3 or any(abs(a - b) > 0.00006 for a, b in zip(m[1], want)):
            raise SystemExit("rows1464: the %s mean on disk (%s) is not the spec's %s" % (k[1], m and tri(m[1]), tri(want)))

    tab += ["", "differences on the same scene and seed (subject / background / imaging); like = at most %.3f either way" % LIKE]
    for scene, name, _ in SCENES:
        r = {a: rows[(scene, a)].get(44) for a in ("S", "O", "served", "author")}
        for a, b in (("S", "O"), ("S", "served"), ("S", "author"), ("O", "served"), ("O", "author"), ("author", "served")):
            if r[a] and r[b]:
                tab.append("%-7s s44  %-6s - %-7s %s" % (scene, a, b, dtri(r[a], r[b])))
        if r["S"] and r["O"]:
            facts["pairs"] += 1
            for i in range(3):
                if round(r["S"][i] - r["O"][i], 4) < -LIKE:
                    facts["worse"].append("%s %s %+.4f" % (name, NAMES[i].lower(), r["S"][i] - r["O"][i]))
        for ref in ("served", "author"):
            ms, mr = means.get((scene, "S")), means.get((scene, ref))
            if ms and mr and ms[0] == mr[0]:
                tab.append("%-7s mean S - %-7s %s (%s)" % (scene, ref, dtri(ms[1], mr[1]), seeds_text(ms[0])))
    sm = {a: smooth(vbdir if a == "S" else VB, TAGS[("stream", a)][44]) for a in ("S", "served", "author")}
    tab += ["", "motion smoothness, stream s44: " + ", ".join("%s %s" % (a, "%.4f" % v if v is not None else "not in") for a, v in sm.items())]

    def arm_text(scene, arm, label):
        got = rows[(scene, arm)]
        out = ", ".join("seed %d %s" % (s, tri(got[s]) if got[s] else "not in") for s in SEEDS if s in got)
        m = means.get((scene, arm))
        if m and len(got) > 1:  # the head line names the seeds of a mean over all three
            out += ", %s %s" % ("mean" if len(m[0]) == 3 else seeds_text(m[0]), tri(m[1]))
        return "%s %s" % (label, out)

    p1 = ("ROWS flash vbench port (1/2): task #1464, order o569, read %s; S = the port as served, O = each speed default off (dense); "
          "10 s clips; subject / background / imaging quality; a mean holds seeds 44, 42 and 43 unless it names its seeds." % now)
    rows_text = ""
    for scene, name, how in SCENES:
        rows_text += " %s (%s): %s; %s; %s; %s." % (name.capitalize(), how, arm_text(scene, "S", "S"), arm_text(scene, "O", "O"),
                                                  arm_text(scene, "served", "served 8-step"), arm_text(scene, "author", "author's branch"))
    p1 += rows_text
    facts["rows_text"] = rows_text.strip()
    sents = []
    for i, dim in enumerate(NAMES):
        parts = []
        for scene, name, _ in SCENES:
            r = {a: rows[(scene, a)].get(44) for a in ("S", "O", "served", "author")}
            parts.append(phrase(i, name, r["S"], r["O"], r["served"], r["author"]))
        sents.append("%s: %s." % (dim, "; ".join(parts)))
    facts["sentences"] = sents
    pair = []
    for scene, name, _ in SCENES:
        S, O = rows[(scene, "S")].get(44), rows[(scene, "O")].get(44)
        if S and O:
            pair.append("%s %s" % (name, dtri(S, O)))
    if not pair:
        verdict = "S against O (dense): no pair is in, so the VBench part of the verdict is open."
    elif facts["worse"]:
        verdict = "S minus O (dense), seed 44: %s: S is worse than dense on %s (limit -%.3f)." % ("; ".join(pair), ", ".join(facts["worse"]), LIKE)
    else:
        verdict = "S minus O (dense), seed 44: %s: S is not worse than dense on VBench (limit -%.3f)%s." % (
            "; ".join(pair), LIKE, "" if facts["pairs"] == 2 else ", on the one pair that is in")
    facts["verdict"] = verdict
    facts["pair"] = "; ".join(pair)
    mdiff = []
    for ref, label in (("served", "served"), ("author", "the author's")):
        ms, mr = means.get(("stream", "S")), means.get(("stream", ref))
        if ms and mr and ms[0] == mr[0]:
            mdiff.append("minus %s %s" % (label, dtri(ms[1], mr[1])))
    facts["means"] = "Stream request, 3-seed means, S %s." % ", ".join(mdiff) if mdiff else ""
    unknown = ["O on seeds 42 and 43 (not rendered)"]
    if miss:
        unknown.append("the rows not in (%s)" % ", ".join(miss))
    facts["unknown"] = "Not known: %s." % "; ".join(unknown)
    facts["smooth"] = "Motion smoothness, stream seed 44: S %.4f, served %.4f, author's %.4f." % (sm["S"], sm["served"], sm["author"]) \
        if None not in sm.values() else ""
    head = "ROWS flash vbench port (2/2): same scene and seed 44; like = within %.3f (the reference-to-device spread at 4 s)." % LIKE
    tail = "Table: %s." % OUT
    for extra in ([facts["means"], facts["smooth"]], [facts["means"]], []):  # the optional sentences go first when it is too long
        p2 = " ".join(x for x in [head] + sents + [verdict] + extra + [facts["unknown"], tail] if x)
        if len(p2) < LIMIT:
            break
    tab += ["", "reading"] + sents + [verdict] + [x for x in (facts["means"], facts["smooth"], facts["unknown"]) if x]
    tab += ["", "rule (written before any S or O row was in): compared only on the same scene and seed; like = at most %.3f either way;" % LIKE,
            "S is not worse than dense when S - O >= -%.3f on each dimension on each scene where O has a row." % LIKE,
            "The side-by-side look is task 1445's sheets under /home/smarton/fasth3/data/t1445/post (crops, hitch, fourway); not redone here."]
    return "\n".join(tab) + "\n", [p1, p2], facts


def main(argv):
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    vbdir, out = VB, OUT
    if "--vb" in argv:
        vbdir = argv[argv.index("--vb") + 1]
    if "--out" in argv:
        out = argv[argv.index("--out") + 1]
    finish, post = "--finish" in argv, "--post" in argv or "--finish" in argv
    rows = load(vbdir)
    table, parts, facts = build(rows, vbdir)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write(table)
    os.replace(tmp, out)
    print("table: %s (%d of 8 S and O rows in)" % (out, 8 - len(facts["missing"])))
    for p in parts:
        print("part of %d characters: %s" % (len(p), p))
    if any(len(p) >= LIMIT for p in parts):
        print("rows1464: a note part is %d characters or more: not posted" % LIMIT)
        return 3
    if finish and facts["missing"]:
        print("rows1464: not in: %s: nothing posted, the task wakes" % ", ".join(facts["missing"]))
        return 1
    if finish and facts["worse"]:
        print("rows1464: S is worse than dense by the rule (%s): nothing posted, the task wakes to judge it" % ", ".join(facts["worse"]))
        return 1
    if finish and ODD:
        print("rows1464: S and O read like neither reference (%s): nothing posted, the task wakes to judge it" % ", ".join(ODD))
        return 1
    if post:
        mark = out[:-4] + ".posted"
        if os.path.exists(mark):
            print("note already posted (%s)" % mark)
        else:
            for p in parts:
                r = subprocess.run([T + "/harness/bin/ttp", "note", p], capture_output=True, text=True)
                print("ttp note rc %d %s" % (r.returncode, (r.stdout + r.stderr).strip()[-200:].replace("\n", " | ")))
                if r.returncode:
                    return 1
            with open(mark, "w") as f:
                f.write("\n".join(parts) + "\n")
    if finish:
        res = os.environ.get("TTP_RESULT")
        if not res:
            print("rows1464: no $TTP_RESULT: the task wakes")
            return 1
        S, O = rows[("stream", "S")], rows[("stream", "O")]
        St, Ot = rows[("track", "S")], rows[("track", "O")]
        ok = True  # a worse row has left above
        lead = "On VBench the HyperFlow Flash port as served (S) is not worse than with each speed default off (O, dense)."
        message = " ".join(x for x in [
            lead, "S minus O on seed 44 (subject / background / imaging quality): %s; the limit is -0.004." % facts["pair"],
            "Against served 8-step HyperFlow and the author's branch, same scene and seed 44, like = within 0.004:"] + facts["sentences"] + [facts["means"], facts["smooth"],
            "Rows (subject / background / imaging quality; a mean holds seeds 44, 42 and 43): " + facts["rows_text"],
            "The side-by-side look is task #1445's sheets under /home/smarton/fasth3/data/t1445/post (crops, hitch, fourway); it was not redone.",
            facts["unknown"], "Table: %s. Note: ROWS flash vbench port." % out] if x)
        hand = {
            "status": "done", "no_push": "rows only, no code", "outcome": "kept",
            "summary": "The VBench rows of the Flash port's arms S and O are read and posted as the note `ROWS flash vbench port` (2 parts). "
                       + facts["verdict"] + " " + " ".join(facts["sentences"]) + " " + facts["unknown"]
                       + " Scored on the Beanfield host yyz2-d26u02 through fasth3-score (list-port-all.txt, detached job score1464c of run 5393), nothing on blx04."
                       + " Exabox Slurm jobs 262934 and 263077 (ours, CPU-only, limits 21 and 14 min, node bh-glx-110-a08u14) were still pending when their"
                       + " drivers were stopped with ttp detach --stop at 18:35 PST 12-07; the scoring route has no withdraw control, so they run to their"
                       + " own end and nothing is read from them. The hand-off was written model-free by tt-project/t1464/finish1464.sh.",
            "message": message,
            "cells": {"vbench-S": "done: stream s44 %s, %s %s; tracking shot s44 %s, %s %s" % (
                          tri(S[44]), seeds_text(SEEDS), tri(mean([S[s] for s in SEEDS])), tri(St[44]), seeds_text(SEEDS), tri(mean([St[s] for s in SEEDS]))),
                      "vbench-O": "done: stream s44 %s; tracking shot s44 %s; S - O: %s" % (tri(O[44]), tri(Ot[44]), facts["verdict"])},
            "artifacts": [out, VB + "/list-port.txt", VB + "/list-port2.txt", VB + "/list-port-all.txt", T + "/t1464/rows1464.py"],
            "metrics": {"S_stream_s44": tri(S[44]), "O_stream_s44": tri(O[44]), "S_track_s44": tri(St[44]), "O_track_s44": tri(Ot[44]),
                        "S_not_worse_than_dense": ok},
            "context_gaps": ["list-port.txt held 5 of the 8 S and O clips on disk: task 1445's second list (S stream seeds 42 and 43) "
                             "never started, and O's tracking shot was in no list; this task scored the three through fasth3-score (list-port2.txt)."],
            "followups": [],
        }
        tmp = res + ".tmp"
        with open(tmp, "w") as f:
            json.dump(hand, f, indent=1)
        os.replace(tmp, res)
        print("hand-off written: %s" % res)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
