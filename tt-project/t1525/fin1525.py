#!/usr/bin/env python3
"""Model-free finish of task 1525 once its last VBench row (S, seed 45) is scored.

fin1525.sh (the on_pass_cmd of run 5869's waiting hand-off) calls it after vb1525.sh has scored the row and
rebuilt TABLE.txt. It checks that RULE-1509's verdict is still NOT DECIDED on both readings, patches
PROPOSAL.md (from a copy of the text as it stood before the row) and writes the done hand-off.

usage: fin1525.py <result.json to write> [--post DIR] [--proposal FILE] [--template FILE]
exit 3: a check failed (row missing, verdict changed, a text to patch not found): a model run must look.
"""
import argparse
import datetime
import json
import os
import shutil
import sys
import zoneinfo

HERE = os.path.dirname(os.path.abspath(__file__))
BG_M = 0.004  # RULE-1509's background margin
KEYS = ("background_consistency", "subject_consistency", "imaging_quality")
BEAN_UP = "/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-score-bean up"


def stop(why):
    print("fin1525: " + why)
    sys.exit(3)


def vb(post, arm, seed):
    p = os.path.join(post, "vb", "flash%s-sc1s-n243-f6-t-s%d.log" % (arm, seed))
    if os.path.exists(p):
        for line in open(p, errors="replace"):
            if line.startswith("VB "):
                return json.loads(line[3:])
    return None


def swap(text, old, new, what):
    if text.count(old) != 1:
        stop("%s: the text to replace is there %d times, not once: %r" % (what, text.count(old), old[:70]))
    return text.replace(old, new)


def followup(dS, bg):
    """The term-split follow-up of the refused done hand-off, without its missing-row part."""
    spec = "\n".join([
        "Goal: turn task #1525's verdict NOT DECIDED, on whether HyperFlow Flash's speed defaults make the "
        "background swim on text requests, into a yes or a no, by splitting the VBench background score into "
        "its two terms. Order: message id 3774, the user's words (verbatim): 'get hyperflow flash in. verify "
        "quality as you have been. and speed of course.' Background rule, message id 1532, the user's words "
        "(verbatim): 'A speed gain that makes the background swim does not ship.'",
        "cells: term-split, sulphur-note",
        "State (task #1525): verdict by RULE-1509 (tt-project/t1525/RULE-1509.txt, sha256 begins 71986e74, "
        "never rewritten) is NOT DECIDED on both readings, with all 9 VBench rows scored. Swim ratio S/O beside "
        "O2/O: 1.009 beside 1.163, 0.926 beside 0.979, 2.270 beside 4.401 (seeds 43, 44, 45): no gap. VBench "
        "background S-O beside O2-O: -0.0547 beside -0.0179, -0.0286 beside +0.0153, %+.4f beside -0.0083 "
        "(S at seed 45 reads %.4f). The clips show no swim and no seams; the arms of a seed are different "
        "pictures from frame 0; the pan is the same length in the arms of a seed. Everything is in "
        "tt-project/t1525/ (NOTES.md first), /home/smarton/fasth3/data/t1525/post-sc1/TABLE.txt and "
        "/home/smarton/fasth3/private/flash/background-text/ (PROPOSAL.md)." % (dS, bg),
        "Steps:",
        "1. Scoring goes only through tt-project/harness/bin/fasth3-score with no route option (never --bean or "
        "--blx04 on your own, never on blx04, nothing on yyz2-d26u02 or yyz2-d35u08: their owner asked for every "
        "workload there to stop, message id 4245).",
        "2. Term split. Before any number, write a rule file beside RULE-1509.txt (hash it in NOTES.md) that says "
        "how the split is read: VBench's background score is the mean of two CLIP similarities per frame, against "
        "the frame before and against the first frame; per seed, take S-O and O2-O of each term; S's gap beyond "
        "O2's (margin 0.004, as in RULE-1509) only in the against-the-first term reads 'different picture, not "
        "swim'; a gap in the frame-to-frame term reads 'a real miss'. Then compute both terms for the nine raw "
        "clips of /home/smarton/fasth3/data/t1525/post-sc1/clips/ with a script in the VBench environment on the "
        "scoring host. `fasth3-score --py` runs today only under the --blx04 switch, which only a spec of the "
        "coordinator may name: if no route runs the script, say so in the hand-off and ask the coordinator for "
        "the line; do not pass the switch on your own.",
        "3. Only if step 2 reads a real miss: one preemptable blx04 broker job (device-lint first, at most 600 s, "
        "never 1200, never on a box serving users) at land head 297e7379abb5 with each speed default on alone "
        "over O at seeds 43 and 44, same noise, scored the same way, to name the default. Job scripts and env "
        "files of task #1525 are in tt-project/t1525/. No sulphur-variant clip is rendered or read.",
        "4. Update TABLE.txt and PROPOSAL.md. A number is quoted only after the difference videos and stills show "
        "the same thing. If the split reads 'different picture, not swim' at seeds 43 and 44 and the swim ratio "
        "still shows no gap, write that as a proposal for the user to drop the off keys on Flash text requests "
        "(never as a landing or a note that it is ready: RULE-1509's own verdict stays NOT DECIDED as written, "
        "message id 1701). On a real miss: sulphur keeps the off keys; name the default. Either way send sulphur "
        "one `ttp note --to sulphur` with the rows and what it should send. The off keys: "
        "MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_QKV_MM_FIDELITY=hifi4 MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4 "
        "MINIMAX_H3_SDPA_MM_FIDELITY=hifi4 MINIMAX_H3_STEP_CACHE=0 MINIMAX_H3_ADALN_PRECOMPUTE=0 "
        "H3_VAE_DECODER_MM_FIDELITY=hifi4 MINIMAX_H3_PROMPT_REUSE=0",
        "No code change: a pipeline cause becomes a `continue:` follow-up. Commit tracked tt-project/ files with "
        "tp-commit. Times for the user in EST.",
        "gap: clip time against the target (3.7 s for the 10 s clip): S 14.1 to 14.3 s, O 21.5 to 21.7 s on a "
        "Flash text clip (measured, blx04 jobs 198, 182, 207); the open cut here is the speed defaults on text "
        "requests, about 7.5 s per clip, measured; the gap left with it is about 10.5 s.",
        "Reply to the chat with the verdict of the split, the per-seed rows, the paths and what sulphur was told.",
    ])
    return {"title": "continue: task #1525's verdict NOT DECIDED: the split of the VBench background score that "
                     "would decide it", "spec": spec, "start_when": BEAN_UP}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--post", default="/home/smarton/fasth3/data/t1525/post-sc1")
    ap.add_argument("--proposal", default="/home/smarton/fasth3/private/flash/background-text/PROPOSAL.md")
    ap.add_argument("--template", default=os.path.join(HERE, "final-result.json"))
    a = ap.parse_args()

    S, O, O2 = (vb(a.post, arm, 45) for arm in ("S", "O", "O2"))
    for name, row in (("S", S), ("O", O), ("O2", O2)):
        if not row or any(not isinstance(row.get(k), float) for k in KEYS):
            stop("the VBench row of %s at seed 45 is missing or incomplete" % name)
    table = open(os.path.join(a.post, "TABLE.txt")).read()
    verdicts = [line for line in table.splitlines() if line.startswith("VERDICT by RULE-1509")]
    if len(verdicts) != 2 or any("NOT DECIDED" not in v for v in verdicts):
        stop("TABLE.txt no longer reads NOT DECIDED on both readings: %r" % verdicts)
    if "not scored yet" in table:
        stop("TABLE.txt still has a row that is not scored")

    # the table's head (TABLE-HEAD.txt, written before the row) still says the row is missing
    new = ("S at seed 45 was scored last\n  (%s), once a scoring host was back after message id 4245; the "
           "verdict did not change." % datetime.datetime.now(zoneinfo.ZoneInfo("America/Toronto")).strftime("%H:%M %Z %m-%d"))
    if "S at seed 45 was scored last" not in table:
        table = swap(table, "S at seed 45 is not scored: the scoring\n  hosts were withdrawn at 18:10 EST 12-08 "
                            "(message id 4245) before its row ran; that row cannot change the verdict.", new,
                     "table head")
        for t in dict.fromkeys(os.path.realpath(os.path.join(d, "TABLE.txt"))
                               for d in (a.post, os.path.dirname(a.proposal))):
            with open(t + ".new", "w") as f:
                f.write(table)
            os.replace(t + ".new", t)

    bg, sub, img = (S[k] for k in KEYS)
    dS = bg - O[KEYS[0]]
    d2 = O2[KEYS[0]] - O[KEYS[0]]
    if "%+.4f" % d2 != "-0.0083":
        stop("O2 - O at seed 45 reads %+.4f, not the -0.0083 the texts quote" % d2)
    lower = dS < d2 - BG_M  # S below O by more than O2 is, beyond the rule's margin
    now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Toronto"))
    stamp = now.strftime("%H:%M %Z %m-%d")
    seeds = "all three seeds" if lower else "seeds 43 and 44"
    s45 = "" if lower else "; at seed 45 it does not, beyond the rule's margin of 0.004"

    # PROPOSAL.md, always from the text as it stood before the row, so a second run gives the same file
    keep = os.path.join(a.post, "PROPOSAL.pre-s45.md")
    if not os.path.exists(keep):
        shutil.copyfile(a.proposal, keep)
    p = open(keep).read()
    p = swap(p, "Written 18:25 EST 12-08. Not a landing",
             "Written 18:25 EST 12-08; the last VBench row (S, seed 45) was added %s.\nNot a landing" % stamp,
             "proposal date")
    p = swap(p, "S reads lower than both dense renders at seeds 43 and 44, beyond what the two dense renders\n"
                "  differ by.",
             "S reads lower than both dense renders at %s, beyond what the two dense renders\n"
             "  differ by%s." % (seeds, s45), "proposal verdict bullet")
    p = swap(p, "| 45 | 2.270 / 2.248 | 4.401 / 4.564 | not scored | -0.0083 |",
             "| 45 | 2.270 / 2.248 | 4.401 / 4.564 | %+.4f | -0.0083 |" % dS, "proposal table row")
    p = swap(p, "  seed 45 O 0.8934, O2 0.8851. Subject", "  seed 45 O 0.8934, O2 0.8851, S %.4f. Subject" % bg,
             "proposal scores")
    p = swap(p, "- S at seed 45 is not scored: the scoring hosts were withdrawn (message id 4245) before its row "
                "ran. Whatever it\n  reads, the verdict stays NOT DECIDED: seeds 43 and 44 already rule out both "
                "other verdicts.",
             "- S at seed 45 was scored last (%s), once a scoring host was back after message id 4245. The verdict\n"
             "  stays NOT DECIDED: seeds 43 and 44 already rule out both other verdicts.\n"
             "- Seed 45, S: subject consistency %.4f (O %.4f, O2 %.4f), imaging quality %.4f (O %.4f, O2 %.4f)."
             % (stamp, sub, O[KEYS[1]], O2[KEYS[1]], img, O[KEYS[2]], O2[KEYS[2]]), "proposal seed 45 bullet")
    p = swap(p, "3. The missing row (S, seed 45), scored when a scoring host is back.\n", "", "proposal step 3")
    p = swap(p, "My pick: run 1 and 3 as soon as a scoring host is back, 2 only if 1 says so.",
             "My pick: run 1 now, 2 only if 1 says so.", "proposal pick")
    with open(a.proposal + ".new", "w") as f:
        f.write(p)
    os.replace(a.proposal + ".new", a.proposal)

    # the done hand-off, from the one the cell check refused while the row was missing
    r = json.load(open(a.template))
    m = r["message"]
    m = swap(m, "seed 45 not scored beside -0.0083. S reads lower than both dense renders at seeds 43 and 44.",
             "seed 45 %+.4f beside -0.0083. S reads lower than both dense renders at %s%s." % (dS, seeds, s45),
             "message background bullet")
    m = swap(m, "S at seed 45 has no VBench row: the scoring hosts were withdrawn (message id 4245) before it ran. "
                "Whatever it reads, the verdict stays NOT DECIDED.",
             "S at seed 45 was scored last (%s), once a scoring host was back after message id 4245; seeds 43 and "
             "44 had already fixed the verdict, and it stays NOT DECIDED." % stamp, "message seed 45 paragraph")
    m = swap(m, "each frame against the first), on a scoring host once one is back.",
             "each frame against the first), on a scoring host.", "message split sentence")
    m = swap(m, "My pick: the split and the missing row as soon as a scoring host is back, the per-default job "
                "only if the split reads a miss. That is queued as a follow-up that waits on the scoring route.",
             "My pick: the split now, the per-default job only if the split reads a miss. The split is queued as "
             "a follow-up.", "message pick")
    r["message"] = m
    r["status"] = "done"
    r["conclusion"] = (
        "by RULE-1509, do Flash's speed defaults make the background swim on text requests: not decided. Swim "
        "ratio S against O beside O2 against O: seed 43 1.009 beside 1.163; seed 44 0.926 beside 0.979; seed 45 "
        "2.270 beside 4.401 (no gap); VBench background S-O beside O2-O: seed 43 -0.0547 beside -0.0179; seed 44 "
        "-0.0286 beside +0.0153; seed 45 %+.4f beside -0.0083 (S lower than both dense renders at %s), so one "
        "measure misses and the other does not." % (dS, seeds))
    r["summary"] = (
        "Verdict by RULE-1509 as written: NOT DECIDED on the export and the lossless reading, with all 9 VBench "
        "rows scored. The swim ratio shows no gap at any seed (S/O 1.009, 0.926, 2.270 beside O2/O 1.163, 0.979, "
        "4.401), and the pair videos and stills show a rigid wall in every arm, but VBench background reads S "
        "below both dense renders at seeds 43 and 44 (-0.0547 and -0.0286 against O2-O of -0.0179 and +0.0153); "
        "seed 45 reads %+.4f against -0.0083. The last row (S, seed 45) was scored %s by the task's on_pass "
        "command (tt-project/t1525/fin1525.sh, no model run) once a scoring route was back after message id 4245; "
        "it rebuilt TABLE.txt and patched PROPOSAL.md. Sulphur was told to keep the off keys (note "
        "79cde9a7022a4abd); the proposal with the pairs, the cost (about 7.5 s per clip) and what would decide it "
        "is PROPOSAL.md in the pairs folder; no fourth device job was run (not a clear miss by the rule). The "
        "term split that would decide it is a `continue:` follow-up; no `ttp notify` was sent (the chat message "
        "carries the answer)." % (dS, stamp))
    r["cells"]["vbench-background"] = {
        "rows_scored": 9,
        "dS": {"43": -0.0547, "44": -0.0286, "45": round(dS, 4)},
        "d2": {"43": -0.0179, "44": 0.0153, "45": round(d2, 4)},
        "row": "S below O by more than O2 is, beyond the margin 0.004, at " + seeds,
    }
    mt = r["metrics"]
    mt["vbench_rows_scored"] = 9
    mt["vbench_background"]["45"]["S"] = round(bg, 4)
    mt["vbench_subject"]["45"]["S"] = round(sub, 4)
    mt["vbench_imaging"]["45"]["S"] = round(img, 4)
    mt["background_S_minus_O"]["45"] = round(dS, 4)
    r["tried"].append({"title": "the last VBench row (S, seed 45) scored model-free by the on_pass command once a "
                                "scoring route was back", "outcome": "kept",
                       "result": "background %.4f, S-O %+.4f beside O2-O -0.0083; verdict unchanged" % (bg, dS)})
    r["context_gaps"].append("the runtime's cell check refuses a done hand-off while one of nine rows of a cell is "
                             "missing, even when the row cannot change the verdict; the task waited on the scoring "
                             "route for it")
    r["artifacts"].append(os.path.join(HERE, "fin1525.sh"))
    r["followups"] = [followup(dS, bg)] + [f for f in r["followups"] if "missing VBench row" not in f["title"]]
    if len(r["followups"]) != 3:
        stop("the template's follow-ups are not the three expected")
    with open(a.result + ".new", "w") as f:
        json.dump(r, f, indent=1)
    os.replace(a.result + ".new", a.result)
    print("fin1525: done hand-off written to %s; S seed 45 background %.4f, S-O %+.4f (O2-O %+.4f); verdict NOT "
          "DECIDED" % (a.result, bg, dS, d2))


if __name__ == "__main__":
    main()
