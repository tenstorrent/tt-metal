#!/usr/bin/env python3
"""FastH3 task 1594: the hand-off while yyz2-d26u08 waits for Quad's work on chip 05:00.0 (from run 6153 on).
  wait1594.py wait     waiting on gate1594.sh (Quad's next change-ledger entry, or 09:32 EST 12-09); starts no job
  wait1594.py reproof  only after Quad says its NOC tests pass on 05:00.0: waiting on a free lock, then
                       reproof1594.sh jobs, rows and finish (READY only when both clips equal blx04's bytes)
  wait1594.py done     the lane stays set up and not READY; a follow-up runs the proof again after the chip is fixed
Each writes $TTP_RUN_DIR/result.json. handoff1594.py's ready() uses DIAG2 and QUAD2."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handoff1594 as h

D, LANE, TASK = h.D, h.LANE, h.TASK
T = "tt-project/t1594/"
HEAD = ("yyz2-d26u08 is set up, but it is still not READY: after Quad's first change on the faulty chip the box again "
        "did not render the proof clip like blx04, and it again did not repeat its own renders (" + TASK + "). Quad "
        "goes on with the chip; the proof clip runs again only after Quad says its tests pass.\n")
CONCL = (
    "\n**Conclusion**\n"
    "- The Flash proof clip (" + h.CLIPDESC + ") ran again at 04:07 and 04:09 EST 12-09, in two jobs: 15.44 s and "
    "15.45 s warm at host load 11.5 and 11.6. Neither clip equals blx04's clip of the same commit, request and seed, "
    "and the two differ from each other. The 02:12 EST clip measured 26.9 dB luma PSNR against blx04's; the first "
    "stage that differs is the denoise, in its first forward.\n"
    "- The box is not repeatable: ten renders of this one request in five jobs (warm-up clips included), and none "
    "equalled blx04's clip or another of its own that we compared. blx04 gives the same bytes in all 8 jobs on "
    "record, one of them at this commit; yyz2-d35u08 (" + h.task(1467) + ") and yyz2-c21u08 (" + h.task(1593) + ") "
    "matched blx04's bytes. So the tree and the weights are not the cause.\n"
    "- Cause, by Quad's finding: chip 05:00.0 (tray 1, ASIC 5) has a NOC data fault; ticket DIIM-915 asks for a new "
    "tray 1 board. Quad stored a higher minimum voltage for that chip (700 to 760 mV, 03:07 EST, change-ledger entry "
    "8532). That removed neither Quad's NOC errors nor our differences. Quad tries 780 and 800 mV next.\n"
    "- Not READY, no marker. No picture row and no seconds row of FastH3 comes from this box until the proof clip "
    "equals blx04's bytes twice in a row; the seconds above are a record only.\n")
NEXT = (
    "\n**What happens next** (no worker slot and no lock held)\n"
    "- A probe watches the box's change ledger for Quad's next entry on the chip, until 09:32 EST 12-09.\n"
    "- A new entry wakes a short check that reads it. If Quad's NOC tests pass on 05:00.0, the proof clip runs twice "
    "under the lock (two jobs, about 110 s each). Both equal blx04's bytes: the READY marker is written, `READY: "
    "yyz2-d26u08` is posted, this answer is replaced and the tree is rebuilt at the tip " + h.TIP + ".\n"
    "- If the tests still fail, the wait goes on and no job of ours starts.\n"
    "- No pass by 09:32 EST: the task ends with the lane set up and not READY, and a follow-up runs the proof again "
    "after the board swap.\n")
NEXT_REPROOF = (
    "\n**What happens next** (no worker needed)\n"
    "- Quad reports that its NOC tests pass on chip 05:00.0. The proof clip runs twice under the lock as soon as it "
    "is free (two jobs, about 110 s each).\n"
    "- Both equal blx04's bytes: the READY marker is written, `READY: yyz2-d26u08` is posted and this answer is "
    "replaced. Anything else: a worker is woken with the rows, and no marker is written.\n")
ROWS = (
    "\n**Proof rows** (" + h.CLIPDESC + ")\n\n"
    "| | job p1-071202 (02:12 EST) | job r1-090707 (04:07 EST) | job s1-090858 (04:09 EST) | blx04, job 366 (same "
    "commit) |\n|---|---|---|---|---|\n"
    "| start noise | equal | equal | equal | equal |\n"
    "| latent | 90791a7cbb14a25e | 7287ee3e3e5e69ff | e9e3bc1eaf863bcc | 9e4ba95f7a2ecf18 |\n"
    "| frames | e228d21ca36dd9e8 | 279226fdbc8171ba | f341ea00bbcfb34c | 0b9816e082610250 |\n"
    "| audio | 836411cbc88fa5cc | b275e2eaf5c355eb | a996008630a01163 | b0a8bb3af139fae6 |\n"
    "| warm seconds a clip (record only) | 15.08 at host load 12.2 | 15.44 at load 11.5 | 15.45 at load 11.6 | "
    + h.BLX_S + " |\n"
    "\n- The first three columns are yyz2-d26u08. Jobs r1 and s1 ran after Quad's 760 mV change on chip 05:00.0; "
    "each took 109 s under the lock, which we released at 04:11 EST.\n"
    "- PSNR of the 02:12 EST clip against blx04's: luma 26.94 dB, all planes 28.65 dB, first frame 47.51 dB, lowest "
    "23.32 dB at frame 142; 0 of 243 frames are equal. Its latent correlates 0.988 with blx04's. So these are small "
    "numeric differences that six forwards amplify, not gross corruption: the clip looks like a normal clip.\n"
    "- Seconds across boxes are relative: blx04 was under a much higher host load.\n")
_cut = "- Quad's task 15473 holds"
assert _cut in h.DIAG
DIAG2 = (h.DIAG.split(_cut)[0] +
         "- Quad's finding (its task 15473): chip 05:00.0 (tray 1, ASIC 5) showed a NOC data fault in its tray test; "
         "ticket DIIM-915 asks for a new tray 1 board. That fits what we see, but it is Quad's finding: our job "
         "cannot name a chip, because the chips exchange data and all 32 hold the same rows.\n")
READY_NO = (
    "\n**READY**: not written. The marker would be `" + LANE + "/READY` in lane folder `" + LANE + "`; the box's build "
    "is at " + h.BUILT + ". Tasks pick a lane by that file alone, so no FastH3 job goes to this box now. "
    "`bin/fasth3-lanes.txt` lists the lane for the day the marker exists.\n")
assert "(four notes)" in h.QUAD and "\nNone since:" in h.QUAD
QUAD2 = (h.QUAD.replace("(four notes)", "(six notes)").split("\nNone since:")[0] +
         "5. After 04:13 EST, answering Quad's question from our record: no record of ours names a chip. After every "
         "forward all 32 chips hold the same rows, the two renders differ from forward 1, and the self-test is equal "
         "on all 32. With the paths of the per-forward sums on the box.\n"
         "6. After 04:15 EST, answering Quad's note that 760 mV on chip 05:00.0 did not remove its NOC errors: our "
         "proof clip is still wrong after that change (two jobs, two different clips, neither blx04's). We hold no "
         "lock and start no further job until Quad says its NOC tests pass on 05:00.0 or the board is swapped.\n"
         "\nNotes 5 and 6 were queued behind the hourly limit on notes to other projects and go out by themselves. "
         "No ask about resets went to Quad after the coordinator's update of 03:14 EST.\n")
CONCLUSION = ("yyz2-d26u08 does not render the proof clip like blx04: bytes differ in every job (luma PSNR 26.94 dB "
              "on the 02:12 EST clip; first difference in the first denoise forward on all 32 chips), also in the two "
              "jobs of 04:07-04:10 EST after Quad's 760 mV change on chip 05:00.0, and no two renders are equal; warm "
              "15.08-15.45 s at host load 11.5-12.2 as a record only (blx04 15.42 s at load 63-70); not READY, no "
              "marker; the proof runs again only after Quad says its NOC tests pass on that chip")
METRICS = dict(h.METRICS, renders_of_one_request_distinct="10 of 10 (warm-up clips included), none equal to blx04's",
               reproof_0407_warm_s="15.441 at load 11.46, 15.445 at load 11.56", reproof_0407_bytes_match_blx04=False,
               quad_change="chip 05:00.0 stored vdd_min 700 -> 760 mV (change ledger 8532); NOC errors remain")
TRIED = h.TRIED[:2] + [
    {"title": "proof clip again after Quad's 760 mV change on chip 05:00.0 (jobs r1-090707, s1-090858, 04:07-04:10 EST)",
     "outcome": "rejected", "result": "both row clips differ from blx04's bytes and from each other; 15.44 s warm at load 11.5"},
    {"title": "watch on Quad's change-ledger entries for the chip (gate1594.sh), proof jobs only after Quad's pass",
     "outcome": "kept", "result": "this hand-off's wait; READY only when two jobs in a row equal blx04's bytes"}]
ARTIFACTS = h.ARTIFACTS + [T + "wait1594.py", D + "/REPROOF-0407.txt"]
FOLLOWUP = {
    "title": "continue: yyz2-d26u08 proof clip again once Quad's NOC tests pass on chip 05:00.0, then READY",
    "spec": "FastH3 task 1594 set the yyz2-d26u08 lane up (" + LANE + ", lock yyz2-d26u08; " + T + "NOTES.md, section "
            "'Run 6153') but the box does not repeat its renders: ten renders of the Flash proof clip, none equal to "
            "blx04's bytes (frames 0b9816e082610250). Quad found a NOC data fault on chip 05:00.0 (tray 1, ASIC 5; "
            "ticket DIIM-915, new tray 1 board); 760 mV did not fix it. Start nothing on the box until a note or "
            "change-ledger entry of Quad says its NOC tests pass on 05:00.0 or the board is swapped (wait on that, not "
            "on a timer: `" + T + "gate1594.sh` passes on a new ledger entry; its own deadline is over, so set "
            "T1594_GATE_DEADLINE). Then `python3 " + T + "wait1594.py reproof` queues the proof clip twice behind a "
            "free lock; `reproof1594.sh finish` writes the READY marker, the READY note and the receipt of o634 only "
            "when both clips equal blx04's bytes. If they differ: no marker, one reply to Quad with the rows, no "
            "further job. Box rules: every device command under `ttp lock yyz2-d26u08`, at most 600 s a run, no "
            "reset, no sudo, no chip write; no picture or seconds row of FastH3 from the box before READY."}


def main():
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode not in ("wait", "reproof", "done"):
        sys.exit(__doc__)
    body = h.STATE + h.SETUP + ROWS + DIAG2 + READY_NO + QUAD2
    res = {
        "summary": "yyz2-d26u08 is set up (tree at ltx-rt commit ba296b215de6 built on the box, 56 weight files "
                   "sha256-equal to blx04's list, 93 G of caches, 32 chips answering) but not READY. After Quad's "
                   "760 mV change on chip 05:00.0 the Flash proof clip ran twice (04:07-04:10 EST 12-09, 15.44 s warm "
                   "at host load 11.5): both clips differ from blx04's bytes and from each other, as did every earlier "
                   "render (luma PSNR 26.94 dB; first difference in denoise forward 1 on all 32 chips). Quad's finding "
                   "is a NOC data fault on that chip (ticket DIIM-915); it goes on to 780 and 800 mV. The FIRST line "
                   "is posted and Quad has the result; no marker, no lock held, no job of ours until Quad says its NOC "
                   "tests pass.",
        "conclusion": CONCLUSION, "no_push": h.NO_PUSH, "artifacts": ARTIFACTS, "metrics": METRICS, "tried": TRIED,
        "context_gaps": h.GAPS,
        "cells": {"state": "passed: 32 chips answer, lane on the root disk, shared with Quad under the lock",
                  "setup": "passed: tree at ba296b215de6 built on the box, 56 weight files sha256-equal, caches 93 G",
                  "proof-clip": "failed so far: bytes differ from blx04's in all five jobs (luma PSNR 26.94 dB), no "
                                "two renders equal; 15.08-15.45 s warm at load 11.5-12.2 as a record only",
                  "ready": "not finished: no marker until the row clips equal blx04's bytes in two jobs in a row"}}
    if mode == "wait":
        res.update({
            "status": "waiting",
            "waiting_for": "Quad's next change-ledger entry or note on chip 05:00.0 of yyz2-d26u08 (780 or 800 mV, or "
                           "the board swap of DIIM-915); 09:32 EST 12-09 at the latest",
            "retry_when": T + "gate1594.sh", "retry_after_s": 900, "wake_tier": "light",
            "next_step": "Read `tt-project/harness/bin/ttp machines change list --all yyz2-d26u08 | tail -n 6` (the "
                         "entries above the id in " + D + "/gate.ledger, 8532 when absent) and any update in the "
                         "wake's prompt. (a) Quad says its NOC tests pass on 05:00.0, or the board is swapped and they "
                         "pass: `python3 " + T + "wait1594.py reproof`. (b) Not that, and `date +%s` is under "
                         "1796826730 (09:32 EST 12-09): write the newest entry's id into " + D + "/gate.ledger, then "
                         "`python3 " + T + "wait1594.py wait`. (c) Past that time with no pass: `python3 " + T +
                         "wait1594.py done`. Each writes $TTP_RUN_DIR/result.json. Start no device job by hand and "
                         "send Quad nothing. Notes: " + T + "NOTES.md, section 'Run 6153'.",
            "message": HEAD + CONCL + NEXT + body})
    elif mode == "reproof":
        res.update({
            "status": "waiting",
            "waiting_for": "the lock yyz2-d26u08 to be free for the two proof jobs (Quad reports its NOC tests pass)",
            "retry_when": T + "gate1594.sh free", "retry_after_s": 300, "wake_tier": "standard",
            "on_pass_cmd": T + "reproof1594.sh jobs",
            "then": [{"retry_when": T + "reproof1594.sh rows", "on_pass_cmd": T + "reproof1594.sh finish",
                      "retry_after_s": 60}],
            "next_step": "nothing by hand while the stages run. A wake means a stage exited non-zero: read its "
                         "REPROOF_NO line, " + D + "/REPROOF.txt and " + D + "/chain/. Bytes differ: no marker, one "
                         "`ttp note --reply` to Quad's last note with the rows, no further job, then `python3 " + T +
                         "wait1594.py wait` (or `done` after 09:32 EST 12-09).",
            "message": HEAD + CONCL + NEXT_REPROOF + body})
    else:
        why = ("no run of ours can make this box repeat its renders: Quad's finding is a NOC data fault on chip 05:00.0 "
               "(ticket DIIM-915, new tray 1 board), and by Quad's note its outputs are unreliable until that is fixed")
        res["cells"]["ready"] = "not finished: " + why
        res.update({
            "status": "done", "outcome": "kept", "cells_unrunnable": {"ready": why},
            "message": HEAD.replace("the proof clip runs again only after Quad says its tests pass",
                                    "by 09:32 EST its tests had not passed, so this task ends here and a follow-up "
                                    "runs the proof again after the fix") + CONCL + body,
            "followups": [FOLLOWUP]})
    h.write(os.environ["TTP_RUN_DIR"] + "/result.json", res)


if __name__ == "__main__":
    main()
