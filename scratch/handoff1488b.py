"""Writes $TTP_RUN_DIR/result.json for task 1488, run 5543 (both device chains still in blx04's line).
argv[1]: the five-file CPU test line on head 59c3debd2a7d; argv[2]: job state line of chain 1."""
import json, os, sys

tests15, chain1 = sys.argv[1], sys.argv[2]
RUN = os.environ["TTP_RUN_DIR"]
ROOT = "/home/smarton/fasth3/tt-metal"
WT = f"{ROOT}/tt-project/worktrees/t1488"
D = "/home/smarton/fasth3/data/t1488"
C = "https://github.com/tenstorrent/tt-metal/commit/"
FIX = f"[bd5a77207f8c]({C}bd5a77207f8c1aa422ae811775745e3a4fe2307e)"
C15 = f"[59c3debd2a7d]({C}59c3debd2a7dbb6e6e3137a5be85a105c220bf7e)"
RULE2 = "/home/smarton/fasth3/private/flash/RULE-port-add2-1488.txt"

rows10 = (
    "10 s first + last Flash on blx04 (243 frames, 1344x768, 6 forwards, served keys; 3 timed clips an arm, head 98a330c029b2): "
    "floor on at rung 77824 15.06 / 15.02 / 15.39 s a call, mean 15.16; off (MINIMAX_H3_AGMM_TABLE_FLOOR=0, rung 82688) "
    "16.41 / 16.39 / 16.74, mean 16.51. Gain 1.36 s a call."
)
gap = (
    "Gap: 10 s first + last 15.16 s a call against the author's 15.22 s (matched), and 7.2 s over the 8.0 s target. 15 s first + last "
    "as served 30.02 s a clip (task #1474's row); the 15 s cell is not measured yet (estimate -1.6 s). Open cuts: only what task "
    "#1491's measured forward split ranks (attention 1,476 ms of a 2,207 ms forward); its ranked list is not in yet. Low-fidelity "
    "attention matmuls and Sol attention on Flash text requests missed their picture lines and are not taken."
)
recon = (
    "Reconcile (seed 42, floor on): forwards 2.28 + 5 x 2.23 = 13.43, set-up 0.02, text encode 0.02, picture encode 0.16, "
    "audio 0.06, decode 1.29, rest 0.08 = 15.06 s, no residue."
)
message = "\n\n".join(
    [
        "Flash with the matmul block-table floor (task #1488), state at 02:25 PST 12-08. Nothing has landed yet.",
        "1. 10 s first + last. "
        + rows10
        + " The independent review of that head found two faults, both fixed in commit "
        + FIX
        + " (on the task branch, not on GitHub yet): the floor's rung now goes only to requests with both a first and a last picture, "
        "so a first-keyframe request keeps the served ladder, and it is on only on Blackhole. CPU tests on the fix: 324 passed, 3 skipped. "
        "The head changed, so its device test runs again on that exact head: "
        + chain1
        + " Not read yet, so the rows above are "
        "still those of the head before the fix.",
        "2. 15 s first + last. Prepared as its own commit "
        + C15
        + ": rung 113664 with the floor in place of 120320 (task #1474 "
        "estimated -1.6 s a clip and did not run it). Its pass and miss lines were written at 02:09 PST, before any 15 s clip ("
        + RULE2
        + "). Its on and off jobs, and a re-run of the 10 s clips on this head, are queued behind the first chain, one "
        "600 s job at a time. " + tests15,
        "3. Not done. Landing: the Flash port is not on origin/ltx-rt in this checkout yet, so no cell is pushed. VBench of the "
        "10 s pair: both scoring routes (the Beanfield hosts and exabox) did not answer at 02:02 and 02:15 PST; nothing is scored "
        "on blx04. 15 s text and 15 s first keyframe (rung 111616): task #1474's rows gain 1.45 s and 0.95 s but miss their flicker "
        "lines, and they need a second dense arm before they can be judged; not started. 5 s first keyframe stays off (pulse "
        "0.043 against 0.038). Not device-tested: warm-up time and memory of the two extra rungs, and a cold rung after a model switch.",
        gap,
        recon,
    ]
)
summary = (
    "The 10 s first + last cell is measured (floor on 15.16 s a call against 16.51 s off, gain 1.36 s; author 15.22 s) and its "
    "review faults are fixed in bd5a77207f8c (324 CPU tests pass); the device test of that exact head is in blx04's line ("
    + chain1
    + "). The 15 s first + last cell is prepared as commit 59c3debd2a7d with its rule written at 02:09 PST before any "
    "clip, and its on / off jobs plus a 10 s re-check are queued behind the first chain (chain1488c, 600 s jobs, never 1200). "
    + tests15
    + " Nothing is pushed: the Flash port is not on origin/ltx-rt yet, and VBench has no route up. "
    + gap
)
next_step = (
    f"Read the last section of {WT}/NOTES.md. (1) {D}/RESULT.txt: the three TOTAL lines (on against 1474's LB, off against D, "
    "served head against base) must each be byte-identical; tp-commit changed and new files under tt-project/t1488 in the root. "
    f"(2) {D}/RESULT15.txt: in the job logs the on15 arm must show bucket 113664 and off15 bucket 120320; seconds a call of the "
    f"3 timed clips an arm; byte-compare {D}/out/flashon10c with {D}/out/flashon1; picture rows and crops by {RULE2} before any "
    "line decides; a missed picture row needs the second dense arm (task 1474's arm LD at 362 frames, with its rig) before it can "
    f"be tolerated. Then `touch {D}/READ15`. (3) VBench: when tt-project/harness/bin/fasth3-score-bean up passes, "
    f'`ttp detach vb1488 --idle-ok "waits on the scoring host" -- tt-project/harness/bin/fasth3-score --list {D}/vb/list.txt`. '
    "(4) When `git cat-file -e origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py` passes: land branch "
    "off origin/ltx-rt with f0f2d48955fe, c7938e213166, 5bf7020359ab, 98a330c029b2, bd5a77207f8c only; ttp checks --target "
    'origin/ltx-rt; the ponytail lane on that head; ttp push --detach; `ttp note "landed: <sha> ..."` naming the skipped hook '
    "check-models-do-not-import-tests; bin/fasth3-gap-row; the sulphur note drafted in NOTES.md; ttp obligation receipt o569. "
    "Then 59c3debd2a7d alone, if its rows pass. Never a 1200 s job."
)
res = {
    "status": "waiting",
    "summary": summary,
    "message": message,
    "waiting_for": "the two device chains in blx04's line (chain1488b on head bd5a77207f8c, then chain1488c on head 59c3debd2a7d) "
    "and the Flash port on origin/ltx-rt",
    "retry_when": f"{ROOT}/tt-project/t1488/wake1488.sh",
    "retry_after_s": 1800,
    "wake_tier": "standard",
    "next_step": next_step,
    "why this size": "why this size: the task head carries task 1456's unlanded Flash commits under it; this task's own change is "
    "about 260 added lines in six code commits, and the land branch will hold only those.",
    "self_check": {
        "review": "inline review of 98a330c029b2: block, two findings (rung given to first-keyframe requests; floor on off "
        "Blackhole), both fixed in bd5a77207f8c; the re-review runs on the land head before the push",
        "tests": "bd5a77207f8c: 324 passed, 3 skipped over five test files (tmp/pt-head.log); the new tests on the code before "
        "the fix: 14 failed, 18 passed (tmp/pt-base.log). " + tests15,
        "device_on_exact_head": "98a330c029b2: jobs 020, 021, 023, 028 read. bd5a77207f8c: " + chain1 + " Not read. "
        "59c3debd2a7d: no job has run yet.",
        "not_device_tested": "warm-up time and memory of rungs 77824 and 113664; a cold rung after a model switch (adopt); "
        "the difference video end to end and the audio by ear",
        "checks": "ttp checks not run: no land branch until the Flash port is on origin/ltx-rt",
        "hooks": "code commits made with SKIP=check-models-do-not-import-tests (fails on the base in "
        "models/tt_dit/tools/diffvae_bench.py:756, not this task's); every other hook ran and passed",
        "rule_first": f"addendum 2 ({RULE2}) stamped 02:09 PST; the first 15 s job is submitted after chain 1 ends",
    },
    "metrics": {
        "flash_10s_first_last_on_s_per_call": 15.16,
        "flash_10s_first_last_off_s_per_call": 16.51,
        "gain_s_per_call": 1.36,
        "author_table_s": 15.22,
        "gap_to_8s_target_s": 7.16,
        "flash_15s_first_last_as_served_s": 30.02,
    },
    "artifacts": [
        f"{WT}/NOTES.md",
        f"{D}/RESULT-98a330c029b2.txt",
        f"{D}/post-look/",
        "/home/smarton/fasth3/private/flash/RULE-port-add-1488.txt",
        RULE2,
        f"{ROOT}/tt-project/t1488/chain1488c.sh",
        f"{ROOT}/tt-project/t1488/wake1488.sh",
        C + "bd5a77207f8c1aa422ae811775745e3a4fe2307e",
        C + "59c3debd2a7dbb6e6e3137a5be85a105c220bf7e",
    ],
    "tried": [
        {
            "title": "Flash 10 s first + last: rung 77824 with the block-table floor",
            "outcome": "kept",
            "result": "15.16 s a call against 16.51 s, gain 1.36 s; picture rows hold within the written spread; lands when the "
            "Flash port is on origin/ltx-rt",
        },
        {
            "title": "Flash 15 s first + last: rung 113664 with the floor",
            "outcome": "shelved",
            "result": "commit 59c3debd2a7d and its rule are ready; its jobs are queued, nothing measured yet",
        },
        {
            "title": "Flash 15 s text and first keyframe (rung 111616), 5 s first keyframe (41984)",
            "outcome": "shelved",
            "result": "task 1474's rows: -1.45 s and -0.95 s with flicker misses; 5 s misses the pulse line (0.043 against 0.038); "
            "not started here",
        },
    ],
    "context_gaps": [
        "git fetch of origin/ltx-rt fails on blx04 (GitHub unreachable), so the wake probe reads the local origin/ltx-rt ref: "
        "whoever lands the Flash port must leave that ref updated, or the landing wake never fires",
    ],
    "followups": [],
}
json.dump(res, open(os.path.join(RUN, "result.json"), "w"), indent=1)
print("wrote", os.path.join(RUN, "result.json"), len(message), "chars in message")
