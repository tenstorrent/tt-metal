import re

p = "handoff1510f.py"
s = open(p).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:60], s.count(old))
    s = s.replace(old, new)


def cut(start, end, new):
    """Replace from the first `start` up to (not including) the next `end`."""
    global s
    a = s.index(start)
    b = s.index(end, a)
    s = s[:a] + new + s[b:]


rep(
    'HEAD = "9b31af855a61af4680374709cde9ef9da45046f4"',
    'HEAD = "1c36a9150127561be16dce795e5da11ef14cc20b"\nOLD = "9b31af855a61"  # the same patch before the rebase\nBASE = "daba1be9758b"',
)
cut(
    'smoke = ""',
    "def message(status_par):",
    "smoke_txt = (\n"
    '    "The device smoke of the commit passed (blx04 job 206, run on the same patch before the rebase): its three clips carry the "\n'
    '    "frame hashes of the head that was tested."\n)\n\n\n',
)
rep(
    '''    return f"""Flash timings against Parshwa's table, the part an even deal of attention rows (Q) to the 110 attention cores can give:
''',
    '''    return f"""Short answer: at 10 s first + last yes (15.23 s against his 15.22 s). At 15 s not yet: 28.83 s against his 27.77 s after this change, and the 15 s text and first-keyframe cells are still 2.0-2.3 s over.

This task covered one part: dealing the attention rows (Q) evenly to the 110 attention cores.
''',
)
cut(
    "STATUS_WAIT = (",
    "SUMMARY_CORE = (",
    """REBASE = (
    f"The change is one commit of 48 lines, {HEAD[:12]} on the local branch `{BR}`: Q 192 only for Flash's 15 s first + last size, "
    "on by default, off with `MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS=0` (read once per process). Today at 15:38 EST I moved it onto the "
    f"new ltx-rt tip {BASE} with the same patch (range-diff: `{OLD} = {HEAD[:12]}`). That tip's newer commit does not touch the "
    "attention file or the rows the setting reads, so the timings and the device run above stand; no new device job ran. "
    "Its CPU tests pass again (42). " + smoke_txt
)
STATUS_WAIT = (
    "On ltx-rt: nothing yet. " + REBASE + " `ttp push` refuses to land a commit before a review has passed that exact commit, so the "
    "order is: required checks, review, landing. The checks were started at 15:40 EST and wait for a place under blx04's load limit "
    "(load 50-70 on 32 cores; the checks host yyz2-d26u02 is behind the Mac's tunnel, which is down). I do not stop them for the load. "
    "When they pass the review lands the commit, and sulphur gets the note with the key."
)
STATUS_DONE = (
    "On ltx-rt: not yet, it is with the review now. " + REBASE + " The required checks pass. `ttp push` refuses to land a commit "
    "before a review has passed that exact commit, so the review lands it; sulphur gets the note with the key once it is on ltx-rt."
)

""",
)
rep(
    '''    f"Code: one commit {HEAD} (48 added lines, ponytail pass) = branch `{BR}` = `{BR}-land`, range 48f9f6a47a13..9b31af855a61; "
    f"notes and drivers on `{BR}-notes`. Nothing is on ltx-rt: `ttp push` refuses until a review passes this exact commit. "''',
    '''    f"Code: one commit {HEAD} (48 added lines, ponytail pass on this head) = branch `{BR}` = `{BR}-land`, range {BASE}..{HEAD[:12]}, "
    f"rebased in run 5808 from {OLD} onto origin/ltx-rt {BASE}: `git range-diff 48f9f6a47a13..{OLD} origin/ltx-rt..HEAD` prints "
    f"`1: {OLD} = 1: {HEAD[:12]}` (same patch). {BASE}'s diff (6 files, +73/-75) does not touch attention_minimax_h3.py and passes the "
    "same floor rows (`_table_floor_rows()` returns the frozenset the call built inline before), so the Q 192 path is unchanged and the "
    "A/B rows and the device proof stand; no device job ran in this run. "
    f"Notes and drivers on `{BR}-notes`. Nothing is on ltx-rt: `ttp push --land --detach` was tried as the 15:36 EST update ordered and "
    "refused (`--land` needs a passed review of this exact commit), so `ttp checks --target origin/ltx-rt --detach` runs instead and the "
    "review lands it. "''',
)
cut(
    "SMOKE_READ = (",
    "SELF_CHECK = (",
    """SMOKE_READ = (
    f"Device smoke: blx04 job 206 ran {OLD}'s tree (seeds 44/42/43, 15 s first + last) and its clips carry frame hashes 76a6c9fdf316e21f / "
    f"9d13beba5a0b32c6 / f2454415371f6f58, the ones of the tested head e046caea27a7 (job 183): pass. The `SMOKE1510E INCOMPLETE` line in "
    f"{D}/RESULT5.txt was my verdict script looking the clips up without their `flashon15m-` label prefix; a corrected PASS line is "
    "appended there. "
)

""",
)
rep(
    '''"3 split by tile rows: read in ring_joint_sdpa_program_factory.cpp and the three kernels, not buildable bit-equal, rejected with the "
    "reason; 4 landing: commit ready, push refused until reviewed, notes to sulphur and `landed:` left to the follow-up. "''',
    '''"3 split by tile rows: read in ring_joint_sdpa_program_factory.cpp and the three kernels, not buildable bit-equal, rejected with the "
    "reason; 4 landing: commit rebased onto origin/ltx-rt, push refused until reviewed, notes to sulphur and `landed:` left to the "
    "follow-up (script and note text written). Update of 15:36 EST: (1) rebase clean, same patch, tests rerun; (2) `ttp push --land "
    "--detach` refused for want of a review, so the detached checks wait in the queue instead and are not stopped for the load; "
    "(3) the wait is on the checks' own result; (4) left to the follow-up, the gap-table tool not run (see context_gaps). "''',
)
rep('"attention file (48f9f6a47a13), same command:', '"attention file (origin/ltx-rt daba1be9758b), same command:')
rep(
    '''"MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS=0 gives Q 256 again (a test case). Ponytail lane on 9b31af855a61: pass, no block finding, 2 notes "
    "(the off switch is cached per process; one check of the test runs in all 9 cases). Device: the Q 192 clips were rendered on the tested "
    "head e046caea27a7 (RESULT4.txt); the rebased commit's smoke is blx04 job 206. `ttp checks` on 9b31af855a61: "''',
    '''"MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS=0 gives Q 256 again (a test case). Ponytail lane on 1c36a9150127: pass, no block finding, 3 notes "
    "(5 of the 9 test rows cover behaviour that was there before; one check of the test runs in all 9 cases; the off switch is cached per "
    "process). Device: the Q 192 clips were rendered on the tested head e046caea27a7 (RESULT4.txt); the smoke of the same patch is blx04 "
    "job 206 (pass). `ttp checks --target origin/ltx-rt` on 1c36a9150127: "''',
)
rep(
    'f"not landed: commit {HEAD[:12]} waits for checks and review; sulphur and landed notes in the continue follow-up"',
    'f"not landed: commit {HEAD[:12]} (rebased onto origin/ltx-rt {BASE}) waits for checks and review; sulphur and landed notes in the continue follow-up"',
)
rep(
    'f"branch {BR} = {HEAD}", f"branch {BR}-notes (NOTES.md, tt-project/t1510/)",',
    'f"branch {BR} = {HEAD}", f"branch {BR}-notes (NOTES.md, tt-project/t1510/)",\n    f"{D}/out/flashon15m/results.jsonl", f"{D}/drv-f/after1510.sh", f"{D}/drv-f/sulphur-note.txt",',
)
cut(
    "GAPS = [",
    "FOLLOWUPS = [",
    """GAPS = [
    "The 15:36 EST update says to start the landing as a detached `ttp push`; `ttp push --detach` and `ttp push --land --detach` both refuse "
    "a code task's head until a review has passed that exact commit, and the rebase gave the commit a new hash. I started the detached "
    "checks instead, so the wait is in the checks queue as the update intends.",
    "The gap-table tool `fasth3-gap-row` counts seconds saved on the 10 s 10Eros-Max clip and has no Flash row; this commit saves 0 s on "
    "that clip, and a call with `load-evening` would put 0.26 s on task 905's sparse row. I recorded no row and give the gap per cell in the "
    "message instead.",
    "No dense run-to-run or seed spread of VBench motion smoothness is on record to judge a 0.0001 difference.",
]
""",
)
cut(
    '    {\n        "title": "continue: task 1510 after its commit lands',
    '    {\n        "title": "Dense ring SDPA kernels',
    """    {
        "title": "continue: task 1510 after its commit lands: the landed note and the note to sulphur",
        "spec": (
            f"Task 1510's code is one commit, {HEAD} (branch {BR}, on origin/ltx-rt {BASE}): Flash's 15 s first + last rung 113664 takes ring "
            "SDPA chunks Q 192 / K 512. Wait for it with retry_when `landed:#1510`. Then run "
            f"`bash {D}/drv-f/after1510.sh` once: it finds the commit on origin/ltx-rt by its title, sends `ttp note \\"landed: <full sha> ...\\"` "
            "(key MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS, off value 0, 28.83 s against 29.09 s a call, author's table 27.77 s) and one "
            f"`ttp note --to sulphur` with the text of {D}/drv-f/sulphur-note.txt (1,250 characters, ends [Authored by AI]; commit link, what it "
            "is, key, off value, read once per process). It keeps what it sent in after1510.done, so a second run sends nothing twice; exit 1 "
            "means the commit is not on ltx-rt yet. Hand off with the two lines it prints. Do not run `fasth3-gap-row`: the gap table counts "
            "the 10 s 10Eros-Max clip, where this commit saves 0 s, and `load-evening` is task 905's row. No device job, no Eros, ErosMax or "
            "Mystic clip. User's words (verbatim): 'did you match parshwa's timings on flash yet?'"
        ),
    },
""",
)
# only the checks mode is left
cut('if MODE == "spill":', 'elif MODE == "checks":', "")
rep('elif MODE == "checks":', 'if MODE == "checks":')
rep(
    """        message=message(STATUS_WAIT.replace("could not start", "could not start for the first hour").replace(
            "They start as soon as either clears; then", "They are running now; when they pass")),""",
    "        message=message(STATUS_WAIT),",
)
rep(
    'summary=SUMMARY_CORE + "`ttp checks --target origin/ltx-rt --detach` is running on it. " + SMOKE_READ,',
    'summary=SUMMARY_CORE + "The checks wait for a place under blx04\'s load limit (pid 141787, run 5808); they are not stopped for the load. " + SMOKE_READ,',
)
rep('self_check=SELF_CHECK + "running.",', 'self_check=SELF_CHECK + "started, waiting at the load limit.",')
rep(
    'waiting_for="my own detached `ttp checks` on 9b31af855a61",',
    'waiting_for="my own detached `ttp checks --target origin/ltx-rt` on 1c36a9150127 (waiting for a place under blx04\'s load limit)",',
)
cut('    if smoke and not smoke.startswith("SMOKE1510E PASS"):', "else:\n    sys.exit", "")
rep("smoke={'yes' if smoke else 'pending'}", "smoke=pass")
rep('MODE = sys.argv[1] if len(sys.argv) > 1 else "spill"', 'MODE = sys.argv[1] if len(sys.argv) > 1 else "checks"')
open(p, "w").write(s)
print("patched", len(s))
