# task #1433: VBench rows of task #1427's 18 look clips, rule (ii)

No device job, no render, nothing to ltx-rt (`no_push`). Times in PST, 2026-12-07.

## State at the hand-off of run 5170 (04:07 PST)

- The scoring list `fasth3-score --list /home/smarton/fasth3/data/t1427/tmp/vb.list` still runs, detached as
  `vb1427` of run 5164 (started 03:35 PST). 2 of 18 clips scored at 04:06 PST.
- Its first copy to exabox failed (about 03:49 PST), so it scores on blx04's 4 shared places, one clip at a
  time: the first clip took 444 s. A second exabox job (Slurm 261097, node bh-glx-110-a08u14, 14 min for 16
  clips) waits in Slurm's queue; blx04 goes on scoring until it starts.
- End of the list: about 06:05 PST if blx04 scores all 16 left (16 x 444 s), sooner if the exabox job starts;
  conservative 06:30 PST.
- I started, stopped and timed out nothing of the scoring.

## The wait

- `retry_when`: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/5164/vb1427.rc`
  (exit 0 once the list ended clean, 4 when it ended with a failure or left no exit code: that wakes a run).
- `on_pass_cmd`: `python3 tt-project/t1433/post1433.py` (model-free, safe to run twice).

## What post1433.py does

1. Runs `tt-project/t1427/vbrows1427.py` (not changed): prints the table and rewrites
   `/home/smarton/fasth3/private/lowres-first2-v1t-10s-look/2026-12-07/table-vb.txt`.
2. Per scene: the mean over seeds 44, 42 and 43 of L minus D and T minus D for imaging_quality,
   subject_consistency and background_consistency.
3. Rule (ii) per arm and scene, as `tt-project/t1427/RULE.txt` has it, with the look task #1427 put on record
   (T visibly softer than D in the moving scene, not on the hedgehog; L not softer in either):
   -0.005 or above holds; -0.010 or lower is a miss only where the look shows the arm softer (so only T in the
   moving scene), and elsewhere it is said plainly as "no miss by the rule as written"; between, the look decides.
4. Posts the notes `ROWS cell-rerender vbench motion i/n` and `... hedgehog i/n` (parts of at most 1,050
   characters), a miss with the pair paths `.../pairs/motion-T-s<44|42|43>.mp4`. Each posted part leaves a
   marker in `/home/smarton/fasth3/data/t1433/tmp/notes/`, so a second run posts nothing twice.
5. Writes the chat message to `/home/smarton/fasth3/data/t1433/tmp/message.md` and the `done` hand-off to
   `$TTP_RESULT`.

Exit codes: 0 done; 3 fewer than 18 clips scored; 4 a row with a missing or out-of-range value; 5 a note failed.
Any non-zero exit wakes a run with the output tail.

`python3 tt-project/t1433/post1433.py --dry` prints the notes and the message, posts and writes nothing.
`python3 tt-project/t1433/test1433.py` checks every rule branch and failure path on made-up rows (8 cases, all ok).

## Next step on a wake

- Exit 3 (N < 18) or a failed list: spec step 3, exactly:
  `tt-project/harness/bin/ttp detach vb1427b --idle-ok "waits on the scoring line" -- tt-project/harness/bin/fasth3-score --list /home/smarton/fasth3/data/t1427/tmp/vb.list`
  (it skips scored clips), then hand off `waiting` on the probe it prints, with the same `on_pass_cmd`.
- Exit 4: read the named clip's `vb/<clip>-raw.log` (capped), say what the row lacks; a clip whose log has a
  broken `VB` line is scored again only through `fasth3-score`.
- Exit 5: read the note error, fix, run `post1433.py` again (posted parts are skipped).
- The pick of task #1427 stays a proposal (D for what users see now; of the fast arms L, not T). The cell stays
  off users until the user's own word after Steve's look. A miss changes nothing here: the coordinator decides.
