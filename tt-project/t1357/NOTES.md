# Task 1357 notes (old Eros, new step grid g31 against served, 10 seeds)

State at 09:39 PST 2026-12-05 (run 4885). No tree change in this task (`no_push`).

## Done
- Rule, written before any clip of this job existed: `/home/smarton/fasth3/private/blur-olderos/RULE-GRID10.txt`
  (08:48 PST, mode 444, sha256 starts `15dde2678ad1f2bc`). Never rewrite it; only dated additions after the first read.
- Step 1 (CPU, no device), sent as the `FIRST:` note at 08:55 PST: serving's tone lift accounts for the brightness gap.
  Served arm, whole frame, frames 8 / 24 / 120, 3 seeds (44 42 43): raw export -4.3 / -4.5 / -4.6 grey levels; the same
  frames as served (as8: tone lift 4-5 levels, pinned first frame, 8-frame fade) +0.4 / -0.1 / -0.3; serving's own clips
  -0.7 / -0.9 / -0.8; TT Console -0.8 / -1.2 / -1.1. Exports: `grid10/tone/`.
  Correction that follows: rows of tasks 1315, 1332 and 1334 that compare two arms on the raw export stand; rows that set
  our raw export against the start picture, Console's clip or serving's clip are 4-5 levels too dark for what users see.
- Machine change ledger (blx04): #7409 data folder `/home/smarton/fasth3/data/t1357`, #7410 result folder
  `/home/smarton/fasth3/private/blur-olderos/grid10` and the rule file (both 7 days).
- Device job: chain `c1357q7a` (detached, `chain1357.sh`), plan `plan.txt` (10 served clips, then 10 g31 clips, seeds
  42-51). Submitted 09:18:13 PST as blx04 broker job `003` (the broker's ids wrapped after 999), log
  `/var/log/tt-device-broker/2026-12-05_171813_003.log`. `-t 600`, preemptable, one model load. Chain files here:
  `c1357q7a.state` (job id), `.pid`, `.log`, `.done` (rc, written when the chain ends).
- The first submit was refused (`TTP_NO_DEVICE=1: this task holds no device`): the task has no blx04 device tag though
  its spec orders the job. Settled as for tasks 1203, 1342 and 1352: missing-entry note at 09:19 PST, the check taken out
  of this task's `blx04-submit.sh` (commit 745b5533390a).
- Step 4 fact: origin/ltx-rt (tip 4601c870464c) has NO env or request key for a PDD node list.
  `_build_schedulers` (`pipeline_minimax_h3.py:3033-3049`) calls `comfy_h3.pdd_step_indices(contract, steps - 1)`, which
  gives the balanced subset (0 8 16 24 32 at 4 forwards). The driver applies g31 (0 12 24 31 32) by a hook on
  `pipeline._build_schedulers`. Serving cannot switch it on today: a code task (a node-list key, CPU tests, device test,
  review) is the follow-up if the rule holds; the note or the proposal must say so.

## Running
- CPU post loop, detached at 09:29 PST: `post1357.sh loop` (log `state/runs/4885/post1357.log`, rc `post1357.rc`).
  Each minute: the `WAIT20:` note if the job waits over 20 min, one `ttp progress report result` per rendered clip,
  exports (raw, as8, raw-sharp) into `grid10/clips/`, the VBench list once all 20 raw exports exist
  (`grid10/vb/list.txt`, through `fasth3-score --list`), the rule's rows (`measure1357.py`: noise, pf fur/whole, pose,
  head, first, pair, sheets) and `grid10/TABLE.txt` + `grid10/verdict.json`. It ends after the chain's `.done`, a last
  pass and the scoring, with `grid10/log/post.done`.
- Milestone reports, detached at 09:38 PST: `prog1357.sh loop` (log `state/runs/4885/prog1357.log`): one
  `ttp progress report result` per stage reached (clips, exports, rows, pairs, sheets, scores; markers in
  `grid10/log/milestones.seen`) and a note at the four big ones, so obligation o496 has evidence while no model runs.
  It ends with `grid10/log/post.done` or after 8 h.
- Notes commit: 387454dfcf2f. Scripts: d6821c01e709, 745b5533390a, eccf26c4ec6a, then `prog1357.sh`.
- Wait probe for the hand-off: `bash tt-project/t1357/wait1357.sh` (exit 0 once the post step ended or the chain died).

## Next step (the wake that follows)
1. `cat tt-project/t1357/c1357q7a.done` (0 = plan kept) and `tail` of `c1357q7a.log`; a failed job: quote its last 20
   log lines and first error line. 20 records under `/home/smarton/fasth3/data/t1357/out/q7a/`.
2. Read `grid10/TABLE.txt`. Lines with rows missing print `OPEN`; rerun `post1357.sh pass` if any is left open by a
   failed step (logs under `grid10/log/`).
3. The AI look (say it is an AI look): `grid10/crops/q7a-s<seed>-fur-2x.jpg` (served | g31 | Console for 44 42 43),
   `grid10/first/q7a-s<seed>-frames0-11.jpg` (served on top), `grid10/stills/q7a-s<seed>-pair-stills.jpg`. Write
   `grid10/look.json`: `{"h": true|false, "notes": ["..."], "pose_seen": [seeds]}`; then
   `harness/bin/fasth3-cpu $PY -I t1357/measure1357.py table`.
4. Judge each rule line as written. All hold: one note to sulphur (nodes `[0, 12, 24, 31, 32]`, no key on ltx-rt yet,
   rows, off switch, pairs' paths, "does not reach Console's line", the e1/e2 statement if e2 misses, under 4000
   characters, `[Authored by AI]`). Any miss: no note; rows, pairs and a one-paragraph proposal in the chat message.
5. `ttp obligation receipt o496 "<evidence>"` once the table and the note or proposal exist and are checked; then
   `result.json` (message = the full answer with step 1's conclusion; cells tone-lift-read, grid10-render, rows, vbench,
   pairs; context gaps: no node-list key exists, the task had no device tag).

## Early signals (task 1332's three seeds, not this job)
- g31 seed 44 reads as a pose jump (X 10.4, Q 0.63) where served reads clean (X 6.77, Q 0.378), and its head sinks
  24 px (search edge) against 12 px: rule lines (a) and (b) may miss on 10 seeds.
- Test of every `measure1357.py` command on those clips: `/home/smarton/fasth3/data/t1357/tmp/gtest`.
