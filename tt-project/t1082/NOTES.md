# t1082: the passing cuts measured together on the Mystic stream clip (notes for the next run)

Serves obligation o359 (user message 2011, chat c3897f6). A measure only: no code change, nothing goes to ltx-rt.
Cells: stack10-ldds, stack10-ldss, stack10-ddss (10 s chain clip), stack4-dsss (4 s answer clip). Times below are PST.
Also serves part 1 of obligation o361 (message 2074).

## State at 04:17 PST 12-01 (fifth run, run folder 3958: FINISHED, hand-off done) - read this first

Nothing is left to do. No device job ran in this run (jobs of the task: 842 failed, 852 = s10, 863 = s4: 3 of 4).
- s4 checked: `flags_ok` true, cache misses 0, patterns as planned on all 8 kept clips.
- `dense4.json`: task 1086's lossless all-dense 4-forward (dddd) clips for c4-s42, c4-s43 and ca-s6 at 10 s (no dddd
  clip for the owl c1-s42, none at 4 s); measured on the crf 17 export like every other clip.
- The look, by AI on stills (not on playback): `look.json`, no miss on any row looked at (the four arm@32 rows and
  ddss's arm@64 and control@32).
- `score1082.py` fixed twice in `judge()`: the shimmer line prints the row's own mean on the clips that have a dddd
  clip; the one-box rows list no longer gets overwritten (`boxrows`), so each arm's margin line is printed.
- Judged 04:09 PST: `/home/smarton/fasth3/private/streaming/stack/TABLE.txt` (300 lines), `verdict.json`.
  - stack10-ldds PASS (4 of 4): control 9.38 s -> 8.19 s here, about 7.87 s as served.
  - stack10-ldss PASS (4 of 4): 9.38 s -> 7.70 s here, about 7.37 s as served.
  - stack10-ddss MISS: VBench background_consistency -1.14% (limit -1%); 9.38 s -> 8.60 s. Its smaller rows (ddss
    alone, overlap 32 alone) are UNCLEAR on VBench: the 24-clip cap was used on the controls and the stacks.
  - stack4-dsss PASS (4 of 4): control 4.30 s -> 3.97 s here, about 3.59 s as served.
  A pass is a proposal for the user's own stream worker only; open condition: the user's look at the pairs.
- Four `result:` notes sent at 04:14 PST and an addendum at 04:16 PST (whole-frame band flicker: Ldds stack +8.6%,
  Ldss stack +8.0%, limit +10%; the notes gave the fur-window readings), receipts filed for o359 and o361 (part 1 only; the rest is task 1083's).
- Clean-up: `data/t1082/jit`, `tmp` and `dit_cache` (a link) removed; the data folder is 4.9 G (ledger entry 6802
  ends 12-14; the result folder's entry 6803 ends 12-30).
- Message 2109 (02:50 PST, the two-pass upscaler lead) is another task's; skipped here.
- Not measured: a dddd clip for the owl and any all-dense clip at 4 s; VBench of ddss alone and of overlap 32 alone
  on these clips; anything inside a stream or on f302 / f102; the look on playback.

## State at 02:25 PST 12-01 (fourth run, run folder 3942: message 2086 taken in)

Done in this run:
- Message 2086 (export crf 17, shimmer against all dense; user's words: "it's hard to judge quality with all that
  shimmer. fix that first.") is in the tools. `/home/smarton/fasth3/private/streaming/stack/AMENDMENT.txt` (02:12 PST,
  read-only, written before any clip was scored or opened) carries it and message 2074's changes; RULE.txt is untouched.
- `score1082.py` (commit 0b54ddd17186): new first stage `export` makes `stack/clips/<name>.mp4` (x264 veryfast crf 17,
  no sharpen, from the crc-checked lossless copy, the job's sound copied in) and `clips/ref-fl8-dense-<key>.mp4` (task
  1066's all-dense 8-forward clips, same recipe); measures, bg, VBench and the stills read `clips/`; pairs are made from
  the lossless frames and encoded once at crf 17; TABLE.txt starts with the `export:` line and has a section "Shimmer
  against all dense"; verdict.json has `shimmer_vs_all_dense` and per cell `shimmer_from_all_dense`; `brief` prints it.
  Tested on 4 clips in a scratch folder (export, measure, pair, judge, brief). A bug of the one-box section (a local
  named `rows` hid the function) is fixed: judge had never run on real data before.
- `hook1082.sh`: one run at a time (lock `data/t1082/hook.lock`), mode `early` (all stages but bg4, no judge) and
  `all-done` (all stages, judge, brief); VBench one clip at a time; no slice and no clip starts while our own job is
  the broker's running job.
- 10 s job 852 (blx04, ended 01:51 PST): 32 clips, forwards as planned, no prompt reuse. control ddds 9.38 s; Ldds +
  overlap 32 8.19 s; Ldss + overlap 32 7.70 s; ddss + overlap 32 8.60 s.
- First shimmer_p90 on the crf 17 export, hedgehog c4-s42 at 10 s: 8 dense 0.023, ddds 0.042, ddds o32 0.044, Ldds
  0.035, Ldds o32 0.037 (the chat agent's own readings, another export: 0.044 and 0.064).
- Running: `score1082` (detached from run 3942, `hook1082.sh early`, log `state/runs/3942/score1082.log`) scores the
  10 s clips; the chain of run 3930 still waits on the 4 s job 863 (4th in blx04's queue at 02:15 PST, behind task
  1086's render), then runs `hook1082.sh all-done` (it waits for `early` on the lock), which ends with judge and brief.
  Jobs used: 842 (failed), 852, 863 = 3 of 4; box time about 8.6 of 40 min before 863.

What the next wake does (it replaces "What a wake does" below):
1. `tail t1082/chain1082.results t1082/chain1082.hook.log`; s4: `flags_ok`, patterns as planned, cache misses 0 in
   `data/t1082/out/ad0eadcc6592-s4/results.jsonl`. If job 863 failed: quote its last 20 log lines and first error line;
   one job of the 4 is left (600 s, never 1200), else the cell is reported as not measured.
2. All-dense 4-forward clips: look for task 1086's (`ttp task FastH3 show 1086`, expected under
   `/home/smarton/fasth3/private/streaming/shimmer-dense/`, hedgehog c4-s42, c4-s43 and alley ca-s6 at 10 s). If they
   exist with the same start and last frames: write `t1082/dense4.json` `{"10s": {"c4-s42": "<file>", ...}}`, then
   `harness/bin/fasth3-cpu python -I t1082/score1082.py work export,measure` (a lossless source is re-exported at crf
   17; another is measured as given, and the table's index says so). None: the table says "no such clip exists".
3. The look, by AI on stills: pages in `stack/pairs/stills/pages/` (index.txt); write `t1082/look.json`
   (`{"<cell>/<row>": {"note": "...", "miss": null or "text"}}`, rows arm@32 first; arm@64 and control@32 only for a
   cell whose stack misses).
4. `python -I t1082/score1082.py judge`, `brief`; check TABLE.txt's first line is `export:`; a cell that misses: the
   next smaller stack is judged from its rows (VBench of it within the 24 clips: `T1082_VB_ROWS`).
5. One `ttp note "result: ..."` a cell (PST times, env, pass = proposal, `open condition: the user's look at the
   pairs`, and per arm how far its shimmer is from all dense, not only from ddds); `ttp obligation receipt o359` and
   `o361`; clean-up (`data/t1082/jit`, raw frames, data under 15 G); `tp-commit`; result.json with `cells`, `message`.


## Where things are
- Rule, written before any clip (23:52 PST 11-30, read-only, never rewritten):
  `/home/smarton/fasth3/private/streaming/stack/RULE.txt`.
- Results: `/home/smarton/fasth3/private/streaming/stack/` (`TABLE.txt`, `verdict.json`, `measures.jsonl`, `bg/`,
  `pairs/` with the side-by-side mp4s and `pairs/stills/pages/` with the still pages).
- Data: `/home/smarton/fasth3/data/t1082/` (`out/ad0eadcc6592-s10`, `out/ad0eadcc6592-s4`: the jobs' records and /v1
  exports; `exports/`: crc-checked lossless copies; `vb/`: VBench logs; `judge.out`). Ledger entries 6802 and 6803.
- Tools here: `drive_t1082.py` + `run1082.sh` + `spec-s10.txt` / `spec-s4.txt` (the device job), `blx04-submit.sh`,
  `chain1082.sh` (submits s10 then s4 through the broker, exports the frames, then runs `hook1082.sh all-done`),
  `score1082.py` (stages `work measure,frames,bg4,bg10,pairs,pages`; `lists`; `judge`; `brief`), `hook1082.sh`
  (the stages in slices through fasth3-cpu, the VBench list through `fasth3-score --local --list` beside them, then
  `judge` on what is measured).

## State at 01:25 PST 12-01 (third run, run folder 3930)
- blx04 job 842 (s10, round 1) FAILED at 01:07 PST: 73 s on the box after 45 min in the queue, 0 clips. Its log
  (`/var/log/tt-device-broker/2026-12-01_082026_842.log`): first error line `E NameError: name 'hashlib' is not
  defined` at `drive_t1082_job.py:263`, in the first warm-up clip. The driver lacked `import hashlib` (lost when it
  was adapted); the device was healthy after the job (broker gate: `device healthy; no reset needed`). The chain
  stopped (`chain1082.results`: `s10 ended 1: chain stops`) and its hook ran on nothing.
- Fixed: `import hashlib` in `drive_t1082.py` (pyflakes clean; the paths behind the first clip were read again
  against task 1072's driver, whose job 809 ran the same hooks and low-res checks). The failed job's folder was
  moved to `/home/smarton/fasth3/data/t1082/failed-job842-s10` (its one warm-up record with the error), so
  `out/ad0eadcc6592-s10` starts empty.
- `chain1082.sh` takes a 5th argument, a round: chainlib does not submit a step key that has ended, so the same
  keys would only replay job 842's failure. Relaunched 01:17 PST as round `r2` with a cap of 4 jobs
  (`chain1082.ran` still holds 842, so at most 3 more: s10, s4, one s10 resume):
  `ttp detach chain1082 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1082/chain1082.sh ad0eadcc6592
  "s10 s4" chain1082 4 r2` (after a reboot: the same command; it adopts the ids in `chain1082.state`).
  Its rc file: `tt-project/state/runs/3930/chain1082.rc` (not 3916, which is the stopped first chain).
- blx04 job 852 (s10, key `s10.r2.1.1`) was queued at 01:17 PST behind quad's job 847 and FastH3's 851.
- Box time used: 1.2 of the 40 minutes. Jobs used: 1 of 4 (842). No slack is left for another failed job: if a
  job fails again (not exit 0 or 7), stop, report what is measured and name the cells not measured; a fifth job
  needs the user's word.
- The chain's live files (`chain1082.state`, `.results`, `.ran`, `.labels`, `.log`, `.hook.log`) are NOT tracked
  in git (commit 9e5ac4cde71c took them out again after b39b95e95257 had added them by mistake): the running
  chain appends to them, and a tracked file left modified in the project root raises an alert. Never name them
  in a `tp-commit` call (it adds every path it is given).
- Queue at 01:22 PST: quad's job 847 running (25 min cap), then FastH3's 851 (task #1079), then our 852, then two
  jobs of sulphur. After 852 the s4 job waits its turn the same way.
- Time estimate for s10 from task 1072's job 809 (31 clips, 392 s): renders about 240 s, load and start about 75 s,
  18 overlap-64 decodes about 80 s, then the second load about 50 s and the overlap-32 decodes: the job ends close
  to its 540 s deadline, so a few overlap-32 decodes may be left for the resume job (exit 7, pass 2).

## The device jobs
- Chain `chain1082`, started 00:09 PST 12-01 with `ttp detach chain1082 --idle-ok "waits on the blx04 broker"`.
  Its rc file: `tt-project/state/runs/3916/chain1082.rc`; log `t1082/chain1082.log`; one line a job in
  `t1082/chain1082.results`; job ids in `t1082/chain1082.state` (a relaunch of the same driver adopts them).
- s10 (four arms at 10 s since message 2074: ctl ddds, ldds, ldss, ddss; no repeated request, every clip with
  `MINIMAX_H3_PROMPT_REUSE=0`; then the overlap-32 decodes of the saved latents in a second process) was submitted
  as blx04 job 842 at 00:20 PST, after the broker's own recovery. The driver was changed at 00:45 PST, before job
  842 started (the job copies it at its start), so no row has to be left out. s4 (ctl ddds, dsss at 4 s, the same
  two phases) follows it.
- Each job: `--preemptable`, 600 s (never more), one at a time. Message 2074: at most 4 jobs and 40 box-minutes
  for the task. The running chain was started with a cap of 3 jobs: if its log says `job cap 3 reached`, relaunch
  the same driver with 4 (`ttp detach chain1082 --idle-ok "waits on the blx04 broker" -- bash
  tt-project/t1082/chain1082.sh ad0eadcc6592 "s10 s4" chain1082 4`); it adopts the recorded job ids.
- s10 with four arms is estimated at about 500 s of its 570 s (from task 1081's job 834). If it runs out of time
  (rc 7), the chain's next job renders what is left, WITHOUT a control in its model load: `score1082.py judge`
  finds such clips by the `job` field of `renders.jsonl`, says so in the cell and leaves them out of its times.
  If that empties a cell's times (most likely ddss, the last block), the cell needs a job of its own with its own
  control block (message 2074), inside the 4 jobs: a driver label with blocks ctl + ddss and names that do not
  collide with s10's (not written yet), or say in the table that its time was not measured like for like.

## What a wake does
1. `cat t1082/chain1082.results; tail -5 t1082/chain1082.log; tail -20 t1082/chain1082.hook.log`.
2. Check each timed clip's `pattern_ran` (forwards as run), `flags_ok`, `trace_captures`, `cache_misses` in
   `out/*/renders.jsonl`; a `<arm>-<S>.unreachable` file means that arm could not be reached by request env
   (that cell then goes to `cells_unrunnable` with the reason).
3. When the hook has ended (`judge rc=` in `chain1082.hook.log`): look at the pages in
   `stack/pairs/stills/pages/` (index.txt lists them), write `t1082/look.json` (`{"<cell>/<row>": {"note": ...,
   "miss": null or text}}` for the rows `arm@32`, `arm@64`, `control@32`), write `t1082/gap.txt` (open cuts, one a
   line), run `python -I t1082/score1082.py judge`, then one `ttp note "result: ..."` per cell, the obligation
   receipt, clean-up (`data/t1082/jit`, raw frames, the scratch folder) and the hand-off with the chat message.
4. A cell that misses: `T1082_VB_ROWS=arm@32,arm@64 python -I t1082/score1082.py lists` only if the list stays at
   24 clips or fewer; else the smaller stack is UNCLEAR on VBench and said so.

## State at 00:58 PST 12-01 (end of the second run: message 2074 taken in)
- Cells: `stack10-ldds`, `stack10-ldss`, `stack10-ddss` (full size, `H3_SOL_DENSE_STEPS_JOB=2`, own verdict
  against the same job's control), `stack4-dsss`. No 8-forward clip of any kind in this task.
- `score1082.py`: the four cells, no prompt reuse anywhere (TABLE.txt says so in its first line), the "One box"
  section (each 10 s row's margin to the 9.3 s real-time line and to 7 s, and the 4 s answers that fit in the room
  under 9.3 s at the dsss + overlap 32 row's measured time; the 9.3 s / 7 s / f302 / f102 figures are the chat
  agent's own stream runs, labelled "data, not ours"), the like-for-like check by job. VBench list: the controls
  and the arm@32 rows = 24 clips, the cap: no room for a smaller stack's rows (step 4 then says UNCLEAR on VBench).
- Each cell's `result:` note carries PST times; a pass is a proposal with `open condition: the user's look at the
  pairs`; nothing changes in serving.
- Data: `data/t1082/jit` is a reflink copy (13 G by `du`, no blocks of its own beyond new compiles); the s10 job
  holds about 12 G of raw frames until its export ends.

## State at 00:37 PST 12-01 (end of the first run)
- `score1082.py`, `hook1082.sh` and `shim/ffmpeg` are installed here and were run on scratch copies of task 1066's
  clips (4 s and 10 s: measures, kept frames, background, pairs, pages, VBench list, judge, brief all ended rc 0).
  The scratch folder is removed; a fix goes straight into `score1082.py` (rename a temp file over it).
- `gap.txt` (the open cuts for the gap line) is written from records; change it only if a record changed.
- The hook reports `ttp progress report result --key t1082-score-<n>` a slice and two `ttp obligation progress o359`.
- Left: the jobs (842 waits behind one job of another project), the scoring the chain's hook runs, then step 3
  above. Scoring takes about 1.5-2 h after the s4 job: 40 clips measured about a minute each, 20 clips on VBench
  one at a time.
- The hook by hand, if the chain died after the jobs: `ttp detach score1082 --idle-ok "CPU scoring, one clip at a
  time" -- bash tt-project/t1082/hook1082.sh all-done ad0eadcc6592`; every stage skips what is on disk.
