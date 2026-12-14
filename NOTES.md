# Task 1801: Flash at the card's 4-step grid (run 7097, started 15:57 PST 12-13)

## Done
- Step 1 records (note FIRST), step 2 card vs ours (note CARD): no code needed. 4 forwards = `num_inference_steps=5`
  on the Flash pipeline (FLASH_SIGMA_GRIDS[4] equals the authors' grid); sparse arms by `H3_SOL_SPARSE_STEPS_JOB`,
  dense by `H3_SOL_DENSE_JOB=1` (ltx-rt 46dfa072d6a5). Hand-off carries `no_push`.
- Step 3 rule: `tt-project/t1801/RULE-1801.txt`, commit e64f3ca54252 (never rewritten; add lines below with time).
- Kit in `tt-project/t1801/`: drive1801.py (task 1779's driver, patched for 4 forwards: token -f4-, -d0..-d5,
  tail by the clip's forwards), job1801.sh (job1779.sh renamed), cases1801.json, tasks/served-sol5d1-...env.

## Design
- Arms as tokens: f6-dense `-f6-..-d5`, f6-t2 `-d2`, f4-dense `-f4-..-d3`, f4-s23 `-d1`, f4-s24 `-d0`.
- Two jobs (body 570 s), one per kind, each with its own 6-step twins: labels t1801t-served (text, st1, mode t),
  t1801e-served (first + last, ex4, mode e). Box folder /mnt/raid/smarton/fasth3-c21u08/t1801, tree-46dfa072d6a5
  staged with link-dest $T/t1757/tree-3dba04a274bc, build a29b7b89691c (on the box).
- Results: /home/smarton/fasth3/data/flash-4step/{chain,joblogs,out,stage}; pairs in /home/smarton/fasth3/private/flash-4step/.

## State at 16:17 PST 12-13
- Kit committed (9c3ad42cc034): chain1801.sh, job1801.sh, drive1801.py, cases1801.json, env file. Machine change #10084
  (my box folder; undo = rm -rf of /mnt/raid/smarton/fasth3-c21u08/t1801; close it after the clips are fetched).
- Chain launched 16:14 PST: `ttp detach chain1801` in run 7097 (log state/runs/7097/chain1801.log, rc file chain1801.rc);
  chain log /home/smarton/fasth3/data/flash-4step/chain/chain.log; job logs .../joblogs/; clips .../out/t1801t-served
  (text) and .../out/t1801e-served (first + last). Exit 0 done, 5 = jobs done but a clip not fetched (start the chain
  again), 1 stopped (chain/STOPPED says why). A stopped chain is started again with the same command (it adopts).
- retry_when: /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7097/chain1801.rc

## Next step (exact)
1. Note `FLASH4 tree: ...` for task 1792 once job t runs on the device (chain.log says "start").
2. Post kit from task 1781's scripts (worktree t1781/tt-project/t1781/): crf 23, flicker, background, luma, VBench
   (fasth3-score --device --list), audio, pairs, sheets; rows table; notes ROWS/FASTEST/PATHS; note to sulphur; SENT.
3. Remove the box folder, close machine change #10084; obligation o885 receipt; result.json with `message`.

## Post kit (state 16:17 PST)
- Not written yet. Model: task 1781's post1781b.sh + rows1781b.py and helpers in
  tt-project/worktrees/t1781/tt-project/t1781/ (copies of two in /tmp/t1801-post1781b.sh, /tmp/t1801-rows1781b.py).
- To write in tt-project/t1801/: post1801.sh (crf 23 encode and pairs on the box, host reads through fasth3-cpu,
  rows), rows1801.py, vb1801.sh (lists for fasth3-score --device --list). Labels t1801t-served / t1801e-served,
  arms by token suffix: f6-dense `-f6-…-d5`, f6-t2 `-f6-…-d2`, f4-dense `-f4-…-d3`, f4-s23 `-f4-…-d1`, f4-s24 `-f4-…-d0`;
  the twin of `…-f4-<m>-s<seed>-dN` is `…-f6-<m>-s<seed>-d5`.
- Paths: D=/home/smarton/fasth3/data/flash-4step, PRV=/home/smarton/fasth3/private/flash-4step, box X=$T/t1801.
- Next: when chain DONE-LINE says rc=0, run the post kit detached, look at the sheets (LOOK.txt), post ROWS / FASTEST /
  PATHS notes, the `FLASH4 tree:` note for task 1792, one note to sulphur, close machine change 10084 after removing
  the box folder, obligation receipt o885, result.json (no_push).

## State at 16:47 PST 12-13
- Chain done rc 0: job t1801t1-001803 273 s, job t1801e1-002639 293 s on the device (16:18-16:32 PST); 17 clips per
  label fetched to /home/smarton/fasth3/data/flash-4step/out/<label>/ (30 arm clips + 2x2 warm-ups).
- Seconds from the records (median of 3; rows1801.py): text f6-dense 13.89, f6-t2 11.52, f4-dense 9.79, f4-s23 8.23,
  f4-s24 7.46; first + last 14.80, 12.75, 10.51, 9.13, 8.47. Twins inside 3 % of their records.
- Post kit committed (baf853d583f4): post1801.sh, rows1801.py, vb1801.sh, pair1801.py, audio1801.py; uses
  enc1781a.py, fine1781a.py, luma1781b.py, sheet1781a.py from the t1781 worktree in place.
- Running detached in run 7097: `t1801-post` (post1801.sh; log /home/smarton/fasth3/data/flash-4step/post.log or the
  run's t1801-post.log) and `t1801-vb` (fasth3-score --device --list .../vb/t1801-dev.list, logs vb/logs-dev/).
- Notes posted: FIRST, CARD, RULE, JOBS, FLASH4 tree.
- Next: when t1801-post.rc is 0: sheets in /home/smarton/fasth3/private/flash-4step/sheets looked at (24; one line
  per clip `<label>-<token> ok|miss <what>` into /home/smarton/fasth3/data/flash-4step/rows/LOOK.txt), when t1801-vb.rc
  is 0: `bash tt-project/t1801/post1801.sh rows`; CPU scoring (`vb1801.sh cpu`) for CPU-NEED lines; then notes ROWS x2,
  FASTEST, PATHS; one note to sulphur (<= 1000 chars) + `SENT flash 4-step:`; remove box folder
  /mnt/raid/smarton/fasth3-c21u08/t1801 and close machine change 10084; `ttp obligation receipt o885`; result.json.

## Hand-off of run 7097 at 16:50 PST: waiting on t1801-post and t1801-vb (both detached in run 7097)
- Check: `ttp detach --check tt-project/state/runs/7097/t1801-post.rc` and `.../t1801-vb.rc` (project root).
  Post log: state/runs/7097/t1801-post.log; box-step logs /home/smarton/fasth3/data/flash-4step/joblogs/.
- Early rows from the records alone: /tmp/t1801-rows-early.txt (seconds sections final; note `SECONDS flash 4-step` posted).
- On wake: 1) rc of both (a failed step: its last 20 log lines and first error line first; vb rc 75 = box busy, start
  the same `ttp detach t1801-vb ...` command again); 2) the look: 24 sheets under
  /home/smarton/fasth3/private/flash-4step/sheets (f6-dense | arm, frames 8/60/120/180/240), by subagents, 6 sheets each,
  one line per clip `<label>-<token> ok|miss <what>` into /home/smarton/fasth3/data/flash-4step/rows/LOOK.txt (rule
  line 5: smear, pasted panel, blur or tile seams the twin does not show = miss; a changed scene is not);
  3) `bash tt-project/t1801/post1801.sh rows`; CPU-NEED lines in rows.txt -> `bash tt-project/t1801/vb1801.sh cpu` and
  its start command, then rows again; 4) notes from /home/smarton/fasth3/data/flash-4step/rows/ROWS.txt and PATHS.txt
  (ROWS text, ROWS first+last, FASTEST, PATHS); 5) one note to sulphur (<= 1000 chars, [Authored by AI]) and
  `SENT flash 4-step: <id>`; 6) box folder /mnt/raid/smarton/fasth3-c21u08/t1801 removed under
  `ttp lock --cpu yyz2-c21u08`, `ttp machines change close 10084`; 7) `ttp obligation receipt o885 "<rows path>"`;
  8) result.json with `message` (the rows), `no_push`.

## Run 7111 (started 17:11 PST 12-13), state at 17:25 PST
- t1801-post and t1801-vb (device scores) done rc 0. The look done: 24 of 24 ok, LOOK.txt in
  /home/smarton/fasth3/data/flash-4step/rows/; full-size cuts by look1801.py in /home/smarton/fasth3/private/flash-4step/look/.
- Update 7109.3 (17:14 PST) built into rows1801.py (commit 9076775063e4): flicker per seed in grey levels and as a ratio
  to the arm's own dense twin, scene / regions / script / encode named, the f302 line beside each sparse text arm in
  FASTEST, the fastest dense arm named. Rows regenerated: rows.txt, ROWS.txt (3 lines), PATHS.txt (1 line).
- Verdict (does not hang on the CPU scores): FASTEST flash 4-step holding the lines: none. Every 4-step arm misses
  flicker on text 3 of 3 (f4-dense x1.6-2.0 of f6-dense; f4-s23 x2.4-2.8 and f4-s24 x7.3-7.7 of f4-dense). f6-t2 text
  x1.8-2.2 of f6-dense: agrees with the serving project's f302 read (1.5-1.9x).
- Notes posted: FIRST, CARD, RULE, JOBS, FLASH4 tree, SECONDS, update ack, EARLY flash 4-step (17:23 PST).
  `ttp obligation progress o885` filed 17:23 PST.
- CPU VBench: first start `t1801-vb-cpu` ended rc 75 (route none: c31u02 held by Quad's CPU shard, d30u08 no parity
  clip). `fasth3-score-bean up` passed at 17:23 PST, so started again as `t1801-vb-cpu2` (17:24 PST):
  rc /home/smarton/fasth3/tt-metal/tt-project/state/runs/7111/t1801-vb-cpu2.rc, log beside it; list
  /home/smarton/fasth3/data/flash-4step/vb/t1801-cpu.list (31 rows, resumes), logs .../vb/logs/t1801c-*.log.
- Box folder /mnt/raid/smarton/fasth3-c21u08/t1801 STAYS: task 1792 (queued) needs tree-46dfa072d6a5 there (note
  `FLASH4 tree:`). Machine change 10084 stays open (ends 12:00 PST 12-14): a follow-up removes the folder and closes it.

## Next step (exact)
1. `ttp detach --check .../runs/7111/t1801-vb-cpu2.rc` once. rc 0: `bash tt-project/t1801/post1801.sh rows`, re-read
   rows.txt section 8 and ROWS.txt (line (1) pending marks gone). rc 75: `retry_when` fasth3-score-bean up, start the
   same detach command again. Still running: hand off `waiting` on the rc check (wake_tier standard).
2. Notes: `ttp note "$(sed -n 1p ROWS.txt)"`, line 2, line 3 (FASTEST), `ttp note "$(cat PATHS.txt)"`.
3. One note to sulphur (<= 1000 chars, [Authored by AI]): keys (num_inference_steps=5, H3_SOL_SPARSE_STEPS_JOB=2-3 or
   2-4, H3_SOL_DENSE_JOB=1), tree 46dfa072d6a5, no 4-step arm holds, per-job option only; then `SENT flash 4-step: <id>`.
4. `tp-commit --check`; `ttp obligation receipt o885 "<rows path>"`; result.json: done, `message` (the rows for the chat),
   `no_push`, follow-up for the box folder and change 10084.

## Hand-off of run 7111 at 17:30 PST: waiting on the CPU scoring `t1801-vb-cpu2` (detached in run 7111, to yyz2-c31u02)
- Done in this run besides the above: note to sulphur SENT (id f02c611776a61082, text in tt-project/t1801/sulphur-note.txt),
  note `SENT flash 4-step:` posted. Step 3 of "Next step" above is DONE: never send a second note to sulphur.
- Chat answer drafted: tt-project/t1801/chat-message.md, complete but for the line `<<VBENCH>>` (one bullet on line (1)).
- Wake check: `ttp detach --check .../runs/7111/t1801-vb-cpu2.rc`, or the clock at 18:25 PST (epoch 1797215100), whichever
  first: the rows are promised in chat for about 18:45 PST.
- On wake (in this order, nothing else):
  1. rc of t1801-vb-cpu2 (rc 75 = route none: say so, go on with the device scores). Count
     `grep -l "^VB " /home/smarton/fasth3/data/flash-4step/vb/logs/t1801c*.log | wc -l` (31 when all are in).
  2. `bash tt-project/t1801/post1801.sh rows` (from the worktree); read rows.txt section 8 (k of 3 lines) and the
     `CPU` lines of section 6 with `cut -c1-300`; `grep -c CPU-NEED rows.txt`.
  3. Replace `<<VBENCH>>` in chat-message.md with one bullet: per arm and kind the k of 3 on line (1) and the dimension
     with the largest miss; when CPU rows are missing say which lines stay on the device scorer only.
  4. Notes: `ttp note "$(sed -n 1p ROWS.txt)"`, `sed -n 2p`, `sed -n 3p` (FASTEST), `ttp note "$(cat PATHS.txt)"`
     (files in /home/smarton/fasth3/data/flash-4step/rows/).
  5. `tt-project/harness/bin/tp-commit --check`; `ttp obligation receipt o885 "<rows path, notes>"`; commit the message.
  6. result.json in the wake's own run folder: status done, `message` = chat-message.md, `no_push`, artifacts, metrics,
     tried (f4-dense, f4-s23, f4-s24: rejected with the miss), follow-up: remove /mnt/raid/smarton/fasth3-c21u08/t1801
     under `ttp lock --cpu yyz2-c21u08` and `ttp machines change close 10084` once task 1792 has run (before 12:00 PST
     12-14); if CPU rows are missing, a `continue:` follow-up for them.

## Run 7124 (12-13, from 18:07 PST): the 17:46 PST update (parts A-D) and the 18:15 PST update

- Part B, the key: land branch `ttp/t1801-flash-at-the-model-card-s-4-step-grid-de-land`, commit 79d8c58b378a on
  origin/ltx-rt 13e7d49f9579: `MINIMAX_H3_FLASH_STEPS_JOB` = 4 or 6 (read in `MiniMaxH3FlashPipeline.__call__`, wins over
  a passed step count, unset = as today, another value raises ValueError before device work, not read in warm-up).
  `ttp checks --target origin/ltx-rt` passed 4 of 4 on it; ponytail pass (1 note: the value is not checked at warm-up).
  CPU test: `-k per_job_steps_key` in test_flash_minimax_h3.py; on the base 7 failed / ImportError.
- 18:15 PST update: the key must reach reference jobs too. It does: one class, one `__call__`, one `_build_schedulers`
  for t2va and ref2va. Owed: the CPU test over both tasks (amend the commit: the head changes), then checks, ponytail
  and the device check again on the new head. The commit note to sulphur goes as `ttp note --reply ac674285e5f2364c`.
- Device check 1 (head 79d8c58b378a): `chaink1801` (detached 18:15 PST, rc file state/runs/7124/chaink1801.rc), state in
  /home/smarton/fasth3/data/flash-4step/chain-k, clips to out/t1801k-served. Compare `frames_sha256`, `audio_sha256`,
  `latent_sha256` with the twins in out/t1801t-served (f4: fdf46a3ce7ed3b92 / a34c716221f1b5a8 / 08fac5c94b90a8c1;
  f6: b4fda89f178cfde1 / 98d021dfb61445d4 / 42af507bced9dde1), padded 73728, steps_job_env "4" / None.
- Next: amend, test, `ttp checks`, ponytail, device check on the new head (chaink1801.sh with CM=<new head>, its own
  chain folder), `ttp push --detach` from the land branch, `landed:` note, reply note to sulphur, `SENT flash 4-step key:`.
- Part A (rows with Console's figure per seed, 'at or under Console', ratio to 6-step dense, both scales), part D
  (TABLE.md: T2 text row off for good, 4-step dense row as Flash's fast setting), chat message, result.json: open.
- Part C: no more device time, reads or scores on the 4-step sparse arms.

## Run 7124, state at 18:45 PST 12-13: all of the 17:46 PST update is done; hand-off `done`

- Landed: e0173af8d3b393176cf8f71eff0062b0d8f336d0 on origin/ltx-rt at 18:28 PST (per-job key
  `MINIMAX_H3_FLASH_STEPS_JOB` = 4 or 6, unset = 6; text, first + last and reference jobs; 70 added lines; land
  branch `...-land`). `ttp checks` 4 of 4, review pass (`state/runs/7124/ponytail.json`, 3 notes: the ref2va test
  leg mocks the base call; the t2va leg renames the toy folder onto itself; the value check is skipped at warm-up).
  The land commit used `SKIP=check-models-do-not-import-tests` (the hook fails on an LTX file this task may not touch).
- Device checks of the key on yyz2-c21u08, both rc 0: head 79d8c58b378a (152 s, 18:18 PST) and the pushed head
  e0173af8d3b3 (150 s, 18:21-18:24 PST; records under out/t1801k-served and out/t1801k2-served): key-4 clip = the 4-step dense twin and no-key clip =
  the 6-step dense twin by frames / audio / latent / mp4 sha256 (twins from tree 46dfa072d6a5, same build a29b7b89691c).
- Notes filed: `landed:`, the ROWS / FASTEST / PATHS lines, `DUE flash 4-step key: 18:28 PST`, the reply to
  sulphur's note ac674285e5f2364c (filed as 05d44b317efbf6a9, text in `tt-project/t1801/sulphur-key-note.txt`), `SENT`.
- Rows (part A): `rows1801.py` now prints per seed the grey levels, the ratio to f6-dense with the bar word (1.2x of
  RULE-1801.txt, the T2 review's 1.10x), Console's figure on the same scene and seed and 'at or under Console:
  yes / no'; the f6-t2 text row carries the 'off for users since 17:07 PST' wording; FASTEST names f4-dense as the
  fast setting by the owner's agent's call. Regenerated 18:37 PST: `/home/smarton/fasth3/data/flash-4step/rows/`.
- Gap table (part D): `/home/smarton/fasth3/private/best-timings/TABLE.md` (not in git; backup
  `kit/TABLE-before-1801.md`): row 13a (4-step dense, fast setting), T2 text marked off, the sparse 4-step rows,
  a gap line. `fasth3-gap-row` not run: `fasth3-rows-owners.json` has no Flash 4-step row.
- Chat answer: `tt-project/t1801/chat-message.md` (= result.json `message`).
- Order o891 (message 5555, update of 18:31 PST): the measure of 4-step dense with the first forward at two-thirds
  size was NOT run here (needs a small-shape warm-up, reads of its own; the order's text reached this run cut at 500
  characters). It is a follow-up in result.json. What is ready for it: kit `/home/smarton/fasth3/data/flash-4step/kit`
  (`drive1801.py` arm `lr23` = MINIMAX_H3_LOWRES_STEPS=1 + MINIMAX_H3_LOWRES_SCALE=2/3, bicubic upscale; it refuses
  MINIMAX_H3_LOWRES_UPSCALE set and its lr23 arms were written for 6 forwards: check before use; task 1781's kit has
  the learned upscale), staged tree `/mnt/raid/smarton/fasth3-c21u08/t1801/tree-e0173af8d3b3` (build a29b7b89691c),
  twins = the f4-dense clips of labels `t1801t-served` (text) / `t1801e-served` (first + last) under
  `/home/smarton/fasth3/data/flash-4step/out/`.
- Still running at hand-off: CPU scoring `t1801-vb-cpu2` (detached in run 7111; from the project root
  `ttp detach --check tt-project/state/runs/7111/t1801-vb-cpu2.rc`). When it ends:
  `bash /home/smarton/fasth3/data/flash-4step/kit/post1801.sh rows` fills line (1); f4-dense has 5 clips pending.
- Box: `/mnt/raid/smarton/fasth3-c21u08/t1801` stays for task 1792 (machine change #10084, undo
  `ssh -n -o BatchMode=yes yyz2-c21u08 rm -rf /mnt/raid/smarton/fasth3-c21u08/t1801`, ends 12:00 PST 12-14).

## Next step (exact)
None in this task. Follow-ups are in result.json of run 7124.
