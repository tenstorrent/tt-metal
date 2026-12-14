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
