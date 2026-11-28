# t821 notes (tasks #821 and #822, one branch: ttp/t821-lightx2v-sol-d2-10-s-rows-and-vbench-ver)

State at 16:35 PST 11-27 (run 3213).

## Done
- LightX2V Sol d2 rows at 6 s and 10 s, the full-size look on 20 pairs, audio after sulphur's export, the grid check:
  sheet /home/smarton/fasth3/private/sol-lightx2v-sheet/index.html, numbers in tt-project/t772/RESULTS.md ("Task 821").
- 6 s VBench: all 8 rows within spread (/home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f158.d2.txt).
- #822 code on the branch: 08faf0b67c0 (run-time packed length), d6365b59f89 (presets), 6c2990900b6 (warm-up fix),
  a5dea291900 (merge of origin/ltx-rt). Host tests: 92 passed.
- LightX2V default-on prepared but NOT on the branch: commit 2575491c196 (detached, scratch worktree
  /home/smarton/fasth3/data/t821/head0, parent a5dea291900). 116 host tests pass with it. Cherry-pick it onto the
  branch only if the 10 s VBench verdict passes; else leave it out and hand off the default as open.

## Running (detached from run 3213)
- chain821: device chain for #822 (5 broker jobs: after, before, preset, presethf, unit). Log tt-project/t821/chain821.log,
  results tt-project/t821/chain821.results and /home/smarton/fasth3/data/t821/out/<key>/results.jsonl; ends by writing
  tt-project/t821/chain821.done. First job 893 submitted 16:23 PST. A reboot: relaunch
  `ttp detach chain821 --idle-ok "waits on the blx04 broker" -- bash tt-project/t821/chain821.sh` (it adopts its jobs).
- vb243loc: 10 s VBench on one blx04 scoring place (tt-project/t821/vblocal821.sh): 20 clips x 3 fast dimensions, then
  20 x motion_smoothness. Logs /home/smarton/fasth3/data/t821/vb/{fast,motion}/. Partial verdict any time:
  `python_env/bin/python -I tt-project/t821/vbpart821.py /home/smarton/fasth3/data/t821/vb`.
- vb243x821: the same scoring on exabox (Slurm jobs 242129, 242130 on bh-glx-120-a06u08, pending since 15:25 PST behind
  other users' allocations). Whichever route finishes first is used; stop the other.

## Next
1. Chain done: read results, run the offline compares (dense bit-identity before/after/#772; preset clips against the
   t828 sheet clips) through fasth3-cpu, fill #822's cells.
2. 10 s VBench in on all 4 verdict dimensions: decide LightX2V's default; cherry-pick 2575491c196 if it passes;
   rebuild the sheet page (sheet821.py page); update RESULTS.md; reply to sulphur (ttp note --reply f47e6425cc89b203).
3. ttp checks --target origin/ltx-rt, the opus review lane, ttp slop, remove the scratch worktrees, hand off.
