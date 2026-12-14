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
