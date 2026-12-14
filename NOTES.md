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

## Next step (exact)
1. Write chain1801.sh from /tmp/t1801-k/chain1779.sh (fetch with mp4 as /tmp/t1801-chain1781b.sh), killscan, commit.
2. `ttp machines change add yyz2-c21u08 ...` for the t1801 folder; note job count and box-minutes (2 jobs, ~12 min).
3. `ttp detach chain1801 --idle-ok "waits on the yyz2-c21u08 lock" -- bash tt-project/t1801/chain1801.sh`.
4. Note `FLASH4 tree: ...` for task 1792 once a job runs on the device.
5. Post kit from task 1781's scripts (worktree t1781/tt-project/t1781/): crf 23, flicker, background, luma, VBench
   (fasth3-score --device --list), audio, pairs, sheets; rows table; notes ROWS/FASTEST/PATHS; note to sulphur; SENT.
6. Remove the box folder, close the machine change; obligation o885 receipt; result.json with `message`.
