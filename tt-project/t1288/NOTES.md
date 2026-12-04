# Task 1288 notes (read this file alone after a compact)

Task: LightX2V reference clip of ex4 on base H3. Part A: 1344x768 x 124 (a) and 1152x640 x 158 (b) on ltx-rt
51a4e808fa4c, level by rule 2 of task 1275. Part B: job 540's request (ltx-rt set like main) and job 514's (main
ef845e9eb28a) with per-stage saves; first stage that parts. Reads and drivers only, nothing pushed (no_push).
Limits: 3 blx04 jobs, 30 box-minutes, 600 s preemptable each. Order o413: `ttp obligation progress o413 "<evidence>"`
every 2 h, `ttp obligation receipt o413 "<evidence>"` once the deliverable is checked.

## State
- 2026-12-03 18:29 PST: RULE-SIZE.txt written (sha256 8f83ea62adcf...), copy at
  /home/smarton/fasth3/private/lx-ref-dark/size/RULE-SIZE.txt. No job submitted before it.

## Plan
- Data: /home/smarton/fasth3/data/t1288 (out/, tmp/); ledger entry #7249 on blx04 (undo: rm -rf that folder).
  ltx-rt inputs read in place from /home/smarton/fasth3/data/t1275 (tree-51a4e808fa4c, dit_cache, jit, frames,
  cases.json); main's from /home/smarton/fasth3/data/t1257 (tree-main-ef845e9eb28a, jit-main, dit_cache-main).
- Job A: run1288.sh <ltx-rt> lxa 570 ap-d,mp-d  (ap-d = 1344x768 x 124, mp-d = 1152x640 x 158; lxa load line of
  job 477, shifts 12 / 3; mp-d uses case ex4's own pictures and the pipeline's 'match' resize).
- Job B: run1288.sh <ltx-rt> twin 570 fp-d      (job 540's request, with stage saves).
- Job C: runm1288.sh <main> 570                 (job 514's request, with the same stage saves).
- chain1288.sh (ttp detach chain1288) submits A, runs rowsA1288.sh (rows + `ttp note "size: ..."` + the section
  'Job A rows' below), then B, C, then post1288.sh (compare cmp1288.py, exports, page, table). One submit per job.
  State: chain1288.results (one line per event), chain1288.done (rc), chain1288.ran (job ids), chain1288.log.
- Stage saves: <out>/twin/twin-fp-d-s44.st-<k>.npy and <out>/main-fp-d/main-fp-d-s44.st-<k>.npy
  (k: noise-*, enc-*, in-*, prompt, dev0-*, fwd1..4-video/audio); record json key "stages".
- Files: make1288.py generates drive_t1288.py, drive_main1288.py, run1288.sh, runm1288.sh from 1275's/1257's.
  rows1288.py (level rows), rowsA1288.sh, cmp1288.py (stage compare), post1288.sh (end of chain).
- After the chain: read chain1288.results, 'Job A rows' here, /home/smarton/fasth3/data/t1288/out/cmp/stages.txt,
  the page /home/smarton/fasth3/private/lx-ref-dark/size/index.html and TABLE-SIZE.txt; if a stage parts read both
  trees' code for what feeds it (file:line), then the hand-off (SZ-V, SZ-R, SZ-A, ST-V, ST-W, SZ-J, SZ-P, SZ-X)
  and `ttp obligation receipt o413`.
