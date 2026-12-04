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
- Data: /home/smarton/fasth3/data/t1288 (out/, tmp/); inputs read in place from /home/smarton/fasth3/data/t1275
  (tree-51a4e808fa4c, tree-main-ef845e9eb28a, dit_cache, dit_cache-main, jit, jit-main, frames, cases.json).
- Job A: run1288.sh <ltx-rt> lxa 570 fa-d,mp-d  (fa-d = 1344x768 x 124, mp-d = 1152x640 x 158; lxa load line).
- Job B: run1288.sh <ltx-rt> twin 570 fp-d      (job 540's request, with stage saves).
- Job C: runm1288.sh <main> 570                 (job 514's request, with the same stage saves).
- chain1288.sh submits A, rows + `ttp note "size: ..."`, B, C, then post1288.sh (compare, page, table).
