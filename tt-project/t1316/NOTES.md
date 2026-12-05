# Task 1316: per-clip cuts of the 10 s first+last-frame ErosMax stream clip (order o497, message ids 3131 and 3155)

Result folder: /home/smarton/fasth3/private/stream-cuts (LIST.txt = the ranked list from records, RULE-CUTS.txt = the
rule, written before any clip was opened and never rewritten; TABLE-CUTS.txt and the page come after the jobs).
Data folder: /home/smarton/fasth3/data/t1316 (ledger #7345): tree-1f60777b73a1, dit_cache, jit, frames, out/<label>.

## What runs
- Every arm runs ltx-rt's head 1f60777b73a1 on task 1140's build (worktrees/t1140-land, build e73131f2687c). Serving's
  tree is f08d45a1ebf1 (blx04 serves d38be857ad21 since 12-04 23:15 PST); 1f60777b73a1 adds the chunk-join fix of task
  1299 to it. The stream clip's switches are serving's (h3.py at aca13af82): H3_SOL_ATTN=0, qkv hifi2, agmm balanced,
  ff-up lofi, sdpa lofi, MINIMAX_H3_DYNAMIC_LENGTH=0; no per-request switch. Every clip is rendered with
  MINIMAX_H3_PROMPT_REUSE=0 (a stream sends a new prompt each clip: the text encode is paid every clip).
- Two jobs, because the Sol and decode-overlap switches are read at load and two loads do not fit one 600 s job:
  - job 1, label srv (plans/srv.plan, optional plans/srv.opt): as served 4 forwards (f4-eu), two passes 4 small + 1
    full (f4r1-2p), 3 small + 1 full (f3r1-2p), one pass at 3 forwards (f3-eu), the served arm again (-b, with its own
    warm-up -wb because the AdaLN tables hold 128 rows); optional 4 small + 2 full (f4r2-2p, the blur task's arm).
  - job 2, label sol (plans/sol.plan, optional plans/sol.opt): load with H3_SOL_ATTN=1 H3_SOL_TAU=1.13
    H3_SOL_DENSE_STEPS=3 H3_VAE_TILE_OVERLAP=32. Arms: d (all 4 forwards dense = the overlap-32 cut alone), s2 (ddss),
    s3 (ddds), f4r1-2p (the stack: two passes + overlap 32; its forwards are all dense), optional s1 (dsss), f3r1-2p.
- Seeds 44 and 42 per arm; the first clip of each block (-w) is a warm-up: timed but not kept as frames.
- Scripts: run1316.sh (the job), drive_t1316.py (the driver), chain1316.sh (one named job with a resume),
  blx04-submit.sh (lint, users-first check, the locked submit), prep1316.sh (the staging), fasth3_ab.py (the table).

## Log (PST)
