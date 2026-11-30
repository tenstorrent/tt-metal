# t1039: LCM sampler (order msg 1829, obligation o302, due 2026-11-30 10:00 PST)

Times in PST. Branch `ttp/t1039-lcm-sampler-for-10eros-max-v1-turbo-and-`. Result folder
`/home/smarton/fasth3/private/lcm-sampler/` (LCM.txt holds the tables, index.html the pairs), raw data
`/home/smarton/fasth3/data/t1039/`.

## State at 05:05 PST 11-30 (run folder `tt-project/state/runs/3783`): finished
- comfy-check: **yes**. Rule written first: `tt-project/t1039/RULES.txt` (never rewrite it).
- All four cells **keep Euler** (floor25 miss): v1t-8f 0.490/0.441, 7 of 12; v1t-6f 0.324/0.322, 2 of 4; mystic-8f
  0.434/0.460, 2 of 4; mystic-6f 0.395/0.359, 3 of 4 (gain 0.036 against 0.108). LCM.txt lines 1-7 are final.
- **Landed on ltx-rt 04:55 PST: `0447200545762321ce1fbd139bd5cc2b919c175c`**, the sampler as an opt-in switch only
  (`MINIMAX_H3_SAMPLER=euler|lcm`, Euler in every cell, no default changed; updates 03:32 and 04:06 PST).
  - Switch check on that commit: blx04 job 607, pass (unset = the measured Euler clip frame for frame, `=lcm` = the
    measured LCM clip frame for frame; `lcm-sampler/switch_044720054576.json`, `tt-project/t1039/chain1039s.results`).
  - Checks 4 of 4, lean lane pass (`runs/3783/ponytail.json`), review #1043 pass.
  - `landed:` note sent; note to sulphur `2da956f29c8ba4b1`. The land worktree is removed.
- Held, never pushed: the 8-forward default for the v1t file, `2c43806c270c` on local branch
  `ttp/t1039-held-v1t-8f-default` (patch `tt-project/t1039/commit2-v1t-8f-default.patch`; job 594 evidence in
  `chain1039d.results`). It lands only on the user's word: rebase onto the landed switch commit, a fresh default-path
  run, the lean lane.
- Shimmer facts (update 04:06 PST (f), message id 1848): `lcm-sampler/P90.txt` (+ `shimmer.jsonl`, `shimser.jsonl`,
  `luma.jsonl`), in LCM.txt and on the page; result notes 04:41 PST (v1t) and 04:52 PST (Mystic). Still-camera cases,
  so facts, not a verdict; the slow-camera renders are another task's.
- VBench: not run (update 04:35 PST: no default changes); `judge1039.py` has `VBENCH_NOT_RUN` for the C2 line.
  **Open:** the 4 `fasth3-score-exabox --list` drivers that `table1039` (run 3771) started still score clip after clip
  on blx04's 4 places (39 of 112 rows at 04:58 PST, nice 19): fasth3-score has no stop control, and the update forbids
  ending them by hand or by signal. `table1039.sh` waits on them and, when they end, reruns rule and page and sends
  one more `result:` note (its C2 line will read "not run"). `ttp detach --stop table1039` would end the whole group.

## Code
- On ltx-rt: `044720054576` (the three branch commits `8c6b0079adf1`, `fd5c6682578`, `92511d28a96` squashed; same tree
  under models/). Host suite: 270 passed, 1 skipped. The endpoints refusal has no test of its own.
- Review #1043's follow-up (not done here; a fresh branch from ltx-rt): refuse weights with PDD heads, test both
  refusals, raise before the step cache is allocated.
