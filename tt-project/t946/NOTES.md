# t946 notes (worker run 3413, 2026-11-28 PST)

Scope in force (coordinator updates): seeds 2-4 of the 10 s text cell, dense beside Sol at 10% kept with the
pooled term off (`H3_SOL_TAU=1.97 H3_SOL_POOLED=0`), one batched blx04 job; no image cell, no 6 s cell, no exabox.
Review #954's findings are fixed here (commit eba884821d5: stub test and env-parsing test cut; the lane notes'
docstrings were already in 29c13c35f12).

## State
- Branch ttp/t946-continue-missing-cells-of-900-10eros-max, head eba884821d5 = origin/ltx-rt 5cb1f0c2f2e + 5
  Python-only commits (the `H3_SOL_POOLED` switch, default on). No notes or drivers on the branch.
- Host tests (h3-host-tests.sh invocation) on the two Sol files: 46 passed (state/runs/3413/out/clip-1.log).
- Lane (opus, fresh context) on 5cb1f0c2f2e..eba884821d5: pass, one note (state/runs/3413/ponytail.json).
- `ttp checks --target origin/ltx-rt --detach`: result with `ttp checks --result tt-project/state/runs/3413`.
- Build of the worktree: log state/runs/3413/build946.log, marker tt-project/t946/build946.done (0 = good).
- Drivers: tt-project/t946/ (prep946.sh, run946.sh, chain946.sh, post946.sh; root commit 445824f86aa).
- Data: /home/smarton/fasth3/data/t946 (ledger entry #6543 on blx04).

## Next steps
1. build946.done = 0 -> `bash tt-project/t946/prep946.sh`.
2. `ttp note` the job plan (1 job expected, at most 3, under 10 box-minutes each), pre-submit checks, then
   `ttp detach chain946 --idle-ok "waits on the blx04 broker, then on scoring places" -- bash tt-project/t946/chain946.sh`.
3. chain946.done = 0 -> post946.sh runs by itself; read /home/smarton/fasth3/data/t946/post/final.txt, look at
   the sheet /home/smarton/fasth3/data/t946/sheet, give the 5-seed verdict (seeds 0, 1 are #900's clips).
4. Land the switch with `ttp push --detach` once checks pass. Default-on for the 10 s text cell: see DESIGN below.

## DESIGN finding for the default-on (10 s text cell alone)
- tau is a compile-time argument of the route program (sol_prepass.py `_route_program`, ct[4]) and pooled off is
  another program of the sparse op: a request with another (tau, pooled) needs its own pre-pass and its own trace.
- One t2va pipeline serves text and image requests; at 10 s both use rung 76800 and so the same Sol trace
  (`tracer_trace_key` = pad_to, tile map, step selector, dense step).
- So "text at 10 s on tau 1.97 without the pooled term, image at 10 s on the preset" needs a third trace at the
  largest rung: Sol variant (tau, pooled) in the trace key, pre-passes held per (rows, tau), route constants per
  variant, warm-up capturing both, and a device proof of a mixed sequence with no capture and with memory to spare.
  #933 (not landed) changes the same policy API and wants all traces of 12 shapes to coexist in one worker.

## State at 03:10 PST 11-28 (run 3413, hand-off `waiting`)
- Head eba884821d5 (review #954's fix): host tests 46 passed, opus lane pass, `ttp checks --target origin/ltx-rt` 4 passed.
- Push of the switch started 03:05 PST: marker `tt-project/state/pushes/t946-20261128-110542-229266.json`
  (`ttp push --result <marker> --pushed`). `landnote946.sh` (detached) posts the `landed:` note when it ends.
- blx04 job 048 (chain946 x.1) running since 03:04 PST: seeds 2-4 of dense, sol10np, sol22, one model load.
  Then post946.sh: `/home/smarton/fasth3/data/t946/postfast.done`, read-out `post/final.txt`, sheet `sheet/`.
- Wake check: `bash tt-project/t946/wait946.sh`.
- Next: report the push; read final.txt (timing, reconcile, audio after export, VBench) and the sheet images; 5-seed
  verdict for sol10np; gap line; o93 progress; note to sulphur; default-on = follow-up (design A, after #933 lands).

## Run 3455 (06:24-06:50 PST 11-28): read-out and hand-off

- Switch `H3_SOL_POOLED` is on ltx-rt (eba884821d5, 03:10 PST; review 961 passed).
- blx04 job 048 clean; read-out in /home/smarton/fasth3/data/t946/post/final.txt: dense 1777 ms a step, 15.92 s;
  sol22 (preset) 1240 ms sparse, 13.25 s; sol10np (tau 1.97, pooled off) 1128 ms sparse (1.58x), 12.70 s.
  VBench subject/background/imaging within spread on 5 seeds; audio after export 1.4 LU under dense (sol22 1.5).
  Look at seeds 2-4 crops and the seed 3 corner: no artifacts, seams or corner defect.
- Still running: chain946 (detached, run 3413) scores the motion_smoothness lines through fasth3-score; it rewrites
  final.txt and writes /home/smarton/fasth3/data/t946/post.done when it ends.
- Not done: default-on for the 10 s text cell. #960's 10 s default was not on ltx-rt at 06:28 PST. The setting cannot
  be a preset line: tau and the pooled term are fixed in a rung's Sol trace, and text, image and other lengths share
  rung 76800's one Sol trace. It needs the Sol variant (tau, pooled) in the trace key, pre-passes held per (rows, tau),
  the variant picked per request from the unchanged schedule, warm-up of both variants, and a device proof of a mixed
  sequence. Handed on as the `continue:` follow-up in run 3455's result.json (budget: about $16 of $50 left).
- fasth3-gap-row not run: the gain (0.55 s) is not in serving until the default lands.
