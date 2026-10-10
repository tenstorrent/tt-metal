# t293: back-to-back LTX e2e at 8+3 on 4x8, t48 best vs origin/main

## Plan
- Test (both arms, unmodified): `models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled -k bh_4x8sp1tp0_ring`,
  LTX-2.3 22B distilled 1.1, 1088x1920, 145 f, seed 10, traced, RUN_VBENCH=0 RUN_CLIP=0. Script: run293.sh best|main.
- BEST: t48 tip 9e20d905481 Python (archive in t293/t48tree) on t48 build bf7db12a149. Tip's only changes since #283's
  tree (5e4e0cd643a) are DiffVAE / neighborhood_sdpa, unused here. Production defaults = bf16, gate fold on (#283 job 077,
  4.67 s at 8+2). bf8 not picked: 4.62 vs 4.67 s is noise, its quality was never accepted, and it needs two non-default
  env overrides (fold off, bf16 activations). 8+3 via LTX_S2_SIGMAS=0.909375,0.725,0.421875,0.0 (t48 default is 2 steps).
  Needs the warm bf16 DiT cache /var/tmp/fasth3/t220/cache/dit-ltx23 (fold-on cold save fails, #283 job 060).
  Warm table = gen #1 (pure replay, default prompt).
- MAIN: origin/main b3e88960ac7 (2026-10-08 17:54 UTC), lean build in /var/tmp/fasth3/t293/main (setup293.sh), t48 venv
  reused via PYTHONPATH. Main default is already 8+3. TT_DIT_CACHE_DIR unset: loads from the checkpoint, no new DiT
  cache. Cold JIT cache in t293/jit-main. Warm table = gen #2 (pure replay; main's test fixes the gen #2 prompt to
  STEADY_STATE_REPLAY_LTX_PROMPT, t48 replays the default prompt; prompt text only affects the encoder row).
- Order: main prewarm job (fills JIT cache; may time out, that is fine), then BEST timed, then MAIN timed, back to back.
  -t 600 each (unmeasured at 8+3; #283's jobs took ~170-250 s).

## Status 2026-10-08 18:56 UTC (run 1165)
- blx03 (g14blx03): ssh "No route to host" (also down in run 1136, ~15:00 UTC). No blx03.READY marker.
- blx01 (g15blx01): ssh "Connection refused" (likely rebooting). Has the full #283 setup (t48 build, venv, LTX-2.3 ckpt,
  Gemma, warm bf16 DiT cache), so the test runs there as soon as it is back. Box switch from blx03 -> blx01 is a
  judgment call: blx03 has been down for hours and has no LTX-2.3 setup (#291/#292).
- g15blx02 ruled out: project /home footprint is 99/100 GB; LTX-2.3 weights + DiT cache + main build do not fit.

## Next step
When blx01 answers ssh: check df / and du /var/tmp/fasth3 (limit 150 GB; main build adds ~10 GB, deleted at the end),
check the dit-ltx23 cache and models/ symlinks are present, copy run293.sh/setup293.sh to /var/tmp/fasth3/t293 (tmp name + mv),
start `setsid nohup bash setup293.sh 9e20d905481 <origin/main sha> > setup.log 2>&1 &`, then submit the jobs above
through blx01's broker after its health check (`tt-device-mcp status`), polling job status in-run.
Cleanup at end: rm -rf t293/{main,jit-main,t48tree,tmp,out_*} (keep logs + stills here); `git -C t48 worktree prune`.

## Status 2026-10-08 19:15 UTC (run 1173)
- blx01 came up at ~19:05 (uptime 4 min, load 239), then went "Connection timed out" and "No route to host" again by 19:13.
  blx03 still "No route to host". Nothing submitted, nothing written on either box.
- Run 1171 (19:08) saw blx01 root fs 54% (416G free), /var/tmp/fasth3 at 159 GB (cap 150 GB). Dirs: cache diffvae home
  models t159 t208 t209 t220 t272 t275 t283 t284 t286 t289 t48 tmp uvboot.
- origin/main is now c398f2b6178 (not b3e88960ac7): fetch and use the current origin/main tip at setup time.
- Disk decision (judgment call): free room by deleting scratch of FINISHED project tasks only: t159, t208, t209, t289,
  tmp, and t283 output dirs (keep t283 logs/stills if small). Measure with du first; target <= ~135 GB before the
  main build (+~10 GB) and JIT cache. Keep t220/cache/dit-ltx23 (best arm needs it), cache/dit-h3hf + t284 + t286 (#286
  queued), t272/t275 (blocked, on hold, ~3 GB each), t48 (build), models, home, uvboot, diffvae unless du shows it big
  and only used by on-hold tasks.
- CONFLICT: queued #290 deletes t220/cache/dit-ltx23 after #286. It must not run before #293's best arm finishes.

## Status 2026-10-08 19:35 UTC (run 1187)
- Box: blx01 (blx03 still "No route to host"). blx01 broker recovered 12:25 PT (job 114 hold ended, ready); ltx-host job 115 running.
- Disk: deleted t220/cache/dit-ltx23/ltx-2.3-22b-distilled-1.1.q-all_bf8_lofi (45 GB, project-made by #283, bf8 quality
  never accepted, no open task uses it; #290 deletes the whole dit-ltx23 later anyway). /var/tmp/fasth3 158 -> 115 GB.
- BEST is now t48 tip f6547442b30 (#295 restored the 3-step S2 default), so run293.sh no longer sets LTX_S2_SIGMAS.
- MAIN is origin/main 80b1cd689d0 (2026-10-08 18:20 UTC).
- Setup started 19:31 UTC: `setsid nohup bash setup293.sh f6547442b30 80b1cd689d0` in /var/tmp/fasth3/t293 (log setup.log, rc in setup.rc).
- Next: when setup.rc = 0, submit main prewarm (JIT), then BEST timed, then MAIN timed, via blx01 broker, -t 600, one at a time.
- 19:37 UTC: prewarm293.sh started on blx01 (setsid). It waits for setup.rc, then queues ONE main prewarm job via
  `tt-device-mcp run-bg -w /var/tmp/fasth3/t293 -t 600 "bash run293.sh main"`; job id -> t293/prewarm.jobid (or prewarm.err).
- Next wake: read prewarm.jobid, `tt-device-mcp status -j <id>` until done (log tail: did gen #0 finish in 600 s?).
  Then submit BEST (`bash run293.sh best`), poll to done, then MAIN (`bash run293.sh main`), poll, grab both warm tables
  from out_<arm>/run.log, stills via ffmpeg, then cleanup (main, jit-main, t48tree, tmp, out_* videos after copying).

## Status 2026-10-08 20:30 UTC (run 1205)
- blx01 rebooted ~19:5x-20:22 UTC (uptime 5 min at 20:27). Setup had finished before it: setup.rc=0, main build
  80b1cd689d0 (6.8G) and t48tree f6547442b30 in place. The 19:37 prewarm submit was refused by the broker ('Python env
  not found'); prewarm.jobid '3' was junk from that error. No t293 job ever ran before this run.
- Main test id is '4x8sp1tp0nl2_ring_is_fsdp0' (t301 found this); run293.sh's main arm used the ltx-rt id and would
  have deselected everything. Fixed. run293.sh now runs pytest under setsid with an EXIT/TERM trap killing the group
  (update rule after job 086). Submit with -e env.yaml (PYTHON_ENV_DIR = t48 venv).
- MAIN arm (judgment call): reuse t301's job 126 = origin/main 80b1cd689d0 (t293's own main build), the unmodified test,
  8+3 default, bf16, seed 10, same box, 4x8sp1tp0nl2_ring_is_fsdp0, RUN_VBENCH=0 RUN_CLIP=0, cold JIT -> warm table is
  gen #2. Identical to what run293.sh main would run; a second main run would only spend ~400 s more on a shared box.
  Log: /var/tmp/fasth3/t301/out_main/run.log. If 126 fails or drops, run `run293.sh main` here right after BEST.
- BEST arm: broker job 145 (blx01), queued 20:28:25 UTC directly behind 126 -> back to back with MAIN.
  `tt-device-mcp run-bg 'bash /var/tmp/fasth3/t293/run293.sh best' -w /var/tmp/fasth3/t293 -e .../env.yaml -t 600`.
  Log /var/tmp/fasth3/t293/out_best/run.log; warm table = gen #1.
- Next: when 145 is done, quote gen #2 table from t301/out_main/run.log and gen #1 table from t293/out_best/run.log,
  stills via ffmpeg from both mp4s, check no leftover processes, cleanup (t293/main only after t301 is done with it: t301
  uses it for its main arm; t48tree, tmp, out_best videos after copying stills).

## Status 2026-10-08 20:55 UTC (run 1208, after g15blx02 reboot 20:42)
- Job 126 (t301 main, 80b1cd689d0): timed out at 595 s (exit 120). Device open 20:26, weights from checkpoint until
  pipeline init 20:29:25, then cold JIT compile of the warmup until the cap. No timing table. Not a drop.
- Job 145 (t293 best, f6547442b30): failed at 101 s: the bf16 transformer cache under t220/cache/dit-ltx23 is gone
  (transformer/ empty; key c40269372929a never existed), and the fold-on cold save raises 'parameter has no data'
  (same as #283 job 060). Not a drop. Fix: best arm now runs with TT_DIT_CACHE_DIR unset (loads from the checkpoint,
  writes nothing), same as main. Judgment call: no new 24 GB cache, and both arms load weights the same way.
- Main JIT: t293/jit-main = reflink copy of t301/jit-main (4.5 GB, same build, warmed by 126).
- blx01 rebooted again ~20:42 (13:41 PT reboot job 152): 31/32 chips in sysfs, broker HELD (degraded), ltx-host 146 queued.
  Not our job's drop (no project job running). blx03 still "No route to host".
- Next (when blx01 broker is out of HELD): submit MAIN then BEST via `tt-device-mcp run-bg 'bash /var/tmp/fasth3/t293/run293.sh <arm>'
  -w /var/tmp/fasth3/t293 -e /var/tmp/fasth3/t293/env.yaml -t 600`. If MAIN times out again (JIT still cold), rerun MAIN right after BEST.

## Status 2026-10-10 04:42 UTC (run 1277)
- blx03: up, broker active, but its serial runner is busy with #286 jobs and it has no LTX-2.3 checkpoint/builds. Not used.
- blx01: broker up (not HELD), 32 chips, but still AICLK clamped at 900 MHz (UMD warnings in t313 job 363 at 03:57 UTC).
  Judgment call: run the pair now on blx01 clamped; both arms see the same clamp, so the delta is fair, absolute numbers
  are relative only. Unclamped main reference from #305: job 214 Total 6.19 s (main 80b1cd689d0, 1350 MHz).
- run293.sh: added blx01 disk guards (device-lint), pytest --timeout 540 for broker -t 570. Lint passed for both arms.
- Queued 04:41:58 UTC behind ltx-host 366: job 367 = MAIN (80b1cd689d0, t293/main, JIT t293/jit-main from job 126),
  job 368 = BEST (f6547442b30 Python on t48 build, JIT cache/tt-metal-cache, warm from #313).
  `tt-device-mcp run-bg 'bash /var/tmp/fasth3/t293/run293.sh <arm>' -w /var/tmp/fasth3/t293 -e /var/tmp/fasth3/t293/env.yaml -t 570`
- Next: when both are done, read out_main/run.log (gen #2 table) and out_best/run.log (gen #1 table), check AICLK lines,
  stills via ffmpeg, no leftover processes. If MAIN timed out (JIT still cold), resubmit MAIN once right after (JIT now warmer).
  Cleanup: t293/{main,jit-main,t48tree,tmp} and videos after copying stills/logs.

## Status 2026-10-10 05:01 UTC (run 1282)
- Job 367 MAIN (80b1cd689d0): FAILED, pytest-timeout 540 s, still JIT-compiling in warmup audio decode (227 kernel
  compiles; warmup s1/s2 done 04:49:53). Not a hang, not a drop. Log overwritten by 370; broker log copied to
  t293/keep_367_broker.log.
- Job 368 BEST (f6547442b30, build bf7db12a149): PASSED, 8+3 confirmed (Step x/8, Step x/3). Warm table (gen #1):
  Total 5.55 s (S1 1.99, S2 2.34, VAE 0.51, audio 0.37, enc 0.19, upsample 0.14). Saved in best_368_table_raw.txt
  and blx01 t293/keep_368/ (run.log, mp4, json).
- CLOCK MISMATCH: 368's log has 0 AICLK clamp warnings; 367 (04:42) and 370 (05:00) have 32 (900 MHz). Same build
  warned at 03:57 (t313 job 363, 7.32 s). So 368 likely ran at full clock, the clamp is intermittent.
- Queued: job 370 MAIN (05:00, -t 570, JIT warmer now) then job 371 BEST right behind it.
- Next: read 370 out_main/run.log (warm table) and 371 out_best/run.log; count AICLK warnings in each
  (`grep -ci aiclk`). Headline = the back-to-back pair whose clock state matches (370+371 if both clamped).
  368 (unclamped) vs #305 job 214 main unclamped 6.19 s is a secondary reference. Then stills, leftover check, cleanup.

## Result 2026-10-10 05:20 UTC (run 1283) — DONE
Headline pair, blx01 (g15blx01), back to back, both 900 MHz AICLK-clamped (32 UMD clamp warnings in each log), 8+3, 1088x1920x145:
- MAIN job 370: origin/main 80b1cd689d0, unmodified test (md5 0ee93e51...), test id 4x8sp1tp0nl2_ring_is_fsdp0. PASSED 501 s.
  Warm gen #2 (pure replay) Total 8.37 s (enc 0.51, S1 2.93, ups 0.15, S2 3.36, VAE 0.94, audio 0.48). gen #1: 10.68 s.
- BEST job 371: t48 f6547442b30 (build bf7db12a149), production bf16 defaults, test id bh_4x8sp1tp0_ring. PASSED 275 s.
  Warm gen #1 (pure replay) Total 7.33 s (enc 0.25, S1 2.79, ups 0.18, S2 3.04, VAE 0.60, audio 0.47).
- Delta: -1.04 s (-12.4%) at 900 MHz. Relative only. Unclamped: best 368 5.55 s vs main #305 job 214 6.19 s (-0.64 s), different runs.
- Caveat: the two standard tests use different prompts (main: 3 fixed prompts per gen; t48: one prompt, seed 10). Shapes are equal,
  so denoise/VAE/audio times do not depend on prompt; encoder may differ slightly.
- Tables verbatim: tables_370_371_raw.txt. Artifacts (gitignored): tt-project/artifacts/t293_ltx_e2e_8p3/.
- No drops. No leftover processes. blx01 /var/tmp/fasth3/t293 deleted (13 GB); / at 51%.
