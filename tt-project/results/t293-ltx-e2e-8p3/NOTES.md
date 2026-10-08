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

## Status 2026-10-08 ~19:10 UTC (run 1165)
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
