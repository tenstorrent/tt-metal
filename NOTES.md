# t188 notes

Code commit: ad1e9269471 (code only, host tests pass). Changes:
- LTX_LATENT_STATS now defaults to 0 (opt in with =1).
- Per-step trace replays and the Euler tail no longer block (tracer_blocking_execution=False).
  LTX_STEP_SYNC=1 brings back the blocking. Without it, step logs say ENQUEUE_MS, not STEP_MS.
- S1->S2 transition replay is non-blocking unless LTX_STEP_SYNC=1.
- New log line "S1->S2 hand-off: X ms [stats, upsampler prep, upsample]".

Device run not done yet. On 2026-10-07: blx01 ssh "No route to host", blx03 ssh timeout,
g15blx02 paused. Exabox needs the Mac tunnel.

Next step (blx01, all under /var/tmp/fasth3):
1. mkdir /var/tmp/fasth3/t188/{files,tree,res}. Build tree like tt-project/t171/mkoverlay.sh: a hardlinked copy of
   /var/tmp/fasth3/t171/tree (t48 f6b806516cc). Replace pipeline_ltx_distilled.py and ltx_euler.py with copies
   (not hardlinks) of the files from ad1e9269471.
2. run_cfg.sh as in t171, env: LTX_FRESH_PROMPTS=0 LTX_E2E_SEEDS=0,1,2,3,4 LTX_E2E_EXTRA_REPLAYS=0, PYTEST_S about 230.
3. Check health (tt-device-mcp status; queue), then tt-device-mcp run-bg ... -w /var/tmp/fasth3/t48
   -e /var/tmp/fasth3/t159/env.yaml -t 240.
4. Compare: cmp seeds 0-4 against tt-project/data/g15/ref_t48_f6b8/seed*.mp4. Reference warm E2E is
   5.719 5.666 5.669 5.619 5.683 (mean 5.671). Its S1 steps take about 260 ms and its S2 steps about 716 ms.
5. If outputs are identical and E2E is faster: cherry-pick ad1e9269471 onto a -land branch from
   origin/ttp/t48-ltx25-integrated, then ttp push --detach.

## 2026-10-07 run 2
blx01 is reachable as `blx01` (not g14blx01). Overlay built at /var/tmp/fasth3/t188/tree (py ad1e9269471).
blx01 broker job 732 submitted (-t 240): run_cfg.sh s5, seeds 0-4, results /var/tmp/fasth3/t188/res/s5.
Next: on T188_EXIT in res/s5/run.log, cmp mp4s vs ref_t48_f6b8, compare E2E, land if identical+faster.

## 2026-10-07 run 3
Job 732 killed by the broker: blx01 tray 4 (chips 16-23, PCIe c1-c8) left the bus at ~05:02:21 UTC, our job,
during S2 (after S1 finished; gen#0 was done, E2E 33.2 s cold). Not a code failure: the box power-cycled for the
same tray at ~04:52 UTC just before, and tray chips 16-23 also dropped in jobs 625/640. Only gen#0 mp4 written.
Drop 1 of this config on blx01. Next: when tmp/t188/blx01_ready.sh exits 0, resubmit the same job once
(cmd in job 732: bash /var/tmp/fasth3/t188/run_cfg.sh s5 LTX_FRESH_PROMPTS=0 LTX_E2E_SEEDS=0,1,2,3,4
LTX_E2E_EXTRA_REPLAYS=0 PYTEST_S=230; -w /var/tmp/fasth3/t48 -e /var/tmp/fasth3/t159/env.yaml -t 240;
clear res/s5 first). If it drops again: skip blx01, use blx03 runner (needs overlay there) or exabox.

## 2026-10-07 run 4
blx01 recovered (hold ended 22:35 PDT). Resubmitted as broker job 755 (same cmd, -t 240), res/s5 cleared.
Next: when job 755 ends, check res/s5/run.log for T188_EXIT; cmp seeds vs ref_t48_f6b8; compare E2E; land if identical+faster.
If 755 drops: 2nd drop on blx01 -> skip blx01, move to blx03 runner or exabox.

## 2026-10-07 run 5: result
blx01 job 755 completed (exit 0, 161.6 s, 0 JIT compiles). Files _1.._5 = seeds 0-4 (_0 = cold gen of seed 0).
Identity: all 5 mp4s md5-identical to ref_t48_f6b8 seed0-4 (cold _0 also identical to seed0).
Warm E2E: 5.534 5.487 5.551 5.514 5.514, mean 5.520 s vs ref 5.671 s (same box, blx01): -151 ms (-2.7%).
gen#5 split: S1 (incl. hand-off) 2.087 s vs ref 2.246 s (-159 ms); S2 2.657 vs 2.676 s; VAE 0.50-0.53 s both.
S1->S2 hand-off: 133-146 ms, all upsample (stats 0.0, prep 0.0).
Next: land ad1e9269471 on ttp/t48-ltx25-integrated via t188-land branch + ttp push --detach.
