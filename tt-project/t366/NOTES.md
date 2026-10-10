# t366: standard LTX-2.5 e2e confirm of the #365 fused YUV default (d2c3d298f96), blx01

State at 2026-10-10 12:57 PDT (run 1418):
- Commit: d2c3d298f96 exactly (not t48 head dad2d7a90cc, which adds a conv3d T_out_block change that would mix into
  the decode delta).
- Baseline choice: t333 job 388 (blx01, 900 MHz clamp, decode 0.70 s) ran f6547442b30 with the 2.3 conv VAE swap and
  lacks the #362/conv3d commits, so it is not a clean "before". The driver therefore runs the old default as its own
  arm at the same commit: y0 = LTX_FUSE_YUV_OUTPUT=0, y1 = default (fused). Both unmodified standard test.
- blx01 driver drv366.sh (started 19:53 UTC via `ttp detach --remote g15blx01 ... drv366b`; the first launch drv366
  failed at the bundle fetch, fixed): worktree /var/tmp/fasth3/t366/b + Release build (build.log), then broker
  jobs -t 570, one at a time: w (fused, cold JIT fill; may hit pytest timeout 540), y0, y1. Marker drv366.done;
  log drv366.log; per job run_<tag>_job<id>.log; outputs out_<tag>/ (mp4 + t=3 s png).
- Lint: device-lint.sh g15blx01 --timeout 570 --cold 570: rc 0.
- retry_when: ttp detach --check --host g15blx01 /var/tmp/fasth3/t366/drv366b

Side effects (code read of d2c3d298f96):
- pipeline_ltx.py:_warmup_decode picks output_type="yuv" when decoder.fuse_yuv_output, so with the new default the
  warm-up decode compiles/captures the fused yuv path (before: "float"). Confirm in the log: warm-up yuv shape.
- vae_ltx.py forward: the fused branch returns a plain ndarray and never reads defer_yuv; LTX_AUDIO_OVERLAP=1 (opt-in,
  off in the standard run) therefore gets no deferred host assembly on the fused path. video.py _encode_video handles
  both (hasattr result), so no crash, only no overlap.

Next on wake: read drv366.done + drv366.log; for each job quote timing table verbatim, VAE decode y0 vs y1, md5 of
mp4s (y0 vs y1 identical?), copy logs/mp4/png to tt-project/t366/results, then delete /var/tmp/fasth3/t366
(git -C /var/tmp/fasth3/t48 worktree remove --force t366/b; rm -rf t366).

## Run 1430 (2026-10-10 13:31 PDT)
- Job 483 (w, fused, cold JIT): pytest-timeout 540 s in warmup stage 2 (JIT cache 0/2741 hits, stage-1 step 1 took
  95 s compiling). T366_EXIT=1 at 20:07:45Z, before the drop. Our own cold-JIT timeout, not the drop. JIT cache t366/jit
  now 4 GB (partial).
- Drop: blx01 chip 14 left the PCIe bus at about 20:08Z, right after 483 ended (the broker named chip 14
  (bridge-reset 486/488/490); the trays relay said chip 11). Health gates 489/491 failed, BMC reboot 492 at 20:25Z, device
  recovered: startup 494 (32/32 ARC), health-gate 497 ok, fabric-check 498 ok, hold 499 ended 20:29:50Z. Whose job:
  ours (483) had just ended. The broker kept the queued job 487 (y0) and started it at 20:29:50Z, so it was not
  resubmitted. drv366b died in the reboot.
- drv366c (ttp detach --remote g15blx01, pid 13358, 20:30:54Z) adopts 487 (y0), then y1. An arm without T366_EXIT=0
  is rerun once. Marker t366/drv366c.done; mp4/png copied to keep_<tag>_job<id>/.
- retry_when: ttp detach --check --host g15blx01 /var/tmp/fasth3/t366/drv366c

## Run 1432 (2026-10-10 14:10 PDT): result, task done
- drv366c ran to the end before the 13:45 PDT update reached me: 487 (y0) broker timeout at 575 s, then 504 (y0 rerun,
  T366_EXIT=0) and 510 (y1 fused default, T366_EXIT=0). 504 could not be withdrawn: it ran 20:51-20:56Z. 510 was
  submitted by the detached driver at 20:56:49Z, after the update (no live session to stop it). No drop after 504 or
  510: fabric-check 511 passed between them and ltx-host job 512 runs normally after 510.
- Why 487 ran past 575 s: cold JIT, not a hang. 483 died at the stage-2 warm-up, so 487 compiled everything after
  that: warm-up took 399.8 s (audio-decode eager warm-up alone 20:35:31->20:38:58, 207 s), on top of ~100 s weight
  load; the broker killed it at 575 s right after warm-up ended (20:39:08). 487 was y0 (unfused), so the fused path
  was not involved. Warm runs (JIT 99.6-99.8% hits): warm-up 124-126 s, process wall 290 s (504) / 319 s (510),
  about half of -t 570. Both drops (20:08Z, 20:40Z) followed a job that was killed by a timeout; the two clean exits
  (504, 510) had none.
- Warm gen#1 VAE decode (table): y0 0.55 s, y1 0.51 s (-0.04 s, -7%); gen#0: 1.76 s vs 0.50 s. 900 MHz clamp,
  relative only. Total gen#1 7.28 vs 7.26 s.
- Output: all four mp4s (y0/y1, gen 0/1) md5 1340be4d394e1a37575d6cc275a4a113, t=3 s stills byte-identical.
- Side effects: warm-up decode uses yuv on the fused path: in 510 the yuv kernels compile at 21:02:36, inside the
  warm-up (done 21:03:02); in 504 (y0, warm-up float) they compile at 20:55:56, during gen#0, which is why y0 gen#0
  decode is 1.76 s. defer_yuv: the fused branch of vae_ltx.py forward returns before the code that reads defer_yuv,
  so LTX_AUDIO_OVERLAP=1 gets no deferred host assembly there (code read; overlap is off in the standard run).
- Broker job 507 (a galaxy reset, owner smarton, 20:49:46Z) did not come from t366 scripts (none issue a reset).
- Kept: results/ (y1_job510.mp4, stills, logs 504/510, gz 483/487, drv366.log). blx01 /var/tmp/fasth3/t366 and its
  worktree deleted (6.2 GB JIT cache included).
