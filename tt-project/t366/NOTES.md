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
