# t339 notes (conv VAE lever 4: residual add in the conv3d epilogue)

## Result (blx01 broker job 390, 07:23-07:27 UTC, no drops)
- Unit: residual C_in=128 and C_in=256 (reducer, C_in_block=128) exact=1.000000, max_abs=0.
- 4x8 1088x1920/145f, 5 seeds: md5 identical on all 5 (PCC 1.000000, PSNR inf). fused_resnets=18.
- decode_s (relative only, clock clamp): r0 (LTX_VAE_FUSE_RESIDUAL=0) min 0.5715 s; r1 (fused) min 0.5537 s;
  -17.8 ms (-3.1%), vs the 21.5 ms estimate.
- blx01 cleanup done: t339/b worktree removed, jit/ out/ deleted; only small logs remain in /var/tmp/fasth3/t339.
- Landing: cherry-pick f7794b9dac7 onto origin/ttp/t48-ltx25-integrated (09a77e41d58), ttp push --detach.

## State (2026-10-10 07:00 UTC)
- Code commit f7794b9dac7 on ttp/t339 (base 09a77e41d58, ttp/t48-ltx25-integrated): conv3d `residual_tensor`
  (bf16 RM DRAM interleaved, output-shaped); reducer writer stages residual rows per block, compute untilizes
  to a separate bf16 CB then add_tiles with the residual into cb_matmul_result_rm. LTX ResnetBlock3D passes the
  skip to conv2 (`LTX_VAE_FUSE_RESIDUAL=0` = old conv2 + ttnn.add). Tests: models/tt_dit/tests/unit/test_conv3d_residual.py
  (fused vs conv3d+ttnn.add, streaming and 2-C_in-block reducer path, 2x4 submesh of the 4x8 mesh),
  models/tt_dit/tests/models/ltx/test_vae_ltx_fuse_residual_ab.py (4x8 1088x1920/145f, 5 seeds, md5 + timings).
- NOT YET COMPILED OR RUN ON DEVICE. Kernel compile errors show up in unit.log / arm1.log.

## Device job (blx01, broker)
- Driver: blx01 /var/tmp/fasth3/t339/drv339.sh (setsid nohup, pid 3065807): builds t339/b (worktree of
  /var/tmp/fasth3/t48 repo at f7794b9dac7 from t339.bundle), then ONE broker job `bash run339.sh` -t 600 once no other
  smarton job runs (t337 had job 384 running at 06:56). Marker drv339.done; log drv339.log; build.log;
  job logs run_job<id>.log, unit_job<id>.log, arm0_job<id>.log, arm1_job<id>.log.
- Gate lines in run_job<id>.log: `[t339] seed=N identical=True|False pcc=... psnr=...` (PCC >= 0.9999 needed),
  `AB arm=r0|r1 decode_s=... min=...` (relative only), unit `residual ... exact=`.
- Probe: ssh blx01 'test -e /var/tmp/fasth3/t339/drv339.done || ! kill -0 3065807'

## Next
- Read the marker and logs. On pass: land (switch -c ttp/t339-...-land origin/ttp/t48-ltx25-integrated, cherry-pick
  f7794b9dac7, ttp push --detach). On kernel failure: fix, rebundle (base 63e54d98036), rerun the driver.
- Cleanup blx01 after: t339/b (git -C /var/tmp/fasth3/t48 worktree remove), t339/jit, t339/out.
