# t336 notes (conv VAE: fold depth-to-space and residual add into conv3d)

## State (2026-10-10)
- Code commit 7af55ab36fc (lever a): conv3d `output_depth_to_space=(p1,p2,p3)` + `output_trim_t_front`;
  writer scatters each C-channel group to its d2s slot. LTX upsample uses it by default
  (`LTX_VAE_FOLD_D2S=0` = old reshape/permute/reshape/slice path). Python falls back when the group
  size is not tile aligned or does not nest with C_out_block.
- conv_out unpatch is NOT folded: 3-channel groups (6 B sticks, below NoC alignment) and the YUV
  path already folds unpatch+BCTHW->CHWT into one permute.
- Lever b (residual add in the conv3d epilogue) not started: needs an optional residual tensor,
  reader fetch, compute tilize+add after bias, CB + runtime args. Left as a follow-up.

## Device job
- Detached driver: `ttp detach t336-driver -- bash tmp/t336/driver.sh` (waits for the cold build,
  rebuilds incrementally, lints, health-checks, submits ONE g15blx02 broker job, -t 600).
- Driver log/marker: tt-project/data/g15/t336-driver/{driver.log,DRIVER.done,job_id}
- Job output: tt-project/data/g15/t336-out/{run.log,arm0.log,arm1.log,yuv/}
- Gate: run.log lines `[t336] seed=N md5 MATCH` for 5 seeds (random-weight decoder, 4x8 1088x1920 145f);
  timing: `AB arm=d0|d1 decode_s=... min=...` (relative only, same box and clock).
- JIT cache: tt-project/data/g15/t336-cache (delete when done).

## Result (broker job 995, g15blx02, 2026-10-10 06:35 UTC)
- md5 MATCH on all 5 seeds (d0 = old path, d1 = 4 upsamplers folded). Lever (a) is bit-exact.
- decode min of 3: d0 582.1 ms, d1 570.7 ms -> 11.4 ms saved (2.0%), clock-relative. Well below the
  45.5 ms/chip FINDINGS estimate for 5 permutes+reshapes (conv_out not folded; writer scatter costs some).
- 2.5 conv VAE (t48 63e54d98036) is byte-identical to the 2.3 VAE weights, same architecture: no
  separate 2.5-weight confirmation needed.
- Job data (yuv 4.3 GB) and JIT cache (900 MB) deleted.
- Landing: branch ...-land, cherry-pick 09a77e41d58, `ttp push --detach`
  marker tt-project/state/pushes/t336-20261010-064111-1010797.json

## Next
- Lever (b) (residual add in the conv3d epilogue) is a follow-up task.
