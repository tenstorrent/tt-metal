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

## Next
1. When DRIVER.done exists: read run.log. MATCH x5 -> land 7af55ab36fc on ttp/t48-ltx25-integrated
   (-land branch cherry-pick, `ttp push --detach`). Timeout -> rerun with the warm cache.
