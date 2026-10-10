# t334 / #349: LTX-2.5 conv VAE per-layer device profile, 4x8, 1080p 145f

## State (2026-10-10 05:12 PDT)
- blx03 is down; #334 moved to blx01 as #349. The blx03 runner entry is already parked
  (`/var/tmp/fasth3/runner/parked/t334-moved-blx01`); nothing queued there.
- blx01 `/var/tmp/fasth3/t349/`: `b` = reflink copy of t345/b (ttp/t48-ltx25-integrated ba3636df5ee, has #337 + #339,
  Tracy on), `run349.sh` (broker job, device part only), `drv349.sh` (driver), `env349.yaml`, `conv_table.py`, `lint.sh`.
- Driver started 12:11 UTC via `ttp detach --remote g15blx01 --dir /var/tmp/fasth3/t349/detach drv349`.
  It waits for `t343/drv343.done` and `t345/drv345.done`, then submits ONE `run-bg -t 600` job (lint first),
  reruns once on a drop, builds the report off-device, then deletes prof, jit and b.
- Inputs: real 2.5 conv VAE `models/ltx-2.5/vae/ltx-2.5-video-vae-conv-bf16.safetensors`,
  latent `diffvae/latents/seed0.pt` (1x128x19x34x60), `LTX_FUSE_YUV_OUTPUT=1`.
- df / before: 54% (418G free); /var/tmp/fasth3 141G before (b copy is reflinked).

## Restart (2026-10-10 11:15 PDT, run 1401)
- First driver hung 6 h: it waited for `t345/drv345.done`, but #345 had already cleaned up `t345/`, so the gate
  could never clear. Killed its process group (pgid 1240559, nothing left), removed the gate, restarted via
  `ttp detach --remote` at 18:14 UTC. Old log kept as `t349/drv349.log.run1`.
- Broker job 448 (run349.sh, -t 600) submitted 18:14:51 UTC, running at once (no other smarton job; LTX service job 447 done).

## Second try (2026-10-10 11:32 PDT)
- Job 448 (18:14:51-18:17:22 UTC, 127.5 s, T349_EXIT=0, test PASSED, clock clamped at 900 MHz, out 145x1632x1920)
  was useless: run349.sh lacked tracy `-r`, so TTNN_OP_PROFILER was off, no host op data, and the report fell back
  to the device-only CSV (no OP CODE / DEVICE ID; conv_table KeyError 'OP TYPE'). drv349 then deleted b.
  Job 448 outputs kept on blx01 in t349/res_job448 (not committed; device-only, no use).
- Fix: run349.sh now runs `tracy -p -r -v` (as run334.sh did), inner timeouts 220/200 s, broker -t 240
  (127.5 s measured cold + op logging).
- drv349b.sh (started 18:32 UTC, `ttp detach --remote g15blx01 --dir t349/detach drv349b`): reflink copy of
  t48 -> b, checkout ba3636df5ee (submodules unchanged vs t48's bf7db12), copies the test in, fresh
  `build_metal.sh --build-type Release` (Tracy on, no ccache, log t349/build.log), then ONE broker job, report,
  conv_table, cleanup. Marker t349/drv349b.done, log t349/drv349b.log, results t349/res2/.

## Check (second try)
`ttp detach --check --host g15blx01 /var/tmp/fasth3/t349/detach/drv349b` exits 0 when done.
Then `scp -r g15blx01:/var/tmp/fasth3/t349/res2 tt-project/t334/results/t349` (skip files > 500 KB in git).

## Check
`ttp detach --check --host g15blx01 /var/tmp/fasth3/t349/detach/drv349` exits 0 when done.
Marker `t349/drv349.done` (`DONE job=<id>:<status> ok=1`), log `t349/drv349.log`, job log `t349/run_job<id>.log`.

## Next
1. `scp -r g15blx01:/var/tmp/fasth3/t349/res tt-project/t334/results/t349` (csv.gz, table, conv csv).
2. Write `tt-project/t334/PROFILE.md`: per-layer table (op, shape, ms, % decode, % HiFi2 peak, % DRAM),
   total decode (clock noted, relative only), 4x8 vs 2x4 (results/t96_2x4_*), top 3-5 data-movement levers.
3. On a failed job: quote last 20 lines + first error line of run_job<id>.log.
4. Clean blx01: `rm -rf /var/tmp/fasth3/t349` after fetching; report df / after.
