# MoE head roofline: resume (WIP, do not merge)

Hand-off of the local `moe_head` roofline experiments (2026-11-29). Base: PR #67650
(`pjosipovic/moe-head-port-polls`, a84895b6554). This branch adds one WIP commit on top of it:
- `LOCAL` probe and profiler-stamp code in the moe_head kernels, sizing and mcast pipe. Never commit any of it to a PR.
- `MOE_HEAD_ROOFLINE_ISSUES.md`: findings, the time split, upper bounds and next steps. Read this first.
- Scratch tests (`test_zz_*_scratch.py` under `models/demos/deepseek_v3_d_p/tests/moe_block/`).
- `moe_head_scratch/`: harness and profile-analysis scripts. Profiles are not included (17 GB); regenerate them.

## Setup

```
git checkout pjosipovic/moe-head-roofline-wip
taskset -c 0,3-32,35-63 ./build_metal.sh --release   # check the CPU pinning on a new host first
```
This needs a Blackhole Galaxy that supports the 4x4 [RING, RING] carve (`xy4-sp1`). Re-measure the baselines before
any A/B: the fabric speed differs between hosts.

## Fast A/B harness

```
bash moe_head_scratch/hx.sh LOG kimi_k3 HEAD_EXP_TOKENS=5120 HEAD_EXP_VARIANTS=0,256 HEAD_EXP_ROUNDS=2 [ENV=...]
```
- Runs moe_head alone: one mesh bring-up, variants in one process, traced device time, about 25–45 s.
- Variant bits set `MOE_HEAD_EXP`, which reaches the kernels as the named arg `local_exp`. The bits are listed under
  "Reproducing" in the issues doc. Early ack is 131072.
- Host-side sizing is built once a process. Host knobs therefore need separate processes:
  - `MOE_HEAD_LAT_REV=1` reverses the latent column split.
  - `MOE_HEAD_FIN_LAG=N` (default 1) delays the reduce-scatter finishes.
  - `MOE_HEAD_L1_DUMP=1` prints the L1 map and the pass widths.
- Device profile: add `HEAD_EXP_PROFILE=1 TT_METAL_DEVICE_PROFILER=1`, then copy
  `generated/profiler/.logs/profile_log_device.csv`.
- Analysis scripts:
  - `busy.py`: per-column gate/up busy and wait times.
  - `occ.py <csv> <chip> <zones>`: per-occurrence zone windows.
  - `down.py`, `waits2.py`, `phases.py`: down-phase and wait breakdowns.
  - `rw.py`, `rx.py`: router round stamps.

## Where it stands (K3 5k, about 755 µs)

- Time split:
  - Router: 74 µs (10%).
  - Gate/up: 453 µs (60%). It runs in lockstep: x row rounds, W column rounds and compute.
  - Down: 169 µs (23%).
  - Reduce-scatter tail: about 45 µs.
- Upper bounds (each probe removes one resource; the results are wrong, the timing is valid):
  - No x payload: −16 µs.
  - No gate/up matmul: −47 µs.
  - No W DRAM reads plus one-tile W multicasts: −58 µs.
  - Both of the above: −96 µs.
- Negative or noise; do not pursue:
  - Early ack with read-ahead: noise.
  - `LAT_REV`: −3 to −6 µs.
  - `FINALS_LAST`: worse, 767–778 vs 751–755 µs.
  - `FIN_LAG=2`: worse, 770–773 vs 756–758 µs at 5k; 410–412 vs 398–403 µs at 2.5k.
- The down-phase W stall (passes 6→7 on chips 8–12 and 14) is the reduce-scatter ring's hop-chain latency, not
  schedule slack. A non-blocking finish would only move the wait.

## Next

1. Done (2026-11-29): the down passes already run in ring order. `plan_transport` sorts each chip's entries by
   descending distance and puts the chip's own block last. K3's reduce-scatter is link-bound, about 46 us a block a
   direction. The router-stage probes are in issue 2 of the doc: nothing above about 10 us there.
2. The W chain is the largest bound (up to −58 µs). Look at the W DRAM re-reads per chunk (5-slot ring) and the W
   multicast volume.
3. PR #67650: watch CI and address review. Don't cancel or re-dispatch CI.
