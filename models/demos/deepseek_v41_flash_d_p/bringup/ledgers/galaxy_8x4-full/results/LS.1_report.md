# LS.1: the ladder times chunks as tt-d-gen runs them (OWNER 2026-12-07)

Test harness only: `tests/packed/ladder_common.py`, `tests/packed/test_packed_walls.py`, `tests/test_skip_positions.py`.
No model change.

## What the b2b metrics mean now
- tt-d-gen's request loop (prefill_runner.py `_socket_next` -> `_decode_metadata`, checkout
  /scratch/$USER/tt-d-gen-dsv4disag @ 05e483801) does one blocking
  `ttnn.to_torch(ttnn.get_device_tensors(metadata)[0])` before every forward, on CQ 0. The read waits for the
  previous forward, so every forward starts on an idle device, and its host prologue is exposed. There is no
  pipelining.
- Every timed chunk, steady and resumed, now runs behind that read (`ladder_common.MetaRead`):
  - a uint32 ROW_MAJOR DRAM tensor, replicated on the mesh, sized as the runner sizes it
    (`prefill_chunk.metadata_size_bytes`, with DS41's token window 3 and cached prefix, DS41-458): 28 B single,
    120 B for 4x2k, 232 B for 8x1k;
  - made once per timing (the runner's persistent buffer) and read with the runner's exact code.
  - The socket drain op the runner enqueues before the read is not reproduced: there is no H2D socket here.
- Everything else is unchanged:
  - steady chunks continue their chains, resumed rounds are the same;
  - the engine inputs are made before the clock, there is one sync at the end, acks are off;
  - MS.1's 21 runs, q25 and stall rate are kept, every metric name is kept.
- Every `*_b2b_*`, `ladder_<path>_steady_*` and `resumed_b2b_*` metric (packed and single) now means this runner
  pattern. Queued chunks (no sync between them) are no longer timed. The module docstrings say this.
- New metric `shm_tracking`: 1 when the process maps tt-metal's per-chip memory-stats shm
  (`/dev/shm/tt_device_*_memory` in /proc/self/maps), else 0.

## OV-133: TT_METAL_SHM_TRACKING_DISABLED and the runner's process environment
- tt-d-gen sets `TT_METAL_SHM_TRACKING_DISABLED=1` before its mesh opens (prefill_runner.py:227 in that checkout).
- Here:
  - The three test modules do the same with `os.environ.setdefault`. That works in a fresh process.
  - The flag is read once into rtoptions at device init (device.cpp:557). So in the resident runner the setdefault
    has no effect, and the process keeps the value of its launch environment.
  - The resident restarts its process when a request carries the variable ("other process variables:
    TT_METAL_SHM_TRACKING_DISABLED None -> '1'"). So runs 2-4 and the gate check were submitted with it exported.
  - `shm_tracking` shows what each run really had: run 1 = 1, runs 2-4 = 0.
- Nothing in our tests reads the tracking. A grep of the model tests and the bring-up testing/ for /dev/shm,
  tt_device_, memory_stats and tt-smi finds only docs. The DRAM views use the allocator, not the shm.
- Other runner settings made before device open, compared with our harness:
  - Fabric: both TORUS_XY (spec device_params). Same.
  - Payload: both use the model's fabric_payload. Same.
  - l1_small_size: both 24576. Same.
  - trace_region: both 0. Same.
  - Reliability mode: runner RELAXED_INIT, harness STRICT_INIT. This affects fabric bring-up only, not steady
    state. Not matched: it is set in the framework's open, outside this step's paths.
  - `TT_METAL_FABRIC_DISABLE_INTERMESH_VC`: set only when `adapter.d2d_relay_default` is true. DS41's is false.
    Same.
  - `PREFILL_TTNN_CACHE` and the manifest env: no effect on timing.
  - The safe runner's `TT_METAL_OPERATION_TIMEOUT_SECONDS` (hang triage) stays. It is a safety rule.
- The effect of tracking off cannot be separated from load-to-load spread with these runs. One load cannot toggle
  it, so it took two loads: run 1 on vs run 2 off, both the first run after a fresh load.

| 131072 | run 1, tracking ON (fresh load) | run 2, off (fresh load) | runs 3 / 4, off (held process) |
|---|---|---|---|
| 4x2k steady q25 | 90.3 | 88.9 | 88.6 / 90.2 |
| 8x1k steady q25 | 91.8 | 91.3 | 91.2 / 91.2 |
| 4x2k pair q25 | 179.5 | 178.3 | 177.8 / 178.4 |
| 8x1k pair q25 | 181.7 | 181.0 | 182.0 / 182.8 |
| steady stall rate 4x2k / 8x1k | 0.143 / 0.238 | 0.238 / 0.238 | 0.19 / 0.286, 0.048 / 0.19 |

- On vs off, comparing the two fresh loads: -0.5..-1.4 ms on the steady q25.
- But the three off runs spread 1.6 ms on 4x2k by themselves. The stall rate does not move.
- Verdict: no effect resolvable above run-to-run spread. The tests set it anyway, to match the runner (DS41-553).

## Repeatability (131072): two or more runs of the same code, tracking off
- Run 2: a fresh process.
- Run 3: a resident submit on the held model.
- Run 4: the gate check's own run, on the held model.
- Each cell shows run 2 / run 3 / run 4, in ms.

| cell | median | q25 | stall rate |
|---|---|---|---|
| 4x2k steady | 89.7 / 88.8 / 90.4 | 88.9 / 88.6 / 90.2 | 0.238 / 0.19 / 0.048 |
| 8x1k steady | 91.4 / 91.5 / 91.9 | 91.3 / 91.2 / 91.2 | 0.238 / 0.286 / 0.19 |
| 4x2k resumed pair | 182.7 / 178.5 / 182.3 | 178.3 / 177.8 / 178.4 | 0.476 / 0.381 / 0.381 |
| 4x2k resumed share | 91.4 / 88.6 / 88.8 | 84.6 / 86.9 / 86.6 | |
| 8x1k resumed pair | 185.7 / 184.9 / 185.9 | 181.0 / 182.0 / 182.8 | 0.476 / 0.429 / 0.381 |
| 8x1k resumed share | 92.0 / 92.1 / 93.1 | 90.1 / 88.9 / 88.9 | |

- Runs 2 and 3, the pair the brief asks for:
  - Steady medians agree within 1.0 % (4x2k) and 0.1 % (8x1k). Their q25 agree within 0.3 % and 0.1 %.
  - Resumed pairs: the medians differ by 2.3 % (4x2k) and 0.4 % (8x1k). The q25 agree within 0.3 % and 0.6 %.
- With run 4 included:
  - 4x2k steady spreads 1.8 %, and its q25 moves too (88.6 -> 90.2). So this is a whole-distribution shift between
    requests, not the stall cluster, as MS.1 saw on 8x1k.
  - 8x1k steady q25 stays within 0.1 %.
  - The pair q25 stay within 0.3 % (4x2k) and 1.0 % (8x1k).
- The resumed shares, a per-run difference of two walls, scatter by 2-4 %, as in MS.1 (DS41-531). The q25 is the
  steadier headline.
- Single path, gate run (8192 tokens, the served entry): steady 87.8 ms (q25 87.4, stall 0.143). Resumed pair 176.3
  (q25 175.2, stall 0.429), share 87.3 (q25 86.6). The serving wall with D2H acks was 86.9.

## How far the new numbers sit from the old timing (131072)

| cell | new, runner pattern (runs 1-4) | IV.1 b2b / synced (lofi, f86f9fed88f) | old queued b2b, MS.1 3 runs / IL.1 gate |
|---|---|---|---|
| 4x2k steady | 88.8-91.0 (q25 88.6-90.3) | 90.57 / 91.31 | 89.6-90.1 (q25 89.3-89.5) / 90.2 (q25 89.4) |
| 8x1k steady | 91.4-93.1 (q25 91.2-91.8) | 92.60 / 93.79 | 90.2-91.8 (q25 90.0-91.5) / 90.8 (q25 90.2) |
| 4x2k resumed pair | 178.5-183.8 (q25 177.8-179.5) | 179.87 (b2b round, XPOS) | 179.3-184.0 (q25 177.3-177.8) / 179.7 |
| 8x1k resumed pair | 184.4-185.9 (q25 181.0-182.8) | 181.69 (b2b round, XPOS) | 183.0-188.2 (q25 180.5-181.7) / 179.9 |
| single steady | 87.8 (q25 87.4) | 88.70 / 88.98 | 88.0 (q25 87.5) |

- The new numbers sit within about 1 ms of the old queued b2b ones:
  - 4x2k: -0.7..+0.8 ms on the q25;
  - 8x1k: +0.2..+1.2 ms on the q25;
  - pairs: +0.3..+1.5 ms on the q25.
- They sit 0.5-2.5 ms below IV.1's synced walls.
- The code changed between these tasks (commit order IV.1, MS.1, UC.1, IL.1, WR.1, LC.1, then this one):
  - IV.1 and MS.1 have neither UC.1's uclamp nor WR.1's worker repin;
  - IL.1 has UC.1 but not WR.1.
  - So a comparison across tasks carries a code delta of up to ~1 ms (UC.1: -0.7..-2.6 ms at 131k, DS41-539).
- Why the runner pattern costs about the same as queued chunks (DS41-552): queued chunks hide the prologue but pay
  DS41-526's layer-1 engram wait, since the ids read sits behind the previous chunk. Behind the metadata read the
  device is idle at the call, so the ids read and the engram chain start at once, and the prologue is paid instead.
  IV.1 section 3a measured these at roughly the same size.

## Gate
`gate LS.1 --check` (TT_METAL_SHM_TRACKING_DISABLED=1 exported): PASS.
- determinism_max_abs_diff 0.0.
- Every stall rate >= 0, every resumed tok/s > 0. The resumed share tok/s: 4x2k 86486, 8x1k 76993, single 92371.
- 0 program builds in every timed run.
- Device opens this task: 3 (resident restarts: model config F269, the SHM variable, determinism's fresh process).

## Re-run
```
export TT_METAL_SHM_TRACKING_DISABLED=1   # as tt-d-gen; the resident restarts once to take it
PYTHONPATH=$PWD python -m models.demos.common.bringup gate LS.1 --spec $BRINGUP_SPEC --check
```
Repeat on the held model: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task LS.1
--results <dir> --cmd "<the LS.1#test_packed_walls command>"`. Raw results:
/scratch/$USER/bringup/deepseek_v41_flash_d_p/runs/galaxy_8x4-full/run1/{ls1_on1,ls1_off1,ls1_off2}/LS.1.json; the
gate's results/LS.1.json. Table script: /scratch/$USER/ls1/table.py.
