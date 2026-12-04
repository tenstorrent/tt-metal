# OP.1: gather_engine, chunk_program (OWNED_SEND, DERIVE) and layer_send as mesh programs (FABRIC_PROGRAMS)

OWNER-delegated perf, EG.1's recommendation. galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), the gate's
packed switches. Switch: FABRIC_PROGRAMS = mesh (the change, default) / per_chip (before).

## Answer

- **One shared factory step, three ops, kernels unchanged.** `ttnn/ttnn/bringup/ds41/common/mesh_program.hpp`
  (`chip_rectangles`) merges an op's per-chip ProgramDescriptors with main's `merge_per_device_program_descriptors`.
  The words that differ by chip (chip index, ports' peers, fabric connection words) become per-device runtime args;
  the per-call patch slots stay on the program's own words.
  - A rectangle merges only when every chip has the same patch slots and no slot lies in a per-device field
    (DS41-422's trap).
  - Chips that differ in structure keep rectangles of their own instead of failing the whole merge.
  - Op option `mesh_program` (default False, in the program key) on `gather_engine`, `chunk_program` and
    `layer_send`.
- **Programs a call on the 8x4 torus** (build statistics, op tests):

  | op kind | programs a call before | after |
  |---|---|---|
  | gather_engine ENGINE (region, drain) | 32 | 1 |
  | chunk_program OWNED_SEND | 32 | 1 |
  | chunk_program DERIVE | 32 | 1 |
  | layer_send SNAP_ONCE | 32 | 1 |
  | layer_send WINDOW_FUSED | 32 | 1 by its host cost (80-84 -> 34-37 us a call); no op test, bytes through the single-path model tests |
  | layer_send GLUED | 32 | 5 (chips 0 and 31 differ in the G_SEND / G_RECV defines) |

- **Bytes identical.** The model's op tests check every chip's bytes against the host. They pass with
  FABRIC_PROGRAMS=mesh: engine, owned send, derive, GLUED, and SNAP_ONCE (SNAP_ONCE also against the per-segment
  kinds). Model level with the switch on: no_rebuild all pass, 0 builds after warm-up; walls 1x8k / 4x2k / 4x1792s /
  8x1k; skip positions.
- **Host: -2.5..-4.6 ms a chunk in the merged ops, -0.4..-2.0 ms of it in pre + layers 0-2.** EG.1 expected
  -2.6..-4.2 total and -0.8..-1.7 early.
- **Walls move -0.3..+1.4 ms, inside the noise.** The device is unchanged by construction: same kernels, cores and
  args.

## Host per op kind (tests/perf/test_eg1_survey.py, sides pc / mesh, one load, 5 runs a side, median)

Format: ms a chunk, per_chip -> mesh; in brackets the early share (begin + layers 0-2); then us a call.

| cell | op (caller) | calls a chunk | per_chip ms (early) | mesh ms (early) | saving (early) | us a call |
|---|---|---|---|---|---|---|
| single 51,200 | layer_send SNAP_ONCE | 20 | 2.45 (0.35) | 0.78 (0.13) | 1.66 (0.22) | 122 -> 39 |
| | layer_send WINDOW_FUSED | 20 | 1.59 (0.32) | 0.67 (0.11) | 0.92 (0.21) | 80 -> 34 |
| | **total** | | 4.39 (0.90) | 1.84 (0.51) | **2.54 (0.39)** | |
| single 1,024,000 | gather_engine region | 7 | 1.07 (0.58) | 0.54 (0.30) | 0.53 (0.28) | 153 -> 77 |
| | gather_engine drain | 3 | 0.36 (0.14) | 0.11 (0.05) | 0.25 (0.09) | 120 -> 38 |
| | layer_send SNAP_ONCE | 20 | 1.86 (0.40) | 0.81 (0.17) | 1.05 (0.23) | 93 -> 40 |
| | layer_send WINDOW_FUSED | 20 | 1.69 (0.40) | 0.75 (0.13) | 0.94 (0.27) | 84 -> 37 |
| | **total** | | 5.70 (1.95) | 3.00 (1.15) | **2.70 (0.80)** | |
| 4x2k 131,072 | chunk_program DERIVE | 3 | 0.56 (0.56) | 0.17 (0.17) | 0.39 (0.39) | 187 -> 57 |
| | chunk_program OWNED_SEND | 12 | 1.72 (0.76) | 0.83 (0.35) | 0.89 (0.42) | 143 -> 69 |
| | layer_send GLUED | 20 | 1.93 (0.34) | 1.09 (0.18) | 0.84 (0.16) | 97 -> 54 |
| | layer_send SNAP_ONCE | 20 | 1.77 (0.31) | 0.80 (0.12) | 0.97 (0.19) | 89 -> 40 |
| | **total** | | 6.36 (2.29) | 3.25 (1.12) | **3.11 (1.17)** | |
| 4x2k 524,288 (engine) | chunk_program DERIVE | 3 | 0.56 (0.56) | 0.19 (0.19) | 0.37 (0.37) | 187 -> 64 |
| | chunk_program OWNED_SEND | 3 | 0.48 (0.16) | 0.11 (0.04) | 0.37 (0.12) | 159 -> 37 |
| | gather_engine region | 13 | 1.67 (0.79) | 0.90 (0.45) | 0.77 (0.34) | 128 -> 69 |
| | gather_engine drain | 6 | 0.56 (0.20) | 0.20 (0.07) | 0.36 (0.13) | 93 -> 33 |
| | layer_send GLUED | 20 | 2.22 (0.34) | 1.15 (0.21) | 1.07 (0.13) | 111 -> 57 |
| | layer_send SNAP_ONCE | 20 | 1.78 (0.31) | 0.92 (0.17) | 0.86 (0.14) | 89 -> 46 |
| | **total** | | 9.05 (3.81) | 4.49 (1.84) | **4.56 (1.97)** | |
| 8x1k 131,072 | chunk_program DERIVE | 3 | 0.57 (0.57) | 0.17 (0.17) | 0.39 (0.39) | 189 -> 58 |
| | chunk_program OWNED_SEND | 12 | 1.98 (0.85) | 0.78 (0.34) | 1.20 (0.52) | 165 -> 65 |
| | layer_send GLUED | 20 | 2.04 (0.36) | 1.13 (0.20) | 0.91 (0.16) | 102 -> 57 |
| | layer_send SNAP_ONCE | 20 | 1.87 (0.34) | 0.81 (0.14) | 1.05 (0.20) | 93 -> 41 |
| | **total** | | 6.84 (2.44) | 3.30 (1.19) | **3.54 (1.25)** | |
| 8x1k 524,288 (engine) | chunk_program DERIVE | 3 | 0.56 (0.56) | 0.17 (0.17) | 0.39 (0.39) | 186 -> 57 |
| | chunk_program OWNED_SEND | 3 | 0.39 (0.16) | 0.11 (0.04) | 0.28 (0.12) | 131 -> 36 |
| | gather_engine region | 11 | 1.53 (0.87) | 0.71 (0.39) | 0.82 (0.47) | 139 -> 64 |
| | gather_engine drain | 6 | 0.57 (0.22) | 0.20 (0.07) | 0.37 (0.15) | 96 -> 34 |
| | layer_send GLUED | 20 | 2.19 (0.39) | 1.17 (0.18) | 1.03 (0.21) | 110 -> 58 |
| | layer_send SNAP_ONCE | 20 | 1.84 (0.35) | 0.80 (0.13) | 1.04 (0.23) | 92 -> 40 |
| | **total** | | 8.92 (4.14) | 4.85 (2.42) | **4.08 (1.72)** | |

Notes:
- The unchanged one-program kinds read the same before and after. Signal: 34-48 us. Page copy / glued rows: 29-88 us.
- ready_bits (one program, unchanged) read 305 -> 49 us and 355 -> 313 us: host noise.
- A whole-chunk host enqueue per cell, per_chip -> mesh (ms): single 51,200 67.6 -> 62.7; single 1M 72.6 -> 64.0;
  4x2k 131k 72.4 -> 69.6; 4x2k 524k 78.3 -> 74.4; 8x1k 131k 78.4 -> 74.0; 8x1k 524k 87.2 -> 76.3. This includes the
  other ops' run-to-run noise.

## Walls (same survey, 5 runs a side, interleaved per cell)

| cell | wall per_chip | wall mesh | gain |
|---|---|---|---|
| single 51,200 | 92.55 | 91.36 | +1.19 |
| single 1,024,000 | 114.84 | 114.01 | +0.83 |
| 4x2k 131,072 | 94.46 | 93.44 | +1.01 |
| 4x2k 524,288 | 103.57 | 103.91 | -0.33 |
| 8x1k 131,072 | 96.37 | 94.97 | +1.40 |
| 8x1k 524,288 | 104.53 | 103.96 | +0.58 |

## Walls / device per packing and position, switch on (the gate's test_packed_walls, steady / resumed)

The off side is the orchestrator's A/B. In brackets: RS.1's accepted run, a different process and older code, for
scale only.

| packing | position | steady wall | resumed wall | device | host exposed |
|---|---|---|---|---|---|
| 1x8k | 51,200 | 91.1 | 94.5 | 79.01 | 12.1 |
| 1x8k | 131,072 | 92.3 | 92.5 | 80.84 | 11.5 |
| 1x8k | 262,144 | 94.5 | 96.9 | 84.85 | 9.6 |
| 1x8k | 1,024,000 | 113.4 | 113.7 | 102.83 | 10.6 |
| 4x2k | 51,200 | 95.7 (93.3) | 92.7 (93.5) | 79.65 (79.49) | 16.0 (13.8) |
| 4x2k | 131,072 | 93.7 (94.0) | 93.0 (94.1) | 81.10 (82.49) | 12.6 (11.5) |
| 4x2k | 262,144 | 97.8 (98.0) | 97.4 (97.3) | 86.72 (86.64) | 11.1 (11.4) |
| 4x2k | 1,024,000 | 116.2 | 115.7 | 104.82 | 11.4 |
| 4x1792s | 51,200 | 92.9 (96.1) | 93.1 (94.5) | 80.66 (80.44) | 12.2 (15.7) |
| 4x1792s | 131,072 | 92.7 (93.3) | 93.0 (93.6) | 81.69 (80.91) | 11.0 (12.4) |
| 4x1792s | 262,144 | 96.7 (99.1) | 96.3 (101.2) | 86.15 (85.85) | 10.5 (13.2) |
| 4x1792s | 1,024,000 | 117.3 | 116.8 | 107.28 | 10.0 |
| 8x1k | 51,200 | 95.7 (97.2) | 97.7 (99.6) | 81.96 (82.06) | 13.7 (15.1) |
| 8x1k | 131,072 | 94.5 (97.5) | 94.0 (96.4) | 82.37 (83.48) | 12.1 (14.0) |
| 8x1k | 262,144 | 98.0 (99.5) | 97.8 (101.1) | 87.49 (87.31) | 10.5 (12.2) |
| 8x1k | 1,024,000 | 121.8 | 121.7 | 110.08 | 11.7 |

Single path (test_skip_positions, switch on):

| position | steady wall | resumed wall | steady tok/s | resumed tok/s |
|---|---|---|---|---|
| 51,200 | 92.0 | 93.3 | 89,044 | 86,431 |
| 1,024,000 | 113.6 | 115.8 | 72,113 | 69,637 |

## Serving

- No per-chunk value is added. The per-call values are runtime-arg patches on the program's own words, the same slots
  as before. The per-device fields are build-time constants: chip index, peers, fabric connections.
- One cached program a (op, plan, switch value). The warm-up builds the run's value: 0 builds after warm-up in
  test_no_rebuild (strict, every layout, steady and resumed).
- Rule 18: data movement only, the same cores. Rule 21: native C++.

## Re-run

    ENV="<the gate's walls env>"
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task OP.1 --cmd \
      "$ENV scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_op1_mesh_programs.py"
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task OP.1 --cmd \
      "$ENV EG1_CELLS=single|51200,single|1024000,4x2k|131072,4x2k|524288,8x1k|131072,8x1k|524288 EG1_SIDES=pc,mesh \
       EG1_HOST=5 EG1_OUT=/scratch/$USER/op1/survey.json scripts/run_safe_pytest.sh --run-all --no-precompile \
       models/demos/deepseek_v41_flash_d_p/tests/perf/test_eg1_survey.py"
    python3 /scratch/$USER/op1/tables.py /scratch/$USER/op1/survey.json
