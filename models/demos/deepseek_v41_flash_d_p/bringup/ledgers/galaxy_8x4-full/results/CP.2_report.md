# CP.2: which history quantity decides basic plan vs gather engine (packed chunks), plus the one-segment paths

This is a measurement only. No model code, setting or default changed. NON-MODEL CHANGES: none. Probe:
`models/demos/deepseek_v41_flash_d_p/tests/perf/test_gather_cutoff_probe.py` (CP.2 sweep, OV-146's cell list). Raw
data (every round, every stamped chunk, `crossover`, `fit`): `/scratch/dnijemcevic/cp2/probe.json`. Attempt 1's file
is kept as `probe_attempt1.json`.

## Method

- One model load on the resident runner, the gate's packed env, layers 0-20 under DECODER_SKIP=decode, 8192-token
  chunks. The plans are switched in-process per chunk. **basic**: PACKED_LONG_HIDE=off, engine forced off. **engine**:
  GATHER_ENGINE_ALWAYS=on. **long**: forced pieces plan, run only as a control.
- Per cell and kind (steady, resumed = write_start + 128), every plan is warmed first. Then come 16 rounds in seeded
  random plan order under CP.1's fresh-traffic rules: the real previous chunk untimed, the position moved by
  0 / 512 / 1024 / 1536, and the lanes rotated.
- OV-146's stop rule: when a paired margin is within 1x the IQR of its per-round differences, the cell gets 16 more
  rounds, once (rounds column: 32).
- Then 3 stamped chunks per plan give the exposed gathers (worst chip; packed multi-segment cells only). Then one
  profiled chunk per plan, after one discarded, gives the compute device ms (slowest chip, send sections excluded).
- Program builds over every cell's timed and stamped chunks: 0. Every timed chunk asserted the plan it ran:
  0 mismatches over 2588 s of device time.
- Reuse (OV-147): attempt 1's records were not re-measured. That covers 4x2k / 4x1792s / 8x1k at 131072..393216 and
  its three mixed cells. Only what OV-146's cells needed was added: each reused cell's device ms per plan, and the long
  control at 196608 / 262144, paired against a control basic.
- Cells measured at 163840 / 229376 / 327680, the 4x1792s row and attempt 1's mixed cells are attempt 1's
  (16 rounds; no device ms, no IQR).
- 1x8k (one 8192 segment on the packed path) has no plan to switch. A lone segment is `PackedChunk.trivial` and runs
  the single path's steps with no `gather_hide.Hide` and the serial prefetch (DS41-484 still holds; asserted per chunk:
  plan "none"). Its two "plans" run the same code, so it is a null A/B: the noise floor of this method.
- The single served 8192 request (PACKED=off) has two plans: **basic** = P.75's serial prefetch at the engram wait
  (`single_gather.force(False)`), and **engine** = SINGLE_GATHER_ENGINE's engine (GATHER_ENGINE_ALWAYS=on, asserted
  from `single_gather.STATS`). It has no long-hiding plan and no gather_hide regions: no exposed ms.

Columns:
- engine - basic: the median of the per-round paired differences (ms), with the rounds the engine was slower and the
  IQR of the differences.
- Verdict: **win** = paired median < 0 in both kinds with <= rounds/4 slower (the brief's rule); **loss** = > 0 in
  both; **tie** otherwise.
- Walls: steady medians.
- exposed / device: steady.

### A: equal histories, 4x2k

| cell | histories | basic wall | engine wall | engine - basic steady (slower/rounds) | resumed | exposed basic / engine | device basic / engine | engine | long - basic (s / r) |
|---|---|---|---|---|---|---|---|---|---|
| 4x2k @ 65536 | 64k x 4 | 87.97 | 88.59 | +0.60 (22/32, IQR 1.43) | +0.22 (21/32, IQR 1.20) | 0.36 / 0.66 | 76.41 / 77.01 | loss |  |
| 4x2k @ 131072 | 128k x 4 | 86.24 | 86.96 | +0.66 (14/16, IQR -) | +0.65 (11/16, IQR -) | 0.77 / 0.64 | 76.49 / 76.50 | loss |  |
| 4x2k @ 163840 | 160k x 4 | 87.39 | 88.33 | +0.79 (12/16, IQR -) | +0.47 (9/16, IQR -) | 1.15 / 0.54 | - / - | loss |  |
| 4x2k @ 196608 | 192k x 4 | 88.95 | 89.37 | +0.46 (9/16, IQR -) | +0.64 (10/16, IQR -) | 1.75 / 0.64 | 79.85 / 79.13 | loss | +1.20 / +0.66 (loss) |
| 4x2k @ 229376 | 224k x 4 | 90.05 | 88.44 | -1.67 (3/16, IQR -) | -0.34 (6/16, IQR -) | 2.54 / 0.59 | - / - | tie | +0.35 / +1.46 (loss) |
| 4x2k @ 262144 | 256k x 4 | 92.55 | 91.33 | -1.30 (3/16, IQR -) | -1.25 (4/16, IQR -) | 3.01 / 0.53 | 82.94 / 81.00 | win | -0.89 / -0.83 (tie) |
| 4x2k @ 327680 | 320k x 4 | 95.08 | 92.46 | -2.32 (0/16, IQR -) | -2.40 (2/16, IQR -) | 4.28 / 1.55 | - / - | win | -1.67 / -1.74 (win) |
| 4x2k @ 393216 | 384k x 4 | 95.65 | 92.90 | -3.07 (2/16, IQR -) | -3.31 (1/16, IQR -) | 5.77 / 0.57 | 83.75 / 82.67 | win |  |
| 4x2k @ 524288 | 512k x 4 | 100.22 | 94.52 | -5.62 (1/16, IQR 1.05) | -5.27 (3/16, IQR 0.90) | 8.53 / 0.57 | 87.38 / 85.11 | win |  |
| 4x2k @ 786432 | 768k x 4 | 110.84 | 100.19 | -10.87 (1/16, IQR 0.95) | -10.07 (0/16, IQR 0.97) | 13.89 / 0.71 | 93.67 / 92.79 | win |  |
| 4x2k @ 1024000 | 1000k x 4 | 119.36 | 105.26 | -14.46 (5/32, IQR 4.65) | -15.28 (2/16, IQR 2.63) | 18.67 / 0.73 | 104.41 / 95.09 | win |  |

### A: equal histories, 8x1k

| cell | histories | basic wall | engine wall | engine - basic steady (slower/rounds) | resumed | exposed basic / engine | device basic / engine | engine | long - basic (s / r) |
|---|---|---|---|---|---|---|---|---|---|
| 8x1k @ 65536 | 64k x 8 | 89.61 | 90.49 | +0.83 (22/32, IQR 1.92) | +0.88 (13/16, IQR 0.48) | 0.43 / 0.85 | 77.51 / 78.33 | loss |  |
| 8x1k @ 131072 | 128k x 8 | 87.95 | 88.44 | +0.15 (9/16, IQR -) | +1.03 (13/16, IQR -) | 0.70 / 0.43 | 78.37 / 78.09 | loss |  |
| 8x1k @ 163840 | 160k x 8 | 88.85 | 90.17 | +1.43 (13/16, IQR -) | +0.87 (14/16, IQR -) | 1.25 / 1.49 | - / - | loss |  |
| 8x1k @ 196608 | 192k x 8 | 92.44 | 92.86 | +0.49 (12/16, IQR -) | +0.19 (9/16, IQR -) | 1.88 / 0.45 | 82.03 / 79.94 | loss | +0.55 / +1.21 (loss) |
| 8x1k @ 229376 | 224k x 8 | 92.89 | 92.50 | -0.18 (6/16, IQR -) | -0.35 (4/16, IQR -) | 1.96 / 0.45 | - / - | tie | +0.81 / +0.65 (loss) |
| 8x1k @ 262144 | 256k x 8 | 94.23 | 93.62 | -0.95 (3/16, IQR -) | -0.51 (4/16, IQR -) | 3.00 / 0.46 | 82.71 / 82.69 | win | -0.58 / -0.93 (win) |
| 8x1k @ 327680 | 320k x 8 | 97.11 | 94.53 | -2.83 (2/16, IQR -) | -2.11 (2/16, IQR -) | 4.29 / 0.48 | - / - | win | -1.59 / -1.79 (win) |
| 8x1k @ 393216 | 384k x 8 | 97.63 | 94.46 | -2.94 (0/16, IQR 0.98) | -3.83 (0/16, IQR 1.17) | 5.70 / 0.51 | 85.35 / 83.86 | win |  |
| 8x1k @ 524288 | 512k x 8 | 102.78 | 96.78 | -5.71 (1/16, IQR 1.13) | -5.68 (1/16, IQR 1.49) | 8.59 / 0.49 | 89.92 / 86.12 | win |  |
| 8x1k @ 786432 | 768k x 8 | 114.92 | 104.81 | -10.16 (1/16, IQR 1.02) | -10.51 (1/16, IQR 1.21) | 13.97 / 0.62 | 99.31 / 95.52 | win |  |
| 8x1k @ 1024000 | 1000k x 8 | 125.42 | 110.83 | -14.57 (1/16, IQR 0.64) | -15.07 (0/16, IQR 0.64) | 13.56 / 0.63 | 109.54 / 99.19 | win |  |

### attempt 1: equal histories, 4x1792s (reused, no device ms)

| cell | histories | basic wall | engine wall | engine - basic steady (slower/rounds) | resumed | exposed basic / engine | device basic / engine | engine | long - basic (s / r) |
|---|---|---|---|---|---|---|---|---|---|
| 4x1792s @ 131072 | 128k x 5 | 86.47 | 86.72 | +0.01 (8/16, IQR -) | +0.53 (9/16, IQR -) | 0.78 / 0.60 | - / - | loss |  |
| 4x1792s @ 163840 | 160k x 5 | 88.17 | 88.95 | +0.64 (12/16, IQR -) | +0.67 (14/16, IQR -) | 1.21 / 0.62 | - / - | loss |  |
| 4x1792s @ 196608 | 192k x 5 | 90.02 | 90.83 | +0.46 (12/16, IQR -) | +0.66 (10/16, IQR -) | 1.80 / 0.50 | - / - | loss |  |
| 4x1792s @ 229376 | 224k x 5 | 91.22 | 90.82 | -0.37 (7/16, IQR -) | -0.33 (5/16, IQR -) | 2.53 / 0.50 | - / - | tie | +1.50 / +0.67 (loss) |
| 4x1792s @ 262144 | 256k x 5 | 94.00 | 93.30 | -1.23 (4/16, IQR -) | -0.64 (8/16, IQR -) | 2.38 / 0.63 | - / - | tie |  |
| 4x1792s @ 327680 | 320k x 5 | 95.39 | 93.28 | -2.03 (3/16, IQR -) | -2.90 (2/16, IQR -) | 4.68 / 0.53 | - / - | win | -1.24 / -1.53 (win) |

### A: 1x8k (packed lone segment: no Hide, both sides the same path: a null A/B)

| cell | histories | basic wall | engine wall | engine - basic steady (slower/rounds) | resumed | exposed basic / engine | device basic / engine | engine | long - basic (s / r) |
|---|---|---|---|---|---|---|---|---|---|
| 1x8k @ 65536 | 64k x 1 | 86.48 | 86.42 | -0.06 (14/32, IQR 0.82) | -0.01 (16/32, IQR 1.27) | - / - | 78.97 / 78.77 | tie |  |
| 1x8k @ 131072 | 128k x 1 | 85.97 | 85.42 | -0.67 (10/32, IQR 2.63) | -0.15 (15/32, IQR 1.70) | - / - | 77.47 / 78.55 | tie |  |
| 1x8k @ 196608 | 192k x 1 | 87.61 | 87.53 | -0.23 (13/32, IQR 1.32) | -0.07 (15/32, IQR 0.70) | - / - | 80.43 / 81.25 | tie |  |
| 1x8k @ 262144 | 256k x 1 | 89.83 | 89.97 | +0.17 (20/32, IQR 1.33) | +0.15 (17/32, IQR 1.46) | - / - | 82.41 / 82.00 | loss |  |
| 1x8k @ 393216 | 384k x 1 | 92.77 | 92.65 | -0.10 (15/32, IQR 1.65) | -0.66 (13/32, IQR 1.58) | - / - | 84.60 / 85.73 | tie |  |
| 1x8k @ 524288 | 512k x 1 | 91.42 | 91.25 | -0.07 (15/32, IQR 1.29) | +0.23 (19/32, IQR 1.73) | - / - | 84.15 / 83.77 | tie |  |
| 1x8k @ 786432 | 768k x 1 | 99.45 | 99.63 | +0.22 (19/32, IQR 1.36) | +0.15 (18/32, IQR 2.01) | - / - | 91.15 / 91.51 | loss |  |
| 1x8k @ 1024000 | 1000k x 1 | 101.47 | 101.52 | +0.16 (17/32, IQR 1.29) | +0.04 (16/32, IQR 1.32) | - / - | 92.92 / 93.09 | loss |  |

### A: single served 8192 request (basic = serial prefetch, engine = SINGLE_GATHER_ENGINE's engine)

| cell | histories | basic wall | engine wall | engine - basic steady (slower/rounds) | resumed | exposed basic / engine | device basic / engine | engine | long - basic (s / r) |
|---|---|---|---|---|---|---|---|---|---|
| single @ 65536 | 64k x 1 | 86.16 | 86.72 | +0.50 (23/32, IQR 1.17) | +0.56 (21/32, IQR 1.23) | - / - | 78.42 / 77.89 | loss |  |
| single @ 131072 | 128k x 1 | 86.02 | 85.69 | -0.07 (15/32, IQR 4.48) | +0.38 (19/32, IQR 2.00) | - / - | 77.50 / 77.54 | tie |  |
| single @ 196608 | 192k x 1 | 87.00 | 87.28 | +0.40 (24/32, IQR 0.69) | -0.01 (14/32, IQR 0.89) | - / - | 79.39 / 79.51 | tie |  |
| single @ 262144 | 256k x 1 | 89.15 | 88.92 | -0.27 (11/32, IQR 1.55) | -0.06 (14/32, IQR 1.19) | - / - | 82.15 / 81.23 | tie |  |
| single @ 393216 | 384k x 1 | 92.18 | 91.93 | -0.52 (12/32, IQR 1.62) | -0.24 (14/32, IQR 2.40) | - / - | 85.01 / 83.82 | tie |  |
| single @ 524288 | 512k x 1 | 90.71 | 90.02 | -0.57 (12/32, IQR 6.55) | -0.43 (8/32, IQR 1.39) | - / - | 83.82 / 82.25 | tie |  |
| single @ 786432 | 768k x 1 | 98.98 | 98.49 | -0.51 (14/32, IQR 1.87) | -0.43 (10/32, IQR 1.92) | - / - | 91.22 / 89.72 | tie |  |
| single @ 1024000 | 1000k x 1 | 100.81 | 100.02 | -0.85 (5/32, IQR 1.01) | -0.89 (6/32, IQR 1.24) | - / - | 93.03 / 89.64 | win |  |

### C: count of long requests (the rest at 8192)

| cell | histories | basic wall | engine wall | engine - basic steady (slower/rounds) | resumed | exposed basic / engine | device basic / engine | engine | long - basic (s / r) |
|---|---|---|---|---|---|---|---|---|---|
| 4x2k_n1 @ 196608 | 192k/8k/8k/8k | 88.66 | 89.89 | +1.13 (14/16, IQR 0.76) | +1.03 (23/32, IQR 1.76) | 1.12 / 0.84 | 77.94 / 77.78 | loss |  |
| 4x2k_n1 @ 262144 | 256k/8k/8k/8k | 89.69 | 90.43 | +0.54 (21/32, IQR 1.94) | +0.52 (21/32, IQR 3.27) | 2.10 / 0.73 | 80.24 / 79.83 | loss | +0.70 / +0.05 (loss) |
| 4x2k_n1 @ 524288 | 512k/8k/8k/8k | 96.23 | 94.19 | -1.97 (3/16, IQR 0.67) | -2.35 (0/16, IQR 0.60) | 4.57 / 0.88 | 84.69 / 81.32 | win |  |
| 4x2k_n1 @ 1024000 | 1000k/8k/8k/8k | 110.34 | 100.26 | -9.96 (1/16, IQR 1.20) | -8.82 (1/16, IQR 1.19) | 14.37 / 3.42 | 94.14 / 88.46 | win |  |
| 4x2k_n2 @ 196608 | 192k/192k/8k/8k | 89.22 | 89.96 | +0.79 (26/32, IQR 1.09) | +0.85 (26/32, IQR 1.08) | 1.62 / 1.85 | 78.19 / 78.32 | loss |  |
| 4x2k_n2 @ 262144 | 256k/256k/8k/8k | 91.73 | 91.31 | -0.80 (11/32, IQR 2.42) | +0.46 (19/32, IQR 2.70) | 2.12 / 1.04 | 80.46 / 80.36 | tie | -0.17 / +0.27 (tie) |
| 4x2k_n2 @ 524288 | 512k/512k/8k/8k | 99.30 | 94.88 | -4.13 (2/16, IQR 2.17) | -4.28 (2/16, IQR 2.10) | 7.68 / 2.37 | 85.44 / 84.14 | win |  |
| 8x1k_n1 @ 196608 | 192k/8k/8k/8k/8k/8k/8k/8k | 90.34 | 91.70 | +1.44 (13/16, IQR 1.09) | +1.43 (28/32, IQR 1.21) | 0.60 / 0.74 | 78.53 / 78.92 | loss |  |
| 8x1k_n1 @ 262144 | 256k/8k/8k/8k/8k/8k/8k/8k | 90.19 | 91.14 | +1.05 (25/32, IQR 1.69) | +1.26 (27/32, IQR 1.84) | 0.92 / 1.80 | 80.00 / 77.85 | loss | +0.90 / +1.13 (loss) |
| 8x1k_n1 @ 524288 | 512k/8k/8k/8k/8k/8k/8k/8k | 94.00 | 93.95 | -0.17 (15/32, IQR 2.87) | -0.24 (13/32, IQR 2.22) | 2.60 / 0.89 | 82.66 / 79.62 | tie |  |
| 8x1k_n1 @ 1024000 | 1000k/8k/8k/8k/8k/8k/8k/8k | 105.71 | 102.20 | -3.55 (3/16, IQR 2.19) | -4.30 (2/16, IQR 1.62) | 8.90 / 1.80 | 92.78 / 91.78 | win |  |
| 8x1k_n2 @ 196608 | 192k/192k/8k/8k/8k/8k/8k/8k | 90.05 | 91.83 | +1.66 (30/32, IQR 1.42) | +1.75 (15/16, IQR 0.99) | 1.04 / 0.78 | 78.82 / 78.08 | loss |  |
| 8x1k_n2 @ 262144 | 256k/256k/8k/8k/8k/8k/8k/8k | 90.23 | 90.42 | +0.03 (16/32, IQR 2.06) | +0.92 (24/32, IQR 1.52) | 1.82 / 0.74 | 81.02 / 79.46 | loss | +0.55 / +1.17 (loss) |
| 8x1k_n2 @ 524288 | 512k/512k/8k/8k/8k/8k/8k/8k | 96.33 | 93.51 | -2.57 (2/16, IQR 1.53) | -3.18 (1/16, IQR 2.48) | 5.74 / 0.79 | 84.86 / 81.83 | win |  |
| 8x1k_n4 @ 196608 | 192k/192k/192k/192k/8k/8k/8k/8k | 90.47 | 91.98 | +1.59 (27/32, IQR 1.90) | +1.14 (25/32, IQR 1.72) | 1.59 / 0.76 | 80.12 / 80.15 | loss |  |
| 8x1k_n4 @ 262144 | 256k/256k/256k/256k/8k/8k/8k/8k | 92.53 | 92.44 | -0.32 (14/32, IQR 1.32) | +0.00 (16/32, IQR 1.87) | 2.54 / 0.75 | 81.65 / 80.54 | tie | +0.20 / +0.04 (loss) |
| 8x1k_n4 @ 524288 | 512k/512k/512k/512k/8k/8k/8k/8k | 100.02 | 95.06 | -5.11 (3/16, IQR 1.36) | -4.98 (1/16, IQR 3.36) | 5.94 / 0.66 | 87.33 / 84.18 | win |  |

### B and attempt 1: mixed histories

| cell | histories | basic wall | engine wall | engine - basic steady (slower/rounds) | resumed | exposed basic / engine | device basic / engine | engine | long - basic (s / r) |
|---|---|---|---|---|---|---|---|---|---|
| 4x2k_1long @ 524288 | 512k/8k/8k/8k | 95.58 | 92.61 | -3.16 (2/16, IQR -) | -4.07 (2/16, IQR -) | 5.90 / 0.99 | - / - | win |  |
| 4x2k_agentx @ 548864 | 60k/136k/300k/536k | 97.95 | 93.36 | -4.60 (1/16, IQR 2.41) | -3.94 (2/16, IQR 1.67) | 6.92 / 1.10 | 86.44 / 82.43 | win |  |
| 4x2k_o262144 @ 1024000 | 1000k/256k/256k/256k | 112.60 | 101.63 | -10.68 (1/16, IQR 1.07) | -10.93 (0/16, IQR 1.32) | 14.30 / 0.76 | 97.16 / 91.06 | win |  |
| 4x2k_o65536 @ 524288 | 512k/64k/64k/64k | 96.92 | 93.26 | -3.53 (1/16, IQR 1.21) | -3.37 (3/16, IQR 2.51) | 4.62 / 1.53 | 83.99 / 83.38 | win |  |
| 4x2k_stair @ 262144 | 256k/128k/64k/16k | 90.49 | 90.36 | -0.49 (7/16, IQR -) | -0.37 (5/16, IQR -) | 2.09 / 0.72 | - / - | tie |  |
| 8x1k_1long @ 262144 | 256k/32k/32k/32k/32k/32k/32k/32k | 90.76 | 91.84 | +1.75 (12/16, IQR -) | +0.69 (9/16, IQR -) | 0.94 / 0.76 | - / - | loss |  |
| 8x1k_agentx @ 548864 | 60k/136k/300k/536k/60k/136k/300k/536k | 97.66 | 95.86 | -1.60 (2/16, IQR 1.39) | -3.07 (2/16, IQR 2.30) | 5.01 / 0.54 | 85.58 / 83.79 | win |  |
| 8x1k_o262144 @ 1024000 | 1000k/256k/256k/256k/256k/256k/256k/256k | 110.31 | 104.09 | -6.50 (2/16, IQR 2.59) | -5.89 (2/16, IQR 2.06) | 6.88 / 0.69 | 98.34 / 93.66 | win |  |
| 8x1k_o65536 @ 524288 | 512k/64k/64k/64k/64k/64k/64k/64k | 95.03 | 93.49 | -1.13 (10/32, IQR 3.42) | -1.06 (6/32, IQR 2.67) | 3.87 / 0.77 | 82.65 / 82.67 | tie |  |

## Per packing crossover (equal histories, the brief's rule)

| packing | crossover h (first win) | wins at every larger h | note |
|---|---|---|---|
| 4x2k | 262144 (32 chunks) | yes (to 1024000) | 229376 tie (-1.67 / -0.34), 196608 loss |
| 8x1k | 262144 (32 chunks) | yes (to 1024000) | 229376 tie (-0.18 / -0.35) |
| 4x1792s | 327680 (40 chunks) | yes (to 327680, attempt 1's top) | 229376 / 262144 tie (-0.3..-1.2) |
| 1x8k | none | - | null A/B: \|margin\| <= 0.67 ms at every h. Three "loss" verdicts at +0.04..+0.22 ms show that a sub-ms "loss" (median > 0 in both kinds) is noise. |
| single | 1024000 | - | 131072..786432 tie (-0.57..+0.40, inside the IQR), 65536 loss (+0.50 / +0.56). Shipped SINGLE_GATHER_ENGINE_MIN_HIST 917504 fits. |

With equal histories, one value fits every multi-segment packing: the engine wins from 262144 and ties at 229376.
4x1792s only ties at 262144.

## Which quantity predicts the winner (all 54 packed multi-segment cells)

Here is why the longest history alone is not enough. At a fixed longest history, the basic plan's exposed gathers grow
with the number of long requests. At 262144: 8x1k 0.92 / 1.82 / 2.54 / 3.00 ms with 1 / 2 / 4 / 8 long requests, and
4x2k 2.10 / 2.12 / 3.01 ms with 1 / 2 / 4. The engine's own cost stays at ~0.5-1.5 ms of wall at short histories (host
work: the device ms are equal or lower). So one long request among short ones needs a longer history before the engine
pays:
- 4x2k_n1: 262144 loss (+0.5), 524288 win (-2.0 / -2.4).
- 8x1k_n1: 262144 loss (+1.1), 524288 tie (-0.2), 1024000 win (-3.6 / -4.3).
- When every request is long, the engine wins from 262144.

Scoring: misclassified cells use the brief's win rule (ties count as errors). Regret is the ms lost against the better
plan in every cell, summed over the 54 cells, using the mean of the steady and resumed paired medians. Always basic
loses 140.4 ms; always engine loses 16.4 ms.

| rule (engine iff ...) | best cutoff(s) | misclassified (win rule) | regret (ms, 54 cells) | cells that cost > 0.3 ms |
|---|---|---|---|---|
| longest >= t (shipped form) | t = 393216 (shipped) | 7 | 12.62 | 4x2k / 4x1792s @ 229376, every equal 262144 / 327680 cell, 4x2k_stair |
| longest >= t | t = 229376 (28 chunks) | 13 | 3.38 | 4x2k_n1 / 8x1k_n1 / 8x1k_1long / 8x1k_n2 @ 262144 |
| longest >= t | t = 327680 (win-rule optimum: 4x2k / 8x1k @ 262144, 8x1k_n1 / 8x1k_o65536 @ 524288) | 4 | 5.33 | every equal 229376 / 262144 cell, 4x2k_stair |
| sum >= t | t = 1048576 (win rule) / 540672 (regret optimum) | 10 | 14.22 / 7.01 | short-h 8x1k (sum 1-1.6M, basic wins) vs 4x2k_n1 / 4x2k_1long @ 524288 (sum 549k, engine wins) |
| count(>= 262144) >= c | c = 1 | 10 | 5.01 | as longest >= 262144 |
| count(>= 393216) >= 1 | - | 7 | 12.62 | as the shipped rule |
| longest >= a or sum >= b | a = 327680, b = 2097152 (win rule) / b = 917504 (regret) | 3 / 11 | 3.25 (b = 917504) | short-h 8x1k |
| **longest >= a or count(>= L) >= c** | **a = 393216 (48 chunks), L = 229376 (28 chunks), c = 3 or 4** | 7 (all ties: no ms lost) | **0.61** | 4x2k_stair @ 262144 (0.43) |
| longest >= a or min >= b | a = 393216, b = 229376 | 6 (ties) | 0.76 | 4x2k_stair (0.43) |

A rule's win-rule misclassifications include cells where it picks either plan in a tie; the regret column is the
measure that matters. The sum is the worst predictor. 8x1k at 196608 (sum 1.57M) loses with the engine, while 4x2k with one request at
524288 (sum 549k) wins. The longest alone gets the equal-history cells right and the few-long cells wrong. The count of
long requests alone misses the single very long request. Every rule's misclassified cells are listed in probe.json
`fit` (win and "engine faster" labels) and in this report's tables.

## Recommendation

- **Packed chunks: engine iff the longest segment history >= 393216 (48 whole 8192 chunks: GATHER_ENGINE_MIN_HIST
  unchanged) OR at least 4 segments have a history >= 229376 (28 whole chunks).**
  - Regret 0.61 ms over the 54 cells, against 12.62 ms for the shipped rule and 3.38 ms for the best single cutoff.
  - c = 3 and c = 4 fit equally; no cell has exactly 3 long requests. 4 is the measured side: 8x1k with 4 long at
    262144 ties (-0.16), with 2 loses (+0.47).
  - Both terms read only the chunk header's segment starts (runtime data). A fresh request (history 0) in the chunk
    does not change them; a min-based rule would.
- If CP.3 must keep ONE number on the longest history: **GATHER_ENGINE_MIN_HIST = 229376 (28 chunks)**. It loses
  ~0.5-1.2 ms on chunks with only 1-2 requests at ~256k among short ones (3.38 ms over the cells).
- One value does not fit every packing and the mixed chunks on the longest history alone. The second term (the count
  of long requests) is what the mixed chunks need.
- Single served requests: SINGLE_GATHER_ENGINE_MIN_HIST 917504 stays. The engine is within the noise from 131072 to
  786432 and wins only at 1024000 (-0.85 / -0.89 ms).
- 1x8k packed: no plan to choose. Its history moves on the serial prefetch (DS41-484). Routing a lone segment through
  single_gather would give it the single engine (a CP.3 / follow-up item, not measured here).
- Long hiding (control): never better than the engine. At 262144 it ties or wins vs basic with all requests long
  (-0.83..-0.89 4x2k, -0.58 8x1k steady). It loses at 196608 and with 1-2 long requests. Deleting it (CP.3) loses
  nothing measured.

## Box note

The probe ran on galaxy_8x4 only. The basic plan's exposure is per chip (owned sends: a chip receives its own
segment's history). The engine's cost is host work per region. The cutoffs are in tokens of history and do not depend
on the chip count in gather_hide's estimate (CP.1 bands: identical on every box), but the measured crossover is this
box's.
