# IX.6 (perf, probe): the indexer score's per-(score tile, head) overhead: no gain

Overseer 2026-12-16, IX.5 option 1. Verdict at the probe: **no_gain** (results/probes/IX.6.json). NON-MODEL CHANGES:
none.

## Result

- The change, built and checked exact: fork option `qk_blocked_mac` of `ttnn.bringup.ds41.ring_indexer_score`
  (setting `INDEX_SCORE_BLOCKED`).
  - It runs each score tile's gate MAC as one blocked call instead of 32 `mul_tiles_bcast_rows`:
    - one unpack context for all heads;
    - a head's fp32 relu tile unpacked whole into SrcA;
    - the gate tile's first row of faces unpacked into SrcB;
    - the same ELWMUL row-broadcast instructions, in the same head and fidelity order.
  - Code: `kernels/indexer_gate_mac_rows.hpp`.
  - Bytes: 0 score and 0 block-maxima values differ on every chip, at 131k / 262k / 1M.
- Op level it moves the call **-2.3 / -1.5 % at 1M** (steady / resumed) and nothing at 131k or 262k.
- Model level (layers 0-2, one index source) it is within noise: +0.09 to -0.22 ms.
- So it is about **-0.3 ms a 4x2k chunk at 1M**, not IX.5's -2.4..-4.7 ms.
- Why IX.5's estimate does not hold (zones, cycles a score tile at 1M):
  - The gate MAC is FPU work: the math thread spends 1233-1314 cycles a tile on it (32 heads x 2 HiFi2 phases).
    IL.1's "~47 unpacker cycles a head" was mostly the unpacker waiting for the FPU.
  - The blocked call cuts the unpacker's gate phase 1561 -> 950 cycles and math 1308 -> 1084.
  - But the call stays bound by the matmul phase (unpacker ~2700-2900) and, at 262k, by the key supply.
  - The relu packs are already one 4-tile `pack_block` a DEST pass. 4 heads a pass is the fp32 half-sync DEST
    capacity, so fewer handoffs would need full-sync DEST and lose the pack / math overlap.
- The mode-switch trim (2 q rows a matmul <-> gate switch, cb_qk 64 tiles) was tried too. It is also exact, but
  trades:
  - -3.5 % at 1M (with the blocked MAC -4..-6 %);
  - +2..5 % at 262k, from the slowest core: its loop 6422 -> 7070 cycles a tile, its writer's row writes
    2113 -> 3358;
  - a larger cb_qk alone (per-row schedule) is flat, so the cause is the schedule, not the L1 layout. Not kept.

## Op probe (`tests/perf/test_ix6_score_blocked_probe.py`)

Setup:
- the held model's plain TtIndexer, IX.5's ship form: the dynamic glued call, 256 rows a chip, q chunk 128,
  qk_transposed + qk_lofi, keys_gathered + lane_ranges, main's block maxima where the model takes them (1M);
- random inputs;
- per side 2 rounds (off-on, then on-off) of 7 calls after 2 warm-ups;
- the real-time profiler, the slowest chip's median.

us a call:

| position | kind | off | on (blocked MAC) | delta | bytes differ (scores / maxima) |
|---|---|---|---|---|---|
| 131072 | steady | 833.0 | 838.7 | +5.7 | 0 / - |
| 131072 | resumed | 834.7 | 835.0 | +0.4 | |
| 262144 | steady | 1396.5 | 1397.3 | +0.8 | 0 / - |
| 262144 | resumed | 1430.8 | 1400.1 | -30.7 | |
| 1024000 | steady | 4790.7 | 4680.0 | **-110.7** | 0 / 0 |
| 1024000 | resumed | 4789.8 | 4719.7 | **-70.1** | |

Noise: off vs off across runs is ±30 us at 262k and ±15 at 131k.

Variants measured on the way, all exact. The code is not kept; the pair variant's kernel is saved at
/scratch/dnijemcevic/ix6/compute_indexer_score.pair_variant.cpp. us a call, steady / resumed:

| variant | 131k | 262k | 524k | 1M |
|---|---|---|---|---|
| blocked MAC (above) | +6 / 0 | +1 / -31 | - | -111 / -70 |
| blocked MAC + 2 q rows a switch | +15 / +39 | +69 / +66 (4 rounds) | -29 / -56 | -201 / -287 |
| 2 q rows a switch, standard MAC | - | +32 / +33 | - | -169 / -166 |
| blocked MAC, cb_qk 64 tiles, per-row schedule | +17 / +14 | -44 / +12 | - | - |

## Zones (`tests/perf/test_iz1_score_zones.py`, token `xm`)

Run on its own mesh open through the safe runner, because the resident runner refuses the device profiler. The ring
form, 256 rows, q chunk 128; cycles a score tile, median core.

| phase | 262k off | 262k blocked + pairs | 1M off | 1M blocked + pairs |
|---|---|---|---|---|
| unpacker: gate MAC | 1561 | 950 | 1560 | 954 |
| unpacker: key wait | 1110 | 1411 | 537 | 882 |
| math: qk matmul passes | 4117 | 4423 | 3227 | 3563 |
| math: gate MAC | 1308 | 1084 | 1314 | 1087 |
| math: mode switches (MmCfg + MulCfg) | 297 | 161 | 319 | 178 |
| loop, median core / slowest core | 6343 / 6422 | 6210 / 7070 | 5836 / 5847 | 5738 / 5762 |

Raw: /scratch/dnijemcevic/ix6/zones_pair.json. Bytes in the ring form: 0 differ, top-512 overlap 1.0.

## Model probe (`tests/perf/test_ix6_model_probe.py`, layers 0-2, one load, median of 6)

ms, sync wall / device end stamp:

| cell | off | on | layers differing | builds after warm-up |
|---|---|---|---|---|
| steady 4x2k 1024000 | 23.91 / 23.52 | 24.00 / 23.62 | 0 of 3 | 0 |
| resumed 4x2k 1024000 | 23.96 / 23.53 | 23.78 / 23.40 | 0 of 3 | 0 |
| steady 4x2k 262144 | 19.41 / 19.16 | 19.29 / 19.01 | 0 of 3 | 0 |
| resumed 4x2k 262144 | 19.92 / 19.66 | 19.72 / 19.44 | 0 of 3 | 0 |

## What would cut the call (for whoever picks it next)

- The matmul phase (unpacker ~2700-2900 cycles a tile for LoFi's 2048) is IX.5's option 4: 2 key columns a unit,
  128 instead of 160 tile unpacks.
- The gate MAC's 1100-1300 math cycles are the FPU's own work at HiFi2. Only a different arithmetic (fidelity,
  operand order) or fewer heads changes them, and every such change also changes the bytes.

## Re-run

All runs use the gate's packed env through `resident submit`:

- op probe: `IX6_POS=131072,262144,1024000 .../tests/perf/test_ix6_score_blocked_probe.py` (one load of layers 0-20
  ~3 min, then ~3 min);
- model probe: `.../tests/perf/test_ix6_model_probe.py` (3 layers, ~2.5 min);
- zones (own open, safe runner): `IZ1_CASES=256@262144,256@1024000 IZ1_VARIANTS=xt+qc128,xt+xm+qc128,on+xt+qc128,on+xt+xm+qc128
  scripts/run_safe_pytest.sh --run-all --no-precompile .../tests/perf/test_iz1_score_zones.py`.
