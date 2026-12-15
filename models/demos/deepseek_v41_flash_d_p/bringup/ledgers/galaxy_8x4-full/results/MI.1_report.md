# MI.1: where routed_experts_combine's time goes (4x2k steady chunk, history 131072)

This task only measured. It changed no model code, setting, default or fork. Probe test:
`models/demos/deepseek_v41_flash_d_p/tests/perf/test_moe_combine_probe.py`. Summary and per-layer tables:
`results/MI.1_probe.json`. Raw record (48 KB): `results/MI.1_probe_raw.json.gz`. The in-chunk op times come from WD.6's
record of the same cell, text and MoE code: `/scratch/dnijemcevic/wd6/wd6.json.gz`, not re-measured. NON-MODEL
CHANGES: none.

## Method

The probe used one load on the resident runner: layers 0-20, `DECODER_SKIP=decode` and the gate's packed environment.
The cell was 4x2k steady at history 131072 on agentic_cc text, run after its real previous chunk. The gate passed in
240 s.

The op has no device-side stamps: its kernels contain no `DeviceZoneScoped` and no timestamp. The device profiler's
per-kernel mode needs `TT_METAL_DEVICE_PROFILER=1` when the mesh opens. The resident runner refuses that, and a mesh of
our own would break the one-load rule. So the call was split into its parts and each part was timed with the
real-time profiler (one record per program and chip), inside the real chunk and on each MoE layer's real inputs:

| variant | what it is | what it measures |
|---|---|---|
| `rec` | `routed_experts_combine` again on the same inputs (rows, counts, regions, token index, the head's table and plan, the block's arena), 4 timed calls back to back behind ~3-4 ms of eltwise filler (DS41-248), the first call dropped | the fused op. Every chip ends together because of the combine's barrier and the rows each chip waits for. Its outputs are bit-identical (int32 snap), so the chunk is unchanged |
| `flat` | `flat_routed_expert` alone on the same rows, counts, regions, token index, plan, weights, LoFi, clamped SiLU and fp32 down accumulation. y goes row-major to DRAM instead of the L1 hand-off. It runs after the layer, once the arena is freed | the experts with no combine and no cross-chip coupling: each chip's own work |
| `syn` | `flat_routed_expert` alone on synthetic counts, with layer 3's weights and the same routing on every chip | the fixed cost, the weight stream, and the FPU cost of a 32-row tile |

The routing was read back in the test only: per chip, the 12 local experts' row counts (`head.counts`).

## 1. How one call splits (mean layer; ms a chunk = sum over the 20 MoE layers)

| part | us a layer | ms a chunk | share | evidence |
|---|---|---|---|---|
| 12 experts' weights at DRAM peak (12 x 19.9 MB bfp4 at 512 GB/s) | 467 | 9.33 | 46 % | arithmetic |
| weight stream below peak (the op streams at 438 GB/s) | 78 | 1.57 | 8 % | syn `all12x1` = 545 us: 12 experts, 1 row tile each |
| median chip's compute beyond the stream (~54 row tiles, 11.7 active experts) | 86 | 1.72 | 9 % | flat median chip 631 us; syn `all12x4` (48 tiles) 623 us |
| slowest chip's extra work over the median chip (imbalance) | 295 | 5.90 | 29 % | flat slowest chip 926 us vs median 631 us |
| combine exposed beyond the slowest chip's experts | 80 | 1.60 | 8 % | rec 1006 us vs flat slowest chip 926 us |
| **fused op (rec)** | **1006** | **20.13** | | in-chunk (WD.6) slowest chip 19.66 ms, fastest chip 17.60 ms |

Reading the parts:

- **Fixed cost.** The flat op with no expert active takes 8 us. DS41-299's 205 us intercept was an extrapolation, not
  a cost.
- **The expert matmuls.** w1 and w3 are already fused: the gate/up cores compute both in one pass (`glu_faces.hpp`).
  - With one expert active, a 32-row tile costs 6.7 us: syn one-expert 1 / 4 / 16 / 48 tiles = 68 / 96 / 179 / 384 us.
    This is the gate/up (w1 / w3) pipeline. Each of the 48 gate/up cores does 31.5 MFLOP a tile, which is 5.69 us at
    LoFi peak, so the pipeline runs at 85 % of peak. The w2 (down) stage is 32 cores, 4.27 us at peak, and runs
    behind it (DS41-299).
  - With all 12 experts active, an extra tile costs only 2.3 us (syn `all12x1..x8`: 545 / 573 / 623 / 738 us). The
    weight stream hides most of the FPU work there.
  - One expert's first tile costs 68 us: 39 us of weights at peak plus the pipeline's fill and drain.
- **Waits on dispatch data: none inside the op.** On every chip `routed_experts_combine` starts 0.1 us (median) after
  that chip's `sparse_dispatch_2d` ends (WD.6). The dispatch program covers delivery: 7.0 ms a chunk, 13 cores.
- **The barrier.** In the chunk, every chip's program lasts at least 17.6 ms a chunk (fastest chip). That is far above
  the median chip's own expert work (12.6 ms): the fast chips wait for the slowest chip's rows (the combine) and at
  the start barrier.
- **Fabric and accumulate.** These are the combine's exposed 80 us a layer (30-130 us across layers): rows still in
  flight after the last expert, the last tokens' accumulate and write, and the padding rows. Everything else of the
  combine runs under the experts.

## 2. Roofline

| quantity | value |
|---|---|
| expert weights a chip a layer | 11.7 active experts of 12 on average (min 11.1 a layer) x 19.9 MB = 233 MB; 4.65 GB a chunk a chip |
| routed rows a layer | 49,152 (8192 tokens x top-6); mean chip 1536 rows = 54 row tiles (balanced: 48) |
| FLOPs a chunk, mean chip | 2,174 GFLOP (rows x 2 x 3 x 5120 x 2304) |
| matmul peak a chip | 80 matmul cores (48 gate/up + 32 down) x 4096 FLOP/cycle (LoFi) x 1.35 GHz = 442 TFLOP/s |
| fused op, achieved | weights 4.65 GB / 20.13 ms = 231 GB/s = **45 % of DRAM peak**; mean chip 108 TFLOP/s = **24 % of peak**; busiest chip (2210 tiles a chunk) 249 TFLOP/s = **56 %** |
| flat alone, median chip | ~370 GB/s (72 % of DRAM peak), ~39 % of matmul peak |
| flat alone, slowest chip | 215-303 GB/s, **51-71 % of matmul peak**: compute-bound, not stream-bound |
| floors a chunk | weights at peak 9.33 ms; matmul at the mean chip's rows 4.92 ms |

Clock: 1.35 GHz from the profiler records. WD.6's effective clock was 1.30 GHz, so the FLOP fractions are ~4 % low.

## 3. Load balance (the slowest chip sets the time)

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| busiest chip's row tiles | 112 | 104 | 87 | 102 | 100 | 122 | 113 | 136 | 117 | 137 | 96 | 99 | 127 | 114 | 88 | 92 | 125 | 112 | 137 | 90 |
| hottest expert (rows) | 1723 | 1362 | 1180 | 1358 | 1172 | 1254 | 1562 | 2042 | 2172 | 2476 | 1428 | 2078 | 1428 | 1803 | 1611 | 910 | 2267 | 1810 | 2398 | 1330 |
| flat alone, slowest chip (us) | 964 | 911 | 812 | 920 | 888 | 1008 | 1039 | 1070 | 880 | 990 | 853 | 877 | 1043 | 892 | 801 | 842 | 1020 | 944 | 985 | 788 |
| flat alone, median chip (us) | 627 | 630 | 642 | 641 | 624 | 641 | 640 | 634 | 620 | 627 | 649 | 607 | 618 | 647 | 627 | 623 | 639 | 620 | 632 | 640 |
| rec, re-called (us) | 994 | 1013 | 855 | 1008 | 953 | 1050 | 1090 | 1150 | 956 | 1105 | 922 | 974 | 1172 | 946 | 908 | 939 | 1121 | 1059 | 1058 | 854 |
| rec, in chunk (WD.6, slowest chip, us) | 981 | 951 | 825 | 970 | 902 | 1019 | 1110 | 1101 | 952 | 1029 | 968 | 965 | 1162 | 927 | 901 | 908 | 1108 | 1013 | 1031 | 833 |

- The mean chip has 54 row tiles and the busiest 87-137, so the busiest chip carries 1.6-2.5x the mean (2210 vs a
  balanced 960 summed over layers). The slowest flat chip is the busiest-tiles chip in 16 of 20 layers. In the other
  4 it has 4-19 tiles fewer than the busiest chip, and the active experts and the hottest expert's rows decide.
- Experts are almost all active. 11.1-12 of the 12 per chip are active on average, so every chip streams nearly all
  of its weights every layer. Balance cannot remove the 545 us stream. It can remove the busiest chip's extra
  ~295 us.
- A per-chip fit of the flat op on real routing (640 chip-layers, R² 0.907): us = 77 + 29.8 x active experts + 4.16
  x row tiles.
- MB.1 measures balance over texts, chunks and packings. This record is a single chunk.

## 4. Ranked options (ms a chunk, 4x2k steady 131072, serving path)

Every option changes the MoE, so every one needs the owner's word. Estimates come from the numbers above. Device
time is what moves; host time moves by ~0 in every option (the launches stay the same).

| # | option | est. device ms a chunk | evidence and cost | owner's MoE word |
|---|---|---|---|---|
| 1 | Balance the routed rows over the chips: a placement from co-activation, per-chunk spreading of hot experts' rows, or replicas | ideal -5.9 (to the median chip: 14.2 ms); realistic -1..-3 | §3: 29 % of the call is the slowest chip's excess. But static replicas cut only the tail and the head's remap cost the gain (DS41-303 / DS41-305), and hot experts follow the text (DS41-302). MB.1 is the follow-up | yes |
| 2 | More gate/up matmul cores on the flat plan (48 -> ~72; rule 18 caps matmul cores at 110 and lets the combine's ports / accumulators use the rest of the 120) | -1.5..-2 | the slowest chip is gate/up-bound: 6.7 us a tile at 85 % of the 48-core peak; 72 cores ~4.5 us. Needs a new weight layout (expert-cache rebuild) and a combine that fits the remaining cores. DS41-299's "at most 70 cores under the 11 x 10 cap" predates the 2026-12-01 rule | yes |
| 3 | Overlap the dispatch with the experts: start experts on rows as they land, or prefetch the first experts' weights during `sparse_dispatch_2d` | -2..-4 (dispatch 7.0 ms a chunk is fully serial today) | WD.6: the experts start 0.1 us after the dispatch ends on every chip. A fused dispatch + experts program is new kernel work | yes |
| 4 | Shrink the combine's exposed tail | -0.5..-1 (of 1.6) | rec minus flat on the slowest chip, 30-130 us a layer | yes |
| 5 | Sync main's flat_routed_expert changes: #69366 (down MT=2 batching, Blackhole row-MOP K-runs; names DSv4.1-Flash) and #69365 (stream ring, half-sync passes) | 0..-0.5 | the slowest chip is gate/up-bound, so a faster down stage shows only where down is on the critical path. Cheap: a fork sync as MO.1 / MO.2 | yes |
| 6 | Weight layout / bank placement (stream 438 -> ~500 GB/s) | ~0 today; -0.5..-1 after #1 | only stream-bound chips gain, and the slowest chip is compute-bound | yes |
| 7 | Fuse w1 / w3 | 0 | already fused: the gate/up cores compute both in one pass | - |
| 8 | Fewer row chunks / bigger sub-blocks | ~0 | one expert's tile costs 6.7 us at 85 % of gate/up peak; no per-chunk overhead is visible (the fixed cost is 8 us) | - |

## Reproduce

```
PYTHONPATH=$PWD python -m models.demos.common.bringup gate MI.1 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check
```

Knobs: `MI1_POS`, `MI1_CASE`, `MI1_REPS` (4), `MI1_SYN_LAYER` (3), `MI1_SYN` (1), `MI1_WARM` (2).
`analyse(raw)` / `report_lines` in the test rebuild every table from the raw record without a device.
