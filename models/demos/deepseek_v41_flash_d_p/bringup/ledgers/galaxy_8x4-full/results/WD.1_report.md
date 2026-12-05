# WD.1: where a chunk's time goes (the wall over device time, and the largest non-MoE device sections)

Overseer 2026-12-05, investigation: no model change. Setup:
- galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), the gate's packed env (PL.5's switches), agentic_cc text.
- Code at ae8ea68fe38. One model load on the resident runner.
- Probe: `tests/perf/test_wd1_chunk_time.py`. Tables: `tests/perf/wd1_tables.py`. Clock and sync probe (mesh only,
  no load): `tests/perf/test_wd1_sync_probe.py`.
- Raw records: `/scratch/dnijemcevic/wd1/wd1.json.gz` (20 cells) and `/scratch/dnijemcevic/wd1/clock_ghz.json`.

Cells: 4x2k, 8x1k, 4x1792s and 1x8k (the packed ladder's harness chunk), plus `single` (one 8192 request,
PACKED=off, host ids: the single path's private harness, as HP.1's single8192). Each at 131,072 and 1,024,000, steady
and resumed.

Per cell:
- warm-up;
- 7 plain walls (the ladder's clock);
- 7 instrumented walls: host marks at every wrapped model call, plus device-clock stamps at the clock's start, the
  embed, every layer entry and the end (GZ.1's `gather_hide.Stamps`, never the per-op device profiler);
- 3 fine runs: a stamp before every section signpost of layers 0, 1, 2, 8 and 14;
- 2 light real-time-profiled runs (program records only);
- 1 real-time-profiled run with every call (the plain profile's per-op rows, with each program's core count).

Program builds after warm-up: 0 in all 20 cells. The instrumentation's cost: instrumented walls are within +-0.5 ms of
the plain walls in 17 of 20 cells.

## Answer

1. **What the ladder's "device ms" is.** It is the sum of every program's start-to-end span, per chip, from the
   real-time profiler, on the slowest chip (`ladder_common._device`, `profiler.charge_rt`). It is not a first-to-last
   span.
   - The rt profiler cannot hold two programs of one command queue open at once (DS41-331). So the per-chip sum equals
     the per-chip union in every cell (measured: union == sum). Gathers that run beside compute on the gather column
     are not double counted; they are booked over the compute's time instead (K-83).
   - The rt timestamps are converted with a frequency calibrated at idle.
   - So "exposed host" = wall - Σ spans. It contains four things: the device's idle time (host-bound stretches and
     dispatch gaps), the end-of-chunk sync, the device time the idle-calibrated clock misses (point 4), and minus any
     K-83 over-booking.
2. **At 131,072 the 10-13 ms is, in order of size:**

   | part | ms a chunk | cause |
   |---|---|---|
   | Host-bound prefix | 7.4-8.3 (packed), 5.1-7.7 (1x8k / single) | the prologue (2.6-3.4 packed, 1.9-2.1 single / 1x8k) plus layers 0, 1 and 2 (L0 1.3-2.4, L1 0.4-1.0, L2 0.9-3.2). The device has no backlog yet and waits for the host's launches. |
   | Dispatch gaps of the device-bound layers 3-20 | 1.2-2.8 | ~0.1 ms a layer: ~22 programs a layer, ~4-8 us between programs. The host leads by 2-24 ms there. |
   | Clock deficit | 1.6-3.0 | the chips' clock (AICLK) runs 2-3 % below the idle-calibrated rate while the chunk runs. This is device time the ladder's device ms do not count (new: DS41-505). |
   | Sync at the end | 0.17 | measured on the idle mesh |

   The host enqueue of the whole chunk ends 20-33 ms before the device finishes. From layer 3 on, no host work is
   exposed.
3. **At 1,024,000 the ladder's "exposed host" (0.8-13.5 ms) is not a usable number.**
   - The rt profiler books 3.2-5.8 ms more device time in layer 2's indexer than the device clock elapses there
     (K-83: the gather column's sends beside the indexer score). In those cells the ladder's device ms is inflated.
   - The profiled run's device ms also varies by up to 8 ms between runs (8x1k resumed: 118.2 in the per-call run vs
     110.1 in the light runs, same chip).
   - The stamped split is stable: host-bound prefix 5.1-7.2 ms, dispatch gaps 2.2-4.0, clock deficit 2.3-4.2, sync
     0.17.
4. **New: the chips run below their nominal clock under load, by different amounts per chip (DS41-505).**
   - Idle, every chip's stamp clock runs at 1.3508-1.3510 GHz.
   - During a chunk, the effective rate over the chunk is 1.30-1.32 GHz on the median chip and 1.25-1.30 on the
     slowest (chips 17 and 24, device ids 31 and 25, every cell).
   - A 100 ms burst of 110-core bf16 matmuls on all chips drops every chip to 1.06, then 0.89, then 0.83 GHz on three
     back-to-back bursts.
   - The same 200 matmuls took 91.9, 109.3 and 117.0 ms of host time on those bursts. That slowdown needs no stamps to
     see, so the clock really drops: the stamps are not misreading it.
   - Effects: the ladder's device ms are 2-4 % short of real device time, and the per-chip stamp clocks drift apart
     (1.5-3 % over a chunk). A kernel pick that raises power density may be partly eaten by the clock.
   - Cause not isolated (power, thermal or current limit). This is a question for the owner and the hardware side.
5. **The largest non-MoE device sections at 4x2k 131,072** (section 2):
   - attention 23.9 ms: sparse_sdpa 9.5, wq_b 4.2, wo_b 3.1, wo_a 2.6, the two RoPE layout chains 3.4.
   - attn + ffn residual mhc_post 7.0 ms.
   - indexer 3.9 ms (ring score 3.3).
   - top-k 1.3 ms.
   - compressor 2.3 ms (~30 small ops a source layer).
   - engram 2.5 ms.
   - At 1,024,000 the ring indexer score is the largest non-MoE op: 7.4 ms a call, 22.2 ms a chunk, ~30 % of its
     matmul peak.
   - The MoE (experts) is 35-36 ms a chunk at 131k and 33-34 at 1M: 37-39 % / 29-30 % of the wall. Not touched.
6. **Ranked picks** (section 3). The single largest lever is serving-side: pipeline the next chunk's host prefix under
   the previous chunk's device tail, 5-8 ms a chunk in back-to-back serving. It needs the ids without a blocking
   CQ-0 read, which is an owner / contract decision.
   - Without that: fuse the source layers' index-table math (26 eltwise ops -> 1 native op), ~1 ms at 131k.
   - Merge mesh_partition into one mesh program, 0.4-0.8 ms.
   - Port the packed prologue's Python, 1-1.5 ms.
   - Device picks: the ring indexer score's head reduction on the FPU (-1.6 ms at 131k, up to -11 ms at 1M), the
     attention matmul re-sweep on the Galaxy (-1.5..-2.5 ms), mhc_post (-2..-3.5), the RoPE chains fused into their
     neighbours (-1.6..-3.4), and sparse_sdpa's row reuse (-3..-5, large).

## 1. The wall split per cell

All values in ms a chunk on the ladder's chip (the largest Σ spans), medians over the instrumented runs. Columns:
- **wall**: plain median.
- **device**: the ladder's Σ spans from the per-call profiled run.
- **prologue**: clock start -> layer 0's entry: ids readback, begin_packed, tables, engram submit, embed.
- **L0 / L1 / L2 / L3-L20**: device elapsed minus device busy (stamps for elapsed, rt for busy).
- **clock deficit**: (wall - 0.17) - the end stamp's device time.
- **over-booked**: rt busy above the stamped elapsed (K-83).
- **rest**: what the terms do not cover. It is the difference between the profiled and the timed runs; large at 1M
  because of the booking.
- **lag at end**: how far the device is behind the host when the host's last launch is done.
- **eff. GHz**: the stamp clock over the chunk (ladder chip / median chip / slowest chip). 1.351 idle.

| cell | wall | device | exposed | prologue | L0 | L1 | L2 | L3-L20 | of it L8 + L14 | clock deficit | sync | over-booked | rest | host enqueue | lag at end | eff. GHz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4x2k steady 131072 | 92.8 | 82.4 | 10.5 | 2.76 | 2.28 | 0.58 | 2.02 | 1.82 | 0.12 | 1.55 | 0.17 | 0.19 | -0.53 | 67.8 | 22.4 | 1.321 / 1.314 / 1.295 |
| 4x2k resumed 131072 | 95.2 | 82.0 | 13.2 | 2.64 | 1.87 | 0.75 | 2.14 | 2.14 | 0.17 | 1.56 | 0.17 | 0.03 | +1.97 | 68.6 | 22.8 | 1.322 / 1.314 / 1.296 |
| 8x1k steady 131072 | 94.3 | 83.3 | 11.1 | 3.39 | 2.41 | 0.41 | 2.06 | 1.39 | 0.00 | 2.16 | 0.17 | 0.22 | -0.71 | 71.4 | 19.7 | 1.315 / 1.316 / 1.297 |
| 8x1k resumed 131072 | 93.9 | 83.5 | 10.4 | 3.09 | 1.77 | 0.59 | 2.25 | 1.76 | 0.18 | 1.79 | 0.17 | 0.25 | -0.77 | 71.6 | 20.4 | 1.318 / 1.314 / 1.300 |
| 4x1792s steady 131072 | 92.2 | 82.0 | 10.2 | 3.00 | 1.94 | 0.44 | 2.20 | 1.70 | 0.26 | 1.98 | 0.17 | 0.30 | -0.97 | 69.8 | 20.4 | 1.315 / 1.311 / 1.285 |
| 4x1792s resumed 131072 | 92.4 | 80.9 | 11.5 | 2.75 | 2.24 | 0.81 | 2.07 | 2.32 | 0.27 | 1.93 | 0.17 | 0.12 | -0.63 | 68.4 | 21.5 | 1.316 / 1.313 / 1.283 |
| 1x8k steady 131072 | 89.6 | 79.8 | 9.8 | 1.90 | 1.36 | 0.96 | 0.87 | 2.49 | 0.63 | 2.20 | 0.17 | 0.01 | -0.18 | 54.1 | 32.5 | 1.311 / 1.311 / 1.271 |
| 1x8k resumed 131072 | 92.0 | 81.4 | 10.6 | 1.92 | 1.30 | 0.76 | 1.35 | 2.28 | 0.73 | 2.02 | 0.17 | 0.00 | +0.83 | 57.4 | 31.9 | 1.315 / 1.314 / 1.283 |
| single steady 131072 | 89.6 | 79.5 | 10.2 | 2.07 | 1.45 | 0.89 | 3.24 | 2.13 | 0.72 | 3.03 | 0.17 | 0.00 | -2.82 | 54.8 | 29.7 | 1.302 / 1.310 / 1.281 |
| single resumed 131072 | 91.6 | 81.2 | 10.4 | 1.90 | 1.49 | 0.64 | 1.58 | 2.78 | 0.84 | 2.19 | 0.17 | 0.01 | -0.36 | 59.8 | 30.1 | 1.312 / 1.305 / 1.270 |
| 4x2k steady 1024000 | 114.1 | 109.0 | 5.1 | 3.30 | 1.45 | 0.73 | 0.00 | 3.49 | 0.97 | 3.14 | 0.17 | 3.86 | -3.29 | 68.4 | 42.2 | 1.308 / 1.304 / 1.251 |
| 4x2k resumed 1024000 | 115.0 | 102.3 | 12.7 | 2.78 | 1.29 | 0.53 | 0.51 | 3.31 | 0.91 | 2.30 | 0.17 | 0.25 | +2.02 | 69.0 | 40.1 | 1.317 / 1.300 / 1.258 |
| 8x1k steady 1024000 | 121.2 | 114.1 | 7.1 | 4.21 | 1.66 | 0.35 | 0.31 | 2.65 | 0.45 | 2.93 | 0.17 | 0.22 | -4.97 | 85.1 | 43.6 | 1.311 / 1.307 / 1.285 |
| 8x1k resumed 1024000 | 120.8 | 118.2 | 2.6 | 4.14 | 2.16 | 0.33 | 0.33 | 2.21 | 0.51 | 3.18 | 0.17 | 0.04 | -9.89 | 74.1 | 39.6 | 1.308 / 1.308 / 1.275 |
| 4x1792s steady 1024000 | 115.9 | 115.1 | 0.8 | 3.75 | 1.96 | 0.33 | 0.00 | 2.34 | 0.50 | 3.40 | 0.17 | 5.84 | -5.25 | 73.2 | 37.3 | 1.304 / 1.304 / 1.266 |
| 4x1792s resumed 1024000 | 115.9 | 107.3 | 8.6 | 3.03 | 2.19 | 0.32 | 0.00 | 2.58 | 0.51 | 4.20 | 0.17 | 3.23 | -0.69 | 72.4 | 38.8 | 1.295 / 1.304 / 1.261 |
| 1x8k steady 1024000 | 111.9 | 100.1 | 11.7 | 2.57 | 2.62 | 0.18 | 0.37 | 2.63 | 0.94 | 3.44 | 0.17 | 0.02 | -0.21 | 64.9 | 42.9 | 1.302 / 1.301 / 1.250 |
| 1x8k resumed 1024000 | 112.8 | 102.1 | 10.7 | 2.25 | 1.36 | 0.43 | 0.78 | 3.39 | 1.24 | 3.19 | 0.17 | 0.27 | -0.60 | 69.1 | 41.4 | 1.307 / 1.302 / 1.249 |
| single steady 1024000 | 113.9 | 100.4 | 13.5 | 2.45 | 3.17 | 0.32 | 1.29 | 3.95 | 1.16 | 2.68 | 0.17 | 0.00 | -0.49 | 66.9 | 38.5 | 1.312 / 1.300 / 1.254 |
| single resumed 1024000 | 115.2 | 101.9 | 13.2 | 2.25 | 3.33 | 0.24 | 0.84 | 3.47 | 1.06 | 2.67 | 0.17 | 0.03 | +0.29 | 67.6 | 40.1 | 1.313 / 1.304 / 1.263 |

The plain walls match PL.5 within +-1.5 ms: 4x2k 131k 92.8 vs 93.3; 8x1k 94.3 vs 94.5; 1x8k 89.6 vs 93.1 (DS41-500
bimodal); 4x2k 1M 114.1 vs 115.9. The `single` cells are the private harness: PL.5S private 89.2 / 91.0 / 115.5 /
117.6. The served single entry is ~3 ms above it at 131k (PL.5S 92.2 / 94.1).

### 1a. Where each exposed ms comes from

**Prologue: 2.6-3.4 ms packed, 1.9-2.1 ms single / 1x8k.** All of it is host work on an idle device (device busy
0.2-0.3 ms). Host ms at 4x2k / 8x1k 131k (instrumented median):
- ids readback 0.72 / 0.83: `packed_device.ids_from_input`, 8 `from_device` reads of mesh column 0, the last one
  blocking.
- begin_packed per-segment Python 0.45 / 0.75: note_tokens 0.16 / 0.26 and begin_chunk 0.28 / 0.49.
- PackedChunk build + bind 0.52 / 0.63 (0.72 / 0.91 at 1M).
- engram submit 0.69 / 0.82.
- device ids 0.10.
- embed 0.36.
- Glue Python ~0.2.

On the single path: embed 1.33 ms (host ids -> device; 1.63 at 1M) and engram submit 0.65.

**Layer 0: 1.3-2.4 ms (3.2-3.3 on single 1M).** Host-bound from the first op to the MoE: the stamps' lag stays at
0.00 +- 0.03 ms through the attention. 4x2k 131k, per section (device elapsed / host / device busy):
- kv: 0.93 / 0.96 / 0.03. Two stock `mesh_partition` calls, ~0.35 ms of host each, plus rms_norm, chunk_program and
  rope.
- attn_region: 0.62 / 0.63 / 0.07 (glued send, untilize, multiply).
- attention: 1.20 / 0.79 / 0.95.
- q_a / attn_hc / attn_norm: ~0.35 between them.

From the experts on, the device builds its first backlog (1.9 ms at L1's entry).

**Layer 1: 0.4-1.0 ms.** The engram wait for layer 1's job: 0.9-2.4 ms of host blocked
(`engram_wait_L1`: 0.94 4x2k, 2.40 1x8k, 2.56 single). The device mostly works off its backlog meanwhile.

**Layer 2 (first KV source): 0.9-3.2 ms at 131k, 0.0-1.3 at 1M.** The host spends 8.1-8.8 ms in L2 for 5.7-5.9 ms of
device work. The backlog it enters with (1.6-2.2 ms) runs out. Sections (4x2k 131k: elapsed / host / busy / idle):
- indexer: 2.75 / 1.87 / 1.30 / 1.45. 13 calls, incl. 2 stock mesh_partition, 2 linears, 2 rms_norm, 2 rope,
  unpack and the score.
- attn_index: 1.06 / 2.00 / 0.14 / 0.92. **26 eltwise calls** on 256 x 512 fp32 / u32 (to_layout, bitcast, typecast,
  add / multiply / floor / clone / subtract x 2, ge, where, concat): the index table of the sparse attention.
- compressor: 0.66 / 2.35 / 0.64 / 0.03. ~30 calls; its host is absorbed by the backlog.

At layers 8 and 14 the same sections cost the same host (attn_index 1.9-2.0, compressor 1.8-2.1 ms), but the device
is 4-13 ms behind there, so none of it is exposed. At 1M, L2's device work (the indexer, 7.7 ms) outlasts its host
time, so only the single path's L2 shows (0.8-1.3 ms).

**Layers 3-20: 1.2-2.8 ms at 131k, 2.2-4.0 at 1M.** The device leads by 1.8-43 ms in every one of these layers, so
these are device-side gaps:
- ~0.1 ms a light layer (~22 programs a chip a layer: ~4-8 us between programs);
- L7 0.3-0.5: the layer where layer 14's deferred engram job runs on the worker (host 3.7-3.9 ms in L7);
- L8 + L14 0.0-1.2: more at 1M (their indexer regions).

The light rt runs agree where their own device kept a backlog: 0.08 ms of gaps a light layer.

**Clock deficit: 1.6-3.0 ms at 131k, 2.3-4.2 at 1M.** This is time the device was working that the idle-calibrated
clocks do not count. See DS41-505:
- From the end stamp to the sync's return takes 1.7-4.4 ms on the ladder chip. On the idle mesh, a stamp + sync takes
  0.167 ms (test_wd1_sync_probe).
- The end stamps of the 32 chips spread by 1.5-5 ms. The spread grows linearly from the first layer on: chip 17
  runs 1.5-3 % fewer ticks than the median at every layer boundary, though every layer ends in a cross-chip
  collective.
- Converting with each chip's own idle rate does not remove it: the idle rates are equal to 1e-4.

**The end: 0.17 ms.** The sync's own latency.

**Not in the exposed time:**
- The host's launches of layers 3-20 (host 1.8-2.3 ms a light layer; ~7.3-7.9 at L8 / L14).
- The engram job of layer 14.
- The serving acks: the ladder's serving entry adds -0.7..+1 ms (PL.5).

## 2. Non-MoE sections per op (4x2k, steady, 131,072)

Rows: the per-call profiled run, ms on the ladder's slowest chip summed over the chunk's 21 layers. Cores: the largest
core count of any of the op's programs.

Floors use per chip:
- matmul 4096 FLOP / cycle a core at LoFi, half that at HiFi2 (attention: HiFi2), 1.35 GHz;
- DRAM 410 GB/s achievable (80 % of 512);
- bfp8 = 1.0625 B, bfp4 = 0.5625 B.

The chips ran at ~1.31 GHz (DS41-505), so a compute floor is ~3 % optimistic.

| section | op | per-chip shape | calls | ms | us a call | cores | bound | floor a call | what would save |
|---|---|---|---|---|---|---|---|---|---|
| attention | sparse_sdpa (history) | q 64x256x512 bf16, ckv 532480x320 u8 (4-bit rows) | 18 | 9.52 | 529 | 110 | neither: 21.5 GFLOP = 72 us HiFi2; distinct rows <= 256 x 640 x 320 B = 52 MB = 128 us | 72-128 | **row reuse**: a chip's 256 queries of one segment pick largely overlapping top-512 sets; gather the union once per core group instead of per query (fork kernel). 13 % of compute peak today. |
| attention | grouped_matmul wq_b | 256x1280 · 1280x32768 bfp8 | 20 | 4.21 | 210 | 88 | DRAM: 44.6 MB of weights = 109 us; 21.5 GF = 90 us HiFi2 | 109 | 53 % of DRAM floor: re-sweep its program config on the Galaxy (owner note: Galaxy re-sweep pending), up to 110 cores. |
| attention | linear wo_b | 256x8192 · 8192x5120 bfp8 | 20 | 3.14 | 157 | 88 | DRAM 44.6 MB = 109 us | 109 | 70 % of floor; same sweep. |
| attention | grouped_matmul wo_a | 8x256x4096 · 8 groups x 4096x1024 bfp8 | 20 | 2.63 | 131 | 80 | DRAM 35.6 MB = 87 us; 17.2 GF = 80 us | 87 | 66 % of floor; same sweep. |
| attention | rope chain q (rotary_embedding_indexed) | 256x32768 bf16 -> head-major | 20 | 1.84 | 92 | 110 | DRAM: 33.5 MB in + out = 82 us | 82 | at 89 % of its floor: the op is a full-width layout pass (64 heads x 512, rope on 64 of them). Only removable by writing wq_b's output head-major with the rope in its epilogue. |
| attention | rope chain out (unrope + layout for wo_a) | 64x256x512 bf16 | 20 | 1.60 | 80 | 110 | DRAM 33.5 MB = 82 us | 82 | at ~100 %: fold the unrope into sparse_sdpa's writer (it already writes this tensor). |
| attention | sparse_sdpa (window, layer 0 / 1) | 64x256x512 · 1408x512 bf16 | 2 | 0.67 | 334 | 110 | | | |
| attn_residual | mhc_post | x 256x5120 + streams 256x20480 bf16 | 20 | 4.20 | 210 | 114 | DRAM: ~26 MB a call = 64 us | 64 | 30 % of the DRAM floor (X.7: 25-30 %). Probe whether its fp32 stats / Sinkhorn part is the limit; then the kernel. |
| ffn_residual | mhc_post | same | 20 | 2.80 | 140 | 120 | DRAM ~26 MB = 64 us | 64 | 46 % of floor; the same kernel. |
| ffn_residual | layer_send (window carry) | 192x512 bf16 | 20 | 0.88 | 44 | 9 | latency (fabric) | | small |
| indexer | ring_indexer_score | q 32x256x128 bfp4, keys 32768 of 524288x128 bfp8 | 3 | 3.26 | 1087 | 88 | compute: 68.7 GF = 289 us HiFi2 (145 LoFi), + ReLU x weight + a 32-head reduction a score on the SFPU | 289 | 27 % of HiFi2 peak; at 1M 7.39 ms a call (537 GF = 2.26 ms; 31 %). **The head reduction as a matmul on the FPU** (relu(QK) x w as a second GEMM) instead of per-element SFPU work. |
| indexer | linear x 3 (q_b, weights, input) + rms_norm, rope, typecast, unpack | | 18 | 0.66 | | 8-110 | small | | part of the attn_index / indexer host work (section 1a) |
| indexer_topk | topk_large_indices | 256 x 32768 valid (524288 wide) bf16 | 3 | 1.32 | 441 | 120 | compute (sort) | | the block path (BSEL) is slower below 196608 keys (PB.FBM). Nothing new. |
| history_gather | chunk_program (owned history sends) | | 6 | 1.32 | 219 | 9 | fabric; on the gather column beside compute (PK.2: 0.8-1.0 ms exposed at 131k) | | done by GH.1 / RS.1 / KT.1 |
| compressor | ~30 ops a source layer: pair_pool 0.33, 4 high_bw_all_gather 0.50, linear 0.13, 3 untilize 0.21, 2 reshape 0.11, 2 multiply 0.12, 2 embedding 0.11, cast + pack 0.06, row writes 0.07 | | ~90 | 2.34 | 15-110 | 8-120 | launch / latency-bound small ops | | fuse into 3-4 native ops: ~-1 ms device, ~-1.5 ms host a source layer (exposed only at L2 at 131k) |
| engram_kv | minimal_matmul | 1024x6144 · 6144x6400 bfp8 | 2 | 0.79 | 394 | 110 | compute: 80.5 GF = 271 us HiFi2 | 271 | 69 % of peak: near floor |
| engram_kv | all_to_all_async_generic | 1024x6400 bf16 | 2 | 0.33 | 167 | 18 | links | | small |
| engram_add | mhc_pre_pack + mhc_post | | 4 | 0.74 | | 110-120 | DRAM | | the mhc_post kernel pick covers it |
| engram_rows | unpack_fp8_rows_targets + all_gather | | 3 | 0.56 | | 12-120 | | | small |
| q_a | linear + rms_norm + typecast | 256x5120 · 5120x1792 bfp8 | 51 | 1.52 | | 80-110 | DRAM 9.7 MB = 24 us vs 50 measured | | 48 % of floor; same Galaxy sweep |
| attn_region | layer_send glued (1 core) + untilize (8 cores) + multiply | | 60 | 1.14 | 36 / 17 / 4 | 1 / 8 / 120 | latency | | small |
| attn_index | 26 eltwise ops (index table) | 256x512 fp32 | 78 | 0.43 | ~5 | 8-120 | launch-bound (5 us of device, ~75 us of host a call) | | **one native op: -0.3 ms device, -1.9 ms host a source layer** |

Section totals (the per-call run, ms; at 4x2k 1M in brackets):
- experts 35.2 [32.8];
- attention 23.9 [27.5];
- attn_residual 4.2 [4.0];
- indexer 3.9 [30.2, of it the score 22.2; the rest is K-83 booking];
- ffn_residual 3.7 [3.7];
- compressor 2.3 [2.4];
- q_a 1.5;
- indexer_topk 1.3 [0.7];
- history_gather 1.3 [0.4];
- attn_region 1.1 [1.2];
- engram 2.5 [1.9].

## 3. Ranked picks

Savings in wall ms a chunk. Where only the device time drops, the saving shows in the wall only where the layer is
device-bound: from L3 on at 131k, everywhere at 1M.
- **Steady / resumed** behave alike (section 1), so one number covers both unless stated.
- **single**: the private single path. The served single entry has the same layers.
- **Agent-hours** are scaled from this run's picks: OP.1 ~6 h (merging 32-program ops), RS.1 ~1.5 h (host Python
  cut), DT.1 / KT.1 ~3-4 h.

| # | pick | 4x2k | 4x1792s | 8x1k | single | evidence | agent-h | risk to the owner's rules |
|---|---|---|---|---|---|---|---|---|
| 1 | **Pipeline the chunk prologue and L0-L2's launches under the previous chunk's device tail.** The host is done 20-43 ms before the device at every chunk's end, but the next chunk cannot start: its first act is a blocking ids read on CQ 0 (HP.2), which waits for the whole previous chunk. Read the engine input's ids on a second command queue, or take them from the engine's host side; then the prologue, the engram L1 job and layers 0-2's launches run while the device still works. | -6..-7.5 (131k), -4.5..-5.5 (1M) | -6..-7.5 / -4.5..-5.5 | -6.5..-8 / -5.5..-6.5 | -5..-7 / -5.5..-6.5 | host-bound prefix 7.4-8.3 / 5.1-7.7 ms (table, section 1); lag at end 20-43 ms | 8-12 | **tt-d-gen contract**: the engine input is a device tensor; reading it on CQ 1 needs the mesh opened with 2 command queues (spec `device_params`, owner) and an event so CQ 1 waits only for the input's write. Serving never rebuilds: unaffected. No per-chunk host derivation: the engram hash is the approved exception. Determinism: chunk n+1's device work stays ordered after chunk n on CQ 0. Shows only in back-to-back serving: the ladder syncs every chunk, so it needs a two-chunk wall to measure. |
| 2 | **The ring indexer score's head reduction on the FPU** (ring_indexer_score fork: relu(q k) x w summed over 32 heads as a second matmul, not per-element SFPU work) | -1.6 (131k), up to -11 (1M) | same | same | -1.5 / up to -10.7 | 1.09 ms a call at 131k (27 % of HiFi2 peak), 7.39 at 1M (31 %); 3 a chunk | 8-12 | Matmul phases <= 110 cores (88 today). Summation order changes, so the scores move within bf16 noise: judge by the indexer's top-k overlap gates and the reference check. Native C++ op. Deterministic. |
| 3 | **Attention matmuls re-swept on the Galaxy** (wq_b, wo_b, wo_a, q_a: tests/perf/test_matmul_sweep.py; 80-88 cores today, 110 allowed) | -1.5..-2.5 (device; wall from L3 on: all of it) | same | same | same | 53-70 % of the DRAM floor (section 2) | 2-4 | Configs only. 110 cores for matmul (MAX_WORKER_CORES). Bytes identical: a matmul config does not change the arithmetic order of a K-block, but check bit-identity per config as P.23 did. |
| 4 | **The source layers' index table (attn_index, 26 eltwise ops) as one native op** | -1.0 (131k: L2's 0.9 idle + device 0.3), -0.3 (1M) | -1.0 / -0.3 | -1.0 / -0.3 | -0.8..-1.0 / -0.3 | L2 attn_index: host 2.0 ms, device 0.14, idle 0.92 (section 1a) | 3-4 | Native C++ op from the start (rule 21). Integer / exact float math: bytes identical. Per-chunk values stay device data (rule 20). Eltwise: no matmul-core cap. |
| 5 | **mhc_post kernel** (attn and ffn residual + engram add: 7.3 ms, 30-46 % of the DRAM floor) | -2..-3.5 | same | same | same | section 2; X.7 | 6-10 | Probe first whether the fp32 stats part limits it. The fp32 accumulation must stay. Matmul phase within 110 cores. Native. |
| 6 | **The two RoPE layout chains folded into their neighbours** (unrope into sparse_sdpa's writer: -1.6; q rope + head-major layout into wq_b's output: -1.8) | -1.6..-3.4 | same | same | same | both at 89-100 % of their DRAM floor: only removal pays | 8-12 each | Fork kernels (sparse_sdpa, the matmul writer). RoPE stays bf16 / HiFi4-exact (DS41-83). The matmul part of a fused op within 110 cores. |
| 7 | **The mesh_partition calls of L0 (kv) and L2 (indexer) merged** into one mesh program, or the fork's row slice (OP.1's method, DS41-499) | -0.4..-0.8 (131k), -0.3 (1M) | same | same | -0.4..-0.7 | L0 kv: 0.96 ms host for 0.03 device; 4 calls a chunk, ~0.35 ms of host each | 2-3 | Stock op calls replaced by a fork or a merged program: bytes identical. No per-chunk attribute. |
| 8 | **The packed prologue's Python in C++ / precomputed** (begin_packed per segment, PackedChunk build, engram submit bookkeeping, ids readback as one read) | -1.0..-1.5 (more at 8 segments) | -1.0..-1.5 | -1.3..-2.0 | -0.5 | prologue host items (section 1a) | 4-6 | No per-chunk host derivation beyond today's (the engram hash only). Subsumed by pick 1 if pick 1 lands. |
| 9 | **The compressor's ~30 ops a source layer fused into 3-4 native ops** | -1.0 (device), + L2's host share at 131k | same | -1.2 | -0.8 | 2.3-2.8 ms device, ~2 ms host a source layer | 6-8 | Native ops. Formats unchanged (fp8 index keys, 4-bit ckv: rule 7). Deterministic. |
| 10 | **sparse_sdpa row reuse** (gather a segment's union of selected rows once per core group) | -3..-5 | same | -2.5..-4.5 (more segments, less overlap) | -3..-5 | 529 us a call, 13 % of compute peak, above its DRAM floor | 16-24 | A large fork kernel change. Softmax statistics in fp32 as today. Within 110 matmul cores. |

Not ranked as picks:
- **Device-side gaps of the light layers: 1.2-4.0 ms.** About 22 programs a layer, ~4-8 us between them. Only fewer
  programs (fusion: picks 4, 6, 9) or a trace would remove them. A trace touches the serving no-rebuild rule (every
  per-chunk value must stay device data); P.57 replayed one layer bit-identical.
- **The clock deficit: 1.6-4.2 ms.** This is hardware behaviour (DS41-505), a question for the owner / hardware.
  - It also means that a pick which raises the chips' power (denser matmuls, picks 2, 3, 5, 10) may lose part of its
    gain to a lower clock. Judge such picks by the wall and the stamps, never by the rt device ms alone.
- **MoE (experts): 32.8-36.0 ms a chunk** (35-39 % of the wall at 131k, 29-30 % at 1M). Out of scope without the
  owner's word.

## 4. Method notes and traps found

- **The real-time profiler with per-call patching (`calls=True`) doubles the wall** (212 vs 92 ms). Its gaps say
  nothing about the host (DS41-309 again, now 2x). Even the light rt run (no patching) had 137-386 ms walls, with
  stalls of up to 18 ms in single layers. So both rt runs here only give busy time and op rows. Elapsed time and idle
  come from the stamps of clean runs.
- **Stamp clocks are AICLK-based** and run 2-4 % slow under load, differently per chip (DS41-505). The split above
  keeps the stamps in idle-calibrated ticks, as the rt profiler does: the per-layer idle is then directly comparable
  with the rt busy, and the whole deficit appears as one term at the end.
- **K-83 at 1M:** a profiled run books the gather column's programs over the indexer score of layer 2 (busy above
  elapsed by 3.2-5.8 ms). The per-call run's device ms also moved by up to 8 ms against the light runs in the same
  cell. The ladder's 1M "host exposed" is therefore not a measurement of host time.
- **The begin stamp's launch latency** is inside the measured 0.167 ms (stamp + sync on the idle mesh).

## Re-run

    ENV="BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode"
    # the cells (one load, ~15 min after it):
    python -m models.demos.common.bringup.devjob start wd1 -- python -m models.demos.common.bringup.resident submit \
      --spec $BRINGUP_SPEC --cmd "$ENV WD1_POS=131072,1024000 WD1_CASES=4x2k,8x1k,1x8k,4x1792s,single \
      scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_wd1_chunk_time.py"
    # the clock / sync probe (mesh only, seconds):
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "$ENV scripts/run_safe_pytest.sh \
      --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_wd1_sync_probe.py"
    # tables:
    PYTHONPATH=$PWD python -m models.demos.deepseek_v41_flash_d_p.tests.perf.wd1_tables /scratch/$USER/wd1/wd1.json.gz [fine]
    PYTHONPATH=$PWD python -m models.demos.deepseek_v41_flash_d_p.tests.perf.wd1_tables /scratch/$USER/wd1/wd1.json.gz ops "4x2k|steady|131072"

## Overseer notes

- OV-3: n/a. Nothing padded or inflated; no kernel or model code touched (probe tests only).
