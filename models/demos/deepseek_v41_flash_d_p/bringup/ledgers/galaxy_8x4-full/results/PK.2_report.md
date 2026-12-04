# PK.2: how much of a packed chunk's owned history / key sends is exposed at short histories

OWNER 2026-12-03 (PK.1 fix 5; investigation, no model change). galaxy_8x4, chunk 8192, layers 0-20
(DECODER_SKIP=decode), PL.3's packed switches, code at a1cacb77cb3 (PF.2 / PF.3 / PF.4 in). ONE model load on the
resident runner, three probe passes in it. Probe: `tests/perf/test_pk2_send_exposure.py`. Tables:
`tests/perf/pk2_tables.py`. Raw data:
- `/scratch/dnijemcevic/pk2/exposure.json`: 30 cells, walls, stamps, rt profile, and the hide-off side.
- `exposure_v2.json`: 24 cells, stamps only, with the stall rule fixed (see Method) and the key-tail split.
- `exposure_v3.json`: 8 cells, per-chip spread of the serial key-tail sends.

History: PL.3's ladder history (only the previous chunk was ever written). A send moves the same rows whatever they
hold, so this does not change the send bytes. Every cell was measured steady (write_start = start) AND resumed
(start + 128), for 1x8k, 2x4k, 4x2k, 4x1792s and 8x1k at 51,200, 131,072 and 262,144 (OV-114, OV-115).

## Answer

1. **The owned sends are mostly hidden.** Exposed sends a chunk (stamps, worst chip, median of 10 runs):
   - 51,200: 0.53-0.60 ms.
   - 131,072: 0.80-1.00 ms.
   - 262,144: 1.08-1.82 ms.

   On top of that, the region switches add 0.24-0.49 ms a chunk. With the hiding off (PACKED_GATHER_HIDE=off, every
   send serial), rt device rises by:
   - 51,200: +1.4..+4.8 ms.
   - 131,072: +2.8..+10.4 ms.
   - 262,144: +7.4..+21.3 ms.

   So the regions hide 75-95 % of the send time.
2. **They are not a per-segment cost.** Each source's history, tail and key piece is ONE owned send for every segment
   (`history_gather.owned_range` / `owned_tails_send`, `owned_keys.Keys._send`). Exposure is the same within
   +-0.1 ms for 2x4k, 4x2k, 4x1792s and 8x1k at each history. The 2+-segment chunk pays it once against 1x8k.
3. **PK.1's "chunk_program ~2.1-2.5 ms rt-summed" overstates them (K-83).** On the same chunks the rt profile books
   +1.0..+3.3 ms of chunk_program over 1x8k. The stamps show 0.8-2.0 ms of real exposure, switches included. The
   rest ran beside compute on the gather column.
4. **Every exposed ms, by named send (Table 2):**
   - **Serial key tails** (`Keys.finish`: the chunk's own index-key rows, decoded at the source layer, sent right
     before its score): 0.35-0.50 ms, every history and packing.
     - Source 2: 0.20-0.28 ms. Sources 8 and 14: 0.05-0.10 ms each, for the same row count.
     - It is not chip skew: source 2's send takes 0.20-0.27 ms on the least chip too.
     - About 0.04 ms of it is a host gap before the send.
   - **hist:8 in layer 1's attention region** (131,072, every packing): 0.37-0.48 ms.
     - PB.3H's plan puts source 8's one owned history item in `('attn', 1)`: `_balance` breaks the tie by the key's
       string, so the earliest phase wins.
     - That is the only phase where key piece keys:2 can go (after the decodes, before layer 2's score). keys:2's
       launch waits for the whole hist:8 send.
     - Layers 3-7's attention phases carry nothing.
   - **Over-filled early regions of the joint plan** (262,144, PACKED_LONG_HIDE's `place_joint`): 0.64-1.35 ms.
     - keys:2 + keys:8 are both in attn 1: 0.43 ms worst chip, 0.25-0.34 median.
     - hist:2 in attn 0: 0.15-0.54 ms.
     - hist:8 / hist:14 with keys:14 in attn 2: 0.09-0.27 ms.
     - The plan fills regions earliest-first against COVER_ATTN_MS = 1.6 ms (gather_hide.py:276, tuned at 1M). At
       262k an attention phase computes 1.1-1.7 ms (attn 1: 1.14).
     - attn 3-7 stay nearly empty.
   - **Tails region at layer 2:** 0.03 ms, every cell.
   - **Region switches:** 0.24-0.49 ms. 0.010 ms a region is the floor (8-10 regions). The rest comes from attn 0
     (0.08-0.12), tails 2 (0.05-0.13) and attn 1 / attn 2 (0.08-0.10 in some cells).
5. **The per-segment overhead of PK.1 section 4 is mostly not the sends (Table 4).** At 51,200 steady, 8x1k over 1x8k
   is +8.2 ms rt device. Of that:
   - Inherent (more histories): +1.7 ms (index-key decodes +1.0, packs, score, sparse_sdpa lanes).
   - Snapshot / window sends (layer_send): +2.4 ms.
   - Glued-path glue: +1.0 ms.
   - Exposed owned sends + switches: 0.9 ms.
   - The rest is the K-83 booking of hidden sends (+1.6 of the +2.6 chunk_program) and MoE noise.
   - 1x8k pays 0.5-1.0 ms of serial whole-mesh history gathers (high_bw_all_gather) that the packed chunk hides.
   - Walls rise more than device (+13.3 ms): host enqueue is +26 ms for +101 ttnn calls.

## 1. Walls, device, exposure per cell

Wall: median of 10 timed chunks after warm-up (the real previous chunk untimed first; 0 program builds during the
rounds, every cell). rt device: median of 2 rt-profiled runs, slowest chip (K-83: a diagnostic). Exposed: the gather
stamps, worst chip a run, median of 10 runs (pass 1). Hide off: the same cell with PACKED_GATHER_HIDE=off (every send
serial at its consumer), minus on. Sends MB: the owned sends' records a chunk / 32 chips (rough estimate).

| case | kind | history | wall | rt device | exposed sends (regions + serial) | region switches | regions | hide off: rt device / wall | sends MB a chip |
|---|---|---|---|---|---|---|---|---|---|
| 1x8k | steady | 51200 | 88.9 | 79.33 | 0 (no region: serial whole-mesh history gathers, in rt) | 0 | 0 | - | - |
| 2x4k | steady | 51200 | 94.4 | 82.05 | 0.494 (0.036 + 0.460) | 0.334 | 8 | +1.40 / -0.2 | 0.44 |
| 4x2k | steady | 51200 | 96.9 | 84.07 | 0.538 (0.035 + 0.504) | 0.384 | 8 | +2.26 / +1.4 | 0.88 |
| 4x1792s | steady | 51200 | 96.9 | 85.00 | 0.544 (0.033 + 0.507) | 0.391 | 8 | +3.03 / +3.6 | 1.11 |
| 8x1k | steady | 51200 | 102.2 | 87.48 | 0.572 (0.041 + 0.535) | 0.368 | 8 | +3.87 / +3.0 | 1.77 |
| 1x8k | resumed | 51200 | 91.7 | 80.59 | 0 | 0 | 0 | - | - |
| 2x4k | resumed | 51200 | 93.1 | 81.80 | 0.520 (0.033 + 0.488) | 0.387 | 8 | +2.41 / +0.4 | 0.44 |
| 4x2k | resumed | 51200 | 94.9 | 83.92 | 0.545 (0.040 + 0.502) | 0.382 | 8 | +2.16 / +3.6 | 0.88 |
| 4x1792s | resumed | 51200 | 97.8 | 85.05 | 0.543 (0.034 + 0.498) | 0.388 | 8 | +2.77 / +2.0 | 1.11 |
| 8x1k | resumed | 51200 | 99.1 | 86.96 | 0.530 (0.031 + 0.498) | 0.485 | 8 | +4.75 / +5.3 | 1.77 |
| 1x8k | steady | 131072 | 90.9 | 81.69 | 0 | 0 | 0 | - | - |
| 2x4k | steady | 131072 | 95.5 | 84.47 | 0.913 (0.475 + 0.435) | 0.316 | 8 | +2.84 / +0.4 | 0.94 |
| 4x2k | steady | 131072 | 96.3 | 85.81 | 0.828 (0.412 + 0.409) | 0.326 | 8 | +6.09 / +3.5 | 1.88 |
| 4x1792s | steady | 131072 | 96.1 | 85.98 | 0.882 (0.450 + 0.411) | 0.267 | 8 | +7.26 / +4.5 | 2.35 |
| 8x1k | steady | 131072 | 100.8 | 87.87 | 0.996 (0.535 + 0.470) | 0.287 | 8 | +10.37 / +6.5 | 3.76 |
| 1x8k | resumed | 131072 | 93.4 | 82.65 | 0 | 0 | 0 | - | - |
| 2x4k | resumed | 131072 | 94.9 | 84.32 | 0.802 (0.408 + 0.411) | 0.387 | 8 | +3.09 / +0.6 | 0.94 |
| 4x2k | resumed | 131072 | 96.2 | 86.07 | 0.871 (0.426 + 0.436) | 0.410 | 8 | +5.63 / +3.2 | 1.88 |
| 4x1792s | resumed | 131072 | 97.9 | 85.59 | 0.979 (0.534 + 0.460) | 0.317 | 8 | +7.57 / +3.7 | 2.35 |
| 8x1k | resumed | 131072 | 100.3 | 88.31 | 0.953 (0.453 + 0.481) | 0.258 | 8 | +10.09 / +5.5 | 3.76 |
| 1x8k | steady | 262144 | 95.6 | 85.95 | 0 | 0 | 0 | - | - |
| 2x4k | steady | 262144 | 98.4 | 89.56 | 1.400 (0.986 + 0.407) | 0.400 | 10 | +7.37 / +7.6 | 1.82 |
| 4x2k | steady | 262144 | 100.5 | 89.58 | 1.582 (1.210 + 0.392) | 0.317 | 10 | +13.89 / +12.7 | 3.65 |
| 4x1792s | steady | 262144 | 101.8 | 90.57 | 1.249 (0.959 + 0.398) | 0.276 | 9 | +14.65 / +12.1 | 4.56 |
| 8x1k | steady | 262144 | 104.8 | 91.89 | 1.054 (0.617 + 0.440) | 0.222 | 9 | +21.30 / +19.1 | 7.30 |
| 1x8k | resumed | 262144 | 97.0 | 87.06 | 0 | 0 | 0 | - | - |
| 2x4k | resumed | 262144 | 98.1 | 88.87 | 1.672 (1.287 + 0.386) | 0.291 | 10 | +7.56 / +7.2 | 1.82 |
| 4x2k | resumed | 262144 | 100.2 | 89.82 | 1.350 (0.944 + 0.398) | 0.334 | 10 | +13.81 / +13.0 | 3.65 |
| 4x1792s | resumed | 262144 | 100.4 | 90.26 | 1.471 (1.100 + 0.378) | 0.272 | 9 | +15.08 / +15.1 | 4.56 |
| 8x1k | resumed | 262144 | 104.2 | 92.11 | 1.129 (0.668 + 0.419) | 0.278 | 9 | +20.78 / +19.5 | 7.30 |

Pass 2 (stamps only, the same code) gives the same totals within +-0.2 ms: 51,200 0.53-0.60, 131,072 0.80-1.00,
262,144 1.08-1.82.

## 2. Every exposed ms, by named send (pass 2; median of 10 stamped runs, worst chip)

Each region's gathers are named by the sends they enqueued, matched by device-operation ids:
- `hist:s`: source s's owned history, every segment's, one program (`owned_range`).
- `tail:s`: the chunk's tail at source s (`owned_tails_send`).
- `keys:s`: index-key pieces (`Keys._send`).

Columns:
- region: hist / keys / tail = compute stalls caused by that gather, plus its end past the region's compute.
- serial key tails = `Keys.finish`, outside any region.
- serial no send = two stamps with nothing between: device idle, a host gap, not a send.
- switches = device time of load + clear outside the region's own span.

| case | kind | history | region: hist | region: keys | region: tail | serial key tails | serial no send (host gaps) | region switches | total |
|---|---|---|---|---|---|---|---|---|---|
| 2x4k | steady | 51200 | 0.001 | 0.001 | 0.030 | 0.456 | 0.053 | 0.395 | 0.94 |
| 4x2k | steady | 51200 | 0.001 | 0.001 | 0.030 | 0.470 | 0.052 | 0.405 | 0.96 |
| 4x1792s | steady | 51200 | 0.001 | 0.001 | 0.032 | 0.452 | 0.055 | 0.387 | 0.93 |
| 8x1k | steady | 51200 | 0.001 | 0.001 | 0.029 | 0.500 | 0.054 | 0.401 | 0.99 |
| 2x4k | resumed | 51200 | 0.001 | 0.001 | 0.030 | 0.434 | 0.054 | 0.383 | 0.90 |
| 4x2k | resumed | 51200 | 0.001 | 0.001 | 0.026 | 0.438 | 0.051 | 0.374 | 0.89 |
| 4x1792s | resumed | 51200 | 0.001 | 0.001 | 0.031 | 0.463 | 0.055 | 0.376 | 0.93 |
| 8x1k | resumed | 51200 | 0.001 | 0.001 | 0.031 | 0.478 | 0.052 | 0.386 | 0.95 |
| 2x4k | steady | 131072 | 0.467 | 0.001 | 0.033 | 0.424 | 0.029 | 0.338 | 1.29 |
| 4x2k | steady | 131072 | 0.371 | 0.001 | 0.030 | 0.399 | 0.028 | 0.390 | 1.22 |
| 4x1792s | steady | 131072 | 0.384 | 0.001 | 0.031 | 0.415 | 0.043 | 0.353 | 1.23 |
| 8x1k | steady | 131072 | 0.466 | 0.001 | 0.030 | 0.431 | 0.032 | 0.343 | 1.30 |
| 2x4k | resumed | 131072 | 0.378 | 0.001 | 0.028 | 0.379 | 0.029 | 0.290 | 1.10 |
| 4x2k | resumed | 131072 | 0.376 | 0.001 | 0.028 | 0.390 | 0.028 | 0.298 | 1.12 |
| 4x1792s | resumed | 131072 | 0.415 | 0.001 | 0.032 | 0.435 | 0.043 | 0.317 | 1.24 |
| 8x1k | resumed | 131072 | 0.476 | 0.001 | 0.032 | 0.436 | 0.040 | 0.460 | 1.45 |
| 2x4k | steady | 262144 | 0.612 | 0.681 | 0.029 | 0.369 | 0.026 | 0.256 | 1.97 |
| 4x2k | steady | 262144 | 0.651 | 0.679 | 0.028 | 0.399 | 0.029 | 0.249 | 2.04 |
| 4x1792s | steady | 262144 | 0.082 | 0.678 | 0.035 | 0.421 | 0.028 | 0.363 | 1.61 |
| 8x1k | steady | 262144 | 0.207 | 0.492 | 0.027 | 0.415 | 0.026 | 0.242 | 1.41 |
| 2x4k | resumed | 262144 | 0.620 | 0.684 | 0.027 | 0.355 | 0.027 | 0.283 | 2.00 |
| 4x2k | resumed | 262144 | 0.270 | 0.657 | 0.030 | 0.415 | 0.029 | 0.381 | 1.78 |
| 4x1792s | resumed | 262144 | 0.418 | 0.702 | 0.032 | 0.393 | 0.028 | 0.265 | 1.84 |
| 8x1k | resumed | 262144 | 0.115 | 0.474 | 0.030 | 0.408 | 0.026 | 0.288 | 1.34 |

(The category medians are taken separately, so they need not add up exactly to Table 1's exposed + switches.)

Where they sit (median over every cell's runs of the history; region: switch / exposed / compute, ms):
- **51,200:** `attn 0` hist:2 (0.118 / 0.000 / 1.26), `attn 1` hist:8 + keys:2 (0.088 / 0.001 / 1.19),
  `tails 2` tail:2 (0.129 / 0.030 / 1.32), `attn 7` keys:8, `tails 8`, `attn 10` hist:14, `attn 13` keys:14,
  `tails 14` (each 0.010 / 0.000).
- **131,072:** as 51,200, but `attn 1` hist:8 + keys:2 is 0.010 / **0.394** / 1.45. The keys:2 launch waits for
  hist:8 on the gather column. hist:8 is read only at layer 8.
- **262,144** (the joint plan of PACKED_LONG_HIDE: pieces):
  - `attn 0` hist:2: 0.076 / **0.390** / 1.65.
  - `dec` hist:8 (+hist:14): 0.010 / 0.000 / 1.48.
  - `attn 1` keys:2 + keys:8: 0.010 / **0.428** / 1.14.
  - `tails 2`: 0.051 / 0.029.
  - `topk 2` hist:8 or keys:14: 0 exposed.
  - `attn 2` hist:8 / hist:14 + keys:14: 0.083 / **0.217** / 1.70.
  - `attn 3` hist:14 (+keys:14): 0.010 / 0.000.
  - `attn 4`: 0.

  Chip skew (pass 3, 2x4k / 8x1k at 262,144), worst / median / least chip:
  - attn 0: 0.54 / 0.37-0.39 / 0.16-0.20 (2x4k); 0.15-0.30 / 0.08-0.13 / 0.00 (8x1k).
  - attn 1: 0.29-0.43 / 0.25-0.34 / 0.16-0.18.

  A third to a half of the worst-chip number is skew. The median chip is the fairer saving.

Serial key tails (`Keys.finish`), split (pass 2 / 3):
- Every source: the gap before the send (host) is 0.034-0.045 ms at source 2 and 0.001 at 8 / 14.
- Source 2: the send itself is 0.20-0.28 ms, and 0.20-0.27 on the least chip.
- Sources 8 / 14: 0.05-0.10 ms each (least chip 0.036-0.048).
- The rows are equal (4x2k: 4096 a source; 8x1k: 8192). So source 2's extra 0.15-0.2 ms is neither skew nor rows.
  Cause not isolated (see fix 4).

## 3. Method (device-clock stamps, GZ.1's)

- The regions are gather_hide.Split's: the compute on sub-device 0 (11x10), the sends on column 11. The stamps are
  gather_hide.Stamps, the chunk_program STAMP kind: before / after each further gather launch on the compute queue,
  then the compute's end and the gather column's end.
- A **stall** (the compute's launches held while gather j is launched) is charged to gather j-1. In-order dispatch
  makes j's launch wait for j-1 on the column.
  - Pass 1 charged it to j, by mistake. `pk2_tables.by_send_run` remaps pass 1's json: the remapped pass 1 matches
    pass 2 within 0.1 ms.
- **past** = max(0, gather-column end - compute end), charged to the region's last gather.
- **Serial windows**: Hide.flush, Hide.before_keys and Keys.finish stamped around, with the sends inside named and
  (pass 2) stamped around too.
- **Region switch**: a compute stamp before `load_sub_device_manager` and after `clear_loaded_sub_device_manager`. The
  time outside [region start, max(compute end, gather end)] is the load + the clear's join, plus any host gap there.
  - The floor is 0.010 ms a region (most regions).
  - The early regions' 0.05-0.13 ms is device idle where the host enqueues the region's packs, plan and load: the
    chunk is host-bound there. Also see "serial no send": 0.02-0.03 ms gaps at source 2's table.
- Worst chip a run, median over 10 runs, as GZ.1. Pass 3 adds the least and median chip.
- K-83: the rt "device" of these chunks books hidden sends as busy. Table 4 shows both the rt chunk_program and the
  stamped exposure. Walls are the judge.

## 4. Per-segment overhead over 1x8k: inherent vs fixable (pass 1; rt device, slowest chip, median of 2 runs)

Columns:
- inherent: the n histories' key decodes, packs, score and sparse_sdpa lanes.
- sends rt-booked: chunk_program, K-83.
- sends exposed: stamps + switches; the real device cost of the sends.
- 1x8k's serial history gathers: negative, because 1x8k pays them fully exposed.
- glue: the glued path's row masks, id tables, served writes, slices, casts.

| kind, history | case | rt device | inherent | sends rt-booked | sends exposed + switches | layer_send (snapshot / window) | glue | 1x8k's serial history gathers | MoE (not touched) | rest | ttnn calls | host enqueue | wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steady 51200 | 2x4k | +2.71 | +0.27 | +2.16 | 0.83 | +0.26 | +0.33 | -0.56 | -0.16 | +0.41 | +37 | +14.8 | +5.5 |
| steady 51200 | 4x2k | +4.74 | +0.88 | +2.27 | 0.92 | +1.16 | +0.53 | -0.50 | +0.45 | -0.04 | +55 | +18.9 | +8.0 |
| steady 51200 | 4x1792s | +5.66 | +0.89 | +2.19 | 0.93 | +2.13 | +0.61 | -0.46 | +0.37 | -0.06 | +61 | +16.3 | +8.0 |
| steady 51200 | 8x1k | +8.15 | +1.72 | +2.58 | 0.94 | +2.42 | +0.98 | -0.55 | +0.51 | +0.49 | +101 | +25.7 | +13.3 |
| resumed 51200 | 2x4k | +1.21 | +0.44 | +1.20 | 0.91 | +0.09 | -0.01 | -0.50 | +0.37 | -0.38 | -10 | +9.7 | +1.4 |
| resumed 51200 | 4x2k | +3.32 | +0.96 | +1.34 | 0.93 | +1.47 | +0.18 | -0.50 | +0.43 | -0.55 | +8 | +10.9 | +3.3 |
| resumed 51200 | 4x1792s | +4.46 | +1.10 | +1.51 | 0.93 | +1.82 | +0.26 | -0.53 | +0.69 | -0.40 | +14 | +16.4 | +6.2 |
| resumed 51200 | 8x1k | +6.37 | +1.93 | +1.31 | 1.02 | +2.68 | +0.64 | -0.51 | +0.76 | -0.43 | +54 | +16.2 | +7.4 |
| steady 131072 | 2x4k | +2.78 | +1.16 | +2.35 | 1.23 | -0.26 | +0.33 | -0.71 | -0.13 | +0.04 | +37 | +15.6 | +4.6 |
| steady 131072 | 4x2k | +4.12 | +1.74 | +2.40 | 1.15 | +0.62 | +0.54 | -0.75 | -0.48 | +0.06 | +55 | +14.8 | +5.4 |
| steady 131072 | 4x1792s | +4.29 | +2.15 | +2.38 | 1.15 | +1.46 | +0.61 | -0.75 | -1.80 | +0.26 | +61 | +17.6 | +5.2 |
| steady 131072 | 8x1k | +6.18 | +3.63 | +1.98 | 1.28 | +2.22 | +0.98 | -0.78 | -2.15 | +0.30 | +102 | +26.1 | +9.9 |
| resumed 131072 | 2x4k | +1.67 | +1.05 | +1.28 | 1.19 | +0.04 | -0.02 | -0.73 | +0.30 | -0.25 | -10 | +10.0 | +1.5 |
| resumed 131072 | 4x2k | +3.43 | +1.86 | +1.44 | 1.28 | +1.64 | +0.18 | -0.69 | -0.76 | -0.25 | +8 | +13.1 | +2.8 |
| resumed 131072 | 4x1792s | +2.95 | +1.74 | +1.06 | 1.30 | +1.86 | +0.26 | -0.74 | -1.42 | +0.19 | +14 | +17.7 | +4.5 |
| resumed 131072 | 8x1k | +5.66 | +3.31 | +1.63 | 1.21 | +2.50 | +0.63 | -0.77 | -1.57 | -0.08 | +55 | +21.7 | +6.9 |
| steady 262144 | 2x4k | +3.61 | +1.05 | +3.32 | 1.80 | -0.27 | +0.33 | -1.05 | +0.42 | -0.20 | +41 | +9.9 | +2.8 |
| steady 262144 | 4x2k | +3.63 | +2.22 | +2.32 | 1.90 | +0.49 | +0.53 | -1.02 | -1.08 | +0.17 | +58 | +16.6 | +4.9 |
| steady 262144 | 4x1792s | +4.62 | +2.55 | +1.98 | 1.53 | +1.76 | +0.62 | -1.04 | -1.90 | +0.65 | +63 | +17.5 | +6.2 |
| steady 262144 | 8x1k | +5.94 | +4.09 | +2.05 | 1.28 | +1.88 | +0.98 | -1.02 | -2.52 | +0.49 | +103 | +28.0 | +9.2 |
| resumed 262144 | 2x4k | +1.81 | +1.45 | +1.57 | 1.96 | -0.04 | -0.01 | -1.02 | +0.11 | -0.24 | -7 | +8.3 | +1.0 |
| resumed 262144 | 4x2k | +2.76 | +2.17 | +1.68 | 1.68 | +0.88 | +0.19 | -1.01 | -1.07 | -0.09 | +10 | +13.3 | +3.2 |
| resumed 262144 | 4x1792s | +3.20 | +2.49 | +1.03 | 1.74 | +1.60 | +0.27 | -0.98 | -1.47 | +0.25 | +16 | +13.9 | +3.3 |
| resumed 262144 | 8x1k | +5.05 | +4.22 | +1.40 | 1.41 | +2.47 | +0.63 | -1.02 | -2.49 | -0.17 | +56 | +23.8 | +7.2 |

Reading it:
- **Inherent (more context): +0.3..+4.2 ms.**
  - Grows with segments x history: n histories of h rows decoded (unpack_fp8_rows +0.14..+2.4), packed
    (ckv_bfp4_rows_targets), scored (+0.2..+0.3).
  - sparse_sdpa's lane path: +0..+1.1.
  - Smaller only by keeping decoded keys across chunks (PK8.2's open item), not by moving sends.
- **Owned sends: 0.8-2.0 ms of real exposure** (stamps + switches), once a multi-segment chunk.
  - About equal across packings.
  - 1x8k's own serial history gathers (0.5-1.0 ms) offset half of it.
  - The rt chunk_program delta (+1.0..+3.3) is not the cost (K-83).
- **Snapshot / window sends (layer_send): +0.5..+2.7 ms** at 4-8 segments (PK.1 fix 3, open). This is the largest
  fixable per-segment device item. It is not an owned history / key send.
- **Glue: +0.2..+1.0 ms.** After PF.4: the row masks +0.24 (fixed a glued chunk), the id tables +0.03..+0.23, the
  served writes +0.04..+0.14, the per-segment casts / slices.
- **Launches / host: +37..+103 ttnn calls a chunk (steady), host enqueue +10..+28 ms.**
  - Walls rise 1-5 ms more than device at 8x1k (51,200 steady: wall +13.3 vs device +8.2): host-bound spans.
  - Resumed 1x8k already runs the single path's replay, so its counts are close to the packed ones.
- **MoE: -2.5..+0.8 ms** (not touched, the brief). At >= 131k the multi-segment chunks' dispatch / combine is
  cheaper than 1x8k's by up to 2.5 ms (expert load spread). Not investigated.

## 5. Ranked fixes (expected saving per chunk, risk)

Every one is host-side planning or an existing native send's placement. The sends stay the same ttnn.bringup.ds41
programs with runtime args, in the same region kinds, so no program is built on the request path (rule 20a: the
regions' (count, grid) pairs must stay among the warmed ones; check with test_no_rebuild). No host table is added:
the plan is made from the chunk header's segment starts, as today. The MoE is not touched.

1. **Snapshot send fan-out (layer_send in ffn_residual; PK.1 fix 3).**
   - Saving: 4x2k +0.6..1.6, 4x1792s / 8x1k +1.5..2.7 ms device, every history.
   - Risk: medium (the served snapshot's layout is in the serving contract).
   - Listed first because it is the largest fixable per-segment item in Table 4. It is not an owned send.
2. **262k joint plan: a real cover per attention phase, later-deadline pieces latest-first.** In `place_joint`
   (gather_hide.py, PACKED_LONG_HIDE), take an attention phase's cover from its compute at the chunk's longest
   history, or a short-history constant ~1.0 ms, instead of COVER_ATTN_MS = 1.6 (tuned at 1M). Place each source's
   pieces from its deadline backwards, so attn 0 / attn 1 keep their room for source 2's history and keys. attn 3-7
   are idle at 262k.
   - Saving: region exposure 0.64-1.35 ms -> ~0.1-0.2 (median-chip saving ~0.4-0.9 ms) at 262,144, and the long
     plan's range below the engine (from where `_long_items` turns on to GATHER_ENGINE_MIN_HIST 393,216).
   - Risk: low-medium (plan only; the same programs; the bytes identical).
3. **131k (PB.3H plan): keep a later source's history out of the keys' only phase.** `Hide._slot` / `_balance` puts
   source 8's one owned item in `('attn', 1)` (string tie-break), where keys:2 must go (after the decodes, before
   layer 2's score).
   - Fix: break ties toward the latest phase before the reader, or skip phases between `dec_layer` and the first index
     source when key pieces are planned there. Also order a region's gathers by deadline (keys before a later
     source's history).
   - Saving: 0.37-0.48 ms a chunk at 131,072 (every packing, both kinds), and wherever a source's history fits one
     attention phase.
   - Risk: low (plan only).
4. **Serial key tails (0.35-0.50 ms every chunk).**
   - (a) Isolate why source 2's 4096 / 8192-row send takes 0.20-0.28 ms against 0.05-0.10 at sources 8 / 14. It is
     uniform over chips, so it is not skew. An op-level stamp of the send alone after the tails region vs after the
     decodes, on the held mesh. Expected ~0.15-0.2 if it can match 8 / 14.
   - (b) Decode the chunk's own key rows before the source layer's tails region and send them there, beside the
     indexer's gates / query (1.0-1.3 ms at layer 2, 0.2 at 8 / 14). Expected up to the sends' 0.3-0.45 ms.
   - Risk: medium (the decode order against the indexer's key reads; the tails region's cover at 8 / 14 is 0.2 ms).
5. **Region switches' host gaps (0.24-0.49 ms; ~0.1-0.3 above the 0.010-a-region floor).** At attn 0, tails 2 and
   attn 1 / 2 the device idles while the host enqueues the region's packs, plan and the sub-device load.
   - Fix: build the chunk's plan and the first packs before layer 0's work is queued (begin_packed). Merge the
     51,200 regions that carry nothing exposed. Or skip a region whose gather is cheap enough to send serially (a
     region costs ~0.01 ms device + its host).
   - Saving: ~0.1-0.3 ms device, more in walls where host-bound.
   - Risk: low-medium (DS41-442: host work moved before layer 0 lands on the wall; measure walls).
6. **Launches on the glued path (+37..+103 ttnn calls, host +10..+28 ms).** Walls exceed the device delta by up to
   5 ms at 8x1k. Batch the per-segment row masks, id-table gathers and casts as PF.4 did for the writes and packs.
   - Saving: 1-4 ms wall at 8x1k, ~0-1 at 4x2k (device-bound).
   - Risk: medium.

Not proposed:
- The GE engine below 393,216: GE.1 measured its host cost too high there. The region exposure it could remove is
  0.03 (51k) / 0.4-0.5 (131k) / 0.6-1.4 ms (262k), which fixes 2-3 reach without the engine's host cost.
- Turning the hiding off: +1.4..+21 ms device.

## Overseer notes

- OV-3: no model code, kernel, fork or padding was touched (a tests/perf probe and offline tables).
- OV-114: 8x1k is in every table, next to 4x2k and 4x1792s (with 2x4k and the 1x8k baseline).
- OV-115: every cell was measured steady AND resumed (write_start = start + 128). Both are in every table.

## Re-run

    ENV="BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode"
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task PK.2 --cmd "$ENV \
      PK2_POS=51200,131072,262144 PK2_CASES=1x8k,2x4k,4x2k,4x1792s,8x1k PK2_KINDS=steady,resumed PK2_WALLS=10 \
      PK2_STAMPED=10 PK2_RUNS=2 PK2_SIDES=hideoff:PACKED_GATHER_HIDE=off@2x4k/4x2k/4x1792s/8x1k \
      scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_pk2_send_exposure.py"
    python -m models.demos.deepseek_v41_flash_d_p.tests.perf.pk2_tables /scratch/$USER/pk2/exposure.json
