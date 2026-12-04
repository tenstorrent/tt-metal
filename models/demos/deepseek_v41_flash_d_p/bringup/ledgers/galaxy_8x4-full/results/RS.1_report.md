# RS.1: the packed chunk's gather-region switches: host work before layer 0 and cheaper owned sends (PACKED_REGION_PREP)

OWNER 2026-12-04 perf, PK.2 fix 5 + OV-121. galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), PL.3's packed
switches. Switch: `PACKED_REGION_PREP` (tt/settings.py), `ahead` = the change (the default, as the task says),
`inline` = the path before. Read per call (hooks.batch_call_settings + the snapshot refresh in batch_call_apply).
Bytes identical: the same programs, row ranges and record buffers; no new device program.

## Answer

1. **Building the plan and the first packs before layer 0 does not touch the switch gaps.** PK.2's early switches
   (attn 0 0.10-0.14 ms, tails 2 0.05-0.13, attn 1 ~0.09) are measured between a stamp just before
   `load_sub_device_manager` and one just after it (plus the clear's join). The plan and the packs run before that
   window in both paths. So moving them changes nothing there. Measured: attn 0's switch 0.117-0.144 -> 0.122-0.155 ms
   at 51,200 (Table 1).
   - What fills those gaps is host time for the load / clear calls themselves (`region_own` ~0.08-0.13 ms of host a
     region, C++ in tt_metal) on a span where the device has no backlog.
   - Layers 0-2 are host-bound at these histories (KT.1). The later regions show the 0.010 ms floor because the host
     is ahead of the device by then.
   - The plan + packs moved into begin_packed: hide_init 0.09 -> 0.26 ms, and the same amount left the first region.
     That is host work moved inside the same host-bound prefix, not removed (DS41-442).
2. **The owned sends' geometry key (OV-121) is the part that removes host work.**
   - Before: `_geom` ran 6 times a send (out, first buffer, every entry: `str(memory_config())`), 72 calls a chunk at
     4x2k. Cost 0.43-0.78 ms a chunk.
   - After: `_geom_fast` runs twice a send, cached per buffer (id + address, re-read when shape / dtype / layout
     differ). Entries are checked by shape / dtype / layout. Cost 0.13-0.18 ms a chunk.
   - Saving: **-0.29..-0.61 ms host a chunk** (every cell).
   - The owned send's Python share goes 0.98 -> 0.59 ms a chunk at 51,200 (12 sends). Its native call stays ~150-170 us
     a send (~1.9-2.1 ms a chunk).
3. **Walls (ABBA, 6 rounds = 12 chunks a side a cell): median -0.18 ms, 14 of 18 cells lower** (range -1.44..+0.44).
   - By history: 51,200 -0.41; 131,072 -0.01; 262,144 -0.24.
   - Host enqueue: median -0.35 ms (12 of 18 lower).
   - Exposure (stamps, worst chip, regions + serial): median -0.03 ms (15 of 18 lower). The serial key-tail windows
     shrink by 0.01-0.04 ms (up to -0.19 in one cell): their host gap holds one fewer slow geometry read.
   - All of it is inside the wall noise (perf_guide s10: +-3 ms). It is a host-work cut by construction, with
     identical bytes.
4. **Not built, and why.**
   - "Merge the regions that carry nothing exposed": the short-plan regions sit in different layers with full-grid
     ops between them, so they cannot be joined. Dropping one means sending its gather serially or moving it to another
     phase:
     - At 51,200 the early regions carry hist:2, hist:8 + keys:2 and tail:2. Moving hist:2 next to keys:2 in attn 1
       recreates PK.2's 131k stall (keys:2 waiting 0.37-0.48 ms behind a same-sized history send).
     - Moving the histories into the existing key regions is GP.1's plan (rejected).
   - "Send a gather serially when cheaper than a region": a serial owned send costs 0.05-0.08 ms of device on a busy
     device and 0.18-0.36 ms on an idle one (KT.1). A region costs 0.010 ms of device at the floor. So no gather here is
     cheaper serially. In the host-bound early layers, a serial send would be launched onto an idle device: the
     expensive case (DS41-491).
   - What would shrink the early switches: fewer host calls in layers 0-2. The load / clear pair (~0.1 ms host a
     region, tt_metal C++, outside this task's paths) and the native owned-send call (~0.15 ms) are the largest ones
     left.
5. **Accuracy and serving** (change on, `orchestrator measure --task RS.1 --part test`, the A/B's change-on side):
   - test_no_rebuild rc 0;
   - test_packed_walls 4x2k / 4x1792s / 8x1k rc 0.
   - `gate RS.1 --check --unit`: test_packed_fast_tier PASS (26 segments vs alone: outputs / served / acks / bystanders
     0, 0 builds after warm-up; wall 403.9 s, compile 98.7 s, so serving 305 s <= 330 under OV-122's budget);
     test_chunk8192_reference PASS (final hidden rel 0.139 / 0.134, top5 1.0).
   - The probe counted 0 program builds after warm-up in all 18 cells (both sides alternating in one cache).
   - test_determinism was not run here: it needs a fresh process, and the orchestrator's gate runs it.

## Table 1: before / after per packing and position (inline -> ahead)

Walls / host: ABBA medians, 12 chunks a side (ms). Owned-send host: the OwnedSend.__call__ total a chunk (native
chunk_program share in brackets). Geometry key: `_geom` / `_geom_fast` host a chunk. Switches, exposure and serial key
tails: device-clock stamps (test_pk2_send_exposure.Probe), worst chip, median of 4 stamped runs a side. 262,144 runs
PACKED_LONG_HIDE's joint plan, so only the geometry key applies there.

| case | kind | history | wall inline | wall ahead | d wall | host inline | host ahead | owned-send host (py+native) inline -> ahead | geom key host | attn 0 switch | tails 2 switch | switches total | exposed (stamps) | serial key tails | regions | builds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4x2k | steady | 51200 | 94.89 | 93.45 | -1.44 | 73.38 | 70.63 | 2.56 (1.81 native) -> 2.73 (2.21) | 0.434 -> 0.144 | 0.117 -> 0.122 | 0.110 -> 0.111 | 0.333 -> 0.337 | 0.503 -> 0.481 | 0.441 -> 0.414 | 8 / 8 | 0 |
| 4x2k | resumed | 51200 | 94.39 | 94.21 | -0.18 | 72.30 | 72.21 | 2.89 (2.16 native) -> 2.95 (2.43) | 0.439 -> 0.141 | 0.137 -> 0.141 | 0.113 -> 0.120 | 0.468 -> 0.597 | 0.515 -> 0.483 | 0.438 -> 0.412 | 8 / 8 | 0 |
| 4x1792s | steady | 51200 | 93.86 | 93.24 | -0.62 | 70.14 | 70.16 | 2.30 (1.53 native) -> 2.04 (1.50) | 0.467 -> 0.127 | 0.130 -> 0.128 | 0.122 -> 0.121 | 0.492 -> 0.378 | 0.538 -> 0.472 | 0.456 -> 0.417 | 8 / 8 | 0 |
| 4x1792s | resumed | 51200 | 93.84 | 93.66 | -0.18 | 70.92 | 70.99 | 2.90 (2.11 native) -> 2.39 (1.84) | 0.478 -> 0.143 | 0.131 -> 0.126 | 0.118 -> 0.117 | 0.384 -> 0.499 | 0.512 -> 0.487 | 0.440 -> 0.433 | 8 / 8 | 0 |
| 8x1k | steady | 51200 | 97.35 | 96.87 | -0.48 | 80.92 | 76.35 | 2.84 (1.86 native) -> 2.59 (1.93) | 0.624 -> 0.141 | 0.129 -> 0.122 | 0.126 -> 0.129 | 0.582 -> 0.489 | 0.531 -> 0.504 | 0.459 -> 0.436 | 8 / 8 | 0 |
| 8x1k | resumed | 51200 | 96.46 | 96.12 | -0.33 | 74.71 | 74.20 | 2.91 (1.92 native) -> 2.88 (2.23) | 0.623 -> 0.141 | 0.144 -> 0.155 | 0.124 -> 0.133 | 0.366 -> 0.398 | 0.533 -> 0.503 | 0.456 -> 0.436 | 8 / 8 | 0 |
| 4x2k | steady | 131072 | 94.44 | 94.29 | -0.15 | 72.47 | 71.83 | 2.98 (2.21 native) -> 2.62 (2.07) | 0.447 -> 0.143 | 0.099 -> 0.106 | 0.051 -> 0.088 | 0.265 -> 0.300 | 0.808 -> 0.776 | 0.388 -> 0.383 | 8 / 8 | 0 |
| 4x2k | resumed | 131072 | 94.54 | 94.52 | -0.02 | 72.56 | 72.66 | 2.79 (2.05 native) -> 2.66 (2.13) | 0.432 -> 0.143 | 0.142 -> 0.166 | 0.096 -> 0.102 | 0.395 -> 0.385 | 0.948 -> 0.845 | 0.403 -> 0.387 | 8 / 8 | 0 |
| 4x1792s | steady | 131072 | 93.72 | 93.73 | +0.01 | 71.58 | 74.72 | 2.36 (1.57 native) -> 2.19 (1.65) | 0.477 -> 0.134 | 0.110 -> 0.106 | 0.119 -> 0.096 | 0.314 -> 0.328 | 0.868 -> 0.802 | 0.396 -> 0.375 | 8 / 8 | 0 |
| 4x1792s | resumed | 131072 | 93.18 | 93.13 | -0.05 | 70.24 | 69.96 | 2.92 (2.10 native) -> 2.65 (2.08) | 0.499 -> 0.142 | 0.102 -> 0.114 | 0.129 -> 0.088 | 0.363 -> 0.289 | 0.782 -> 0.872 | 0.397 -> 0.382 | 8 / 8 | 0 |
| 8x1k | steady | 131072 | 96.66 | 96.85 | +0.19 | 77.89 | 77.59 | 3.07 (2.06 native) -> 2.78 (2.09) | 0.649 -> 0.145 | 0.093 -> 0.147 | 0.140 -> 0.118 | 0.400 -> 0.321 | 0.937 -> 0.853 | 0.504 -> 0.392 | 8 / 8 | 0 |
| 8x1k | resumed | 131072 | 94.73 | 95.16 | +0.44 | 74.87 | 74.10 | 2.67 (1.71 native) -> 2.33 (1.69) | 0.616 -> 0.138 | 0.050 -> 0.116 | 0.115 -> 0.126 | 0.221 -> 0.318 | 0.971 -> 0.802 | 0.425 -> 0.378 | 8 / 8 | 0 |
| 4x2k | steady | 262144 | 98.39 | 98.57 | +0.17 | 72.93 | 73.94 | 3.05 (2.13 native) -> 2.77 (2.11) | 0.543 -> 0.176 | 0.122 -> 0.132 | 0.053 -> 0.052 | 0.390 -> 0.338 | 1.632 -> 1.358 | 0.393 -> 0.382 | 10 / 10 | 0 |
| 4x2k | resumed | 262144 | 97.09 | 96.90 | -0.18 | 70.61 | 70.22 | 2.84 (1.92 native) -> 2.52 (1.86) | 0.542 -> 0.179 | 0.053 -> 0.059 | 0.053 -> 0.052 | 0.289 -> 0.311 | 1.679 -> 1.746 | 0.373 -> 0.354 | 10 / 10 | 0 |
| 4x1792s | steady | 262144 | 99.35 | 99.05 | -0.30 | 83.19 | 74.86 | 3.10 (2.13 native) -> 2.75 (2.09) | 0.583 -> 0.166 | 0.063 -> 0.060 | 0.089 -> 0.052 | 0.370 -> 0.271 | 1.491 -> 1.426 | 0.406 -> 0.385 | 9 / 9 | 0 |
| 4x1792s | resumed | 262144 | 97.14 | 97.00 | -0.14 | 71.18 | 71.68 | 2.99 (2.03 native) -> 2.81 (2.02) | 0.581 -> 0.169 | 0.080 -> 0.048 | 0.054 -> 0.052 | 0.292 -> 0.249 | 1.498 -> 1.576 | 0.427 -> 0.376 | 9 / 9 | 0 |
| 8x1k | steady | 262144 | 99.39 | 99.04 | -0.36 | 77.42 | 76.41 | 3.08 (1.88 native) -> 2.61 (1.82) | 0.766 -> 0.174 | 0.010 -> 0.010 | 0.010 -> 0.010 | 0.190 -> 0.121 | 1.246 -> 1.023 | 0.388 -> 0.196 | 9 / 9 | 0 |
| 8x1k | resumed | 262144 | 99.31 | 98.47 | -0.84 | 76.31 | 75.21 | 3.10 (1.88 native) -> 2.61 (1.81) | 0.780 -> 0.174 | 0.010 -> 0.040 | 0.051 -> 0.030 | 0.209 -> 0.255 | 1.517 -> 1.482 | 0.404 -> 0.405 | 9 / 9 | 0 |

## The changed step's device time

- The region switches (load + clear outside a region's own span): 0.19-0.58 ms -> 0.12-0.60 ms a chunk. attn 0
  0.117-0.144 -> 0.122-0.155 ms at 51,200; tails 2 0.110-0.126 -> 0.111-0.133. Flat: the moved plan / packs were
  never inside the switch window (Answer 1).
- The owned sends' device programs are unchanged (the same chunk_program calls with the same values). The serial key
  tails (`Keys.finish`) 0.37-0.50 -> 0.20-0.44 ms; most cells move by 0.01-0.04 ms.
- The first region's packs (owned_prepare: one ckv_bfp4_rows_targets call) run at the chunk's start instead of right
  before attn 0's region: the same program on the full grid, outside any region either way.

## Host breakdown (median over the cells of a history, ms a chunk; inline -> ahead)

| history | begin_packed | Hide init (plan + first packs on ahead) | plan (_slot) | packs (owned_prepare) | owned sends (native) | geometry key | region own (load + clear + placement) |
|---|---|---|---|---|---|---|---|
| 51,200 | 1.71 -> 1.89 | 0.09 -> 0.26 | 0.10 -> 0.09 | 0.40 -> 0.38 | 2.87 (1.89) -> 2.66 (2.07) | 0.47 -> 0.14 | 0.71 -> 0.93 |
| 131,072 | 1.68 -> 1.86 | 0.09 -> 0.26 | 0.10 -> 0.10 | 0.41 -> 0.39 | 2.86 (2.06) -> 2.64 (2.07) | 0.49 -> 0.14 | 0.62 -> 0.63 |
| 262,144 | 2.00 -> 1.99 | 0.39 -> 0.40 | - | 0.67 -> 0.51 | 3.07 (1.97) -> 2.68 (1.94) | 0.58 -> 0.17 | 1.08 -> 0.69 |

(region own and the native call vary by +-0.2-0.4 ms between runs. They are host calls that also absorb any wait on
the command queue.)

## What changed (code)

- `tt/settings.py`: `PACKED_REGION_PREP` (ahead default, inline).
- `bringup/hooks.py`: call-time switch (batch_call_settings, the snapshot refresh in batch_call_apply).
- `tt/owned_gather.py`:
  - `prep_ahead()`;
  - `_geom_fast` (the per-buffer geometry cache, bounded at 512 entries);
  - `OwnedSend.__call__` builds the program key from it and checks entries by shape / dtype / layout when ahead.
    Inline keeps the old key and checks.
- `tt/gather_hide.py`:
  - `Hide.__init__` (inside begin_packed): when ahead, on the short plan (not the long plan, no gather engine), it takes
    the first attention region's items (`_take(order[0])`, the same call attn 0 makes) and packs them (`_plans`) into
    `self.ahead`.
  - `Hide.attention` uses them for that layer.
  - `Hide.flush` sends serially any ahead plan whose phase never ran (a guard; not hit in the runs).
  - `_send_plan` is the old inline closure, factored out.
- Per-chunk values (rule 20): none new. The plan is host-side from the chunk header's segment starts as before. The
  sends' ranges, map and addresses stay OwnedSend's common value slots. No region (count, grid) pair changes.
  - Both switch values use only programs runtime.compile builds. The record buffers ("slot", k) are the ones attn 0
    used before, and no region runs between the chunk's start and attn 0.
- Not a model change, OV-122: `tests/packed/test_packed_fast_tier.py` asserts packed_fast_tier_serving_s = wall -
  bench.compile_s <= 330, records it, and still records packed_fast_tier_s. Every correctness assertion is unchanged.

## Re-run

    ENV="BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode"
    python -m models.demos.common.bringup.devjob start rs1ab -- python -m models.demos.common.bringup.resident submit \
      --spec $BRINGUP_SPEC --cmd "$ENV RS1_POS=51200,131072,262144 RS1_CASES=4x2k,4x1792s,8x1k RS1_KINDS=steady,resumed \
      RS1_WALLS=6 RS1_STAMPED=4 RS1_HOST=4 scripts/run_safe_pytest.sh --run-all --no-precompile \
      models/demos/deepseek_v41_flash_d_p/tests/perf/test_rs1_region_prep.py"   # ~4 min on the held model
    # raw: /scratch/$USER/rs1/ab.json; table: python3 /scratch/$USER/rs1/tables.py /scratch/$USER/rs1/ab.json

## Overseer notes

- OV-3: nothing padded or inflated; no kernel touched.
- OV-120: DS41-490 rewritten (state only, <= 600 chars): a plan change must weigh a new region's cost and prefer
  phases that are regions already (GP.1); layer 2's tails region computes ~0.21 ms.
- OV-121: done (the geometry cache, entries by shape / dtype / layout; bytes unchanged): host -0.29..-0.61 ms a chunk.
- OV-122: done (the serving-time budget; DS41-488's Fix line updated).
