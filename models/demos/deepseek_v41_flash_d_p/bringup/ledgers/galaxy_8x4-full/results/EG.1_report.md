# EG.1: the gather engine as one mesh program, and every other ds41 fabric op built per chip (investigation)

OWNER 2026-12-04. galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), PL.3's packed switches, the shipped
defaults otherwise. No model, op or kernel change. Three probes in one model load on the resident runner:
- `tests/perf/test_eg1_survey.py` (new): every `ttnn.bringup.ds41.*` / `moe_block.*` call timed on the host, per
  caller and span (pre / L0-2 / L3+), 5 chunks a cell, 9 cells x 2 sides;
- `test_single_gather_ab.py`: 12 ABBA walls, 6 stamped, 3 rt-profiled runs a side;
- `test_gather_engine_ab.py`: 12 ABBA walls, 6 stamped, 2 rt-profiled runs a side.

0 program builds after warm-up in every cell. 0 layer outputs differ between sides in both A/Bs.

## Answer

1. **The engine can be one mesh program with no kernel change.** The engine programs differ per chip only in
   runtime-arg values: the chip index, each port's peer and fabric channel, and the fabric connection's words. Main's
   per-device runtime args (#65124, `ttnn::merge_per_device_program_descriptors`) turn those 32 programs into one.
   This model's MoE already does this through `moe_block/common/chip_program.cpp:merge_chip_workload`.
   - Work: about 60 lines in `gather_engine_program_factory.cpp`, kernels unchanged, ~2 agent hours.
   - DS41-225's pattern (a chip-independent table, the chip read from the routing table) gives the same host cost
     but needs `engine_home` / `engine_port` rewritten: ~5 agent hours. Section 1.
2. **Expected host cost after the change:**
   - a region launch: 115-184 us -> ~40-60 us;
   - a drain: 80-128 us -> ~40-60 us;
   - signal, ready, table, sub-device load and clear: unchanged.
   - Per chunk: -0.8..-1.6 ms on the packed path at >= 393,216 (-0.4..-0.7 of it in layers 0-2), and -0.6..-0.9 ms on
     the single path at 1M. Section 2.
3. **The big question: no. A cheap engine does not pay where it is off today.** Measured now, engine forced on:

   | path, history | wall | device |
   |---|---|---|
   | single 131k / 262k / 524k | -1.62 / +0.14 / -0.66 ms | -0.40 / -1.15 / -0.45 ms |
   | 4x2k 131k / 262k | -0.56 / -0.20 ms | -0.89 / -0.28 ms |
   | 8x1k 131k / 262k | -1.31 / -0.51 ms | -0.66 / +0.31 ms |

   Wall: + = the engine is better; negative = worse. Device: on - off, negative = less device time with the engine.

   - Adding back the early-span host the one-program engine saves (~0.3-0.6 ms) leaves every cell in -1.0..+0.7 ms,
     inside the ±1 ms wall noise.
   - What the engine can hide there is small: exposure off 0.8-1.7 ms, on 0.8-0.9. Of "on", 0.64-0.68 is serial (the
     key tails and the k2 drain), which the engine does not remove.
   - The engine does not replace gather-hide regions. It launches inside them: 7-9 regions vs GH.1's 8-10, and the
     11 x 10 sub-device's load / clear cost stays.
   - Keep `GATHER_ENGINE_MIN_HIST` = 393216 and `SINGLE_GATHER_ENGINE_MIN_HIST` = 917504. Section 3.
4. **Survey: four ds41 ops still run 32 per-chip programs a call in the model's hot paths, and two run 8 (one a mesh
   row).** Ranked by the host saving in layers 0-2, the host-bound span at short histories (table, section 4):

   | rank | op | early host saving a chunk | total host saving a chunk |
   |---|---|---|---|
   | 1 | owned sends (`chunk_program` OWNED_SEND, packed < 393k) | 0.4-0.9 ms | 0.9-1.3 |
   | 2 | gather engine region / drain (packed >= 393k, single >= 917k) | 0.4-0.7 | 0.8-1.6 |
   | 3 | glued derive (`chunk_program` DERIVE, packed, all early) | 0.26-0.41 | 0.26-0.41 |
   | 4 | `layer_send` (three kinds, every path) | 0.15-0.38 | 1.0-2.5, the largest total |

   Below them: the packed indexer's lanes, `embedding`, glued rows, and `fabric_reduce_scatter` (0 calls in these
   paths).
5. **Recommendation:** implement, as one task, a shared "merge or keep per chip" factory step for gather_engine,
   chunk_program (OWNED_SEND, DERIVE) and layer_send, as the MoE did.
   - Expected: -0.8..-1.7 ms host in layers 0-2 a packed chunk (wall, where host-bound), -2.6..-4.2 ms host in total.
   - Bytes identical, ~6 agent hours.
   - Then re-measure the two engine thresholds once. Do not expect them to move below 262k.

## 1. The engine's per-chip differences and how each becomes chip-independent

Today (`gather_engine_program_factory.cpp:create_mesh_workload`) the SIGNAL kind is already one program for the
mesh. The ENGINE kind (region launches and drains) builds one program per mesh coordinate: 32 programs, each with a
home core and 8 port cores (4 directions x 2 links on the 8x4 torus).

What differs between the 32 programs, and how each could become chip-independent:

| per-chip difference | where | (B) per-device runtime args (main #65124) | (A) DS41-225 table |
|---|---|---|---|
| chip index `me` (q) | home arg 1, port arg 1 | a per-device field (the merge finds it) | the kernel reads `routing_l1_info_t::my_device_id`, a common-arg table maps chip id -> q |
| port i's peer chip id | port arg 4+NSLOT | per-device field | common table [q][port] -> peer |
| fabric connection (`append_fabric_connection_rt_args`: eth channel, plus the words the connection adds) | port args after `ids` | per-device field (the MoE's channels already ride this way: `routed_experts_combine_program_factory.cpp:144`) | channel from the table, written into the arg before `build_from_args` (`mhc_post_feed_common.hpp`) |
| everything else: mesh id, link index, home xy, progress page, the chip-id list, semaphores, CB, compile args | - | identical already | identical already |

Notes:
- The per-call values the override patches are identical on every chip: the table address (an `io_addr` slot) and
  the common values (mode, gen, ready, upto, slots, tag, np, oob, look, MAXP). DS41-422's trap (patching a
  per-device value from the range's first chip) does not apply. A guard should still check that every chip's patch
  slots are the same, and fall back to per chip if not.
- On a mesh where the chips have different port counts (a non-torus 2x2 / 2x4), the descriptors differ in core sets.
  The merge refuses and the per-chip path stays, as today. Merging there too needs idle args (`ProgramMergeOptions.
  idle_runtime_args`) and a port kernel that returns on a "no peer" arg. That is out of scope; this box and the
  deployment box are tori.

**Design B (recommended).** `create_mesh_workload` builds the 32 descriptors as today, then calls
`merge_chip_workload` (moe_block/common/chip_program.cpp: merge, `ArePerDeviceRuntimeArgsSupported`, fallback). It
adds one program on the whole range plus `apply_per_device_runtime_args`, and keeps the `Patch` list from the one
program.
- Kernels: no change, the same binaries.
- Bytes: identical by construction (every core gets the same args as today).
- Host: one program's dispatch plus 32 cached per-device images. Main's `BM_PerDeviceRuntimeArgs` on this Galaxy:
  12.7 us an enqueue with 30 per-device fields vs 12.2 with none vs 29.1 for 32 programs.
- Effort: ~2 agent hours. That covers the factory (~60 lines, with the slot-equality guard), the build,
  `tests/packed/test_gather_engine_op.py` (bytes on all 32 chips: drains, stopped regions, ready masks) and
  `test_single_gather_op.py`, and the model gate.
- References: GE.2 took 1.15 h; P1.6a (the ring indexer onto main's merge, DS41-422) 1.16 h; NC.2 (a fabric op to
  native) 1.77 h.

**Design A (DS41-225).**
- Changes:
  - `engine_home.cpp`: `me` from `my_device_id` through a common table.
  - `engine_port.cpp`: `me`, peer and channel from the table; the channel written into the connection args before
    `WorkerToFabricEdmSender::build_from_args`.
  - The factory: builds the table (~150 lines over the three files).
- Host: the same as B. A program with no per-device fields saves ~0.5 us an enqueue over B (the benchmark above).
- Effort: ~5 agent hours. P.36's feed (DS41-225) and the MoE's args tables were multi-hour tasks.
- Not worth it over B.

Risk (B):
- the merge refusing on this mesh (then the per-chip path stays: no regression, but no gain; it shows at the first
  launch);
- a patch slot that differs per chip (the guard);
- nothing about serving: the same program-cache key, one workload a key, no new builds (rule 20);
- 110-core rule untouched (data movement only, 9 cores).

## 2. Host cost a chunk after the change, per call kind

Measured per call today (the native call alone, `test_eg1_survey.py`; median of 5 chunks):
- region: 115-137 us packed, 142-184 us single;
- drain: 79-99 us packed, 117-128 us single;
- signal (one program, 1 core): 32-46 us;
- ready: 31-48 us.

The one-program estimate is anchored on the ds41 fabric ops that are already one program with per-device args, as
measured in the same runs:
- high_bw_all_gather: 43-50 us a call;
- sparse_dispatch_2d: 28-32 us;
- moe_tail: 39-53 us;
- moe_head / routed_experts_combine (many kernels): 69-82 us.

DS41-225's ratio (336 -> 110 us) gives the same range. The estimate is 40-60 us for a region or a drain.

| path (calls a chunk) | kind | today ms a chunk | after (est.) | saving |
|---|---|---|---|---|
| packed 4x2k 524k (13 regions, 6 drains) | region | 1.78 | 0.52-0.78 | -1.00..-1.26 (early -0.46..-0.58) |
| | drain | 0.59 | 0.24-0.36 | -0.23..-0.35 |
| packed 8x1k 524k (11, 6) | region | 1.32 | 0.44-0.66 | -0.66..-0.88 (early -0.36..-0.48) |
| | drain | 0.49 | 0.24-0.36 | -0.13..-0.25 |
| single 1M (7, 3; GE.2's counts, 0.118 / ~0.115 ms a call) | region + drain | ~1.17 | 0.40-0.60 | -0.57..-0.77 |
| single 131k / 262k / 524k, engine forced (2-4, 3) | region + drain | 0.73-0.92 | 0.20-0.42 | -0.45..-0.60 |
| every path | signal, ready, table write, first pack, sub-device load / clear | unchanged | unchanged | 0 |

The engine's whole host work a chunk (HOST_S, packed 524k): 4.1-5.1 ms. Of that, the change takes 1.0-1.6 ms. What
is left: init (table + first packs) 0.67-0.78, sub-device load + clear 0.6-1.4, signals 0.42-0.55, ready 0.11-0.16.

## 3. Does a cheap engine pay where it is off today?

### Single path (SINGLE_GATHER_ENGINE_MIN_HIST = 917504)

Off is the serial prefetch at the engram wait; on is the engine at every history.

| history | wall off | wall on | wall gain | device off / on (rt, slowest chip) | exposed off / on | regions on | engine host a chunk | one-program saving (est.) | projected wall gain |
|---|---|---|---|---|---|---|---|---|---|
| 131,072 | 89.03 | 90.65 | -1.62 | 80.49 / 80.09 | 0.62 / 1.23 | 2 | 1.54 | 0.45-0.55 | -1.1 |
| 262,144 | 93.44 | 93.29 | +0.14 | 85.36 / 84.21 | 1.12 / 1.34 | 3 | 1.76 | 0.5-0.6 | +0.7 |
| 524,288 | 96.49 | 97.15 | -0.66 | 88.14 / 87.69 | 1.90 / 1.03 | 4 | 1.87 | 0.55-0.65 | -0.05 |

- The device time drops with the engine at all three rungs (-0.40 / -1.15 / -0.45 ms). The walls lose 1.1-2.0 ms
  against that.
- That loss is the engine's host work in the host-bound span:
  - begin and the first region at layer 1's engram wait (DS41-442);
  - layers 0-2: 17-20 ms of host enqueue, the span where the device waits for the host (KT.1, DS41-308).
- The one-program change takes 0.45-0.65 ms of that host work. The projected walls (measured gain + that saving) stay
  inside the ±1 ms noise, and below zero at 131k. GS.1's own run had 786k at -3.08 ms wall.
- **Do not lower the threshold.** After the change, one re-measure at 655k / 786k is worth its ~3 minutes.

### Packed path (GATHER_ENGINE_MIN_HIST = 393216)

Off is GH.1's plan; on is the engine with GATHER_ENGINE_MIN_HIST=0. The 524k rows are today's default on both
counts: engine vs GH.1.

| case, history | wall off | wall on | wall gain | rt device off / on | exposed off / on (serial part of on) | regions off / on | engine host | owned sends host off -> on | net added host | projected wall gain |
|---|---|---|---|---|---|---|---|---|---|---|
| 4x2k 131,072 | 93.46 | 94.02 | -0.56 | 81.43 / 80.54 | 0.80 / 0.88 (0.66) | 8 / 7 | 3.35 | 1.64 -> 0.40 | +2.1 | -0.1 |
| 4x2k 262,144 | 98.57 | 98.77 | -0.20 | 85.22 / 84.94 | 1.67 / 0.86 (0.67) | 10 / 9 | 3.58 | 1.83 -> 0.42 | +2.2 | +0.3 |
| 4x2k 524,288 (today: on) | 105.16 | 103.65 | +1.51 | 91.83 / 91.94 | 2.33 / 0.94 (0.67) | 15 / 13 | 4.8-5.1 | (3 sends both) | - | (+0.5 more) |
| 8x1k 131,072 | 95.44 | 96.75 | -1.31 | 82.28 / 81.62 | 0.88 / 0.81 (0.64) | 8 / 7 | 4.37 | 1.74 -> 0.44 | +3.1 | -0.9 |
| 8x1k 262,144 | 99.90 | 100.41 | -0.51 | 85.61 / 85.92 | 1.34 / 0.85 (0.68) | 9 / 8 | 4.22 | 1.89 -> 0.38 | +2.7 | -0.1 |
| 8x1k 524,288 (today: on) | 106.05 | 104.72 | +1.33 | 91.54 / 92.88 | 3.85 / 0.48 (0.30) | 12 / 11 | 4.1-4.9 | (3 sends both) | - | (+0.4 more) |

- **Below 393k the engine has little to win.**
  - GH.1 exposes only 0.8-1.7 ms there.
  - The engine leaves 0.81-0.88 ms exposed: 0.64-0.68 ms of it is serial (the key tails, ~0.4, plus the first
    source's key drain, 0.12-0.14). The engine does not touch the key tails (KT.1).
  - So the most it can take off is ~0.0-0.8 ms. The rt device gains are +0.89 / +0.28 / +0.66 / -0.31 ms (2 runs a
    side, K-83: a diagnostic).
- **Its host work is 1.3-2 ms more than GH.1's (net of the owned sends it replaces).** The one-program change takes
  0.75-0.9 ms of that (0.4-0.5 in layers 0-2). Projected walls: -0.9..+0.3 ms.
- **The owned sends would get the same treatment (survey rank 1),** and that makes GH.1's path cheaper by
  0.9-1.3 ms too. So the comparison at short histories stays where it is.
- **At >= 393k the change is a straight gain** for the default path: -0.4..-0.7 ms early host, -0.8..-1.6 total.
- **"Replacing gather-hide regions" is not what the engine does.** Each engine launch sits inside a region, because
  the walk needs column 11 split off. It needs a region per attention phase it walks beside: 7-13. GH.1 needs 8-15
  at the same cells, so only 1-2 regions a chunk go away.
  - The region's real cost stays: the 11 x 10 compute grid, and the host's load / clear, ~0.1 ms a region in layers
    0-2 (DS41-495).
  - Fewer regions would need the engine resident across the MoE, which OV-103 closes.

## 4. Survey: ds41 ops by how their programs are built, and the saving as one program

Host per call is the native call (`ttnn.bringup.ds41.*` / `moe_block.*`), the median of 5 chunks, steady, from
`test_eg1_survey.py`. "Early" is the share in begin_* and layers 0-2: the span that is host-bound at these histories
(KT.1, RS.1, DS41-308). Saving per call = today - the one-program estimate (35-60 us for a small fabric program,
60-100 for the derive and the indexer, anchored as in section 2; per op in /scratch/dnijemcevic/eg1/savings.py).

| rank | op (kind, caller) | programs a call today | calls a chunk | host a call | host a chunk | early share | est. host saving a chunk (early) | effort, risk | recommendation |
|---|---|---|---|---|---|---|---|---|---|
| 1 | chunk_program OWNED_SEND (tt/owned_gather.py: owned history / key / tail sends; packed < 393k, 3 a chunk above) | 32 | 12-15 | 122-145 us | 1.6-1.9 ms | 5-10 calls | 0.9-1.3 (0.4-0.9) | ~2 h (with DERIVE); B as the engine; owned_port.cpp unchanged | **implement** |
| 2 | gather_engine region + drain (packed >= 393k; single >= 917k) | 32 | 17-19 packed, 10 single at 1M | 81-137 us | 1.8-2.4 ms | 8 calls | 0.8-1.6 (0.4-0.7) | ~2 h; section 1 | **implement** |
| 3 | chunk_program DERIVE (tt/glued_derive.py, packed) | 32 | 3 | 167-195 us | 0.5-0.6 ms | all 3 | 0.26-0.41 (0.26-0.41) | in rank 1's task | **implement** (with 1) |
| 4 | layer_send SNAP_ONCE (snapshot_send) + window fused (single) / GLUED (packed) | 32 | 40 | 69-109 us | 3.1-4.1 ms | 6 calls | 1.0-2.5 (0.15-0.38) | ~2-3 h: three kinds, each must merge (one factory, the same Args / Patch pattern) | **implement** (the largest total; small early) |
| 5 | ring_indexer_score with lane_rows / lane_ranges (packed score_step) | 32 (DS41-422: the merge is off with lanes) | 3 | 192-305 us | 0.6-0.9 ms | 1 call | 0.27-0.68 (0.09-0.23) | ~3-4 h: the lane values must be per-device patches on a hit (SetRuntimeArgsPerDevice) | later |
| 6 | embedding (compressor `_write_lanes_multi` / `write`, the chunk's embed) | 8 (a program a mesh row, DS41-407) | 9 | 66-211 us | 0.6-0.7 ms | 3 calls | 0.08-0.33 (0.03-0.11) | ~1-2 h: the row index from the routing table or a per-device arg | later |
| 7 | chunk_program GLUED_ROWS (lane_rows.many) | 8 (a program a mesh row) | 4 | 68-82 us | 0.3 ms | 3 calls | 0.03-0.15 (0.02-0.11) | ~1 h | later |
| 8 | fabric_reduce_scatter | 32 | 0 in these paths (tp_sum / sum_rows not taken) | - | - | - | 0 | - | no |
| - | gather_engine signal / ready, chunk_program PAGE_COPY / PAGE_MULTI / STAMP | 1 | 7-14 / 1-3 | 26-71 us | - | - | 0 | - | already one |
| - | high_bw_all_gather | 1, with per-device args (`one_program_per_range`) | 14-21 | 43-50 us | 0.6-1.0 ms | - | 0 | - | already one |
| - | moe_head, routed_experts_combine, moe_tail, sparse_dispatch_2d (merge_chip_workload / args tables) | 1 | 20 each | 28-82 us | 0.6-1.6 ms | - | 0 | - | already one |
| - | mhc_post (incl. the feed, DS41-225), rotary_embedding_indexed (whole-mesh chip table), update_padded_kv_cache(_targets), ring_indexer_score (single path, merged) | 1 | 8-71 | 33-118 us | - | - | 0 | - | already one |

- **Ranks 1-4 together: -0.8..-1.7 ms of early host a packed chunk at short histories, and -2.6..-4.2 ms of host in
  total.** Single path: layer_send's -0.9..-1.6 ms total and ~0.2 early (the owned sends and the derive are packed
  only).
- The walls follow only the early share. After layer 2 the host runs ahead: it finishes queueing the chunk 25-35 ms
  before the device (host enqueue 60-78 ms, walls 92-105 ms).
- One task for ranks 1-4 is ~6 agent hours: a shared `merge_or_per_chip` helper (or `moe_block/common/chip_program.
  cpp` used directly; same namespace), applied to the three factories, then their op tests (bytes on all chips) and
  the model gate.

## Accuracy, serving

Investigation only: nothing in tt/, the forks or the defaults changed.
- Both A/Bs: 0 of 21 layer outputs differ on vs off (gs_output_mismatch = 0; ge_output_mismatch = 0).
- 0 program builds after warm-up in every cell and side (survey, single A/B, packed A/B).
- The gate's unit (test_fork_scope) is the only gated check.

## Re-run (one load, the resident runner, ~10 min)

    ENV="BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode"
    R="scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf"
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task EG.1 --cmd \
      "$ENV EG1_HOST=5 EG1_OUT=/scratch/$USER/eg1/survey.json $R/test_eg1_survey.py && \
       $ENV GS_POS=131072,262144,524288 GS_N=12 GS_STAMPED=6 GS_PROF=3 GS_RAW=/scratch/$USER/eg1/single_ab.json $R/test_single_gather_ab.py && \
       $ENV GE_CELLS=lanes4x2k_p131072,lanes4x2k_p262144,lanes4x2k_p524288,lanes8x1k_p131072,lanes8x1k_p262144,lanes8x1k_p524288 \
         GE_SIDES=off:PACKED_GATHER_ENGINE=off,on:PACKED_GATHER_ENGINE=on+GATHER_ENGINE_MIN_HIST=0 GE_N=12 GE_STAMPED=6 \
         GE_PROF=2 GE_SKIP_PLACE=1 GE_RAW=/scratch/$USER/eg1/packed_ab.json $R/test_gather_engine_ab.py"
    # tables: python3 /scratch/$USER/eg1/tables.py /scratch/$USER/eg1/survey.json def; python3 /scratch/$USER/eg1/savings.py

Raw: /scratch/dnijemcevic/eg1/survey.json, single_ab.json, packed_ab.json.
