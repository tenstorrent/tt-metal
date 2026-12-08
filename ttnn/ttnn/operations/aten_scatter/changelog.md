# Changelog: aten_scatter

## Phase 0 — Core Implementation (`index_copy_rows`: torch-tt's KV-cache write)
- **Date**: 2026-12-04
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier).
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], mode=[index_copy], src_kind=[tensor], dim_kind=[rows],
  alignment=[tile_aligned], reduce=[None], include_self=[True]
- **Accuracy achieved**: exact. PCC=1.000, max_abs_err=0.0, rms_err=0.0, max ULP 0, 0 bit mismatches over all of x,
  got/true ratio 1.0 [p5 1.0, p95 1.0], measured on 5 shapes (single tile, qwen3_decode, chat_turn, scattered_slots,
  qwen3_prefill) via test_aten_scatter_precision_baseline.py.
- **Golden suite at Phase 0**:
  - With `EVAL_CAPTURE_L1=0`: 8 / 44 items pass; `verifier_report.json`: supported_pass 7, supported_fail 0,
    xpass_drift 0, xfail_wrong_mode 0, xfail_expected 36, plus the contract test (no_axes_found, passed).
  - Default runner (L1 capture on): 6 / 44. `test_empty_index[index_copy]` and `test_invalid_call_raises_value_error`
    raise the harness's `L1ProfilingError: peak_total=0`, because neither dispatches a program, by spec. See
    verification_report.md.
- **Issues encountered**: no drift fixes. Two verifier code-review fixes (Verification below). One eval-harness
  artifact reported (above).
- **Tests added**: test_aten_scatter.py (acceptance, planner), test_aten_scatter_perf.py and
  test_aten_scatter_trace.py (implementer), test_aten_scatter_precision_baseline.py (verifier).

### Implementation detail (implementer)

**Built:** variant `index_copy_rows` (mode index_copy, src tensor, dim_kind rows, reduce None, bfloat16, TILE,
tile_aligned), regimes `rows_src_partition` and `rows_src_partition_streamed` from op_design.md, same kernels.

- `aten_scatter.py`: the four registry declarations (taggers verbatim from the prompt), `validate()` = the 13 ValueError
  contract checks in the design's order, then the typed support refusal. In place: `generic_op([index, src, x])` with x
  last, returns the x object; an empty index dispatches nothing.
- `aten_scatter_program_descriptor.py`: knobs `MIN_SRC_TILES_PER_CORE = 4`, `MAX_BLOCK_BYTES = 256 KiB` (module
  globals read at call time). Derived: one row-major launch rectangle (smallest area, smallest h on a tie),
  split_work_to_cores ranges of src tiles, `block_src_tiles`, `src_block_depth` (2 only when a next block exists),
  `index_pages`, CB sizes. Every shape scalar is a common RT arg; CT args are dtype geometry, CB ids and accessors.
- `kernels/index_copy_rows_reader.cpp` (NCRISC, NoC0): `load_src_block`, one valid-row span read per src tile, one
  reserve / barrier / push per block (nominal quanta).
- `kernels/index_copy_rows_writer.cpp` (BRISC, NoC1): `load_index_block` (face rows of the block's bands, one barrier),
  `plan_band_writes` (signed clamp in place once per loaded slot, whole-tile test, runs computed once per band segment
  and applied to every tile column), `store_rows_block` (whole-tile or face-row-run writes straight from cb_src_block
  into x); block i+1's index reads issued inside block i's write flush; `invalidate_l1_cache()` after each index read
  barrier (Blackhole's RISC L1 cache: slots are rewritten by the NoC after the RISC read them).
- `kernels/index_copy_rows_args.hpp`: the common / per-core RT arg layout both kernels share (mirrors
  `COMMON_ARGS` on the host).

**Deviations (advisory items only):**
- Kernel files are named per the design's variant (`index_copy_rows_{reader,writer}.cpp`), not the generic
  `aten_scatter_{reader,compute,writer}.cpp`; there is no compute kernel, as the design requires (bytes never pass
  the unpacker / packer). Later variants add their own kernel sets.
- Slot = t mode loads each distinct band's entries once per kernel and skips a band shared with the previous block
  (the design's "load each distinct t once", made exact for blocks that split a band).

**Correctness:** acceptance test 19/19 (`--dev` and production mode). Golden: the Phase 0 gate (qwen3_decode with 2
steps, qwen3_prefill, chat_turn, scattered_slots, test_special_values[bfloat16-index_copy_rows],
test_padding_never_leaks[index_copy_rows_last_row], test_empty_index[index_copy],
test_invalid_call_raises_value_error) all pass; the other 36 items xfail strictly.

**Performance** (Blackhole p150b, device kernel duration from the Tracy op CSV, one fresh-cache run each; trace per
call = host wall-clock over 10 replays of a 100-call trace; `tests/.../aten_scatter/test_aten_scatter_{perf,trace}.py`):

| Target | Cores | Device | Trace / call | Gate | SOL (prompt) | Gap |
|--------|-------|--------|--------------|------|--------------|-----|
| qwen3_decode | 8 | 1.54 us | 1.94 us | <= 2.5 us device, <= 3.0 us trace | 1.23-1.44 us (minimal kernel, 32 / 8 cores) | 1.07x of the 8-core floor |
| qwen3_prefill | 32 | 2.81 us | 3.32 us | <= 4.0 us device | 3.00 us (minimal kernel, 32 cores; 2.69 on 110) | at the floor |
| chat_turn | 8 | 2.14 us | — | report only (stock 454.3 us) | — | — |
| scattered_slots | 8 | 8.34 us | — | none | — | write-issue bound |

Grid lamp (`MIN_SRC_TILES_PER_CORE`, device ns at 1 / 2 / 4 / 8): decode 1545 / 1562 / 1573 / 1803 (32 / 16 / 8 / 4
cores); prefill 3036 / 2991 / 2907 / 3725 (110 / 64 / 32 / 16); chat_turn 2003 / 2073 / 2225 / 2730; scattered_slots
5153 / 6820 / 8361 / 14748. Kept 4: the best prefill, a flat decode (and the smallest launch for the trace).
Finding: scattered_slots (runs of one row, ~160 face-row writes per core at 8 cores) scales with the core count,
i.e. it is bound by the per-core write issue rate; the design's "writer issue rate" lamp (the reader RISC takes half
of the band segments after its reads) or a per-variant core count is what moves it. Not applied in Phase 0.


### Verification (2026-12-04)
- **Fixed: the block partition is single-sourced on the device.** `kernels/index_copy_rows_args.hpp` now holds
  `num_blocks`, `block_extent` and `band_valid_rows`. Before, the reader and writer each computed the per-block
  extent, the block count and `v_t` with their own copy of the formula. The CB reserve/push and wait/pop quanta must
  agree, and these copies would desync the moment a refinement turns `block_src_tiles`.
- **Fixed: the streamed buffer depth is a knob.** `STREAMED_SRC_BLOCK_DEPTH = 2` is a module constant in
  `aten_scatter_program_descriptor.py`; it was an inline literal in the `src_block_depth` derivation.
  `op_design.md` and `l1_ledger.md` are updated to match.
- **Re-measured after the fixes** (Tracy device kernel ns, one fresh run): decode 1566, prefill 2793, chat_turn 2122,
  scattered_slots 8339. Trace per call: decode 1.94 µs, prefill 3.32 µs. All within noise of the implementer's
  numbers.
- **Extended probe** (`probes/probe_001.py`): the natural streamed regime (16384 src tiles, permuted and whole-tile
  indices, a 512 KiB double-buffered block), a wide 8192-column row and the face-2 span boundary (n = 17). All
  bit-exact.
- **Refinement queue** (op_requirements.md):
  - Generality: R1 index_copy cols + outer, R2 scatter + value, R4 reductions, R5 non_aligned, R7 float32 + int32.
  - Perf: R3 top-p mask ≤ 100 µs, R6 KV-cache write path, R8 top-p stretch 61 µs.

## Refinement 1 — index_copy along the last dim (cols) and an outer dim (whole matrices)
- **Date**: 2026-12-04
- **What was done**: `SUPPORTED["dim_kind"]` = rows, cols, outer. The host picks one kernel set per canonical dim.
  - Reused: Phase 0's src-tile split, reader and CB handshake for `outer_tile_move`; `_launch_rectangle` / `_split` for
    both new variants (now `_grid_split`); the index face-row slot reads; validate() unchanged.
  - Changed (shared path): the src-tile reader takes src's own row geometry as its own common-arg list
    (`SRC_READER_ARGS`), so rows and outer feed it the same way. Rows kernels otherwise byte-identical.
  - Added, `outer_tile_move`: `index_copy_outer_writer.cpp`. One entry per slice, whole-tile writes, index slots per
    band change.
  - Added, `cols_dest_rmw` (scheme-change, destination ownership): `index_copy_cols_{reader,writer}.cpp`,
    `index_copy_cols_args.hpp` (arg layout, `decode_step`, `plan_layout`), `dest_rmw.hpp`. `dest_rmw.hpp` holds the
    piece read / RISC-V placement / write-back that R2's scatter owners and R4's reductions reuse. Ownership units
    are R rows × a column group; a core merges its units inside one face-row half into steps. Every core reads all
    entries; one plan per (block, group): touched columns, halves and runs. The reader RISC places half of each step's
    rows (two one-page signal CBs).
  - Knobs: `COLS_UNIT_ROWS` (16), `MIN_COLS_UNITS_PER_CORE` (1). Column groups and `block_src_cols` are derived (fill
    the grid; fit `MAX_BLOCK_BYTES`).
- **Accuracy achieved**: exact (plain writes move bits). PCC = 1.0 and relative RMS = 0, 0 bit mismatches over all of
  x, padding kept, on kt_cache_cols, batch_slot_outer, test_special_values[bfloat16-index_copy_cols] and the 22
  cases of test_aten_scatter_cols_outer.py (special bit patterns included).
- **Golden test progress**: 11 / 44 with `EVAL_CAPTURE_L1=0` (Phase 0's 8 + kt_cache_cols, batch_slot_outer,
  test_special_values[bfloat16-index_copy_cols]); the default runner reports 9 / 44 (the two L1-capture artifacts).
  Host-side tagging confirms exactly those 6 golden cells and 2 regression items are inside SUPPORTED; every other
  item stays strict-xfail on another axis (no XPASS drift).
- **Performance** (Blackhole p150b, Tracy DEVICE KERNEL DURATION, one fresh run each):

  | Cell | Cores | Device | Note |
  |------|-------|--------|------|
  | qwen3_decode | 8 | 1532 / 1544 ns | Phase 0: 1566 (noise) |
  | qwen3_prefill | 32 | 2723 / 2857 ns | Phase 0: 2793 (noise band) |
  | chat_turn | 8 | 2212 / 2148 ns | Phase 0: 2122 |
  | scattered_slots | 8 | 8336 / 8339 ns | Phase 0: 8339 |
  | kt_cache_cols | 64 | 8707 ns | first version 14585 ns |
  | batch_slot_outer | 64 | 3437 ns | grid lamp 1/2/4/8: 3664 / 3864 / 3437 / 3367 |

  kt_cache_cols, by device zones: RISC-V scalar work is the bound. Blackhole's RISC L1 data cache is off, so every load
  blocks. The volatile plan took 71 cycles per entry and the placement 19 cycles per word. Levers, each measured:
  plain pointers between compiler barriers, with clamp fused and the run kept in registers (10.9 µs); the reader RISC
  placing half the rows (8.8 µs); x-piece reads issued during the plan scan (8.7 µs). Not kept as the default: 1-row
  units on 110 cores (10.9 µs). Half of those cores run two steps at ~1.2 µs fixed cost each, and 110 readers of the
  same two index pages stretch the index round trip to 1.8 µs. `COLS_UNIT_ROWS` stays a live knob at 16.
  Remaining: index RTT 1.2 + plan 1.7 + placement 3.0 µs per RISC.
  Next levers:
  - a multi-step block (read every step's x pieces under one barrier) so finer units stop paying per-step round trips;
  - an index multicast to remove the hot index pages at 110 cores.
- **Issues encountered**: `scripts/run_safe_pytest.sh --profile --no-py-zones` passes `--no-py-zones` through to
  pytest in this checkout (no CSV), so profiling used `--profile` alone. The pre-commit clang-format / black hooks
  reformat new files (formatting only).
- **Tests added**: `tests/ttnn/unit_tests/operations/aten_scatter/test_aten_scatter_cols_outer.py` (22 cases).
  - cols: kt_cache_cols, column groups, rows ending mid-tile, a 1-row x, a 1-D x, differing src / x parity, reversed,
    special bit patterns, unit rows 1 / 4 / 8 with merged steps, entry blocks, out-of-range clamps.
  - outer: batch_slot_outer, a negative dim, a middle dim of a rank-5 x, > 32 entries, streamed, out-of-range
    clamps.
  - `test_aten_scatter_perf.py` gained the kt_cache_cols and batch_slot_outer cells.

## Refinement 2 — mode scatter and a number src
- Date: 2026-12-04
- What was done: `SUPPORTED["mode"]` = index_copy, scatter; `SUPPORTED["src_kind"]` = tensor, value (every dim_kind).
  - Reused: R1's / Phase 0's kernels for `value_src` on index_copy (CT `src_is_value` + a common RT `value_bits`; the
    src-tile split, the cols plan and placement unchanged); `_launch_rectangle` / `_split`; validate() unchanged;
    `dest_rmw::compiler_barrier`; kernel_lib `fill_l1_range` (the value tile / slot) and `McastArgs` (the barrier).
  - Added, `value_src`: rows / outer writers fill one value tile once in the shadow of the first index read and write
    every tile / run from it (source stride 0); no reader is launched. The cols writer fills one piece slot; the cols
    reader reads no src pieces. Host `value_bits()` converts the number with torch itself (`torch.full` in x's dtype:
    bfloat16 is double → float32 → bfloat16 RNE). A new number is a new RT value, so it hits the program cache
    (tested). New grid lamp `MIN_VALUE_TILES_PER_CORE` = 1 (no reads, write-issue bound).
  - Added, `scatter_route` (scheme-change: cross-core routing), `kernels/scatter_route_{args.hpp, sender.hpp,
    reader.cpp, writer.cpp}`:
    - Senders: each core's contiguous range of index tiles, halved between NCRISC (reader) and BRISC (writer). Each
      half reads its tiles' valid-row spans of index and src (src with its own geometry) and routes every element:
      clamp, x tile page and in-tile position by dim kind (CT), virtual owner floor(g / Q) by a `mulhu`, an 8-B record.
      A counting sort groups the core's records per owner (the halves exchange counts through two signal CBs), and
      half 0 writes the table {bucket address, count}.
    - One global barrier: core 0 gathers every core's ready and multicasts go (McastArgs control signal, NoC1).
    - Owners (the writer): virtual owners of Q x tiles (rounds when an owner's image would exceed
      `SCATTER_OWNER_IMAGE_BYTES`). Each pulls its table entry from every sender, then the buckets through a bounded
      receive buffer, and applies one RISC-V store per record to an L1 image.
      - Dense regime: x valid-row spans are pre-read before the barrier and written back whole.
      - Touched-only regime (sparse, e.g. rep_penalty_mask): face rows are read on first touch and only the runs of
        touched face rows are written back.
  - Pull model: buckets are never rewritten after the barrier, so a single barrier suffices (no counts / offsets /
    "consumed" rounds).
- Accuracy achieved: exact. Plain writes move bits; PCC = 1.0, relative RMS = 0, 0 bit mismatches over all of x with
  padding kept on topp_mask, unsort_cols, scatter_rows_corner, scatter_outer, rep_penalty_mask, kv_evict_fill,
  special_values[scatter_cols / scatter_value] and the 43 new unit cases. Duplicates leave one colliding value;
  out-of-range entries clamp.
- Golden test progress: 20 / 44 with `EVAL_CAPTURE_L1=0` (R1's 11 + topp_mask, unsort_cols, scatter_rows_corner,
  scatter_outer, rep_penalty_mask, kv_evict_fill, test_special_values[bfloat16-scatter_cols],
  [bfloat16-scatter_value], test_empty_index[scatter_value]); 13 strict-xfail on dtype / reduce / alignment in the
  slice run, no XPASS. The default runner reports the 3 empty-index / contract items as the known L1-capture artifact.
- Performance (Blackhole p150b, Tracy DEVICE KERNEL DURATION, one fresh run each):

  | Cell | Cores | Device | Note |
  |------|-------|--------|------|
  | qwen3_decode | 8 | 1563 ns | Phase 0: 1566 (trace 1.94 µs / call, unchanged) |
  | qwen3_prefill | 32 | 2861 ns | Phase 0: 2793; R1 2723 / 2857 (trace 3.36–3.42 µs; Phase 0 3.32) |
  | topp_mask | 110 | 116.4 µs | **R3 baseline**; trace 116.7 µs per call. First version 171.6 µs |
  | unsort_cols | 110 | 102.9 µs | first version 181.7 µs |
  | rep_penalty_mask | 40 | 13.7 µs | touched-only; 100.0 µs before the write-back skipped empty bitmap words |
  | kv_evict_fill | 32 | 5.7 µs | 11.1 µs on 8 cores at the shared `MIN_SRC_TILES_PER_CORE` = 4 |

  topp_mask levers, each measured:
  - Moving the hot loops out of `kernel_main` (`noinline`, restrict pointers): route 139k → 68k cycles. Inlined, the
    loop spilled to the stack, i.e. L1.
  - Sender work split over both RISCs: 171.6 → 116.4 µs.
  - No divisions in the owner's per-read and per-tile walks.
  - `SCATTER_TIGHT_MAX_ROWS` (exact face-row reads instead of one span for 1-row tiles): 116.5 / 116.6 / 117.5 µs at
    0 / 1 / 16. Flat; kept live at 0 (span).
  - Measured breakdown now (cycles per core): sender half load 9–16k (spread to 39k), route 35k, place 30k; barrier
    wait median 12k (the slowest core); owner table 5k, pull issue 11k, apply 21k, write-back 5–8k.
  - Next levers (R3): split the owner's pull + apply over both RISCs (~11 µs); 4-byte records for bf16 (half the stores
    and pulled bytes); overlap block reads with routing (`trid_double_issue`) to shrink the load spread the barrier
    waits on; the ~97-cycle pull issue.
- Issues encountered:
  - The per-element loops spilled to L1 when inlined (above).
  - `McastArgs::receiver()` static-asserts on a one-core rectangle: switched to `optional_sender` /
    `optional_receiver`.
  - The trace bench needed a 16 MiB trace region for topp_mask's 110-core program (20 calls).
  - `-k` arguments with spaces break `run_safe_pytest.sh --profile` (the Tracy wrapper splits them): use one word.
  - Known cap, not a SUPPORTED change: a scatter routes in one round, so staging + buckets (16 B per index element per
    core) bound it at about 35 K index elements per core (3.9 M on the 11×10 grid); beyond that the CB allocation
    fails. Owner images beyond the cap run in rounds.
- Tests added: `tests/ttnn/unit_tests/operations/aten_scatter/test_aten_scatter_scatter_value.py` (43 cases):
  - value_src on index_copy rows / cols / outer (-0.0, NaN, -inf, True, an int, a large finite) and a cache hit with a
    new value (index_copy and scatter).
  - scatter on every dim kind with tensor and value src: an index smaller than x along other dims, src larger than the
    index, leading dims smaller than x's, a 1-D x, partial index tile rows.
  - Regimes pinned by knobs: owner rounds, one-tile sender blocks, 8-record receive flushes, tight reads, touched-only
    on dense cells, a one-core rectangle.
  - Duplicates (one colliding value wins) and out-of-range clamping.
  - `test_aten_scatter_perf.py` gained topp_mask, unsort_cols, rep_penalty_mask, kv_evict_fill and the
    `SCATTER_TIGHT_MAX_ROWS` lamp; `test_aten_scatter_trace.py` gained topp_mask.

## Refinement 3 — Speed up the top-p mask scatter (perf target 1)
- Date: 2026-12-04
- What was done: topp_mask went from 116.4 µs device to **73.1 µs** (gate ≤ 100 µs), and from 116.7 µs to **73.7 µs per
  traced call**. Same scheme (`scatter_route`), no SUPPORTED change. The levers, each measured on device (one fresh
  run per variant, zones compiled in, see op_design.md "R3"):
  1. **Owner role on both data-movement RISCs** (dense regime): 116.5 → 96.6 µs.
     - `kernels/scatter_route_owner.hpp` (new, shared by both kernels). Each RISC takes half the senders' buckets
       and half the round's x tiles.
     - The RISCs meet twice per round over the signal CBs: "x landed" before any store, "applied" before any
       write-back. The writer passes "go" to the reader after the global barrier.
     - The x pre-read moved off BRISC's sender start. It had cost 10k cycles of issue ahead of BRISC's own reads and
       made NCRISC wait 12k at the count exchange. The reader now issues its share after "placed", the writer after
       its table pulls.
     - Touched-only stays single-RISC (one first-touch bitmap).
  2. **Sender read pipeline**: 96.6 → 91.6 µs. Transaction-id groups (`SCATTER_READ_GROUP_TILES` = 4,
     `SCATTER_READ_GROUPS_AHEAD` = 2); each group is counted as soon as its id retires. Lamp (zones off): (2,4) 72.1,
     (4,2) 72.8, (1,4) 73.9, (4,4) 78.0, (8,2) 79.5, one batch 81.1 µs. unsort_cols is flat.
  3. **Two-pass counting sort plus compact records**: 91.6 → 81.5 µs.
     - Count pass, count exchange, cursors, then a place pass that routes again straight into the buckets. The staging
       CB is deleted (16 B per index element per core).
     - With several sender blocks per half, the place pass reads each block again.
     - `RecordFormat<compact>` (CT): 4-byte `offset << 16 | value` for bf16 when an owner image is ≤ 2^16 elements,
       else 8-byte `{offset, value}`. Buckets and receive pieces are whole 16-B granules.
  4. **Software-pipelined element loops**: 81.5 → 75.1 µs. In `count_tile`, `place_tile` and `apply_piece`, the next
     step's loads issue under the counter read-modify-write. A compiler barrier pins them: GCC sank them to the loop
     end, which measured flat.
  5. Table pulls on their own transaction id: flat, kept (NCRISC's table wait no longer waits on its image reads).
  - Reused: the R2 scheme, CB layout, barrier, owner loop body, `dest_rmw::compiler_barrier`, and kernel_lib
    `set_read_trid` / `async_read_barrier_with_trid` (local_copy_helpers_dataflow).
  - Added: `scatter_route_owner.hpp`, the two-pass sender, `RecordFormat`, two knobs, and `SCATTER_ZONES` phase zones
    (compiled out unless `ATEN_SCATTER_ZONES=1`).
- Accuracy achieved: exact. PCC = 1.0, relative RMS = 0, 0 bit mismatches over all of x, on topp_mask, unsort_cols,
  scatter_rows_corner, scatter_outer, rep_penalty_mask, special_values[scatter_cols / scatter_value], the 43 R2 unit
  cases and the 5 new R3 cases.
- Golden test progress: 20 / 44 with `EVAL_CAPTURE_L1=0`, the same as R2: 20 passed, 24 strict-xfail, no XPASS
  (whole-suite run).
- Performance (Blackhole p150b, Tracy DEVICE KERNEL DURATION, zones off, one fresh run each):

  | Cell | Device | Before | Note |
  |------|--------|--------|------|
  | topp_mask | 73.1 µs | 116.4 µs | trace 73.7 µs / call (116.7) |
  | unsort_cols | 74.6 µs | 102.9 µs | same scatter path |
  | rep_penalty_mask | 13.9 µs | 13.7 µs | touched-only, wide records: noise |
  | kv_evict_fill | 5.75 µs | 5.7 µs | index_copy, untouched |
  | qwen3_decode | 1546 ns | 1563 ns | trace 1.94 µs / call (unchanged) |
  | qwen3_prefill | 2890 ns | 2861 ns | trace 3.36 µs / call; R1 measured 2723–2857 (noise band) |
  | chat_turn / scattered_slots / kt_cache_cols / batch_slot_outer | 2112 / 8325 / 8804 / 3689 ns | 2122 / 8339 / 8707 / 3437 ns | index_copy kernels untouched; batch_slot_outer sits inside R1's lamp range 3367–3864 |

- Bottleneck now (topp_mask, median cycles per RISC at 1.35 GHz):
  - count 23k + place 34k: the counting sort, at ~49 cycles per placed element. Each element costs two random L1
    stores (~10 each) and a cursor load.
  - barrier 4.4k;
  - owner: table 3.2k, pull issue 5.8k (55 reads at ~105 cycles), apply 10.9k (~16 per random halfword store),
    write-back 4.7–6.5k.

  Microbenchmark (probes/probe_004.py, probe_005.py with ubench_l1_latency_kernel.cpp):

  | Pattern | Cycles per op |
  |---------|---------------|
  | Dependent L1 load | ~9 |
  | Independent loads | ~3.5 |
  | Sequential stores | ~1.8 |
  | Random RMW, 1-way | ~24 |
  | Random RMW, 2-way | ~15 |

  Both RISCs at once cost 10–25 % more.
- Next (R8):
  - the idle TRISCs as scalar routers: five RISCs on count / place, the only lever that moves the ~57k-cycle sort;
  - stateful per-core pull reads;
  - apply overlapped with later pulls;
  - rebalancing the owner shares (the writer reaches "x landed" ~1.5k later).

  Not done here: the gate holds with 27 % margin, and the TRISC route is a scheme change (a compute kernel running
  scalar code) beyond this refinement.
- Issues encountered:
  - GCC sank the software-pipelined loads to the loop end. A compiler barrier fixed it.
  - Issuing the writer's image reads before its table pulls queued the table behind them (3.2k → 5.1k cycles), so the
    order stayed table first.
  - `-k` with brackets or spaces breaks the Tracy wrapper of `run_safe_pytest.sh --profile`. Single-word `-k` works.
  - The precompile pass of the trace bench reports inflated per-call times under host load. `--no-precompile` gives
    the clean 1.94 µs / 3.36 µs.
- Tests added:
  - `test_aten_scatter_scatter_value.py::test_scatter_records_and_pipeline` (5 cases): wide records into dense images
    on two owner RISCs (Q = 128); compact records at their 2^16 offset limit (Q = 64); partial read groups with 15 in
    flight; one tile per group with several sender blocks re-read by the place pass; the one-batch pipeline with 64
    receive flushes per owner RISC.
  - `test_aten_scatter_perf.py::test_device_time_scatter_read_pipeline`: the read-pipeline lamp.

## Refinement 4 — reductions: sum, prod, mean, amax, amin, include_self False
- Date: 2026-12-04
- What was done: `SUPPORTED["reduce"]` = None, sum, prod, mean, amax, amin; `SUPPORTED["include_self"]` = True, False, on
  every mode, src kind and dim kind (bfloat16, tile_aligned). Regime `dest_rmw_reduce` (scheme-change: destination
  ownership plus a float32 combine on the RISC-V).
  - Added, `kernels/reduce_math.hpp`: the combine, dtype-parametric in CT (`Reducer<elem, op>`: bfloat16 / float32
    accumulate in float32 bits, int32 exact and wrapping, mean = floor for int32). R7 only instantiates it.
    - Blackhole's data-movement RISC-V has no F extension. Add is an integer fast path for normal operands with a
      normal result, libgcc's IEEE `__addsf3` otherwise. It is bit-exact against hardware float32 on 2e8 random
      pairs (host test; same / near-cancelling exponents, bfloat16-valued operands).
    - Mul and div are libgcc. amax / amin are an integer compare on the bits, and a NaN term wins.
    - The bfloat16 result is rounded once, to nearest even.
    - Microbenchmark (`probes/ubench_softfloat_kernel.cpp`, BRISC, per accumulated element incl. L1 load / store):
      fast add 62–68 cycles, libgcc add 81, mul 103, div 100.
  - Added, `kernels/index_reduce.cpp` + `index_reduce_args.hpp`: index_copy with a reduce on rows / cols / outer, one
    source on both data-movement RISCs (CT role).
    - Unit = R rows of one x face (R = 16, 8, 4, 2, 1). The host picks the largest R whose units fill the grid's
      RISCs `REDUCE_UNITS_PER_RISC` = 4 deep. Units split over the rectangle (`_grid_split`), halved per core
      between the RISCs.
    - Each RISC reads the index, clamps it and counting-sorts the entry ids that fall in its own band range by band
      key. Each unit then finds its terms in its bucket.
    - Per unit: the unit's x rows plus its src pieces are read: a src face row (rows), a src face column-half's rows
      (cols, one read per 16 entries) or a src face's rows (outer).
    - Reads are pipelined over two staging buffers on two NoC transaction ids (kernel_lib `set_read_trid`).
    - A lane (a row, a column, or the unit) starts from x (include_self) or the identity on its first term. Each
      lane counts its terms (the mean's divisor).
    - The rows go back after every lane with a term is rounded once. Untouched elements keep their bits: RISC-V
      only, never unpacked.
    - Two-level blocking: entry blocks `REDUCE_ENTRY_BLOCK_ENTRIES` (8192) and unit blocks
      `REDUCE_UNIT_BLOCK_BYTES` (96 KiB per RISC). Bucket keys get coarser past `REDUCE_MAX_KEYS` (4096). Chunk
      size is `REDUCE_STAGE_PIECES` (32).
  - Changed (shared path), scatter_route:
    - Under a reduce the owners run touched-only on one RISC. Every record of an element meets one RISC, so there
      is no read-modify-write race.
    - A newly touched face row zeroes its 16 term counts. Each record combines into its element's float32
      accumulator word (`reduce_piece`).
    - Before the write-back every touched face row rounds its counted elements into the image
      (`reduce_finish_face_row`).
    - Owners own *units* of 2^k element ids (CT `owner_unit_log2`). Plain writes keep k = 10, whole tiles, the same
      code path as before. A reduce takes the largest k ≥ 5 (two face rows) whose units fill the cores
      `SCATTER_REDUCE_UNITS_PER_CORE` = 4 deep.
    - A core with one index tile routes it on both RISCs, one row half each (RT `row_split`). This also applies to
      plain writes.
  - Reused: R2's senders, records, barrier and owner loop; R1's `_grid_split` / `_launch_rectangle`;
    `dest_rmw::compiler_barrier`; `value_bits` for a number src; kernel_lib trid helpers; validate() unchanged
    (SUPPORTED widened only).
- Accuracy achieved (golden check: float32 accumulation bound, bfloat16 rounded once; amax / amin exact):
  - moe_combine, moe_combine_topk, blt_patch_amax: PCC = 1.0, relative RMS = 0. They are bit-identical to torch,
    since both accumulate in float32 in index order.
  - kmeans_centroids: PCC = 0.999995, RMS = 3.2e-3, max abs 0.031. torch rounds the bfloat16 sum before it divides;
    this is within the mean's +2⁻⁸ allowance.
  - Shapes: [128, 2048], [64, 1024], [2, 16, 256], [64, 128].
- Golden test progress: 25 / 44 with `EVAL_CAPTURE_L1=0`: R3's 20 plus moe_combine, moe_combine_topk,
  blt_patch_amax, kmeans_centroids and `test_special_values[bfloat16-index_add_rows]`.
  - The float32 / int32 reduction items (expert_histogram, tapas_segment_mean, first_occurrence, group_prod,
    `test_padding_never_leaks[scatter_add_rows_partial]`, `test_empty_index[scatter_add]`) stay strict-xfail on dtype.
  - No XPASS in the slice run (32 items: R4 cells, scatter / index_copy representatives, every special-values and
    padding item).
- Performance (Blackhole p150b, Tracy DEVICE KERNEL DURATION, one fresh run each):

  | Cell | Cores | Device | First version | Note |
  |------|-------|--------|---------------|------|
  | moe_combine (report-only) | 110 | **37.5 µs** | 37.3 µs | R = 16 (1024 face units) |
  | moe_combine_topk | 110 | 189.7 µs | 290.8 µs | R = 4 |
  | kmeans_centroids | 110 | 37.6 µs | 108.4 µs (16 cores) | R = 1 |
  | blt_patch_amax | 110 | 85.5 µs | 314.4 µs | scatter, 32-element owner units, row split |
  | qwen3_decode / qwen3_prefill | 8 / 32 | 1537 / 2897 ns | — | Phase 0: 1566 / 2793 (R3 2890): noise |
  | topp_mask / unsort_cols | 110 | 73.2 / 74.6 µs | — | R3: 73.1 / 74.6 |

  Levers, each measured:
  - Unit rows R, the grid lamp: moe_combine_topk 290.8 → 189.7 µs; kmeans 108.4 → 37.6 µs (from 16 cores to 110).
  - Band-range bucketing per RISC: part of the same step.
  - Scatter sub-tile owners plus row split: blt 314.4 → 85.5 µs. Before, its 16-tile x had 8 owners holding 4096
    records each (218k cycles of apply), and 32 one-RISC senders.
- Bottleneck now (device zones, `ATEN_SCATTER_ZONES=1`, cycles per RISC at 1.35 GHz):
  - index_reduce (moe_combine_topk): combine 184k cycles, ~72 per float32 element-add, the RISC-V soft-float floor.
    Entries load + sort 30k (both RISCs sort the whole index). Piece-read issue 17k. Finish 8k.
    - 524288 element-adds / 220 RISCs at this rate is a ~130 µs floor.
  - scatter reduce (blt): senders 44k (only 32 cores hold an index tile: 512 elements per RISC); the barrier waits on
    them; owner apply up to 41k (~800 records).
- Next levers (not done here; R4 has no perf gate and each is a scheme change):
  - The float32 combine on the vector unit, or the three idle TRISCs as extra scalar combiners (2.5× the RISCs):
    the only levers that move the ~72-cycle element-add.
  - For rows-mode sums: a one-hot matmul `x += P · src` with bf16 operands (exact in the 19-bit source registers)
    and a float32 DEST. Untouched rows would still be merged by RISC-V copies.
  - Face-granular scatter sender units across cores: blt's sender side would halve.
  - One bucket sort per core shared by both RISCs (saves the duplicated 30k-cycle sort's L1 traffic, not its time).
- Issues encountered:
  - First-touch face-row reads need L1 ≡ DRAM (mod 64). With one-face-row owner units an odd owner base flips the
    parity, so units are ≥ two face rows (static_assert, host minimum k = 5).
  - Owner Q is clamped to ≤ 2^10, which keeps `owner_of`'s multiply exact for sub-tile units.
  - `--profile` runs sometimes end with "tracy-capture exited with code 3". The device log is still written, and a
    re-run gives the CSV.
- Tests added: `tests/ttnn/unit_tests/operations/aten_scatter/test_aten_scatter_reduce.py` (92 cases).
  - The 4 golden R4 cells.
  - The rectangle: index_copy rows / cols / outer (a middle outer dim with an inner dim) and scatter rows / cols /
    outer, each with all 5 reduces × include_self True / False.
  - A number src on all six (mode, dim kind) pairs; 1-D x; 96 terms on one element.
  - Regimes pinned by knobs: entry blocks, unit blocks, both together, coarse keys, one-piece chunks, scatter owner
    rounds and receive flushes under a reduce, every unit-rows R on each dim kind.
  - `test_aten_scatter_perf.py::test_device_time_reduce`: the 4 R4 cells.
  - `probes/ubench_softfloat_kernel.cpp` + `r4_f32_soft.hpp` + `probe_006.py`: the soft-float microbenchmark.

## Refinement 5 — partial tiles (non_aligned)
- Date: 2026-12-04
- What was done: added `"non_aligned"` to `SUPPORTED["alignment"]` on every variant (regime `partial_tiles`, a
  knob-turn per kernel set). A row width, an index length or a matrix may now end mid-tile. Reused: every kernel set,
  CB, split and helper as they were. Added: `kernels/partial_tile.hpp` (shared by the src-tile reader and the rows /
  outer writers), a CT flag per kernel set, and runtime valid extents (`Wv`, `Hv`, `Wv_i`, cols `n`). All tile counts
  are now ceils.
  - index_copy rows / outer (src-tile reader): after its read barrier the reader zeroes the padding inside the bytes
    the writer moves. rows: the padding columns of rows < v_t of the last tile column's written faces. outer (CT
    `whole_tiles`): everything outside the matrix's valid rows × columns. Whole face rows are NoC zeros (loopback from
    `MEM_ZEROS_BASE`); partial face rows use kernel_lib `fill_l1_range`. Then one more barrier and the push.
  - rows writer: when the last tile column's right faces hold no valid column (`Wv ≤ 16`, Phi-2's head dim 80) they
    are never written. A run writes face f only, and a whole tile goes as faces 0 and 2, so x keeps its own padding
    there. A number src gets a second source tile (the value in columns < Wv, zeros past them).
  - outer writer: a number src gets four source variants, (last tile row) + 2 (last tile column), each zeroed by the
    NoC and then filled with `partial_tile::fill_valid`.
  - cols_dest_rmw: `Nt = ceil(n / 32)`, `Wt_x = ceil(W / 32)`, and a block's entries are capped at n
    (`block_entries`), so the index's padding is never an entry. The x pieces already write back the bits they read.
  - index_reduce: a unit carries its face's valid columns `vc`. A face with none holds no terms, and init / finish
    touch columns < vc only. So neither the identity (include_self False) nor src's padding reaches x's padding.
  - scatter_route sender: the index's last tile column walks only its `Wv_i` valid columns (a scalar loop per face
    row). The owners needed no change.
  - The alignment axis is chosen on the host: CT `partial` / `partial_cols` per kernel set, so aligned kernels compile
    the pre-R5 code. The first version branched at runtime, and that cost decode +2.5% and topp_mask / unsort_cols +1%.
- Accuracy achieved: plain writes bit-exact (PCC 1.0, relative RMS 0) on phi2_kv_decode, index_copy_rows_head_dim_80
  and scatter_cols_partial, and on every non_aligned unit case. The non_aligned reductions pass the golden check's
  float32-bound rule, and amax / amin are exact.
- Golden test progress: 28 / 44 with `EVAL_CAPTURE_L1=0` (R4's 25 plus the 3 R5 targets). Confirmed in a targeted slice:
  `phi2_kv_decode`, `test_padding_never_leaks[index_copy_rows_head_dim_80]` and `[scatter_cols_partial]` pass. The
  float32 / int32 non_aligned items (`one_hot`, `suppress_tokens`, `outer_partial`,
  `test_padding_never_leaks[index_copy_outer_partial]`, `[scatter_add_rows_partial]`) stay strict-xfail on dtype
  alone. The prior representatives in the slice (qwen3_decode, kt_cache_cols, batch_slot_outer, scatter_rows_corner,
  rep_penalty_mask, kv_evict_fill, moe_combine(_topk), every bf16 special_values item) pass. No XPASS.
- Performance (Tracy device kernel ns, 3–4 runs each, against the pre-R5 commit on the same board):

  | Cell | R5 | pre-R5 | Note |
  |------|----|--------|------|
  | qwen3_decode / qwen3_prefill | 1569 / 2858 ns | 1544 / 2859 ns | noise. Phase 0: 1566 / 2793. Trace per call 1.94 / 3.35 µs |
  | chat_turn / scattered_slots | 2169 / 8135 ns | 2149 / 8350 ns | noise |
  | kt_cache_cols / batch_slot_outer / kv_evict_fill | 8.65 / 3.3–3.5 / 5.7 µs | 8.83 / 3.3–3.7 / 5.7 µs | noise |
  | topp_mask / unsort_cols | 73.7 / 74.7 µs | 74.2 / 74.7 µs | noise. topp_mask trace 74.2 µs per call |
  | moe_combine / _topk / blt / kmeans | 37.5 / 190.2 / 85.5 / 37.5 µs | 37.5 / 189.8 / 85.7 / 37.8 µs | noise |
  | phi2_kv_decode (new, non_aligned) | 2.08 µs, 24 cores | — | `test_aten_scatter_perf.py` cell added |
- Issues encountered:
  - `--no-py-zones` is not supported by this checkout's tracy. Use plain `--profile`. Some runs still end with
    "tracy-capture exited with code 3"; a re-run gives the CSV (a device-only CSV has no OP CODE column).
  - An A/B swap through `git checkout <rev> -- <dir>` / `git checkout HEAD -- <dir>` wiped an uncommitted edit once.
    Commit before swapping.
- Tests added: `tests/ttnn/unit_tests/operations/aten_scatter/test_aten_scatter_non_aligned.py` (35 cases), each
  through the golden check (`run_aten_scatter`: NaN x padding, 2^127 src padding, the index padding at D − 1):
  - index_copy rows with Wv = 16 / 8 / 18, as runs and as whole-tile writes, with a number src and in the streamed
    regime;
  - index_copy outer with 15 × 50, a middle dim, rows-only and columns-only partial matrices, a number src;
  - index_copy cols with n = 45 into W = 100, a number src, a 1-D x;
  - scatter cols_partial (src larger than the index), rows, a corner, outer, 1-D, one-hot value, rows value;
  - reductions on each (mode, dim kind), include_self either way, with a number src.
  - `test_aten_scatter_perf.py`: the `phi2_kv_decode` cell.

## Refinement 6 — Speed up the KV-cache write path (index_copy rows)
- Date: 2026-12-04
- What was done: a perf refinement; SUPPORTED is unchanged. Every named lever was implemented and measured on device,
  then left in the tree: built, or parked at a byte-identical trivial default as a live knob.
  - Reused: the src-tile split, reader and CB handshake, and the writer's load / plan / store logic. The plan / store
    logic moved verbatim into `kernels/index_copy_rows_store.hpp` (`RowsStore`), now shared by both RISCs.
  - Added, writer issue rate (`split_reader`): `ROWS_SPLIT_WRITES` = 1 and `ROWS_SPLIT_MIN_WRITES` = 32. The reader
    issues the second half of each band segment's tile columns after its push, from the writer's index slots read in
    place (`cb_index_ready` / `cb_index_free`, two one-page signals, ids 2 and 3). Both RISCs decide per block from the
    same entries:
    - an aligned band counts one write per tile;
    - a contiguous range counts two writes per run (at most 4 runs);
    - a scattered band counts two writes per row.

    The host launches the split-capable kernels only when a block's upper bound can reach the threshold, in the
    single-block regime (`ROWS_SPLIT_STREAMED` = 0).
  - Added, per-write cost: single-packet writes (`noc_async_write<NOC_MAX_BURST_SIZE>`), the clamp inline at each use
    (the in-place clamp pass is gone), a division-free segment walk, and the full-half merge (one `2·face_bytes` write
    for a 16-row half-aligned run).
  - Parked (live knobs, measured slower):
    - `ROWS_POSTED_WRITES` = 0: posted writes plus a per-bank 16-B non-posted completion fence;
    - `ROWS_TIGHT_SPAN_MAX_ROWS` = 0: two face-row reads instead of the partial band's span.
  - Grid lamp `MIN_SRC_TILES_PER_CORE` co-tuned over {1, 2, 4, 8}, device and trace; 4 kept.
  - `ATEN_ROWS_ZONES=1` compiles per-phase device zones into the rows kernels (the ablations below used them).
- Measured (Blackhole p150b, Tracy DEVICE KERNEL DURATION. Trace = minimum per-call over clean replays; the host load
  average was ~50, so some trace runs showed outliers on every cell, untouched topp_mask included):

  | Cell | Before R6 | After R6 | Note |
  |------|-----------|----------|------|
  | scattered_slots | 8129 ns | 4993 ns (−39%) | split −27%, per-write cost −15% |
  | chat_turn | 2124 ns | ~1930 ns (−9%) | the split is neutral here (estimate 32: it splits) |
  | qwen3_decode | 1573 ns, trace 1.94 µs | ~1450–1515 ns, trace 1.94 µs | plain kernels (host gate) |
  | qwen3_prefill | 2930 ns, trace 3.35 µs | ~2460–2630 ns, trace 3.03 µs | never splits (aligned bands) |
  | kv_evict_fill | 5721 ns | 4983 ns (−13%) | value src: per-write cost only |
  | phi2_kv_decode / batch_slot_outer / kt_cache_cols / topp_mask | 2076 / 3653 / 8.83 µs / 73.7 µs | 2049–2096 / 3423–3539 / 8.85 µs / 73.9 µs | noise (outer, cols and scatter are untouched) |

  Gates: qwen3_decode ≤ 2.5 µs device (1.5) and ≤ 3.0 µs traced (1.94); qwen3_prefill ≤ 4.0 µs (2.6).
- Ablations that shaped it:
  - Zones on scattered_slots, writer: STORE was 6.5 of 8.3 µs. With every write stubbed, STORE still took ~3.2 µs:
    planning and x addressing cost ~40 ns per (run, column), and a write issue ~44 ns. The writer RISC was bound by
    its own work, not by NoC bandwidth; this is the `split_reader` case.
  - Split capability, round 1. The reader read its own index copy, so its push waited on that read: decode +260 ns
    without splitting. Moving the copy behind trids still left +100–600 ns of exact run counting (~18 ns per entry).
    That led to the in-place shared slots and the 2–3-load estimate.
  - Forced split (threshold 0): chat −2%, decode +2%, prefill +15%. Prefill's whole tiles are DRAM-bound and NoC0
    writes don't help; the estimate already keeps it whole-tile and unsplit.
  - Split vs not on scattered slots per band (`[1,8,256,128]`): 4 / 8 / 16 slots measure 1967 / 2520 / 3726 vs
    2174 / 3170 / 5085 ns. It wins from ~32 writes per block, which set the threshold.
  - Posted writes: without a fence −15% on decode, but no completion guarantee. With the fence (full-size, then 16 B)
    slower everywhere: per-write bookkeeping plus ≤ 8 fence writes outweigh the ~3 ns per write (one ack-counter RMW)
    that posting saves.
  - Grid lamp, trace per call at 1 / 2 / 4 tiles per core: decode 2.69 / 2.15 / 1.94 µs, prefill 5.21 / 3.70 /
    3.03 µs, chat_turn 2.69 / 2.15 / 2.31 µs, scattered 4.43 / 4.52 / 5.35 µs. Dispatch costs ~17 ns per extra core.
- Findings (remaining headroom):
  - At 2 tiles per core, chat_turn / scattered_slots gain 7–15% traced (13% device), and decode / prefill lose 11–22%
    traced. A data-aware grid lamp would need the run count, which only the device knows.
  - In the streamed regime the split takes scattered slots from 33.4 to 22.9 µs, but costs aligned / contiguous
    blocks +8 / +29%: the reader waits for each block's slots and loses its read-ahead. A reader that issues block
    i+1's reads before storing block i would remove that cost; it is parked until a streamed cell matters.
  - decode is latency-bound: index round trip ~280 ns, eight writes ~350 ns, the ack ~100 ns. Only a fence-free
    posted write would move it further.
- Accuracy achieved: exact. Plain writes move bits: PCC = 1.0 and relative RMS = 0 (bit-exact) on every rows golden cell
  in the slice and on the 35 new unit cases (special bit patterns via the acceptance runner, x padding NaN-or-zero).
- Golden test progress: 28 / 44 with `EVAL_CAPTURE_L1=0`, unchanged (a perf refinement). Slice run:
  `qwen3 or chat_turn or scattered_slots or phi2 or index_copy_rows or batch_slot or kv_evict` = 10 passed, 1 xfailed
  (fp32_kv_decode: float32, R7).
- Issues encountered: the Tracy wrapper of `run_safe_pytest.sh --profile` drops `[..]` test ids and `-k` expressions
  with spaces, and this checkout's script has no `--no-py-zones`; benches go through environment variables instead.
  Host trace timings are noisy under load.
- Tests added:
  - `test_aten_scatter_write_split.py` (35 cases): forced and never split over eight segment shapes; the split in the
    streamed regime (slots handed back per block); posted writes (two decode steps included); tight spans; the
    partial last column under the split.
  - `test_aten_scatter_bench.py` and `test_aten_scatter_bench_trace.py`: env-driven device / trace benches with knob
    overrides; smoke tests at the defaults.

## Refinement 7 — 4-byte dtypes: float32 and int32
- Date: 2026-12-04
- What was done: added `ttnn.float32` and `ttnn.int32` to `SUPPORTED["dtype"]` on every variant (regime `four_byte`,
  a knob-turn). Reused: every kernel set, CB, split, helper and the R4 combine, unchanged. Added: nothing on the
  device. Each kernel already takes `tile_bytes` / `face_bytes` / `face_row_bytes` as CT geometry from x's page size
  (4096 / 1024 / 64 B) and uses `elem_t = uint32_t` for 4-byte elements; `ELEM_KIND` instantiates
  `reduce_math::Reducer<F32 / I32, op>`; `value_bits` lets torch convert a number (float32 round-to-nearest-even, int32
  truncation toward zero). The scatter record falls back to 8-B `{offset, value}` (compact records are 2-byte only).
  Plain writes stay byte / word copies: nothing passes the unpacker, the packer or a float conversion.
- Accuracy achieved:
  - Plain writes bit-exact (PCC 1.0, relative RMS 0, 0 ULP, 0 bit mismatches over the whole of x) for float32 and
    int32 on single_tile, qwen3_decode, chat_turn, scattered_slots and qwen3_prefill (`test_precision_baseline_four_byte`;
    int32 over its full range, so values beyond 2^24 are exact), and on every special-bit item (float32 NaN payloads,
    subnormals, ±inf; int32 extremes and words that are NaN / inf as a float32).
  - Reductions: the golden float32 cells expert_histogram (sum), tapas_segment_mean (mean, include_self False) and
    group_prod (prod) are bit-identical to torch (PCC 1.0, RMS 0). The int32 cells first_occurrence (amin) and the
    int32 versions of moe_combine_topk (sum), kmeans_centroids (mean, floor) and blt_patch_amax are exact. The float32
    kmeans_centroids mean: PCC 1.0, RMS 3.6e-8, max abs 4.8e-7, 1 ULP at p99 (summation order).
- Golden test progress: 44 / 44 expected with `EVAL_CAPTURE_L1=0` (R5 / R6's 28 plus the 16 float32 / int32 items),
  `xfail_expected` 0. Confirmed in a targeted slice: all 16 R7 items pass (rep_penalty_scores, fp32_kv_decode,
  block_table_rows, inverse_perm, expert_histogram, tapas_segment_mean, first_occurrence, group_prod, one_hot,
  suppress_tokens, outer_partial, `test_special_values[float32-index_copy_rows]` / `[int32-scatter_cols]`,
  `test_padding_never_leaks[index_copy_outer_partial]` / `[scatter_add_rows_partial]`, `test_empty_index[scatter_add]`).
  The 28 prior items run the same programs as before (no bf16 code changed).
- Performance (Blackhole, device kernel ns, one run per variant; the bf16 version of the same shape in parentheses):

  | Cell | 4-byte | bf16, same shape | Note |
  |------|--------|------------------|------|
  | fp32_kv_decode / block_table_rows / one_hot / suppress_tokens | 1448 / 2253 / 6230 / 4613 | 1433 / 2241 / 6163 / 4628 | latency-bound: equal |
  | outer_partial / inverse_perm | 3419 / 15714 | 2844 / 14249 | 2× bytes |
  | rep_penalty_scores | 10662 (77 cores) | 11396 (40 cores) | smaller owner images → more owners |
  | qwen3_decode / qwen3_prefill in float32 | 1539 / 3961 | 1461 / 2616 | prefill is DRAM-bound: 2× bytes |
  | topp_mask in float32 | 87.2 µs | 73.9 µs | 8-B records + 2× data |
  | expert_histogram / tapas_segment_mean / first_occurrence / group_prod | 35.7 / 62.9 / 26.8 / 67.0 µs | 35.9 / 63.3 / 30.7 / 66.3 µs | R4's touched-only owner bound |

  Phase 0 (bf16, unchanged programs): qwen3_decode 1442 / 1526 ns, qwen3_prefill 2499 / 2640, chat_turn 1960 / 1925,
  scattered_slots 5041 / 4993, kt_cache_cols 8.67 / 8.72 µs, batch_slot_outer 3.43 / 3.28, topp_mask 73.9 / 74.1,
  unsort_cols 74.3 / 74.5, rep_penalty_mask 11.4, kv_evict_fill 4.90 / 4.92, phi2_kv_decode 2.05 (two runs): within
  noise of R6.
- Findings (not R7 levers): the small-x scatter reductions (expert_histogram, tapas, group_prod, first_occurrence) take
  27–67 µs on 2–32 cores in either dtype: the grid lamp `SCATTER_MIN_ELEMS_PER_CORE` sizes the rectangle by index
  elements, so 1024 entries get 4 cores, and each owner combines its records serially in soft-float on one RISC. A
  reduce-specific grid lamp (more senders and owner units for a small x) or the vector-unit combine (R4's open lever)
  would move them. A compact record for 4-byte values (16-bit offset + 32-bit value, 6 → 8 B) would not shrink the
  record; topp_mask in float32 is not a target.
- Issues encountered: none in the op. My first rectangle run had one bad case (a `-inf` number into an int32 x, which
  torch and the contract both reject); the case now uses a finite value, and `-inf` is tested on float32. Tracy capture
  crashed (exit 3) on 3 of 5 `--profile` runs; the device-side `cpp_device_perf_report.csv` still has the durations.
- Tests added:
  - `test_aten_scatter_four_byte.py` (278 cases), float32 and int32, each through the golden check: plain writes on
    every kernel path (index_copy rows / outer / cols, scatter dense / touched-only / rows corner / outer / 1-D), tensor
    and number src, aligned and partial tiles; special bit patterns on four paths; number conversion (int32
    truncation, bool, INT32_MIN; float32 RNE, 2^24 + 1, NaN, -inf, -0.0) on four paths; every reduce × include_self on
    seven (mode, dim kind) shapes; number-src reductions; int32 mean floor and sum wrap; knob-pinned regimes (streamed
    rows, forced and streamed split writes, cols unit rows 4, scatter owner rounds / sender blocks / receive flushes /
    touched-only / tight spans, index_reduce entry / unit blocks and unit rows 16, scatter reduce owner rounds and
    flushes).
  - `test_aten_scatter_precision_baseline.py::test_precision_baseline_four_byte` (10 cases).
  - `test_aten_scatter_perf.py::test_device_time_four_byte` (14 cells; `ATEN_BENCH_DTYPE=bfloat16` runs the same cells
    in bf16).

## Refinement 8 — Speed up the top-p mask scatter toward its stretch
- Date: 2026-12-04
- What was done: a perf refinement on `scatter_route` (scheme-change: the TRISCs as extra RISC-Vs), no SUPPORTED
  change. topp_mask went from 74.2 µs device (pre-R8, same session; R3 recorded 73.1) to **62.9 µs**, and from 73.7 to
  **62.9 µs per traced call**. The stretch is 61 µs; the ≤ 100 µs gate holds.
  - Classification first (zones, R3 code, cycles per RISC): the sender's RISC-V scalar work dominated: count ~16.6k,
    place 34k. The owner's apply took 10.9k. The DRAM reads took ~7k (issue 4.1k, wait 2.7k) and the barrier 5k.
    - `/perf-ceiling-dm`'s R3 floor (30.6 µs: reads 22.6, writes 8.1) is the data-movement bound. The remaining ~43 µs
      was the redistribution's RISC-V work, so the levers target it.
    - Microbenchmark `probes/r8_ubench_5risc.py` + `ubench_5risc_kernel.cpp`: TRISCs run L1-bound scalar code as fast
      as BRISC / NCRISC (place-like step 41 vs 51 cycles per element alone, 48 vs 60 with all five busy).
  - Reused: R3's count / place / cursor code, records, buckets, table, barrier, owner loop and meetings; kernel_lib
    `set_read_trid` / `async_read_barrier_with_trid`.
  - Added, TRISC routers (`kernels/scatter_route_route.hpp`, `scatter_route_router.cpp`): 74.2 → 64.6 µs; unsort_cols
    74.7 → 51.7 µs.
    - The routing code moved out of the sender into a header with no NoC call. A compute kernel runs it on the three
      TRISCs as routers 2..4.
    - Slices are whole tiles, or tile rows when a core holds fewer tiles than routers (this replaces `row_split`).
    - Counts and "placed" go through program semaphores 0..7 (the barrier's multicast moved to 8+). The NCRISC ↔
      BRISC CB signals of the sender phase are gone.
    - The data-movement routers issue every read, the TRISC slices on their own transaction ids. A TRISC's "landed" is
      posted when its id retires, checked before each of the issuer's own tiles.
    - Knobs: `SCATTER_ROUTER_TRISCS` = 3, `SCATTER_TRISC_MIN_ELEMS_PER_CORE` = 512.
  - Added, TRISC apply helpers (`kernels/scatter_route_apply.hpp`): 64.4 → 62.9 µs; unsort_cols 51.3 → 45.7 µs.
    - In the dense regime each owner RISC publishes each flush on its own phase semaphore (values past "placed": no new
      semaphores) and applies 2/5 of it. Each TRISC applies 1/5 of each owner RISC's flush, polling both.
    - Acks are L1 words, zeroed before the TRISC's "counted". There is a ROUND_END item per round.
    - Knobs: `SCATTER_APPLY_TRISCS` = 3, `SCATTER_APPLY_DM_PARTS` = 2.
  - Also: router ids compile-time in the cursor loop (5.3k → 4.4k cycles); the table on the last router; single-packet
    reads (`noc_async_read<NOC_MAX_BURST_SIZE>`, flat, kept); `ATEN_SCATTER_ZONES` = 1 / 2 / 3 (data-movement kernels /
    router kernel / both: all three with zones exceed the 70.6 KB kernel config buffer).
  - Parked as live knobs at a trivial default, each measured:
    - `SCATTER_INDEX_TIGHT_MAX_ROWS` = 0: index face rows instead of spans measured 66.1 vs 64.7 µs. The reads are
      request-bound.
    - `SCATTER_TRISC_LAND_GROUPS` = 1: 3 groups measured 63.8 vs 62.8 µs. On the slow cores the groups land in one
      burst.
    - `SCATTER_ISSUER_FLIP_ROWS` = 0: 3 / 5 rows measured 62.0 / 62.5 vs 62.6 µs (noise).
  - Measured and not kept (noted in op_design.md R8): tight reads everywhere (69.7 µs), index-first read order (flat),
    other TRISC-slice issuer maps (65.4 / 65.6 µs), three cursor variants (4.5–5.8k vs 4.4k cycles), DM kernels at -O3
    (flat).
- Accuracy achieved: exact. Plain writes move bits; PCC = 1.0 and relative RMS = 0 (0 bit mismatches over the whole of
  x, padding checked by the golden check) on topp_mask `[1, 151936]`, unsort_cols `[2, 3, 64, 512]`, scatter_rows_corner,
  scatter_outer, rep_penalty_mask, inverse_perm and one_hot, and on every new unit case. The reductions under routers
  (blt_patch_amax, expert_histogram, tapas_segment_mean, first_occurrence, group_prod) meet the golden check as in R4 / R7.
- Golden test progress: 44 / 44 expected with `EVAL_CAPTURE_L1=0`, as R7. Confirmed in a targeted slice: every
  scatter-mode item (golden cells, `test_special_values` / `test_padding_never_leaks` / `test_empty_index` scatter
  items) plus qwen3_decode, kt_cache_cols, batch_slot_outer, one_hot, inverse_perm: **44 passed**, no XPASS.
- Performance (Blackhole p150b, Tracy DEVICE KERNEL DURATION, same session, pre-R8 code restored for the baseline column):

  | Cell | pre-R8 | R8 | Note |
  |------|--------|----|------|
  | topp_mask | 74.2 µs | **62.9 µs** | trace 62.94 µs / call (R3: 73.7) |
  | unsort_cols | 74.7 µs | 45.5 µs | trace 46.1 µs / call |
  | blt_patch_amax (scatter amax) | 85.4 µs | 73.0 µs | routers; touched-only owners, no helpers |
  | group_prod (float32 prod) | 67.3 µs | 55.1 µs | |
  | topp_mask float32 | 87.4 µs | 75.4 µs | wide records |
  | rep_penalty_scores / inverse_perm | 10.7 / 15.6 µs | 10.1 / 15.7 µs | |
  | rep_penalty_mask / one_hot / expert_histogram / tapas / first_occurrence | 11.3 / 6.3 / 35.7 / 62.9 / 26.7 µs | 11.1 / 6.2 / 36.1 / 63.3 / 27.0 µs | noise |
  | index_copy cells (decode, prefill, chat, scattered, kt_cache, batch_slot, kv_evict, phi2, fp32 / int32, moe, kmeans) | — | within ±3.5 % | kernels untouched by R8 |

- Bottleneck now (topp_mask, median cycles per RISC at 1.35 GHz):
  - sender: start → count exchange ~22.5k, DRAM-served reads (a TRISC's slice lands at 7–23k cycles by core); cursors
    4.4k; place 15.4k;
  - barrier: ~8k waiting for the slowest core. The top rows' NoC0 reads land last: NCRISC on core (2,3) spends 14k
    cycles issuing under NoC0 back-pressure. On NoC1 the high-x columns are slower;
  - owner: table 3.2k, pull issue 5.8k, apply 5.2k (helpers in parallel), write-back 4.4–5.8k.
- Next (not done here):
  - fixed-capacity buckets with a count header in the bucket. The owner would read header + records in one read per
    sender and skip the table round trip (~3.2k cycles on every core's critical path, ~2.4 µs). A bucket over capacity
    falls back to the variable bucket, which costs a second read. It needs a host predicate for scatters that spread
    over all owners (topp_mask yes, unsort_cols no). It is a layout change across the sender, the owner and the
    helpers, larger than this refinement's remaining budget.
  - the barrier's straggler (~8k): a placement- or topology-aware read split. The per-core NoC flip measured noise.
- Issues encountered:
  - Zone builds with all three kernels exceed the kernel config buffer (71.8 vs 70.6 KB); hence
    `ATEN_SCATTER_ZONES` = 1 / 2 / 3, and the in-loop `s_issue` / `s_rdwait` zones are gone. Non-zone builds peak at
    ~58 KB (writer ≤ 20.2 KB, reader ~20 KB, router ~6–8 KB per TRISC).
  - The first apply-helper version served owner RISC 0's items before owner RISC 1's: BRISC waited 3.4k for its
    helpers. Polling both owner RISCs fixed it.
  - Tracy capture occasionally writes an empty device log; a re-run gives it.
- Tests added: `tests/ttnn/unit_tests/operations/aten_scatter/test_aten_scatter_routers.py` (45 cases):
  - 0..3 TRISC routers × apply helpers off / on, on a wide permutation and a row-wise one;
  - helper weights 1 / 6; 32-record flushes (many publish / ack rounds); owner rounds (ROUND_END);
  - landing groups 3, and 4 with more groups than tiles; the issuer flip on every core; index-only tight reads;
    touched-only owners; the read pipeline with 15 groups in flight (capped below the TRISCs' ids);
  - tile-row slices incl. empty slices (3 valid rows, 5 routers), partial index tiles;
  - reduce (sum, amax) and wide records (float32, int32) under routers; duplicates through five routers and helpers.
  - Probes: `r8_zones.py` (zone summary), `r8_core_map.py` (per-core zone maps), `r8_timeline.py` (one core's zones on
    every RISC), `r8_ubench_5risc.py` + `ubench_5risc_kernel.cpp`.
  - Unit suites run on the changed path: scatter_value 48, reduce 92, four_byte + non_aligned 313, routers 45, all
    passed.

## Perf 1 — perf tournament round 1: the index_copy reduction path (`dest_rmw_reduce`, `index_reduce.cpp`)
- Date: 2026-12-04. A perf tournament; SUPPORTED is unchanged. Coordinator: perf-coordinator. Three ideas were run by
  perf-part-optimizer subagents in waves of one, because there was a single spare chip (chip 3). The coordinator
  measured on chip 2.
- **Focus.** No LOOSE_CASE carries an `attention:` flag. Only cells larger than 32 tiles were measured: 17 golden
  cells. The coordinator picked the cells with the most headroom:
  - `moe_combine_topk` (bf16 index_add_, 512 entries into 64 rows of 1024), the op's slowest cell at 190.2 µs;
  - `moe_combine` as the secondary (36.9 µs).
  The comment-marked targets (qwen3 decode / prefill, topp_mask) were already tuned by R3, R6 and R8.
- **Baseline.** One fresh Tracy run per cell, DEVICE KERNEL DURATION, Blackhole p150b. The bench is
  `tests/.../test_aten_scatter_perf_t1.py`, which runs every golden cell over 32 tiles with the golden inputs. The
  numbers come from the device-side `cpp_device_perf_report.csv`, because Tracy's capture tool exited 3 on this host.

  | qwen3_decode | qwen3_prefill | chat_turn | scattered_slots | kt_cache_cols | batch_slot_outer | topp_mask | unsort_cols | rep_penalty_mask |
  |---|---|---|---|---|---|---|---|---|
  | 1420 | 2516 | 1921 | 4956 | 8670 | 3387 | 63000 | 45692 | 10882 |

  | kv_evict_fill | rep_penalty_scores | fp32_kv_decode | inverse_perm | moe_combine | moe_combine_topk | phi2_kv_decode | suppress_tokens |
  |---|---|---|---|---|---|---|---|
  | 4934 | 10136 | 1435 | 15734 | 36912 | 190242 | 2050 | 4596 |

### Measured breakdown (before)
- **Instrumentation.** The kernels now carry permanent stage zones, `MaybeDeviceZoneScope` from the new
  `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp`. That file is an alias of `DeviceZoneScopedN` and compiles away
  without the profiler.
  - Wait and work are separate zones: `r_idx_issue` / `r_idx_wait` / `r_sort` / `r_issue` / `r_wait` / `r_combine` /
    `r_finish` / `r_wb_issue` / `r_wb_wait`. Coverage is 96% of the kernel span, at ≤ 62 markers per RISC.
  - The rows / cols / scatter kernels keep their env-selected zones (`ATEN_ROWS_ZONES`, `ATEN_SCATTER_ZONES`). All
    three scatter kernels zoned at once overflow the 70.6 KB kernel config buffer (R8).
- **Zones, moe_combine_topk.** Cycles at 1.35 GHz on the critical NCRISC, which holds 5 units against BRISC's 4:

  | Stage | Cycles |
  |---|---|
  | kernel | 248k |
  | r_combine | 184k (~72 per element-add) |
  | r_sort | 23k |
  | r_issue | 17k |
  | r_finish | 7.7k |
  | r_idx_issue + r_idx_wait | 4.8k |
  | r_wait | ~0 |

- **Cumulative ablation.** Each payload was stubbed with its sync kept, peeled one after another:
  - moe_combine_topk: 190.8 → 77.8 (no combine) → 66.4 (no init / finish) → 38.6 µs (no src reads).
  - moe_combine: 37.5 → 20.5 → 10.1 → 8.4 µs.
  - So the combine costs 113 µs and init / finish 11 µs.
  - The src reads cost about 28 µs once the combine stops hiding them. They are request-bound 32-B face-row reads.
- **Ranking and gate.**
  1. The float32 software combine, 59%. It sat at its 2-RISC soft-float floor (~65 cycles per add), so it is not a
     data-movement stage.
  2. The src reads, hidden behind the combine.
  3. Fixed DM work: sort, index reads, chunk generation.
  4. Init / finish.
  - The DM floor of the reads, from the measured ~105 cycles per small read issue, is ~12 µs (32768 reads over 220
    RISCs). The `noc_estimate` CLI is not built in this checkout, which has no test targets.

### Portfolio and verdicts
| Idea | Tier | Verdict | moe_combine_topk (µs) | moe_combine (µs) | Domain |
|---|---|---|---|---|---|
| `fast_f32_combine`: a faster bit-exact soft-float add and combine loops | T2 | **WIN** | 191.3 → 159.2 | 37.8 → 29.8 | everywhere, no exceptions |
| `trisc_combine`: the 3 idle TRISCs as extra combiners | T3 | **WIN** | 158.9 → 96.8 | 29.6 → 21.7 | everywhere, no exceptions (cols / outer / R = 1 correct, untested for speed) |
| `dm_sort_issue`: cheaper sort, read issue and TRISC start | T2 | **WIN** | 97.1 → 74.7 | 21.8 → 20.2 | everywhere; carve-outs below |

All options in every menu are bit-identical to the code before them; the precision contract is unchanged.

- **fast_f32_combine options** (topk / moe_combine, µs):
  - branchless add `rk`: 162.8 / 34.0;
  - `rk` + batched init / finish (`rkf`): **159.2 / 29.8, graduated**;
  - `rkf` + a 4-wide rows loop: 156.4 / 29.6. FLAT against `rkf` (−1.8%), not graduated;
  - lane-major batches: 158.9 / 35.6;
  - software-pipelined combine loads: 168.8 / 34.5, a regression.
  - Bit identity was checked against the old `f32_add` on 3.4e8 host pairs plus every bf16×bf16 pair, and on device
    bits for the 8 reduce golden cells and 96 special configurations.
- **trisc_combine options** (topk / moe_combine, µs):
  - lane split, 3 TRISCs, sequences `012301230` / `032103210`, 4 staging buffers: **96.8 / 21.6, graduated**;
  - 2 buffers: 98.4 / 23.8; 8 buffers: 97.5 / 21.8;
  - equal sequence `0123`: 99.4 / 24.4;
  - whole-unit split with 2 / 4 buffers: 155.6 / 118.7;
  - 2 TRISCs: 115.4; 1 TRISC: 137.9;
  - smaller units (`REDUCE_UNITS_PER_RISC` 8): 101.0.
- **dm_sort_issue options** (topk, µs), each built on the previous row:

  | Option | topk |
  |---|---|
  | filtered sort | 91.2 |
  | + register-level reads | 90.7 |
  | batched-latency sort | 87.6 |
  | one range test per entry + used-band mask | 84.9 |
  | + fixed-capacity buckets | 81.4 |
  | + shared index read (flat on its own) | 80.6 |
  | + first chunk issued from inside the sort | **74.1–75.0, graduated** |

  Not graduated:
  - deeper read-ahead (2 / 3 chunks ahead): 89.0 / 94.3, a regression;
  - four-wide address formation: flat;
  - TRISC polling back-off: flat or worse;
  - owner re-weighting `01230` / `03210`: 79.8 / 76.2, a regression;
  - the stateful one-packet API instead of register writes: flat.
- **Coordinator check of the raw read path** (Perf 1's only raw bypass): the graduated combination with
  register-level piece reads against the same combination with `noc_async_read` per piece, 3 alternating runs.
  - moe_combine_topk: 74084 / 74466 / 74486 against 76741 / 77027 / 77428 ns. Median −3.3%, consistent 3 of 3.
  - moe_combine: 20653 against 21101 ns, −2.1% (noise).
  - Kept on the focus cell's measured win.
- **Not floated:**
  - The SFPU (vector-unit) combine. It needs term-tile staging plus a compute kernel. With the combine free, the reads
    and sort (~66 µs) remain, which is about what the bit-exact route reached. The SFPU's subnormal flush risks
    `test_special_values[index_add_rows]`.
  - A one-hot FPU matmul. Matrix-unit accumulation is outside the precision contract (software or vector unit only).

### What graduated (one path for every index_reduce cell; the code it replaced is deleted)
- **`reduce_math.hpp`: branchless `f32_add`.** Rotated keys, `maxu` / `minu` ordering, one `clz` normalization,
  round-to-nearest-even at bit 4. Rare operands go to the same libgcc fallback with the same operand order. The scatter
  owners use this same add.
- **`index_reduce.cpp`: batched lane init / finish.** Four loads in flight per step.
- **TRISC helpers.**
  - New files: `index_reduce_helper.cpp` (the compute kernel on all three TRISCs: scalar RISC-V on L1, no Tensix-engine
    work) and `index_reduce_combine.hpp` (the `ct` layout, the item protocol and the shared combine).
  - Each DM RISC publishes a landed chunk as a 64-B item in an 8-slot ring and bumps program semaphore 0 + role. The
    helpers ack in semaphores 2..7.
  - Every lane of a unit has one owner from `REDUCE_OWNER_SEQ`, and each owner combines its lanes in entry order.
  - Staging buffers: `REDUCE_STAGE_BUFS` = 4, each on its own read transaction id.
  - Deleted: the DM-only combine path. Also the experiment switches (`by_unit`, `early_pub`, a helper count), the
    `ATEN_SCATTER_ZONES` defines on this variant, and `for_each_lane_elem`.
- **Sort.**
  - One range test per entry and a used-band mask, with ids written straight into fixed-capacity buckets. CB_IR_BUCKETS
    grows to `4 (num_keys + 1) + 8 E` bytes per RISC, +2 KB on the focus cell.
  - One shared index read per core when the index is one entry block (semaphores 8, 9).
  - The first chunk's src reads are issued from inside the sort.
  - A publish-then-issue chunk loop.
  - Chunk generation without a per-term band lookup when every bucket is one band.
- **Carve-outs, each earned:**
  - A fixed bucket that would overflow (a skewed index) sends the block through the previous counting sort. This is a
    correctness carve-out; it was exercised by the subagent's `r_sort_cnt` cases.
  - The in-sort first-chunk issue covers only rows / outer with key_shift 0 and a tensor src. It is inexpressible for
    cols (16 terms per piece), coarse keys and a number src (no reads).
  - The shared index read applies only for a single entry block (n ≤ `REDUCE_ENTRY_BLOCK_ENTRIES`). It is inexpressible
    for several blocks, which each RISC streams.
  - Every other regime runs the graduated path unqualified.
- **Program resources.**
  - 10 program semaphores.
  - CB 4, a 1 KB ring.
  - L1: rows +4 KB per DM RISC for the staging buffers. Cols / outer add 2 × 32 more piece slots per DM RISC, ≤ 70 KB
    for f32 with 16-row units.
  - Kernel text: DM kernels +5 KB, ≤ 19.9 KB each; helpers ~4 KB per TRISC. About 58 KB in total, against 70.6 KB.

### Whole op after (same bench, same chip, one fresh run)
| Cell | Before | After | Δ |
|---|---|---|---|
| **moe_combine_topk** | 190242 | **74183** | **−61.0% (2.56×)** |
| **moe_combine** | 36912 | **20622** | **−44.1% (1.79×)** |
| qwen3_decode / prefill / chat_turn / scattered_slots | 1420 / 2516 / 1921 / 4956 | 1447 / 2485 / 1946 / 4921 | noise |
| kt_cache_cols / batch_slot_outer / kv_evict_fill / phi2_kv_decode / fp32_kv_decode | 8670 / 3387 / 4934 / 2050 / 1435 | 8679 / 3484 / 4936 / 2067 / 1430 | noise |
| topp_mask / unsort_cols / rep_penalty_mask / rep_penalty_scores / inverse_perm | 63000 / 45692 / 10882 / 10136 / 15734 | 62585 / 45776 / 10864 / 10193 / 15699 | noise |
| suppress_tokens | 4596 | 5387 in the sweep; re-measured 4595 / 4580 / 4702 | noise (one outlier; cols kernels untouched) |

- **Guard set.** One representative per kernel path × layout × placement: rows / outer / cols / scatter dense /
  scatter touched-only / scatter int32 / value src / partial tiles / float32, all DRAM-interleaved TILE. Every cell
  outside the reduce path is within noise; their kernels are byte-identical.
- **Correctness.**
  - Golden `eval/golden_tests/aten_scatter/`: 44 / 44 passed after each graduation.
  - `test_aten_scatter_reduce.py` + `four_byte` + `non_aligned`: 405 passed after each graduation.
  - Subagent bit-identity suites: 190 + 96 + 270 cases.
- **Critical path now** (moe_combine_topk, cycles; slowest core ~100k against ~130k before wave 3):
  - NCRISC: own combine 54k, sort 12k (32 piece reads issued inside it), piece issue 8k.
  - Each TRISC: combine ~66k, wait ~19k.
  - The 34 cores that own 10 units set the time (~99k) against the 9-unit cores (~89k).
- **Next round candidates:**
  - a sort shared across all five RISCs (estimated 7–12%);
  - fewer, wider src reads (the 32-B face rows are DRAM-request bound at startup; deeper read-ahead regressed);
  - per-core unit balance (10 against 9 units);
  - scatter_route (topp_mask 62.6 µs, unsort_cols 45.8 µs): R8's fixed-capacity buckets and barrier straggler.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `noc_async_read` (dataflow API; kernel_lib has no batched small-read issue helper) | capability | No issue path keeps the read command buffer's invariant state (length, transaction id) across a batch of 1-packet reads and writes only the changing registers per read (`RET_ADDR_LO`, `TARG_ADDR_LO`, `TARG_ADDR_COORDINATE`, `CMD_CTRL`). Nor does one update `noc_reads_num_issued` once per batch. `noc_async_read` reprograms every register and stores the global issued count per read, which also forces the compiler to reload every by-reference value. The stateful one-packet API waits for the command buffer twice per read and measured flat. | 77027 | 74466 | `kernels/index_reduce.cpp:81-97` (`set_read_len` / `send_read`), `:125` (`issue_pieces`), `:179` (`PreIssue`, the in-sort first chunk) |

The kernel-head and bypass-site comments in `index_reduce.cpp` carry the same measured justification. The TRISC
helpers bypass no kernel_lib helper, because no helper runs scalar code on L1 (the same reasoning as R8), and they
make no LLK call.

## Perf 2 — perf tournament round 2: the two hottest paths (`dest_rmw_reduce` index_copy, `scatter_route`)
- Date: 2026-12-04/05. A perf tournament; SUPPORTED is unchanged. Coordinator: perf-coordinator on chip 2. Four
  perf-part-optimizer runs on the one spare chip (chip 3), in waves of one. The fourth produced the graduation form of a
  wave-3 winner.
- **Focus.** No LOOSE_CASE carries an `attention:` flag. Only cells larger than 32 tiles were measured (17 golden cells).
  After round 1, the two hottest cells sit on two different kernel paths, so the round targeted both:
  - `moe_combine_topk` (index_reduce, 74.1 µs), with `moe_combine` as its secondary;
  - `topp_mask` (scatter_route, 63.0 µs), with `unsort_cols` as its secondary.
- **Baseline.** One fresh Tracy run per cell, DEVICE KERNEL DURATION, Blackhole p150b, chip 2, zones off.
  - Bench: `tests/.../test_aten_scatter_perf_t1.py`.
  - Parsing: `perf_experiments/t1_csv.py` on the ops_perf_results CSV.
  - This checkout's `run_safe_pytest.sh` passes `--no-py-zones` through to pytest, which rejects it, so every run used
    `--profile` alone.
  - Numbers are in the whole-op table at the end of this entry.

### Measured breakdown (before)
- **Zones.** index_reduce carries the permanent `MaybeDeviceZoneScope` zones from Perf 1. scatter_route uses its
  env-selected `SCATTER_ZONE`s (`ATEN_SCATTER_ZONES` = 1 for the DM kernels, 2 for the routers). With all three kernels
  zoned, the program overflows the kernel config buffer.
  - moe_combine_topk (median cycles at 1.35 GHz; kernel max 100k):
    - TRISC `h_combine` 66k (max 74.5k on the 10-unit cores).
    - TRISC `h_wait` 19k, of which the first wait (the serial prefix) is 17.5k. NCRISC's `r_sort` ends 17.6k cycles
      after kernel start: index read ~4k, sort ~12k per DM RISC.
    - NCRISC: `r_combine` 54k, `r_issue` 8.4k.
    - BRISC idles 18k in `r_ack_fin`.
  - topp_mask (median cycles):
    - DM `s_count` ~20k, which includes read issue and landing. The TRISC routers spend ~16k in `s_landwait`.
    - `s_place` 15.3k, `s_cursors` 4.5k.
    - `barrier` 8.5k, waiting for the slowest core.
    - `o_table` 3.1k, `o_pullissue` 5.6k, `o_apply` 5.4k, `o_wb` 4.3–5.8k.
- **Cumulative ablation.** A temporary `ATEN_ABL` define stubbed each payload with its sync kept. It was reverted after
  the breakdown. Stages were peeled in order (µs):

  | Peel | moe_combine_topk | moe_combine | | Peel | topp_mask | unsort_cols |
  |---|---|---|---|---|---|---|
  | full | 75.1 | 19.9 | | full | 63.0 | 46.0 |
  | − combine_term | 52.4 | 15.2 | | − owner apply | 58.8 | 39.1 |
  | − init / finish | 47.7 | 11.9 | | − pulls | 57.9 | 37.9 |
  | − src piece reads | 23.6 | 11.5 | | − place | 47.3 | 21.7 |
  | − sort (and every chunk) | 6.8 | 5.2 | | − count | 44.3 | 14.1 |
  | | | | | − sender DRAM reads | 26.5 | 11.9 |

  - index_reduce: the combine (22.7 µs) and the src reads (24.1 µs) are **balanced**: each hides the other. The sort and
    chunk machinery is 16.8 µs, and its 17.5k-cycle prefix sits directly on the critical TRISCs.
  - topp_mask: the sender reads are 17.8 µs. The 26.5 µs residual is DM and control work: `o_meet` (x image landing)
    6.8–7.8k, `o_wb` 6.7k, `s_cursors` 4.5k, `o_table` 3.1k, `barrier` 1.9k.
- **Knob probes** (moe_combine_topk), all regressions, so the prefix needs code changes rather than a knob turn:
  - `REDUCE_ENTRY_BLOCK_ENTRIES` 128: 94.6 µs.
  - `REDUCE_ENTRY_BLOCK_ENTRIES` 256: 82.4 µs.
  - `REDUCE_UNITS_PER_RISC` 8: 82.0 µs.
- **Gate** (by hand: the `noc_estimate` CLI is not built in this checkout).
  - topp_mask's sender span reads move 7.7 MB in 17.8 µs, about 433 GB/s, against a ~512 GB/s DRAM peak. So they sit
    at the DRAM roofline *for spans*; only fewer bytes or fewer requests can help.
  - The index_reduce src gather (32768 × 32-B reads) is request-bound, but hidden behind the TRISC combine.
  - Count, place, combine and sort are RISC-V L1 scalar work, not DM.
- **Ranked:**
  1. The index_reduce serial prefix plus chunk machinery.
  2. topp_mask's DRAM traffic on one-row tiles.
  3. topp_mask / unsort_cols count pass + cursors + the owner's table round trip.
  4. The index_reduce combine, balanced with its reads: only SIMD moves the soft-float add.
  5. Place, already at the 5-RISC scalar floor (R8 microbench).

### Portfolio and verdicts
| Idea | Tier | Verdict | Focus before → after | Domain |
|---|---|---|---|---|
| `ir_prefix`: index read once + multicast (the reuse-shared broadcast), lane-tagged bucket lists, sort on 5 RISCs | T2/T3 | **WIN** (multicast + lane tags); 5-RISC sort NULL | topk 75.4 → 70.2 µs, moe_combine 20.65 → 19.64 µs (chip 3, median of 3) | everywhere, no exceptions |
| `sc_tight_dram`: exact face-row DRAM transfers with cheap issue, reads (sender, owner image) + writer twin (write-back) | T2 | **WIN** for the write-back; tight reads REGRESSION; register-level issue NULL | topp_mask 62.9 → 59.3 µs (median of 3) | every dense owner write-back, no exceptions |
| `sc_fixed_buckets`: fixed-capacity per-owner regions with the count in a header (no table round trip); one-pass variants | T3 | **WIN** (mode 2 graduated; mode 3 faster, not graduated) | topp_mask 59.5 → 55.0 µs (mode 2), 53.1 µs (mode 3) | spread scatters; carve-out: concentrated scatters (measured) |
| `ir_sfpu_combine`: the float32 sum on the SFPU over gathered term faces | T3+ | **not run** (deferred) | — | — |

Every graduated option is bit-identical to the code before it, so the precision contract is unchanged.

- **ir_prefix options** (topk / moe_combine, µs, chip 3):
  - M, index multicast: 72.6 / 19.7.
  - L, lane-tagged lists: 71.9 / 20.7.
  - **M+L: 70.2 / 19.6, graduated.**
  - M+L+E, publishing the next chunk from inside the combine: 69.5 / 19.4. FLAT against M+L (−1.1%).
  - SORT5, the filter on all 5 RISCs: 75.8 / 21.6, a REGRESSION. M+SORT5 measured 73.1 µs.
  - Smaller first chunks (8 / 16 pieces): 76–78 µs, a REGRESSION.
  - Owner sequences `0123` / `0321` and a 13-long sequence: a REGRESSION.
  - Mechanism: the startup is DRAM/NoC request-bound, not sort-bound. With a 5-way sort the time moved straight into
    `r_wait`. The lever is fewer startup requests.
- **sc_tight_dram microbench** (110 cores, 4748 one-row tiles):
  - Small DRAM reads are **request-bound**: ~1.17 ns per 32/64-B request chip-wide, against ~1.5 ns for a 544-B span
    and ~2.3 ns for a 1088-B span. So two exact pieces never beat one span.
  - Writes are **byte-bound**: ~250 GB/s for spans. A bf16 one-row write-back drops from 10.4 to 4.8 µs when tight.
  - Raw register issue against the API is flat: the command buffer stalls ~200 cycles per read either way.
- **sc_tight_dram options** (topp_mask, µs):

  | Option | topp_mask |
  |---|---|
  | **write-back tight, API (graduated)** | **59.3** |
  | write-back tight, raw issue | 59.4 |
  | spans with raw issue | 63.5 |
  | owner tight (read + write-back), API / raw | 62.8 / 62.4 |
  | sender tight (API / raw) | 67.8 / 68.2 |
  | index tight + write-back tight | 61.1 |
  | everything tight | 67.5–68.7 |

- **sc_fixed_buckets options** (µs, chip 3):

  | Option | topp_mask | inverse_perm | Sorted perm (topp shape) | rep_penalty_scores | L1 per core |
  |---|---|---|---|---|---|
  | base | 59.4–59.6 | 15.2–15.6 | 54.9 | 10.4 | — |
  | mode 1: one pass, per-router areas pulled whole | 61.3–61.9, REGRESSION | | | | |
  | mode 2: two passes, count in the region header, spill per owner | 54.7–55.8 | 15.2–15.5 | 56.8 | 10.3 | +21.5 KB |
  | mode 3: one pass + per-core compaction | **52.8–53.7** | 16.1–16.3, +4–6% | 61.3, +11.7% | 9.6 | +57 KB |
  | **mode 2, graduation form** (modes 1 / 3 deleted, regions applied straight from their headers) | **55.0** | 15.1 | 54.7 | 10.0 | +15.6 KB |

  - Mode 3 was not graduated. It carries a measured regression on a golden cell (inverse_perm). It also regresses by
    11.7% on index data with locality, which no shape predicate can fence. The graduation form of mode 2 is flat or
    faster on everything measured.
  - The sibling also found a latent HEAD bug, fixed separately (below).
- **ir_sfpu_combine, deferred (not run).** The combine is balanced against the src reads (22.7 against 24.1 µs), and
  those reads are DRAM-request-bound at ~0.85 G requests/s. An SFPU combine alone therefore caps moe_combine_topk at
  roughly 45–50 µs. Going further also needs the src gather moved off DRAM (src staged in L1, gathered L1-to-L1). Both
  are a scheme change: term faces in L1, a Tensix-engine compute kernel on the TRISCs, and identity rows for lanes
  with fewer terms. With waves of one on the single spare chip, it did not fit this round; it is the top candidate for
  the next one.
- **Not floated:**
  - A FPU / matrix-unit combine: a 19-bit source register would take the accumulator outside the precision contract.
  - Tight reads anywhere, and register-level issue on the scatter path: both measured above.

### What graduated
Each graduation is one path for every case it is correct on, and the code it replaced is deleted.
- **ir_prefix** (commit 77901411c7c): `index_reduce.cpp`, `index_reduce_combine.hpp`, descriptor.
  - When the index is one entry block (n ≤ E, the existing shared-index structure), core 0's NCRISC reads the index
    once and multicasts it over the rectangle. It uses kernel_lib `McastArgs` on NoC0 with no handshake: the region is
    this launch's own. Each NCRISC then posts `SEM_IDX` to its BRISC.
  - Deleted: the per-RISC half reads and `SEM_IDX + 1`. Program semaphores: 9, plus the multicast's own.
  - Every bucket-list word carries its term's lane (`id | lane << 16`, host assert E ≤ 2^16). A worker skips another
    owner's term with one L1 load, and a fine key skips the band test.
  - Several entry blocks keep the per-RISC reads: the multicast is inexpressible there, since each RISC streams its own
    blocks. Zones: new `r_idx_mcast`.
- **sc_tight_dram** (commit 574cc1f55b7): `scatter_route_owner.hpp`, `scatter_route_args.hpp`.
  - Every dense owner's write-back writes its tiles' exact face-row runs, and a 16-row tile is one exact span. The span
    write-back is deleted from the dense branch.
  - Reads keep their spans, a measured choice. `SCATTER_TIGHT_MAX_ROWS` now documents that it covers reads only.
  - Touched-only owners keep their own run write-back, which was already exact.
- **Bug fix** (commit 0fc3fda1fef, found by sc_fixed_buckets).
  - In the scatter reduce owners, `red_cnt` sat at `red_acc + (Q << TILE_ELEMS_LOG2)`, while the host sizes
    `cb_owner_reduce` for Q units of 2^unit_log2 elements.
  - With sub-tile reduce units (small x: blt_patch_amax, expert_histogram, …), the term counts were written past the
    program's last CB. The offset is now `Q << unit_log2`.
- **sc_fixed_buckets mode 2** (commit 178f5b2eecf): `scatter_route_{route,owner,apply,args}.hpp` and the descriptor
  (`_fixed_regions`, `SCATTER_FIXED_*`).
  - The table router writes one 16-B region header per owner (`region_cursors`) instead of the table, and records are
    placed into fixed-capacity regions.
  - Owners pull one region per sender with no `o_table`. Dense owners apply the regions with the TRISC helpers (new
    item `APPLY_REGIONS`).
  - A region over capacity spills to a variable bucket, pulled by the factored `pull_bucket`. Touched-only owners apply
    regions and spills in sender order, so reductions keep their per-element order.
  - The host sizes the capacity C from a Poisson tail (1e-3 expected spilled regions per launch) of a uniform spread
    over the owners an entry can reach.
  - **Carve-out, earned by a measured regression:** the two-pass table path stays when C > 64 or the regions exceed
    192 KB. That is a scatter that concentrates each sender's records on a few owners: unsort_cols forced onto regions
    measured 84.1 against 46.1 µs. In the unit suites, 13 of the 65 scatter descriptors take regions and 52 take the
    carve-out.
  - Zones: all of HEAD's, plus `o_regions`.
  - L1: +15.6 KB per core on topp_mask (+2.9 to +30 KB across the measured cells; 0 on the carve-out).
  - Kernel text: unzoned program 60.3 KB, DM-zoned 69.2 KB, router-zoned 65.5 KB, against 70.6 KB.
- **Correctness after every graduation:**
  - Golden `eval/golden_tests/aten_scatter/`: 44 / 44.
  - Unit suites on the changed path:
    - ir_prefix: reduce + four_byte + non_aligned, 405.
    - sc_tight_dram: scatter_value + routers + non_aligned + four_byte, 406.
    - bug fix: reduce + routers + scatter_value + four_byte, 463.
    - mode 2: scatter_value + routers + reduce + non_aligned + four_byte + basic, 517.
  - Subagent suites:
    - ir_prefix: 302 special cases + 449 op-suite cases, bit-identical.
    - sc_tight_dram: 469.
    - mode 2: 561 each under the default capacity, forced spill (C = 4), forced whole-core fallback (C = 0), and the
      carve-out everywhere.

### Whole op after (chip 2, same bench, one fresh run)
| Cell | Before | After | Δ |
|---|---|---|---|
| **topp_mask** | 62970 | **55069** | **−12.5%** |
| **moe_combine_topk** | 74084 | **69702** | **−5.9%** |
| **moe_combine** | 20543 | **19436** | **−5.4%** |
| inverse_perm | 15764 | 15160 | −3.8% |
| rep_penalty_scores | 10270 | 9976 | −2.9% |
| unsort_cols / rep_penalty_mask | 45981 / 10867 | 45884 / 10990 | noise |
| qwen3_decode / qwen3_prefill / chat_turn / scattered_slots | 1461 / 2492 / 1910 / 4950 | 1488 / 2447 / 1913 / 4894 | noise |
| kt_cache_cols / batch_slot_outer / kv_evict_fill / fp32_kv_decode / phi2_kv_decode | 8816 / 3360 / 4934 / 1427 / 2035 | 8749 / 3373 / 4980 / 1450 / 2093 | noise (kernels byte-identical) |
| suppress_tokens | 4696 | 5085 in the sweep; re-measured 4724 / 4583 / 4699 | noise (the same one-run outlier as Perf 1; cols kernels untouched) |

Per graduation (chip 2):
- After ir_prefix: moe_combine_topk 69412, moe_combine 19450.
- After sc_tight_dram: topp_mask 59347.
- After mode 2: topp_mask 55069, rep_penalty_scores 9976, inverse_perm 15160.

- **Guard set.** One representative per kernel path × layout × placement, all DRAM-interleaved TILE:
  - index_copy: rows (qwen3 decode / prefill, chat_turn, scattered_slots, phi2 partial, fp32), cols (kt_cache_cols,
    suppress_tokens value src), outer (batch_slot_outer), value src (kv_evict_fill);
  - index_reduce: moe_combine, moe_combine_topk;
  - scatter: dense (topp_mask, unsort_cols, inverse_perm int32), touched-only (rep_penalty_mask, rep_penalty_scores
    float32).

  Every cell is faster or within noise. No carve-out was needed beyond the one above.
- **Critical path now** (median cycles at 1.35 GHz):
  - moe_combine_topk (kernel max ~93k): TRISC `h_combine` 60k (max 67.7k); `h_wait` ~19k, mostly the startup prefix
    of ~15–16k (request-bound reads); NCRISC `r_combine` 53k, `r_sort` 12.7k, `r_issue` 8.4k. The soft-float combine
    on the TRISCs is the wall.
  - topp_mask (kernel ~73k):
    - sender: `s_count` ~20k (DRAM-request-bound span reads); `s_place` 15.3k; `s_cursors` 4.4k;
    - `barrier` 7.5k median (max 15.9k);
    - owner: `o_regions` 3.3–4.5k, `o_apply` 5.6k, `o_wb` 2.0–2.2k (from 4.3–5.8k). `o_table` is gone.
- **Next round candidates:**
  - `ir_sfpu_combine` together with an L1-staged src gather. Each half alone is capped by the other: combine 22.7 µs
    against reads 24.1 µs.
  - Mode 3's one-pass routing (−10.9% on topp_mask), if its locality fallback and its wide-record compaction can be made
    cheap.
  - The scatter barrier straggler (NoC0 back-pressure on the top rows).
  - For fully covered dense owners (a permutation), the x image read is unnecessary (~7 µs of span requests in the
    microbench), but tracking coverage costs an L1 read-modify-write per record.

### Helper bypasses — none
No graduated path of this round bypasses a helper:
- The index multicast uses kernel_lib `McastArgs`.
- The tight write-back uses `noc_async_write`; its register-level twin measured flat and was not graduated.
- The fixed regions are RISC-V scalar L1 code on the DM RISCs and TRISCs. No kernel_lib helper covers scalar L1 code,
  as in R8 and Perf 1.

Perf 1's `send_read` read bypass in `index_reduce.cpp` is unchanged and still carries its measured justification.
