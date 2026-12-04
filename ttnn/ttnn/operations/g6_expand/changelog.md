# Changelog: g6_expand

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier):
  regime R1 — column-major `split_work_to_cores` over output tiles, per-core row-0 fetch of x into the
  broadcast tile slot, in-L1 replicate (RISC-V rows 0..7 + local NoC doubling), whole-tile writes split
  between writer (NoC1) and reader (NoC0). One `generic_op` dispatch, single CB, no compute kernel.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], alignment=[tile_aligned, w_non_aligned]
  (= TARGET).
- **Accuracy achieved**: bit-exact — PCC=1.0, max_abs_err=0, mean_abs_err=0, rel_rms_err=0, bit diffs 0
  (measured on W ∈ {185, 196, 256, 512} via test_g6_expand_precision_baseline.py); special values and
  poisoned padding bit-exact in golden + acceptance.
- **Device time at Phase 0** (BH, DEVICE KERNEL DURATION): W=512 ≈ 2.38–2.51 µs (110 cores; goal
  ≤ 1.54 µs); W=256 ≈ 1.70 µs; W=196/207 ≈ 1.52 µs; W=185 ≈ 1.49 µs.
- **Golden suite at Phase 0**: 20 / 20 passing; verifier 14 supported_pass, 0 supported_fail /
  xpass_drift / xfail_wrong_mode (per `verifier_report.json`).
- **Issues encountered**: verifier fix — reader `cb_reserve_back` wrapped in its own profiler zone
  `G6E_RESERVE` (BB-21). No drift.
- **Tests added**: test_g6_expand.py (acceptance), test_g6_expand_precision_baseline.py,
  test_g6_expand_perf_bench.py (device-ns bench for the perf refinements).

## Refinement 1 — Co-tune the cheap knobs on the perf-flagged W=512 profile
- Date: 2026-11-27
- What was done: exposed the grid-size knob (`MAX_CORES`, `MIN_TILES_PER_CORE` → `_split_core_count`,
  single source; the split now runs over `num_cores_to_corerangeset(split_cores, grid, row_wise=True)`;
  `split_cores`/`max_cores`/`min_tiles_per_core` reported in `last_plan`). Co-tuned with
  `READER_WRITE_EIGHTHS`, `CORE_ORDER_STRIDE`, `REPLICATE_CPU_ROWS` via an opt-in device sweep
  (`test_g6_expand_knob_sweep.py`, `G6E_SWEEP=1`, 9-rep medians — run-to-run noise is ~±5 %).
  Chosen: `MAX_CORES=80`, other knobs unchanged (4 / 1 / 8). Device kernel time W=512: 2.49 → 2.31 µs
  median (−7 %). Guards W=256/196/207/185 run the identical program (cap binds only above 80 tiles):
  1.73 / 1.57 / 1.57 / 1.52 µs, unchanged. Findings: bank stagger cannot help (Wt=16 ⇒ a whole column
  sits on one of 8 banks; aggregate bank load already balanced); stride 3/7 and cpu_rows 2/4/16/32 were
  neutral-to-worse; 16–48 cores plateau ≈ 2.45–2.5 µs → remaining cost is the per-core fetch→replicate
  →write critical path (Refinement 2).
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on W ∈ {512, 256, 196, 207, 185} (every sweep
  case asserts torch.equal).
- Golden test progress: 20/20 passing
- Issues encountered: None
- Tests added: tests/ttnn/unit_tests/operations/g6_expand/test_g6_expand_knob_sweep.py (opt-in perf
  sweep tooling; skipped unless G6E_SWEEP=1)

## Refinement 2 — Shorten the fetch → replicate → write critical path on W=512
- Date: 2026-11-27
- What was done: reader/writer mechanism change, everything behind single-source host knobs in
  `g6_expand_program_descriptor.py` (reported in `last_plan`):
  - `HALF_TILE=1` — build only faces 0/1 in a 1 KiB slot (CB page = slot) and write every output page
    as two 1 KiB writes from it (reader and writer write shares both); drops the faces 0/1 → 2/3 copy.
  - `REPLICATE_SPLIT=1` — the writer (BRISC) fetches row 0 of face 1 on NoC1 and builds face 1 (and
    face 3 when not half) by RISC-V stores, in parallel with the reader building face 0. It hands
    off through a local counter semaphore `SEM_FACE1_BUILT` that the reader polls before its write
    share. The host gates it to the pure-RISC-V build and one block per core (no slot reuse).
  - `REPLICATE_CPU_ROWS=16` — pure RISC-V build (no local NoC copies or barriers), each column
    published as soon as it is built (finer publish).
  - Measured and parked at the old byte-identical defaults: `ROW_FETCH_REQUESTS` (1 request of
    face+row vs 2 × 64 B: flat) and `REPLICATE_NOC_FANOUT` (prefix fan-out under one barrier instead
    of doubling: worse for prefixes < 8 rows, flat at 8).
  - Device kernel ns (BH, paired A/B medians): W=512 ≈2.33 → ≈2.25 µs; W=256 1.73 → 1.52;
    W=207 1.58 → 1.42; W=196 1.57 → 1.41; W=185 1.53 → 1.37 µs.
  - Ablations (W=512): stubbing the replicate alone ≈ −0.25 µs. Stubbing fetch + replicate together
    (sync kept) gives a write-only floor of ≈1.79 µs: 512 KiB of writes take ≈1900 cyc (≈270 B/cyc),
    which is above the 1.54 µs goal. The remaining headroom is in write throughput and fetch latency
    (≈500 cyc), not on-core replicate cost.
- Accuracy achieved: bit-exact — PCC=1.0, relative RMS=0 on W ∈ {512, 256, 207, 196, 185} plus the
  multi-column/multi-block knob-path matrix (int16 view equality, poisoned x padding).
- Golden test progress: 20/20 passing
- Issues encountered: tracy-capture crashed on a few `--profile` sweep runs for W=196 (capture
  side; the test passed). W=196 was measured through the standard perf bench instead.
- Tests added: tests/ttnn/unit_tests/operations/g6_expand/test_g6_expand_replicate_paths.py
  (5 build paths × 4 geometries, including a single core with 16 columns and one with 66 columns,
  i.e. two blocks with the split gated off). test_g6_expand_knob_sweep.py was extended with
  half_tile / fetch_reqs / fanout / split fields.

## Refinement 3 — Column-group multicast of the broadcast tile (regime R2) on W=512
- Date: 2026-11-27
- What was done: built regime R2 behind host knobs in `g6_expand_program_descriptor.py`:
  - `COL_GROUP_SPLIT` — column-aligned placement: g = min(Ht, split_cores // num_cols) cores per
    output column, each core inside one column (g=5, 80 cores at W=512). Order knob
    `COL_GROUP_ROW_WISE`. Falls back to R1's linear split when g < 2.
  - `COL_GROUP_MCAST` — the first core of each group fetches + replicates (face 1 still built by its
    BRISC), then multicasts the 1 KiB slot to the group: `ttnn.Mcast` with
    `McastFixedSenderConfig(0)` and `handshake=False`, `McastArgs` `optional_sender` / `optional_receiver`
    on the reader. Receivers skip fetch and replicate (role is a runtime argument on both kernels).
    With the knob off, the channel is attached as absent (`ttnn.attach_absent_mcast`).
  - Measured (W=512, same harness, medians of 7): W=512 device kernel ns, same harness, medians of 7 calls, two runs each: R1 linear split 2318 / 2278; column groups (g=5, column-major order) without multicast 2544 / 2524, with R2 multicast 2807 / 2801; column groups (row-major order) without multicast 2193 / 2200, with R2 multicast 2627 / 2615.
    R2 loses because the receivers wait, in series, for the injector's fetch, its replicate and the
    multicast. Column-major groups also cost about 0.25 µs, because the cores of one column (one DRAM
    bank) cluster in one grid column.
  - Shipped default: `COL_GROUP_SPLIT=1`, `COL_GROUP_ROW_WISE=True`, `COL_GROUP_MCAST=0` (R2 parked as a live
    knob). Perf bench W=512 2237 / 2199 → 2161 / 2184 / 2176 ns. Guards are flat: their tile assignment
    is unchanged.
  - Reused: the R1 reader/writer pipeline, `cb_bcast_tiles` (multicast lands in slot 0), the replicate
    split. Added: the group placement branch, the multicast role branches, three knobs.
- Accuracy achieved: bit-exact (int16-view equality) on W ∈ {512, 256, 207, 196, 185} and (2,1,1,96),
  in all 5 placement / multicast variants.
- Golden test progress: 20/20 passing
- Issues encountered: in a kernel that is not a template, `McastArgs::sender()` / `receiver()` cannot
  be named inside `if constexpr` for an absent channel, so I used `optional_sender()` /
  `optional_receiver()`. `tracy-capture` crashed or truncated the profile on some runs (capture side;
  those runs were repeated).
- Tests added: tests/ttnn/unit_tests/operations/g6_expand/test_g6_expand_col_group_mcast.py (5 variants × 6
  shapes, set G6E_REPS for profiling).

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `g6_expand` now takes every call form ttnn.expand takes (same positional and keyword arguments). The generated entry point is kept as `_g6_expand_strict`; the public `g6_expand` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `expand` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 4 — g6_expand answers every ttnn.expand call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - The native fallback is gone (`NATIVE_FALLBACK`, `FALLBACK_CALLS`, `_g6_expand_strict` and the native call deleted). The
    public `g6_expand(input_tensor, sizes, *, memory_config=None)` serves every call itself, with at most one program:
    - **view / empty**: where stock returns the input's own buffer (only leading 1-dims added, nothing expanded) the same
      view (`ttnn.view`, or the input itself when the shape is unchanged), no program; a zero-volume output is allocated and
      returned without a program (stock allocates a new buffer too).
    - **R1** (unchanged kernels and knobs): the production form, 4-D bf16 TILE DRAM-interleaved, only dim 2 expanded from 1.
    - **RG** (new, `g6_expand_generic_{reader,writer}.cpp`): every other call. It handles any rank (sizes are right-aligned),
      2- and 4-byte dtypes (bf16, fp32, int32, uint32, uint16), TILE and ROW_MAJOR, any expanded dim, and DRAM or L1
      interleaved placement. The output pages are walked with the expanded page dims innermost, so each run of
      `seg_len` pages shares one source page: R1's column trick, generalized. The reader fetches the whole source page,
      broadcasts the last two dims in place (TILE row 0 → all rows, column 0 → all columns; RM stick element 0 → whole
      stick; RISC-V word stores, bit-exact) and publishes slot by slot. The writer writes each slot to its pages.
      Linear split over the whole grid. The block knob `GENERIC_BLOCK_BYTES` (64 KiB) sets the segments per read barrier;
      the CB holds 2 blocks. The grid knob `GENERIC_MIN_BYTES_PER_CORE` stays at 1: a sweep on 5 small cases (1–16 KiB
      cores) was always slower than the whole grid.
  - Argument checks match ttnn.expand: `RuntimeError` with its message stems ("Leading dimension must be non-negative",
    "Only size 1 dimensions can be expanded", "Expand dimension size must be -1"; fewer sizes than dims refused).
  - SUPPORTED: dtype {bf16, fp32, int32, uint32, uint16}, layout {TILE, ROW_MAJOR}, alignment adds `h_non_aligned`;
    interleaved placements only (`SUPPORTED_MEMORY_LAYOUTS`, outside the golden axes). Sharded placements, block formats
    and uint8 are refused (`UnsupportedAxisValue`). None of them appears in ttnn's tests.
  - The `_strict_no_native_fallback` fixture is removed from the unit and golden conftests, since the attribute no longer exists.
  - Reused: R1's program untouched; the R1 placement idea (linear split, segment = one built slot written many times).
    Added: regime RG (2 kernels, `_build_generic` / `get_generic_program`), the sizes semantics, and routing.
- Accuracy achieved: bit-exact. Every call is compared with ttnn.expand on the same input: values (bit view), shape,
  padded shape, dtype, layout, memory config, and same-buffer-ness.
- Golden test progress: 20/20 passing. ttnn's `tests/ttnn/unit_tests/base_functionality/test_expand.py` with
  `ttnn.expand` → `g6_expand` (shim `g6_expand_ttnn_shim.py`): 83/83 passed, 170 calls, 0 refusals.
- A/B vs stock ttnn.expand (device kernel ns, stock = sum of its untilize/repeat/tilize programs, `test_g6_expand_ab_stock.py`):
  - Production (R1, unchanged): W=512 2199–2222 vs 21684; 256 1587–1651 vs 9755; 196 1416–1461 vs 13846;
    185 1381–1407 vs 8845; 207 1430–1436 vs 11807.
  - RG: (32,1)→(32,32) fp32 TILE 1825 vs 12004. (2,1,4)→(3,2,2,3,4) int32 TILE 2177 vs 7371; same in RM 930 vs 2803.
    (1,1,1,512)→512² fp32 TILE 5273 vs 44605; same in bf16 RM 3792 vs 11217. (1,1,512,1)→512² bf16 TILE 3482 vs 17453;
    same in fp32 RM 5424 vs 9093. (1,1,1,256)→(8,1,256,256) bf16 TILE 5323 vs 19552. (1,64,128)→(16,64,128) bf16 RM
    1781 vs 2939.
  - **Tie**: (32,1)→(32,32) fp32 ROW_MAJOR, 918–1044 vs stock 893–957 over 3 runs. Thirty-two 128 B sticks on 32 cores is
    fixed launch cost; 4 cores and 1 core measured 1.7 and 4.6 µs. No case is slower than stock beyond its noise band.
  - The first RG version rebuilt the broadcast for every output page and lost on (1,1,1,256)→(8,1,256,256)
    (20.5 vs 19.5 µs) and fp32 RM W-broadcast (9.2 vs 9.0 µs). The segment walk and the slot-by-slot publish fixed both.
- Issues encountered: the golden harness only knows the TARGET axes, so a `memory_layout` SUPPORTED key made every golden
  cell XPASS-strict; the placement gate moved to `SUPPORTED_MEMORY_LAYOUTS`. Tracy needs `TT_METAL_HOME` pointing at this
  checkout (the shell default points elsewhere).
- Tests added: `test_g6_expand_ttnn_calls.py` (every call form of ttnn's test_expand: 19 shapes × 2 layouts × fp32/int32,
  invalid sizes, program cache; plus bf16/uint16/uint32, L1 and multi-tile shapes; all compared with ttnn.expand);
  `test_g6_expand_ab_stock.py` (A/B bench); `g6_expand_ttnn_shim.py` (pytest plugin that counts refusals). In
  `test_g6_expand.py`, the size-0, dim-0 expand and L1 input cases now expect results, not refusals (stock accepts them).
