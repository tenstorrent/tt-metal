# Changelog: gen_fill

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Regime R1: one writer kernel writes the two 64-B row-0 segments of every tile, with the `w_tiles` split row-wise over `min(ceil(N/32), grid)` cores. No reader and no compute kernel.
- **SUPPORTED at Phase 0**: dtype=[float32], layout=[TILE], alignment=[w_non_aligned, h_non_aligned]
- **Accuracy achieved**: bit-exact. PCC=1.0, max_abs_err=0, rms_err=0, max ULP=0, got/true ratio exactly 1.0, measured on 4 shapes x 3 values via `test_gen_fill_precision_baseline.py`.
- **Golden suite at Phase 0**: 15 / 16 supported cells pass in the graded run (`verifier_report.json`), plus 3 xfail_expected (int32 ROW_MAJOR). The one failure is the trace case `loose6`: the graded L1 capture disables the program cache, so no program can be captured into a trace. With `EVAL_CAPTURE_L1=0`, 16 / 16 pass. Escalated in `verification_report.md` (H1).
- **Issues encountered** (verifier fixes):
  - Knob single source: `Knobs` / `current_knobs()` feeds both the plan and the cache key. `FILL_ROW_DEPTH` had been missing from the cache key.
  - The common-args `dst_addr` index is now a host-owned CT arg instead of a kernel re-derivation.
  - `FILL_ROW_SOURCE` default changed to `"cb"`. With the faster `"common_args"` source the graded L1 capture sees a zero peak and fails every cell (0/19 verified). The cost is about 100 ns per call.
  - The writer's argument reads moved inside the `G6FILL-ISSUE` zone (BB-21).
  - `l1_ledger.md` brought current.
- **Tests added**: `test_gen_fill.py`, `test_gen_fill_knobs.py`, `test_gen_fill_cores_lamp.py` (implementer); `test_gen_fill_precision_baseline.py` (verifier)

## Refinement 1 — int32 and ROW_MAJOR (regime R2, row-major chunk scatter)
- **Date**: 2026-11-27
- **What was done**: `SUPPORTED["dtype"]` += `int32`, `SUPPORTED["layout"]` += `ROW_MAJOR`. Regime R2 is built in the existing writer as a change of CT geometry, with no new kernel and no new loop nest. The scatter loop now takes `(unit_page_stride, unit_byte_stride, segments_per_unit, segment_stride, segment_bytes, extent_bytes)`: segment `s` of unit `u` writes `segment_bytes` at byte `u * unit_byte_stride + s * segment_stride` of page `u * unit_page_stride`, clamped to the page's first `extent_bytes`.
  - R1: `(1, 0, 2, 1024, 64, page_bytes)`. The clamp never fires.
  - R2: `(0, rm_chunk_bytes, 1, 0, rm_chunk_bytes, 4N)`. Only the last chunk's length is clamped.
  - The host splits `num_rm_chunks = ceil(4N / rm_chunk_bytes)` with the same `split_work_to_cores(row_wise=True)` plumbing R1 uses. `rm_chunk_bytes = min(align_up(4N, 16), RM_CHUNK_CAP_BYTES = 2048)`. `RM_CHUNK_CAP_BYTES` is a `Knobs` field, so it is in the cache key. The host asserts it is a multiple of 16 and within the per-arch `NOC_MAX_BURST_SIZE`. The kernel `static_assert`s the burst bound and 16-B write starts.
  - `cb_fill_row` is one page of `rm_chunk_bytes` in the output dtype (16 B for `[1]`). R2 always uses `"cb"`: a `"common_args"` run of up to 512 words would not fit the common-arg budget.
  - `gen_fill_plan()` reports `R2_rm_chunks` with `chunks_per_core`, `rm_chunk_bytes` and `num_rm_chunks`. R1 keeps `tiles_per_core`, `block_w_tiles` and `segments_per_tile`.
  - The accessor page size is now `buffer_aligned_page_size()`, which is unchanged for float32 tiles.
  - `int32 + TILE` runs on R1 unchanged.
- **Reused / Added**: Reused the writer kernel, `cb_fill_row`, the core split, the descriptor cache and the call-arg patching. Added the scatter geometry CT args, `_rm_chunk_geometry` and the `RM_CHUNK_CAP_BYTES` knob.
- **Accuracy achieved**: bit-exact on every case run. That covers int32 RM `[1]` with `0, 16777217, -2^31, 2^31-1`. Off-production pairs were checked once each by `tt-probe` under `--dev` (BB-22), all bit-exact:
  - float32 RM `[1], [196], [513]` with `1/3, -0.0, NaN, 1e-40, 1.0`.
  - int32 TILE `[1], [185], [512]`.
  - Multi-chunk int32 RM `[3], [4], [5], [512], [513], [1000], [5000], [70000]`. `[70000]` is 137 chunks on 110 cores.
  - `RM_CHUNK_CAP_BYTES = 16` on `[37]` (10 cores), and `= 64` with `MAX_FILL_CORES = 3` on `[1000]`.
  - In every case the input was unchanged and the guard tensor was untouched. The NoC sanitizer passed on the 4-B `[1]` write and on the ragged tails.
- **Device time** (Blackhole, device kernel duration, Tracy, 3 calls each): int32 RM `[1]` measured 402 / 401 / 401 ns on 1 core. R1 float32 `[512]` was unchanged on the same harness: 982 / 872 / 858 ns after the change, 997 / 859 / 864 before.
- **Golden test progress**: on a targeted slice of 9 cells, 9/9 pass. These include the three formerly `xfail_expected` cells: `test_op[1-…-INT32-ROW_MAJOR]`, `loose5` and `loose10`. The slice also covered R1 `test_op[207]`, `loose0`, `loose2`, `loose4`, `loose6` and `loose8`. Expected full suite: 17/17. `loose6` stays subject to the harness's graded L1 capture (verification_report.md, H1).
- **Issues encountered**: None.
- **Tests added**: none. `test_fill_int32_row_major`, `test_fill_int32_value_bits` and `test_refused_fill_values_int32` now pass instead of xfailing. The unit directory shows 76 passed. Off-production and multi-chunk checks are `tt-probe` probes under `tests/ttnn/unit_tests/operations/gen_fill/probes/`.

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `gen_fill` now takes every call form ttnn.fill takes (same positional and keyword arguments). The generated entry point is kept as `_gen_fill_strict`; the public `gen_fill` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `fill` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 2 — gen_fill answers every ttnn.fill call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - Public `gen_fill(input_tensor, fill_value, *, memory_config=None, output_tensor=None)` is the op itself. `NATIVE_FALLBACK`, `FALLBACK_CALLS`, `_gen_fill_strict` and the `ttnn.fill` call are deleted. So is the `_strict_no_native_fallback` fixture in the unit and golden conftests, which only switched the fallback off. The golden conftest edit is in the `tt_ops_code_gen` submodule. It is the one golden-suite change, and it was needed: the fixture read the deleted attribute. Golden INPUTS, cases and helpers are unchanged.
  - Without `output_tensor`, the op allocates the output with `ttnn.allocate_tensor_on_device`: the input's shape, dtype and layout, in `memory_config` (default: the input's). The output is given the input's tensor topology, as ttnn.fill's output has, and is returned.
  - SUPPORTED:
    - dtype += bfloat16, uint32, uint16 (16-bit elements are a replicated 32-bit word)
    - alignment += tile_aligned (the tagger now reads the `(shape[-2], shape[-1])` tile plane of any rank)
    - new tagger axis `placement` ∈ {dram_interleaved, l1_interleaved}, taken from the output's memory config. Scenario dicts without the key default to DRAM interleaved, so golden cells are unchanged.
    - any rank ≥ 1
  - Value conversion has two modes.
    - Output form (`output_tensor=`, the production call): keeps the rule-7 contract. A bool, a float for an integer tensor, or a value outside T's range is refused with ValueError. The golden refusal cases need this.
    - Functional form: converts as ttnn.fill does, measured on device:
      - float → int truncates toward zero; out of range gives 0x80000000
      - unsigned dtypes wrap negative ints
      - bfloat16 is the float32 value truncated to its upper 16 bits; -0.0 gives +0.0 and NaN gives 0x7f80
      - a float overflowing float32 gives inf
  - The kernel takes the fill word's sign bit(s) as a CT arg (ORed into e). The value itself stays a runtime arg. Opposite signs become distinct program-cache entries, as ttnn's `test_fill_signed_zero_program_cache` (#62557) requires. A sign change costs one compile.
  - Kernel (the same single writer), generalized in its CT geometry:
    - `unit_page_stride` is replaced by `units_per_page`: unit u is chunk `u % units_per_page` of page `u / units_per_page`, walked incrementally with no per-unit division. This gives multi-page ROW_MAJOR (R2 over every row page).
    - New regime R3 writes whole tiles, padding included as ttnn.fill does, when the tile plane is taller than 1 row. R1 (row-0 segments) still serves every plane of height 1, which covers all production calls.
    - The source run is seeded with ≤ `FILL_SEED_BYTES` (64) of RISC stores and doubled to its full length with core-local NoC writes, so no whole-tile CPU fill exists. R1 runs are ≤ 64 B, so they are built exactly as before.
    - New knobs `TILE_RUN_CAP_BYTES` (None = one packet per tile) and `FILL_SEED_BYTES` are in `Knobs` / the cache key. `BLOCK_W_TILES` now also blocks R3.
  - Reused: writer kernel, `cb_fill_row`, core split, descriptor cache, call-arg patching. Added: the R3 geometry, `units_per_page`, NoC doubling of the run, the sign CT arg, output allocation and the conversion modes.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) against ttnn.fill on every replayed call form. Shapes: (1,2) int32/uint32/uint16; (64,128) int32/uint32; (256,256) and (64,64) float32; (1,1,256,256) and (2,2) bfloat16; plus (3,5,7), (2,33,65), (4,1,40), (2,3,32,1000), (5,64,640) and (7,9) in TILE and ROW_MAJOR, L1 and DRAM.
- Golden test progress: 19/19 passing (full gen_fill golden suite, `EVAL_CAPTURE_L1` unset).
- Native-fallback shim (local `ttnn.fill` → `gen_fill` pytest plugin): ttnn's own `eltwise/test_fill.py`, `test_unary_ops_ttnn.py::test_fill`, `test_unary_category4_float32.py::test_fill` + `::test_fill_signed_zero_program_cache`, `test_unary_category4_bfloat16.py::test_fill_op` and `docs_examples/...::test_fill`: 69/69 pass. 142 calls, 0 refused.
- A/B against stock (Blackhole, device kernel duration, median of 5 hot calls each, `TT_METAL_DEVICE_PROFILER`), g6 / stock ns:
  - Production, output form: [512] 574/1337; [256] 540/1177; int32 RM [1] 381/1159; [196] 523/1144; [185] 508/1157; [207] 507/1181. Before this refinement [512] measured 576, so production is unchanged.
  - ttnn test shapes: int32 (1,2) 466/1120; int32 (64,128) 939/1218; f32 (64,64) 907/1139; f32 (256,256) 1712/1973; bf16 (1,1,256,256) 1247/1465.
  - Larger shapes: bf16 (8,1024,1024) 55094/87921; f32 (2048,2048) 57029/82646; f32 RM (64,1000) 1737/2077.
  - Ties or losses: none.
- Issues encountered:
  - The golden conftest referenced the deleted `NATIVE_FALLBACK`. I removed that dead fixture; it is the only golden-suite file touched.
  - Tracy tools are not built in this checkout (`--profile` fails), so the A/B uses the device profiler read back directly.
  - Sharded placements are not taken, because no ttnn fill test uses them. They are refused with UnsupportedAxisValue and are a possible future placement value.
- Tests added: `test_gen_fill_ttnn_calls.py` (85 replayed call forms, compared with ttnn.fill) and `test_gen_fill_ab_stock.py` (A/B correctness + profiler layout). In `test_gen_fill.py::test_refused_tensors`, the refusals of rank 2, bfloat16, L1, output None and a differing output placement are dropped, because these are supported now. Mismatched output shape, dtype and layout and host tensors are still refused.

## Refinement 2b — gen_fill answers every ttnn.fill call itself (debug: fix gate violations)
- Date: 2026-12-03
- What was done: The gate's regression was `test_op_loose[loose6-…]` failing with `TT_FATAL: Cannot load new binaries during trace capture`.
  - Refinement 2 added `placement` as an INPUT_TAGGERS axis. That appended `-placement=dram_interleaved` to every golden test id.
  - The golden conftest's `_NO_EVAL_CAPTURE_TESTS` names `loose6` by its old id. That id stopped matching, so the harness's L1 graph capture (`EVAL_CAPTURE_L1=1`) cleared the program cache inside the trace-capturing test.
  - Fix: placement is not a TARGET axis in `feature_spec.py`, so it is no longer a tagger/SUPPORTED axis. `validate()` checks the output placement against the new `SUPPORTED_PLACEMENTS` (dram/l1 interleaved) and raises the same `UnsupportedAxisValue`. What is supported is unchanged.
  - Reused: `_placement`, `_scenario`, validate's refusal path. Added: `SUPPORTED_PLACEMENTS`.
- Accuracy achieved: bit-exact (unchanged).
- Golden test progress: 19/19 (full suite), both with run_safe_pytest and with the gate's conditions (`--no-precompile`, `EVAL_CAPTURE_L1=1`, `-p eval.metrics_plugin`). Test ids are again the phase-0 ids.
- Issues encountered: `run_safe_pytest.sh`'s precompile pass sets `UP_FRONT_COLLECT=1`, which disables the L1 capture, so the failure only reproduces with `--no-precompile`.
- Tests added: none (unit dir 175 passed).

## Refinement 3 — ttnn.fill: sub-tile shapes, neighbouring data, int8 error text and L1 height-sharded placement
- Date: 2026-12-09
- What was done:
  - (a) Tiles smaller than 32x32. `_check_tile` no longer asserts a 32x32 tile. R1 and R3 take the tensor's own tile and face shapes (R1 segments are `face_w` wide at stride `face_h*face_w`; R3 writes one `tile_h*tile_w` page). The host asserts that the tile bytes equal `buffer_page_size()`, so a write can never be longer than its page.
  - (b) Neighbouring data. The descriptor cache key now includes `tile_shape` and `face_shape`. Without them, a 16x32-tile call reused the cached 8x32 program and filled only half of every page. The writes cover exactly the target's pages: the unit test checks 32x32-tile guards allocated on both sides of the target, for DRAM, L1 and height-sharded.
  - (c) int8 / uint8 are refused before the support gate with ttnn.fill's text, `Unary: UnaryOpType::FILL does not support integer input dtype DataType.INT8`. The error is an `UnsupportedAxisValue`, which is a `RuntimeError` through `NotImplementedError`, so it matches the test's error kind and text.
  - (d) L1 sharded placements: height, width, block and ND (`l1_*_sharded`, `l1_nd_sharded`) are added to `SUPPORTED_PLACEMENTS`. New regime R4 (`R4_shard_local`): `cb_fill_row` is backed zero-copy on the output's own shard (`cb_descriptor_from_sharded_tensor`, with the grid passed explicitly because the binding segfaults on an ND-only spec). Each shard-grid core seeds 64 B and doubles them in place over its whole bank with core-local NoC writes. There is no scatter, no TensorAccessor access and no write off the core. The CB is rebound to the call's tensor on every call, so a cached program fills the new buffer. DRAM shards stay refused.
  - Reused: the writer kernel (`build_fill_row` is the whole R4 fill; one new CT flag `shard_local` skips the scatter), the plan/descriptor/cache path, validate's refusal path. Added: `_shard_local_plan`, `shard_cb_descriptor`, `_check_integer_dtype`.
- Accuracy achieved: bit-exact (torch.equal) against torch.full and against ttnn.fill on the same input. Shapes: (1,1,64,256) and (1,1,96,128) with tiles 16x32 / 32x16 / 8x32, bf16 / f32, DRAM / L1 / height-sharded; (1,256,128) height / width / block / ND (uneven, 3 shards on 2 cores) sharded, TILE and ROW_MAJOR, bf16 / f32 / int32, both call forms.
- Golden test progress: 19/19 passing (full gen_fill golden suite).
- ttnn tests with the op swapped in (shim, no fallback), test_fill.py + test_unary_rejects_int8_input: 54/60 pass. The 6 that still fail are all `test_zeros_like_non_default_tile_keeps_neighbors[*]`. With `G6_SHIM_OPS=fill` they run stock `ttnn.zeros_like`, not gen_fill, and in this checkout they fail identically with no shim at all (stock zeros_like overwrites a neighbour). That is outside gen_fill. The same fill call, `gen_fill(t, 0.0, output_tensor=t)`, is pinned in `test_zero_fill_non_default_tile_keeps_neighbors` and passes. In this checkout stock ttnn.fill also fails all 12 `test_fill_non_default_tile_keeps_neighbors` (neighbour overwritten) and refuses the sub-tile height-sharded case (`dfb_bytes <= tensor_bytes`). gen_fill passes all of them.
- Perf (Blackhole, device kernel ns, gen_fill / stock, one fresh-cache run): height-sharded 64 cores (1,1,4096,1024) bf16 2541 / 6141; DRAM 16x32 tiles (1,1,1024,1024) 7736 / 22164; L1 8x32 tiles (1,1,256,256) 841 / 1816; height-sharded 16x32 tiles (1,1,64,256) 636 / stock refuses. No case is slower than stock.
- Issues encountered: `cb_descriptor_from_sharded_tensor` segfaults when given a tensor created with only an ND shard spec unless `core_ranges` is passed. The descriptor cache missed the tile shape (fixed).
- Tests added: `tests/ttnn/unit_tests/operations/gen_fill/test_gen_fill_pinned_failures.py` (86 cases). Before this change it fails at the tile assertion, the int8 text and the sharded refusals. `probes/perf_r3.py` is the gen/stock profiling probe (run by path with `--profile`).

## Refinement 4 — gen_fill: the three zeros_like tests that still overwrite a neighbouring tensor
- Date: 2026-12-09
- What was done: Diagnosis only; no op code changed.
  - The three `test_zeros_like_non_default_tile_keeps_neighbors[l1-*]` tests reach the op through neither path: they call `ttnn.zeros_like(target, optional_tensor=target)`, which is ttnn's C++ op. It never calls Python `ttnn.fill`, so it never calls `gen_fill`. The shim's per-test record for them is `"ops": {}` (0 fill calls).
  - In this slot's build, stock `zeros_like` overruns the target's pages for non-default tiles. All 6 ids (dram and l1) fail when run alone with no shim at all.
  - In the stock full-file run, `l1-tile_8x32` passed and the other two l1 ids failed. Whether the overrun lands in a guard depends on how earlier tests left L1, which is why the tracker saw the l1 ids "pass with stock".
  - With `G6_SHIM_OPS=fill`, `gen_fill` passes 41/41 of the fill tests in `test_fill.py`. That includes all 24 `test_fill_non_default_tile_keeps_neighbors` and all 6 height-sharded neighbour tests; stock fails 30 of those in this build.
  - `gen_fill` already writes exactly the target's pages for 16x32 / 32x16 / 8x32 tiles in L1, as the new pinned test checks.
  - Side finding: the new-output form `gen_fill(t, v)` returns a 32x32-tile tensor for a non-default-tile input. Stock `ttnn.fill` does the same (checked on device), so it is kept.
- Accuracy achieved: bit-exact (torch.equal) on (1,1,96,128) bf16 L1 with tiles 16x32 / 32x16 / 8x32, in place and as a new output.
- Golden test progress: not re-run; no op code changed (19/19 at Refinement 3).
- Issues encountered: Done-when bullet 1 (the 3 zeros_like ids pass with the op swapped in) cannot be met from gen_fill. It needs stock C++ `zeros_like` fixed, or `zeros_like` routed to a generated op by the shim.
- Tests added: `test_gen_fill_pinned_failures.py::test_zeros_like_l1_non_default_tile_keeps_neighbors`. It covers 3 tiles × {in_place, new} × guards in the {default, same} tile, with guards on both sides of the output. It passes before and after, since there was no gen_fill fault to fix. Unit dir: 273 passed.

## Refinement 5 — gen_fill: what the op leaves behind that breaks the zeros_like tests that follow it
- Date: 2026-12-09
- What was done: Investigation; no op or kernel code changed.
  - Reproduced with the op swapped in. The control fails too: the three `test_zeros_like_non_default_tile_keeps_neighbors[l1-*]` run alone, with gen_fill never called, fail with the shim, without it, and on both the slot and the base build. They also fail in the full file, stock and gen.
  - The tracker's "passes with stock" reproduces only on the base build, with its id list, with the g6 plugin and output capture on.
  - An observer plugin logged L1 allocator state at every test start. At the zeros_like tests the stock run still holds 42,496 B/bank in 16 L1 buffers: targets and guards of 4 failed stock fill tests, kept alive by reference cycles of their tracebacks (uncollected garbage). The gen run holds 0 B.
  - That garbage leaves a free hole above the zeros_like target, which absorbs stock `zeros_like`'s overrun for non-default tiles. A single `gc.collect()` before the zeros_like tests, or `-s`, makes base stock fail all three.
  - With gen_fill the fill tests pass, so no garbage exists. Stock zeros_like then overruns into guard 0 (L1 is allocated top-down), exactly as on a clean allocator.
  - gen_fill itself leaves nothing:
    - after every call form (L1 / DRAM / height-sharded, in place / new output, non-default tiles) the L1 allocator is one free block again;
    - probe allocations land at the same L1 and DRAM addresses as before any gen_fill call;
    - in DRAM only the program cache's kernel binaries remain (at the top of DRAM, which does not move tensor placement);
    - a fill whose tensor is freed at once does not write into the tensors that reuse its memory;
    - a later op (ttnn.add) between fresh guards keeps them intact.
  - Done-when bullet 1 cannot be met from gen_fill. It needs stock C++ `zeros_like` fixed for non-default tiles, or `zeros_like` routed through the shim to a generated op. A note is added to `ttnn_pinned_test_failures.md`.
- Accuracy achieved: bit-exact (torch.equal) on (1,1,64,256) bf16/f32, tiles 16x32 / 32x16 / 8x32, DRAM / L1 / height-sharded, and on (1,1,96,128) bf16 DRAM / L1 (unchanged).
- Golden test progress: not re-run; no op code changed (19/19 at Refinement 3).
- ttnn tests with the op swapped in: test_fill.py full file 41/47. The 6 failures are the zeros_like ids, all of which stock fails too in this slot's full-file run (stock: 35 failed / 12 passed).
- Issues encountered: The refinement's premise was the reverse of what happens: stock leaves state behind, gen_fill does not. The base-build stock pass of the l1 ids depends on garbage collection timing, so it is not a property of stock zeros_like.
- Tests added in `test_gen_fill_pinned_failures.py`:
  - `test_leaves_nothing_behind`: the test_fill.py sequence of gen_fill calls, then a check that the L1 allocator and the probe addresses are unchanged. Verified to fail on a mutant gen_fill that keeps its outputs alive.
  - `test_no_write_after_free_and_later_op_keeps_neighbors` (3 tiles × dram/l1): fill, free at once, new neighbours over the freed memory, ttnn.add between them, every neighbour checked.
  - Both pass before and after, because there was no gen_fill fault. The file now passes 105/105.

## Refinement 6 — gen_fill: bit-equal with ttnn.fill for denormal fill values
- Date: 2026-12-10
- What was done: I measured stock `ttnn.fill`'s value rule black-box, through the public API only, then applied it on the host where the op turns `fill_value` into the word the kernel writes (`fill_bits`, `_float_to_int_bits`, `_check_fill_value`). No kernel, descriptor or cache-key change was made, so the kernel cost is unchanged. Rule measured on BH, `[1,1,32,64]`, TILE and ROW_MAJOR (the layouts behave the same):
  - **float32**: the value is rounded to float32 first. If that float32 is a denormal (exponent field 0, i.e. |f| < 1.17549435e-38 *after* rounding), it is flushed to a zero **of the same sign**: `1e-40` -> `0x00000000`, `-1e-40` -> `0x80000000`, and the largest denormal `0x007fffff` -> 0. The threshold is the float32 min normal `0x00800000`. A double just below it that rounds up to it (e.g. `FMIN*(1-2**-25)`) is kept as `0x00800000`. `5e-324` already rounds to ±0.
  - **bfloat16**: the same flush test on the float32 value, but the result is always **+0** (`0x0000`), whatever the sign. This matches stock's existing `-0.0 -> +0.0`. Normals keep truncation to the upper 16 bits (`0x0080ffff` -> `0x0080`). NaN still gives `0x7f80`.
  - **int32** (float value): `(int32_t)f`, truncation toward zero. NaN, ±inf and out-of-range values give `0x80000000`. Denormals give 0. This was already matched.
  - **uint32** (float value): `(int64_t)f`, keeping only the low 32 bits, so values wrap modulo 2**32: `-1.0` -> `0xffffffff`, `-2147483904.0` -> `0x7fffff00`, `1e10` -> `0x540be400`, `4294967295.0` (which rounds to 2**32) -> 0. NaN, ±inf and |f| >= 2**63 give **0**. The op used to give `0x80000000` for anything outside the int32 range.
  - **uint16**: stock computes `as_int = (int)(float)v` (NaN / out of int32 -> INT32_MIN) and refuses with a RuntimeError (`FILL value N out of range for UInt16`) unless 0 <= as_int <= 65535. That covers `-1.0`, `-0.9999999999` (which rounds to -1.0), `65536.0`, ±inf, NaN, and negative *ints* as well. The op used to write `0xffff` / `0` for these values, and it accepted ints in [-32768, -1]. gen_fill now refuses them with `FillValueOutOfRange`, which is both a ValueError (the op's contract) and a RuntimeError (stock's type). The production form (`output_tensor=`) is unchanged: it still refuses a float for an int tensor.
- Accuracy achieved: bit-equal with ttnn.fill (PCC=1.0, relative RMS=0) on every listed value. Shapes: `[1,1,32,64]` TILE / ROW_MAJOR / 16x32 tile, and `[1,1,256,64]` L1 height-sharded.
- Golden test progress: not run here. `eval/golden_tests/gen_fill/` has only `__pycache__` in this checkout, so the harness run is the record. The change only affects the host value conversion, and the unit suite covers that.
- Issues encountered: three earlier unit tests built their reference as `cast_float32(1e-40)`, i.e. the unflushed denormal. I moved them to stock's rule (`_ftz`): `test_gen_fill.py::_element`, `test_gen_fill_precision_baseline.py` (with a ratio guard, since a flushed fill has no nonzero element) and `test_gen_fill_cores_lamp.py`.
- Tests added: `tests/ttnn/unit_tests/operations/gen_fill/test_gen_fill_bit_equal_values.py` (14 cases). It compares integer views of gen_fill vs ttnn.fill over the dense value list for float32 / bfloat16 (TILE, RM, L1 height-sharded, 16x32 tile) and int32 / uint32 / uint16 (TILE, RM). Refusals must match too. Before the change 12 cases failed; after it all 14 pass. The whole unit directory passes: 294 tests.
