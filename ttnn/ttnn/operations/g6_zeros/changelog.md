# Changelog: g6_zeros

## Phase 0 — Core Implementation
- **Date**: 2026-11-28
- **What was done**: initial implementation via the incremental pipeline (planner → implementer → verifier). Regime R1, bank-affine coalesced zero runs:
  - one writer kernel (BRISC, NoC1);
  - 104 cores = 8 banks × `cores_per_bank` 13;
  - each core writes one contiguous run of bank-rows of one DRAM bank, from a ≤16 KiB core-local zero source, ending with one write barrier.
- **SUPPORTED at Phase 0**: dtype=[float32], layout=[TILE]. No op-specific axes.
- **Accuracy achieved**: exact. PCC=1.0, max_abs_err=0.0, rms_err=0.0, max ULP 0, no -0.0, measured on 2 supported shapes via test_g6_zeros_precision_baseline.py. bf16 p4 and bf8b p1 are also bit-exact past `validate()` (probe_031).
- **Golden suite at Phase 0**: 13 / 19 cells passing (per `verifier_report.json`). The other 6 are `xfail_expected` (bf16 / bf8b, which go to Refinement 1). 0 supported_fail, 0 xpass_drift, 0 xfail_wrong_mode.
- **Device kernel time** (default plan): p1 1,092,860 ns (target ≤ 837,190 ns, Refinement 2), p2 47,114 ns, p3 24,271 ns, p4 1,807 ns.
- **Issues encountered (verifier fixes)**:
  - `g6_zeros_plan()` no longer allocates a device tensor. A shared host derivation, `_plan_inputs`, now feeds both the plan report and dispatch, and is cross-checked against the buffer on a cache miss.
  - The descriptor-cache key is now the plan input `(dtype, N, aps, grid, B)` and no longer uses `id(device)`.
  - The stale perf harness was rewritten as a `cores_per_bank` sweep.
- **Tests added**: test_g6_zeros.py (acceptance, planner), test_g6_zeros_precision_baseline.py, test_g6_zeros_perf.py (knob sweep harness).

## Refinement 1 — Numerical formats: bfloat16 and bfloat8_b
- Date: 2026-11-28
- What was done: `SUPPORTED["dtype"]` widened to `[float32, bfloat16, bfloat8_b]`. No kernel or descriptor change was needed. The writer kernel is dtype-agnostic: the dtype reaches it only through `aps` (CT arg) and the `burst_pages` that `make_plan` derives from it (bf16 2048 B / 8 pages, bf8b 1088 B / 15 pages). There is no compute kernel, so no `compute_kernel_config` is exposed, as the spec requires. No EXCLUSIONS were added; every INPUTS shape is tile-aligned.
  - Reused: the whole R1 writer path, the plan, and the descriptor cache, which is already keyed on dtype. Added: the two SUPPORTED entries.
- Accuracy achieved: exact. PCC=1.0, relative RMS=0, max ULP 0, no -0.0 on p1 (32831,1,32,256) bf8b, p4 (1,4,256,128) bf16, p2/p3 fp32, from test_g6_zeros_precision_baseline.py.
- Golden test progress: 19/19 expected. The 6 previously-xfail bf16/bf8b cells were run as a golden slice and all 6 pass (plain + loose ×2 each). The 13 fp32 cells use the same untouched path.
- Issues encountered: None.
- Tests added: none. The existing acceptance and precision-baseline cases for bf16/bf8b now run instead of xfailing (21/21 pass).

## Refinement 2 — Speed up the perf-flagged p1 profile (writer count and bank-near placement)
- Date: 2026-11-28
- What was done: added the core-placement knob to the plan, and changed the defaults of it and of the writer-count knob.
  - `make_plan(..., placement=)` accepts `"row_major"` (the old map) or `"bank_near"`. `G6ZerosPlan.cores` is now the single source of truth for which core serves which (bank, slot).
  - `bank_near` anchors bank b on `ttnn.get_optimal_dram_bank_to_logical_worker_assignment(device, NOC_1)[b]`, because the writer uses BRISC / NoC1. Extra slots take the nearest free cores, preferring the anchor's row.
  - `core_range_set()` merges the used cores into horizontal runs per row.
  - Defaults: `placement="bank_near"` and `cores_per_bank=1` (8 writers); previously `cores_per_bank` was 13 at row-major placement. The plan report (`g6_zeros_plan`) now includes `placement`. The descriptor-cache key is unchanged, because the plan is a deterministic function of it.
  - Reused: the writer kernel (unchanged), the run split, and the descriptor. Added: the placement function and knob, and the perf sweep axis.
- Device kernel time (ns, Blackhole), Phase 0 default → new default: p1 1,092,860 → 559,495; p2 47,114 → 25,492; p3 24,271 → 13,139; p4 1,807 → 1,439. Full sweep, p1 (row_major / bank_near): cpb1 906,910 / 559,495; cpb2 972,962 / 749,901; cpb4 941,513 / 813,387; cpb13 1,102,287 / 814,536. p1 now writes at ≈511 GB/s, which is the DRAM write ceiling, so `burst_pages` was not co-tuned.
- Accuracy achieved: exact. PCC=1.0, relative RMS=0 on p1, p2, p3, p4 (precision baseline, 4/4).
- Golden test progress: 19/19 passing.
- Issues encountered: None.
- Tests added: `test_g6_zeros_perf.py` now sweeps `placement` × `cores_per_bank` ∈ {default, 1, 2, 3, 4, 8, 13}.

## Refinement 3 — Accept every zeros call form of FLUX.2-dev and Qwen3.8-27B
- Date: 2026-12-02
- What was done:
  - `memory_config` is optional. When omitted, it defaults to native's DRAM interleaved; that is the FLUX call form, refused 56 times per pass.
  - Ranks 1..4 are accepted. TILE pads H and W up to whole tiles exactly as the allocator does; rank 1 counts as H = 1.
  - ROW_MAJOR is in `SUPPORTED["layout"]`. That covers the Qwen `(1|8|16, 3, 2560)` bf16 calls; one was refused per pass.
  - Zero dims and non-tile-aligned dims are accepted. bf8b + ROW_MAJOR stays a `ValueError`, because bf8b exists only in tiles. L1 and sharded output stay refused, since no model call uses them.
  - Kernel: `store_zero_run` counts bytes, not pages (CT arg 1 is now `burst_bytes`). A page wider than the 16 KiB cap (a wide RM row) is written in cap-sized bursts from the same ≤16 KiB zero source. For every page ≤16 KiB, `burst_bytes = burst_pages · aps`, so the NoC writes are byte-identical to before.
  - Plan/key: `_pages()` derives `(N, aps)` for both layouts. RM pages are rows aligned to `ttnn.get_dram_alignment()`. The descriptor cache key gains the layout, and the existing cache-miss cross-check against the buffer still holds. `g6_zeros_plan(..., layout=)` reports `burst_bytes`.
  - Native equality: tested against `ttnn.zeros` for values, shape, padded shape, dtype, layout, memory config and topology.
    - Native fills with a device program only for TILE output of bf8b, or of ≥128 KiB of padded tile bytes. Every other form it writes from the host, and that tensor carries a 1-D replicate topology.
    - The probe `test_g6_zeros_native_probe.py` pins the threshold: bf16 60 tiles → host, 64 → program; fp32 28 → host, 32 → program.
    - Our op still fills those forms with its one program, then stamps the same 1-D topology on the output (`update_tensor_topology`, host metadata only).
  - Native forms with no program, where ours ties stock by launching none either: zero-volume shapes, e.g. FLUX `(1, 24, 0, 128)` bf16 TILE. Nothing is written, so the tensor is allocated and returned. `g6_zeros_plan` reports `regime="empty_no_program"`.
  - Native forms served by a host write (no device program): the Qwen rank-3 RM calls, and small or RM generic forms. We dispatch exactly one program (1.06–1.36 µs device time) rather than a host transfer, because the one-native-dispatch rule requires all of the op's work to run inside its own device program.
  - Reused: the whole R1 writer path, plan, placement and descriptor cache. Added: optional memory_config, the rank/layout page derivation, byte bursts, and the topology stamp.
- Device kernel ns (BH, 110-core grid, same profiler session, stock `ttnn.zeros` → ours):
  - p1 `(32831,1,32,256)` bf8b: 1,373,454 → 559,460
  - p2 fp32: 67,361 → 25,444
  - p3 fp32: 32,514 → 13,158
  - p4 `(1,4,256,128)` bf16, with or without memory_config: 1,946 → 1,442
  - Qwen RM `(1|8|16,3,2560)`: stock launches no program (host write); ours 1,055 / 1,176 / 1,364
  - FLUX `(1,24,0,128)`: no program on either side
- Accuracy achieved: exact, bit-identical to native on every form (max ULP 0, no -0.0), including dirty-destination runs on every non-empty form.
- Golden test progress: 19/19 expected. Nothing was xfail before this refinement. A slice was run (4 test_op cells + 2 dirty-destination loose cells), and all of it passed.
- Issues encountered: the acceptance test's validation cases asserted that rank-3, zero-dim, non-aligned and ROW_MAJOR calls are refused. This refinement makes those legal, so they were replaced by forms that remain invalid: rank 5, rank 0, a negative dim, and bf8b + ROW_MAJOR.
- Tests added: `test_g6_zeros_forms.py`, covering 11 forms (every model form plus generic rank 1..4 / TILE pad / wide RM row / bf8b rank 3). Each form is checked for native equality, dirty destination and program count. `test_g6_zeros_native_probe.py` is the native-threshold probe. `test_g6_zeros_perf.py::test_g6_zeros_vs_stock` measures every model form against stock.

## Refinement 4 — Launch no program where native zeros writes the tensor from the host (Qwen 2237, 2239, 2240)
- Date: 2026-12-02
- What was done:
  - `g6_zeros()` now checks `_native_writes_from_host(dtype, layout, N, aps)` before it allocates. This is the existing Refinement 3 gate, which mirrors native `full_impl`: a device fill only for TILE bf8b with non-zero volume, or for TILE with at least 128 KiB of padded bytes.
  - For those host-written forms the op returns `ttnn.full(shape, 0.0, dtype, layout, device, memory_config)`, which is native's own host fill + upload. It is the API `ttnn.zeros` is built on; the op does not call `ttnn.zeros`, so a model shim on that name cannot recurse. These forms launch no device program, so the output equals native's by construction, topology included.
  - Removed: the Refinement 3 path that ran our program for host-written forms and then stamped native's 1-D topology (`_native_topology`). Device-filled forms keep the allocated topology, as native does.
  - `g6_zeros_plan` now reports `regime="host_write_no_program"`, `cores_used=0` for those forms.
  - Forms where both sides launch 0 programs (a tie by design): Qwen 2237 `(1,3,2560)`, 2239 `(8,3,2560)` and 2240 `(16,3,2560)` bf16 ROW_MAJOR; every ROW_MAJOR form; TILE fp32/bf16 under 128 KiB, e.g. `(3,50)`, `(128,)`, `(1,1,480,128)` bf16; and zero-volume forms such as FLUX 370 `(1,24,0,128)`.
  - Reused: the native-gate function, validate(), and the whole device path. Added: the host-write branch and the plan regime.
- Device kernel ns (BH, same profiler session, stock → ours):
  - p1 1,375,882 → 558,969
  - p2 67,889 → 25,484
  - p3 32,937 → 13,186
  - p4/F369 2,021 → 1,440
  - Qwen 2237/2239/2240: 0 programs on both sides (ours was 1,034 / 1,154 / 1,353 ns)
  - F370: 0 / 0
- Accuracy achieved: exact (bit-identical to native on all 11 forms: values, shape, padded shape, dtype, layout, memory config, topology); golden PCC=1.0, relative RMS=0.
- Golden test progress: 19/19 passing.
- Issues encountered: none. The cluster A/B harness `zeros_r9/run.sh` is hard-wired to the base checkout and chip 2, so the in-tree `test_g6_zeros_vs_stock` A/B was run under --profile instead.
- Tests added: `test_g6_zeros_form_program_count` now covers 8 forms and asserts that ours and native launch the same number of programs. It expects 0 for the three Qwen RM forms, a TILE form below the gate and the empty form, and 1 for a TILE form at the gate, FLUX 369 and small bf8b.

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `g6_zeros` now takes every call form ttnn.zeros takes (same positional and keyword arguments). The generated entry point is kept as `_g6_zeros_strict`; the public `g6_zeros` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `zeros` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 5 — g6_zeros answers every ttnn.zeros call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - The public `g6_zeros` now uses native's signature and defaults: `(shape, dtype=None, layout=None, device=None, memory_config=None)`, so bfloat16, ROW_MAJOR, a host tensor when no device is given, and DRAM interleaved. The 25 positional-dtype calls of test_prepare_conv_weights are host tensors. The shape may be a list, tuple, torch.Size or ttnn.Shape, of any rank ≥ 0.
  - `SUPPORTED["dtype"]` now lists every dtype ttnn.zeros documents: fp32, bf16, bf8b, bf4b, uint8, uint16, uint32, int8, int32. Any MemoryConfig is accepted. The structural refusals that remain are negative dims, bf8b/bf4b with ROW_MAJOR, and a non-device `device`.
  - Native's split is mirrored, as measured on BH with probes. Native fills on the device only for an interleaved (DRAM **or L1**) TILE output of bf8b with non-zero volume, or of fp32/bf16 with ≥128 KiB of padded tiles. Every other form is a host write with no program: integer dtypes and bf4b at any size, every sharded placement, ROW_MAJOR, small TILE, zero volume, and no device. `_native_writes_from_host` encodes this; host forms take `ttnn.full(..., 0.0)` with the caller's memory_config (native's host path, 0 programs).
  - New device-filled forms:
    - Rank 0 and rank > 4: `_pages` handles any rank.
    - L1 interleaved: the plan takes `buffer_type`; the bank count comes from the L1 memory view (110), with row-major placement. The descriptor key and program hash include the buffer type.
  - New knob `banks_per_core` (plan + kernel CT arg 4 `runs_per_core`): one writer writes the whole runs of several banks. The default is 1 for DRAM, which keeps the same plan and the same NoC writes as before. For L1 the default is 14, giving 8 writers instead of 110. Wall-clock sweep of L1 bf16 (1,1,512,128), µs: 110 writers 53, 55 → 37, 28 → 31, 14 → 27, 8 → 24, 4 → 23. 4 MiB loses at 1–2 writers.
  - Fallback removed: no `ttnn.zeros(` call, no `FALLBACK_CALLS`, no `_g6_zeros_strict`. `NATIVE_FALLBACK = False` remains as an inert constant only because `eval/golden_tests/g6_zeros/conftest.py` (read-only here) saves and restores it; the same was done for g6_embedding. The unit-test conftest's fallback fixture was deleted.
  - Reused: the writer kernel, plan, placement, descriptor cache and native-gate function. Added: the run loop in the kernel, `banks_per_core`, `buffer_type` in the plan, and the signature and host-path routing.
- Performance: host-inclusive wall-clock, cached program, µs per call, stock → ours. This build has no Tracy/device profiler, so no device-ns could be taken. The DRAM device path is unchanged from Refinement 4 (`banks_per_core = 1`), so those device-ns figures stand.
  - p1 1403 → 580
  - p2 80 → 53
  - p3 81 → 53
  - p4 75 → 52
  - rank 9 bf16 75 → 56
  - (1,1,8192,3072) bf16 264 → 103
  - L1 (1,1,512,128) bf16 74 → 46
  - L1 4 MiB 78 → 49
  - L1 bf8b (2,64,64) 78 → 49
  - Ties: every host-written form, 0 programs on both sides by construction. Losses: none.
- Accuracy achieved: exact, bit-identical to native on all 25 ttnn-test forms. That covers values, shape, padded shape, dtype, layout, storage, memory config, topology and program count. L1 dirty-destination is all +0.0. Golden PCC=1.0, relative RMS=0.
- Golden test progress: 19/19 passing.
- Shim over ttnn's tests that call ttnn.zeros: a pytest plugin, `tests/.../g6_zeros/shim/g6_zeros_shim_plugin.py`, counts any call where g6_zeros raises and native answers. It ran over test_creation, test_full, test_cumprod, test_cumsum, test_argmax, test_sort, test_composite, test_ternary_composite, test_multi_scale_deformable_attn, test_binary_backward_device_op, test_slice, test_binary_composite (situ_glu / clamped_silu_glu) and test_prepare_conv_weights (owned storage): 112 calls, 0 refusals, all selected tests pass.
- Issues encountered: the Tracy profiler tools are missing from this build, so `--profile` fails. The `test_g6_zeros_validation` cases for rank 0, rank 5, L1 and `device=None` are now legal calls and were replaced by bf4b + ROW_MAJOR and a non-device `device`.
- Tests added: `test_g6_zeros_ttnn_calls.py` (25 forms vs native, plus 2 L1 dirty-destination cases); `test_g6_zeros_perf.py::test_g6_zeros_ttnn_forms_vs_stock`; the shim plugin.

## Refinement 7 — No host write: every device output of g6_zeros is written by a device program
- Date: 2026-12-06
- What was done:
  - Deleted `_host_write`, `_native_writes_from_host` and the module-level `torch` import. Every call with a device and non-zero volume runs exactly one program of this op. This covers ROW_MAJOR, the integer dtypes (uint8, uint16, uint32, int8, int32), bfloat4_b, small TILE tensors and every sharded placement. The only host-built result left is the host tensor returned when `device is None`; it uses a lazy `torch` import inside that branch.
  - Interleaved (DRAM and L1): the existing R1 plan and kernel, with the form's page count and page size. That is a ROW_MAJOR row aligned to the buffer type's alignment, or one tile of the dtype. All bytes of a zero tensor are zero for every dtype, bf8b and bf4b included.
  - Sharded (height, width and block, L1 and DRAM, ROW_MAJOR and COL_MAJOR orientation, TILE and ROW_MAJOR): new `G6ZerosShardedPlan` / `make_sharded_plan`.
    - Each shard is one contiguous byte range of its bank, because every bank holds whole shards, partial edge shards included. So a shard is one run (first page id of the shard, pages per shard) of the **same** writer kernel, addressed through the sharded TensorAccessor.
    - The kernel gained one CT arg, `is_sharded`, which only skips the interleaved-only ASSERTs.
    - Shard s is written by writer core s % n. For L1 the writers are the shard grid's own cores in shard order, so each core zeroes its own shard with a local write. For DRAM shards the writers are worker cores in row-major order.
  - Topology: an allocation carries the device's 2-D topology. Native's host upload carries a 1-D replicate topology, and native uses one for every form it writes from the host. The old gate is now `_native_topology_is_1d`, which only decides which topology metadata gets stamped (`update_tensor_topology`). The output equals native's in values, shape, padded shape, dtype, layout, memory config and topology.
  - Zero volume: the tensor is allocated, gets the 1-D topology and is returned with no program, as native does.
  - Host time per call: added a per-call fast path, `_CALL_CACHE`, keyed on the raw arguments (element types included) and the device. A repeat call skips validate() and plan derivation and only allocates, stamps the cached topology, patches the address and dispatches. This cut ours from ~58 to ~26 µs per call on every form.
  - Reused: the R1 writer kernel (one CT arg added), make_plan, the descriptor cache, the program descriptor builder (`runs_per_core` attribute, shared `_core_range_set`). Added: the sharded plan, the shard-geometry derivation, the topology stamp and the call cache.
- A/B against stock (BH p150, 110-core grid):
  - Device kernel ns, same profiler session, stock → ours:
    - p1 1,376,503 → 559,456
    - p2 66,995 → 25,716
    - p3 33,935 → 13,370
    - p4 / FLUX 369 `(1,4,256,128)` 1,991 → 1,442
    - Qwen 2237 / 2239 / 2240 RM: stock launches no program (host write); ours is 1,073 / 1,198 / 1,380 ns
    - FLUX 370 `(1,24,0,128)`: no program on either side
  - Programs per call: ours is 1 for every non-empty device form and 0 for zero volume. Stock is 1 only for interleaved TILE bf8b, or fp32/bf16 ≥ 128 KiB, and 0 otherwise.
  - Host µs per call, steady state, `test_g6_zeros_perf.py::test_g6_zeros_host_time_vs_stock`, stock → ours:
    - p1 1378 → 561
    - p2 71 → 27
    - p3 71 → 27
    - p4 / FLUX 369 70 → 27
    - Qwen 2240 `(16,3,2560)` 27.8 → 26.0
    - FLUX 370 empty 11.3 → 7.7
    - bf4b `(5,96,64)` 30.9 → 26.8
  - **Slower than stock (host time)**:
    - Qwen 2237 `(1,3,2560)` RM: 16.4 → 26.8
    - Qwen 2239 `(8,3,2560)` RM: 21.8 → 26.2
    - int32 `(1,1,32,32)` TILE: 16.2 → 26.9
  - Why the three slower cases cannot tie: the floor of any device-program form in ttnn is one allocation plus one generic_op launch. Measured: alloc + dealloc 8.7 µs, generic_op on a cache hit 10.0 µs, address patch 1.2 µs, so ~21 µs. Stock's host write of a ≤ 15 KiB tensor costs 16 µs. Ours is within ~4–5 µs of that floor, which is Python fast-path overhead. A further cut needs a generic_op that binds the buffer address itself; the C++ `CommonBufferBinding` exists, but it is not exposed to Python.
- Accuracy achieved: exact. Values are bit-identical to native, and so are shape, padded shape, dtype, layout, storage, memory config and topology, on all 36 ttnn-call forms (11 new sharded / integer / bf4b / L1 forms) and the 11 model forms. Dirty-destination checks are all +0.0 on 15 formerly host-written or sharded forms, partial edge shards included. Golden PCC=1.0, relative RMS=0.
- Golden test progress: 19/19 passing.
- Issues encountered: the native-gate predicate is still needed, but only for topology metadata (renamed `_native_topology_is_1d`). The ttnn decorators cost < 1 µs per call, so they were left in place.
- Tests added:
  - `test_g6_zeros_ttnn_calls.py`: program counts now expect 1 for every non-empty device form. Added 11 forms: width/block/height sharded in L1 and DRAM, COL_MAJOR ragged block, ROW_MAJOR height/width sharded, many shards per grid, uint8 RM L1, int8 TILE, bf4b L1. Added `test_g6_zeros_dirty_destination_every_placement` (15 forms).
  - `test_g6_zeros_forms.py`: program counts are 1 for every non-empty form.
  - `test_g6_zeros_perf.py::test_g6_zeros_host_time_vs_stock`.
