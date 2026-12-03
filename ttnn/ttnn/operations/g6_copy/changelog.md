# Changelog: g6_copy

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier).
  - Whole-page DRAM → L1 → DRAM copy over the full grid: a reader on NCRISC/NoC0 and a writer on BRISC/NoC1.
  - One staging CB. Transfers are coalesced bank runs with bank stagger on.
  - `one_block` plan by default, with a `streamed` fallback under the L1 clamp.
- **SUPPORTED at Phase 0**:
  - dtype=[float32]
  - layout=[TILE]
  - alignment=[tile_aligned, w_non_aligned, h_non_aligned]
  - EXCLUSIONS (contract): {float32, ROW_MAJOR}, {int32, TILE}, {uint32, TILE}
- **Accuracy achieved**: bit-identical on 4 fp32 shapes, (1, 1) to (16, 12, 128, 128), measured with
  `test_g6_copy_precision_baseline.py`: PCC=1.0, max_abs_err=0.0, rms_err=0.0, 0 ULP, got/true ratio 1.0.
- **Perf at Phase 0**: (16, 12, 128, 128) fp32 runs at 67.6 µs median device kernel time (goal < 68.56 µs,
  roofline 54.61 µs).
- **Golden suite at Phase 0**: 13 / 42 passed (per `verifier_report.json`):
  - 10 / 39 registry cells supported_pass.
  - 29 xfail_expected.
  - 0 loud.
  - 3 / 3 numerics regression tests pass.
- **Issues encountered** (verifier):
  - No op or kernel fix needed.
  - Deleted the stale untracked `test_g6_copy_perf.py`, `ablation_kernels/` and `test_g6_copy_knob_sweep.py`.
    They were left by an earlier implementer session; the perf test patched symbols the current descriptor
    does not define, failing 24 tests in a directory run.
  - The local conftest now keeps a module's own `use_module_device(...)` marker.
  - `op_design.md` updated to match the code's `BANK_STAGGER = True` default.
- **Tests added**: `test_g6_copy_precision_baseline.py`, `test_g6_copy_trace.py` (BB-16 trace replay). The
  acceptance test `test_g6_copy.py` and perf sweep `test_g6_copy_lamps.py` come from the implementer.

## Refinement 1 — Full dtype set and ROW_MAJOR layout
- Date: 2026-11-28
- What was done: SUPPORTED widened to dtype {float32, bfloat16, bfloat8_b, int32, uint32} and layout
  {TILE, ROW_MAJOR}. No kernel or descriptor change: the page walk is already the pure-RM data-movement
  pattern (a page is a row, `page_bytes = buffer_aligned_page_size()`), and the CB format is the tensor's own,
  never interpreted. The three contract EXCLUSIONS ({float32, RM}, {int32, TILE}, {uint32, TILE}) kept;
  bfloat8_b × RM stays INVALID (feature_spec). New paths stay on the full-grid page split (plan test asserts
  `num_cores = min(pages, grid)`). Reused: SUPPORTED/validate(), the reader/writer pair, descriptor. Added:
  only SUPPORTED values and one test file.
- Accuracy achieved: bit-exact (float32 / bfloat16 / int32 / uint32) and within the bfp8 one-step gate
  (bfloat8_b) on every production row, adversarial bits per dtype and bf16 poisoned padding.
- Golden test progress: the 29 former xfail cells (24 production rows + 5 loose cases) pass (golden slice
  `-k "not float32"`: 29/29); the 10 float32 cells were untouched.
- Issues encountered: None.
- Tests added: `tests/ttnn/unit_tests/operations/g6_copy/test_g6_copy_dtypes_layouts.py` (values per
  non-float32 production row incl. shortest RM rows uint32/int32 `(1,)`, adversarial bits per dtype, bf16
  poisoned padding (1, 1, 1, 256), `describe_plan` determinism / full-grid / L1 per row).

## Refinement 2 — Speed up the perf-flagged profile: overlap reads and writes
- Date: 2026-11-28
- What was done: knob-turn on the existing `streamed` plan. New single-source knob `BLOCK_BYTES = 16384` in
  `g6_copy_program_descriptor.py`: `block_target = BLOCK_BYTES // page_bytes` (capped by the forced-test
  `MAX_BLOCK_PAGES`). `_plan()` keeps `one_block` when the per-core assignment fits one block (so 1–4 page/core
  shapes get no extra hand-offs) and otherwise streams `block_target`-page blocks through a
  `STREAM_DEPTH_BLOCKS = 2` ring, so the writer drains block k while the reader fills block k+1. `BLOCK_BYTES = None`
  restores the Phase 0 coarsest-block plan byte-for-byte. No kernel change (the reader/writer already block both
  halves symmetrically). Knob in the descriptor cache key and reported by `describe_plan()`.
  Reused: `_plan()`, the streamed path and both kernels. Added: one knob, one perf sweep file.
- Measured (device kernel ns, Blackhole 11x10, fresh-cache, median of 5): (16, 12, 128, 128) fp32 68.0 → 61.6 µs
  (samples 60.5–61.7); (8, 12, 128, 128) fp32 32.9 → 30.8 µs; bf16 (1, 1, 32, 62080) 21.3 → 19.2 µs (single run);
  (2|1, 12, 128, 128), bf16 (1, 1, 8448, 128), bf8b (5, 1, 32, 256), bf16 RM (16, 3, 2560) within noise.
  Depth 3 / 8 KiB / 24 KiB / 32 KiB measured, none better beyond noise across both flagged shapes.
  Remaining headroom (61.6 vs 54.61 µs roofline): per-block `noc_async_read_barrier` hand-off and 4 KB runs —
  Refinement 3 levers.
- Accuracy achieved: bit-exact (fp32/bf16/int/uint), bfp8 one-step gate, on every guard shape and variant.
- Golden test progress: slice `-k "float32 or bfloat16 or loose"` 30/30; unit directory green.
- Issues encountered: `test_g6_copy_plan` pinned `one_block`; relaxed to the BB-08 contract (default plan per
  `BLOCK_BYTES`). Stagger / lamp tests now pin `BLOCK_BYTES = None` since they measure the one-block plan; the
  forced streamed test sets it to None so `MAX_BLOCK_PAGES` alone sets the extent.
- Tests added: `tests/ttnn/unit_tests/operations/g6_copy/test_g6_copy_overlap.py` (BLOCK_BYTES × depth sweep over
  the guard set, 5-repeat samples on the flagged shapes).

## Refinement 3 — Speed up the perf-flagged profile: transaction shape toward the roofline
- Date: 2026-11-28
- What was done: built both levers the heading named as live knobs in `g6_copy_program_descriptor.py`, measured
  them on device, and parked both at byte-identical defaults because neither wins.
  - `READ_TRIDS` (trid read pipeline, catalog `trid_double_issue`). In the reader's streamed path block k gets id
    (k % T) + 1 via `dataflow_kernel_lib::set_read_trid`. Once T blocks are outstanding the oldest is retired with
    `async_read_barrier_with_trid` and pushed. A block lands at `write_ptr + in_flight` slots, wrapped by hand, and
    the reserve covers `(in_flight + 1)` blocks. The ring grows to `STREAM_DEPTH_BLOCKS + T − 1` blocks. `T = 1` is
    the Refinement 2 loop, unchanged. The writer twin needs nothing: it already only flushes per block and acks
    once at the end, so its writes already stay on the wire across hand-offs.
  - `BANK_AFFINITY` (design candidate B, catalog `read_coalescing` bank affinity). A new shared
    `walk_block` → `transfer_block_bank_major` in `g6_copy_page_walk.hpp`, called identically by the reader and
    the writer: per-core ranges index a bank-major enumeration, so a block is one long run per bank. On the host,
    consecutive ranges are handed to cores `ceil(cores / banks)` apart (`num_banks` from `dram_grid_size()`).
  - New common RT args: read_trids, cb_depth_blocks, bank_major, tensor_pages. Both knobs are in the cache key and
    in `describe_plan`.
  - Reused: `_plan()`, the streamed path, both kernels, and the block walk. Added: two knobs, one walk variant, the
    reader's trid branch, and one test file.
- Measured (device kernel ns, Blackhole 11x10, flagged (16, 12, 128, 128) fp32):
  - Default (unchanged): 10-sample median 61.5 µs.
  - Trids: 2 ids 61.2 µs, 3 ids 61.8 µs (tie). At 4 / 8 KiB blocks trids help (70.6 → 65.5 µs) but never beat the
    16 KiB block.
  - Bank affinity: 86–94 µs unspread, 67–72 µs spread (regression). Guard set at 16 KiB: trids are within noise
    everywhere. Affinity regresses (8, 12, 128, 128), bf16 (1, 1, 32, 62080) and (1, 1, 8448, 128), and is flat on
    the rest.
  - Ablation: reads alone 32.9 µs, writes alone 43.6 µs, both 61.5 µs (409 GB/s = 89% of the 460.8 GB/s roofline),
    scaffold 1.7 µs. The op is DRAM-bound and the write stream is the weaker half. Remaining headroom is a writer
    DRAM-efficiency question, outside this heading's transaction-shape levers.
- Accuracy achieved: bit-exact (fp32 / bf16 / int / uint), bfp8 one-step gate, on every guard row, every trid /
  affinity variant, and forced 1–3 page blocks (ring wrap, ragged tails, 15 ids).
- Golden test progress: loose slice 10/10. Unit directory 355/355.
- Issues encountered: Tracy capture crashed intermittently (exit 3, capture-side); re-runs succeeded.
- Tests added: `tests/ttnn/unit_tests/operations/g6_copy/test_g6_copy_transaction_shape.py`. It covers the forced
  trid ring × affinity correctness, affinity on one-block shapes, the guard-set sweep, the block × trid co-tune,
  and 5-repeat samples.

## Perf 1 — fixed per-launch cost of small cells; bank-row placement
- Date: 2026-11-28. Board: Blackhole p150b, 11x10 workers, chip 2. Times: DEVICE KERNEL DURATION [ns], median of
  launches 2..12 of the case bench (`generated/meta/g6_copy/bench/bench_cases.py`, rows p0..p28 =
  PRODUCTION_CASES[i]), one fresh process per row; stock = `ttnn.copy` as a black box in the same bench.
- Goal (user): faster than stock on every production row. Start: 28 of 39 A/B rows lost (operator findings r01).

### Measured breakdown (start of round)
- At c7a3fc655a2 the 13 `DeviceZoneScopedN` stage zones executed on the reader -> writer critical path: (1,1) bf16
  1153 ns with zones vs 901 ns gated (operator's 1100 / 906 confirmed). Group C (fp32 (b,12,128,128)) did not
  reproduce as a loss in the bench (p2 8479 op vs 9486 stock), as the operator said.
- Cumulative ablation, zones gated (ns): p14 (1,1) bf16 TILE, 1 core: full 907, no read 463, no write 603, no NoC
  (CB scaffold only) 145, empty kernels 40. p23 (32,) uint32 RM: 838 / 439 / 557 / 149 / 40. p15 bf8b, 40 cores:
  1064 / 636 / 754 / 318 / 204.
- Ranked: (1) serial DRAM read latency ~460 ns, (2) write + ack ~320 ns, (3) per-core scaffold ~105 ns,
  (4) launch spread ~4 ns per core. The large shapes are DRAM-bound at ~89% of roofline (Refinement 3), so they
  were treated as guards.

### Portfolio and verdicts (subagents, experiment dirs under `perf_experiments/`)
| idea | verdict | key numbers (ns, on the c7a3fc655a2 kernels with zones gated) | outcome |
|---|---|---|---|
| operator candidate 1 — gate the stage zones | WIN | p14 1153 -> 901, p4 1144 -> 967, p0 61924 -> 61131 | graduated |
| tiny_placement — each bank's pages on cores in its NoC0 endpoint row, both kernels on NoC0; fewer cores | WIN (placement), NULL (fewer cores: p15 8 cores 993 vs 40 cores 906) | p14 910 -> 733, p23 839 -> 667, p8 3284 -> 2832, p0 60595 -> 54737 | placement graduated |
| scaffold_trim — compile-time plan, host-side div/mod, lighter handshake, one-packet issue | WIN | p14 906 -> 767, p15 1066 -> 923, p23 839 -> 694; p0/p8 flat | graduated (merged) |
| noc_issue_and_completion — armed write, lean issue, slim binary, per-run push | WIN | p14 907 -> 754, p23 844 -> 685, p8 3272 -> 3061; posted completion is racy (not used); the final barrier costs ~180 ns, a fixed cost of correctness | armed write + lean issue graduated (merged); per-run push moot (bank-run blocks are one run) |
| single_risc_fused — one RISC reads and writes for one_block cores; split2 across both RISCs | WIN in isolation | p14 905 -> 745, p8 3330 -> 2892, p18 1373 -> 1147 | not graduated: conflicts with the two-kernel trims; the trims + placement reached p14 584, below its 745. It needs NCRISC's NoC borrowed in dedicated mode or dynamic mode (+45 ns). Not measured on top of placement: a follow-up candidate |

### What graduated (4 commits)
1. `G6C_STAGE_ZONE` macro (`kernels/g6_copy_stage_zones.hpp`): the 13 zones compile in only with
   `G6_COPY_STAGE_ZONES=1` (host define `G6C_STAGE_ZONES`, in the cache key). The instrumentation stays permanently,
   gated.
2. Bank-row placement (host): pages enumerated bank-major, k = min(ceil(pages / banks), grid.x) cores per bank,
   placed first in the worker row of the bank's NoC0 endpoint (`get_optimal_dram_bank_to_logical_worker_assignment`),
   then rows no bank maps to, both kernels on NoC0. It covers every supported cell. **Carve-out (feasibility):** the
   flat row-wise split remains only when `MAX_CORES` caps the pool or a bank row lies outside the grid.
3. Fix: both RISCs on NoC0 in dedicated mode share the NoC's hardware transaction counters. Golden passed, but under
   `--dev` the firmware end-of-kernel asserts tripped (`ncrisc_noc_reads_flushed`, `nonposted_writes_sent`) and all
   42 tests hung. The bank-row kernels now run in `DM_DYNAMIC_NOC`, and `--dev` golden passes 42/42. Cost: p14
   730 -> 767, p23 670 -> 708, p0 flat.
4. Lean per-core path (kernels + host): plan constants as compile-time args. `WALK_BANK_RUN`: a block is one transfer,
   because a bank-row core's pages sit in one bank. One-packet issue. The writer arms its write before `cb_wait_front`.
   Block 0 skips the reserve; the last block skips the flush. The trid pipeline (`READ_TRIDS`) and the
   `BANK_AFFINITY` walk stay as compile-time modes, compiled out at the defaults. The old per-run `% num_runs` and
   runtime-arg plan constants were deleted. Measured: p14 767 -> 584, p23 708 -> 527, p15 914 -> 696, p8 3090 -> 2767,
   p0 flat.

### Whole op, every production row (ns)
| row | shape | dtype | layout | stock | op at c7a3fc655a2 | op after Perf 1 | stock / op after |
|---|---|---|---|---|---|---|---|
| p0 | (16, 12, 128, 128) | F32 | TILE | 68345 | 61716 | 54626 | 1.25 |
| p1 | (8, 12, 128, 128) | F32 | TILE | 32633 | 30716 | 27970 | 1.17 |
| p2 | (2, 12, 128, 128) | F32 | TILE | 9486 | 8479 | 7721 | 1.23 |
| p3 | (1, 12, 128, 128) | F32 | TILE | 4609 | 4626 | 3601 | 1.28 |
| p4 | (1, 1) | F32 | TILE | 825 | 1154 | 652 | 1.27 |
| p5 | (1, 1, 32, 62080) | BF16 | TILE | 20854 | 19139 | 17963 | 1.16 |
| p6 | (1, 2048, 128) | BF16 | TILE | 3049 | 3025 | 2367 | 1.29 |
| p7 | (1, 1, 2048, 128) | BF16 | TILE | 3126 | 3036 | 2370 | 1.32 |
| p8 | (1, 1, 2304, 128) | BF16 | TILE | 3175 | 3467 | 2767 | 1.15 |
| p9 | (1, 8192, 128) | BF16 | TILE | 11092 | 10719 | 9832 | 1.13 |
| p10 | (1, 1, 8192, 128) | BF16 | TILE | 11099 | 10902 | 9878 | 1.12 |
| p11 | (1, 1, 8448, 128) | BF16 | TILE | 11656 | 11114 | 10095 | 1.15 |
| p12 | (1, 256, 3072) | BF16 | TILE | 8347 | 8223 | 7764 | 1.08 |
| p13 | (1, 1, 1, 256) | BF16 | TILE | 871 | 1167 | 668 | 1.30 |
| p14 | (1, 1) | BF16 | TILE | 759 | 1108 | 584 | 1.30 |
| p15 | (5, 1, 32, 256) | BF8B | TILE | 913 | 1251 | 696 | 1.31 |
| p16 | (1, 3, 2560) | BF16 | RM | 1008 | 1202 | 719 | 1.40 |
| p17 | (2, 3, 2560) | BF16 | RM | 1167 | 1260 | 784 | 1.49 |
| p18 | (8, 3, 2560) | BF16 | RM | 1579 | 1573 | 1047 | 1.51 |
| p19 | (16, 3, 2560) | BF16 | RM | 1962 | 2029 | 1494 | 1.31 |
| p20 | (1,) | U32 | RM | 781 | 1024 | 530 | 1.47 |
| p21 | (8,) | U32 | RM | 776 | 1031 | 525 | 1.48 |
| p22 | (16,) | U32 | RM | 771 | 1029 | 520 | 1.48 |
| p23 | (32,) | U32 | RM | 775 | 1051 | 527 | 1.47 |
| p24 | (1, 1, 1, 32) | U32 | RM | 779 | 1039 | 531 | 1.47 |
| p25 | (7, 1, 1, 32) | U32 | RM | 844 | 1099 | 603 | 1.40 |
| p26 | (1,) | I32 | RM | 777 | 1031 | 527 | 1.47 |
| p27 | (8,) | I32 | RM | 772 | 1031 | 524 | 1.47 |
| p28 | (16,) | I32 | RM | 773 | 1030 | 522 | 1.48 |

All 29 rows beat stock, by 1.08x (p12) to 1.51x (p18); every row passed the bench's bit-exact check. The rows of the
three loss groups: A (p4, p13, p14, p15, p20..p28) 1.27-1.48x; B (p16..p19) 1.31-1.51x; C (p1..p3) 1.17-1.28x.
Guard set (the 11 rows that already won at the start): all still win and all moved faster (e.g. p8 (1,1,2304,128)
3467 -> 2767, p0 61716 -> 54626).

### Operator candidates
- operator candidate 1: graduated - zones behind `G6C_STAGE_ZONES` / env `G6_COPY_STAGE_ZONES=1`, off by default - (1,1) bf16 1153 -> 901, (32,) uint32 1051 -> ~840, (16,12,128,128) fp32 61924 -> 61131.
- operator candidate "A after candidate 1" (shorten the fixed per-core path): graduated as tiny_placement + the lean per-core path - (1,1) bf16 901 -> 584, (32,) uint32 844 -> 527, (5,1,32,256) bf8b 1072 -> 696. The operator's inference that the split was not the gap held for core COUNT (fewer cores lost), but core PLACEMENT (row of the bank's NoC0 endpoint) was worth ~170 ns per 1-page cell.

### Correctness
Golden 42/42 after each commit, and 42/42 under `--dev` (watcher, NoC sanitizer, end-of-kernel asserts) on the
final op. Unit directory 355/355: the two plan assertions now expect the bank-row core count. The
`G6_COPY_STAGE_ZONES=1` build passes golden too. Every result is bit-exact; this op has no precision axis.

### Helper bypasses — none
The kernels were already raw dataflow (no kernel-lib helper reads or writes multi-run DRAM bank runs through a CB).
This round added only raw dataflow API calls (`noc_async_read_one_packet` / `noc_async_write_one_packet`,
`noc_async_write_one_packet_set_state` / `_with_state`). No compute or kernel-lib helper path was replaced. The
kernel-head comments state why the arming has no helper form.

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `g6_copy` now takes every call form ttnn.copy takes (same positional and keyword arguments). The generated entry point is kept as `_g6_copy_strict`; the public `g6_copy` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `copy` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 4 — g6_copy answers every ttnn.copy call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - Reused: the DRAM-interleaved page_copy path (reader/writer, bank-row plan, descriptor cache) is
    unchanged byte for byte for every production case. The flat split (bank_rows=None) now also
    serves an L1-interleaved copy (same memory config both sides); the cache key gained the buffer type.
  - SUPPORTED dtype widened with uint16 and fp8_e4m3 (a dtype is only a page size to a byte copy);
    EXCLUSIONS {int32, TILE} and {uint32, TILE} dropped (a tile page like any other).
  - Added: sharded source regimes (one new kernel `kernels/g6_copy_shard.cpp`, built on NCRISC/NoC0 and
    BRISC/NoC1, each moving a disjoint half of the shard's pages). The source shard is consumed in place
    from a CB backed on the source buffer (`cb_descriptor_from_sharded_tensor`, zero-copy, no NoC fetch).
    `shard_local` (identical L1 height/width/block-sharded memory configs): one self-aimed L1 -> L1 read
    (kernel-lib `local_addr`) into a CB backed on the destination shard. `shard_to_pages` (L1 height-sharded
    source -> interleaved destination, equal logical page size): each core writes its resident shard's
    contiguous page range through the destination TensorAccessor. A separate kernel was needed: the
    existing reader/writer pair is built around a DRAM fetch, which a resident shard does not have.
    `shard_regime()` in the descriptor module is the single placement rule for validate() and dispatch.
  - Native fallback removed: the public `g6_copy` is the strict entry point; `FALLBACK_CALLS`,
    `_prefer_native` and every `ttnn.copy` call are gone. `NATIVE_FALLBACK = False` stays as an inert
    attribute only because the read-only golden conftest (`eval/golden_tests/g6_copy/conftest.py`) saves
    and restores it around every test (deleting it would error every golden test at fixture setup);
    nothing reads it. The unit-test conftest's fallback fixture was removed.
  - The refinement text also asks to widen the golden suite; `eval/golden_tests/` is read-only to this
    agent, so the new call forms are pinned in the unit test instead (proposal for a human: add the
    uint16 / fp8_e4m3 / int TILE / L1-sharded forms to feature_spec.py TARGET and LOOSE_CASES).
  - Still refused (no ttnn test makes these calls): DRAM-sharded or ND-sharded sources, mixed placement
    pairs other than L1 height-sharded -> interleaved (e.g. DRAM interleaved -> L1 interleaved), rank 5.
- Accuracy achieved: bit-exact on every replayed ttnn.copy call (38/38 forms: the 27 refusals of
  ttnn_unit_test_refusals.md plus the 11 previously accepted), compared with ttnn.copy run on the same source:
  values, shape, padded shape, dtype, layout, memory config.
- Golden test progress: targeted slice 9/9 (uint32, bfloat8_b, (16,12,128,128) fp32); the production path is
  unchanged. Unit suite 393/393.
- Perf: the DRAM-interleaved production path is byte-identical (same kernels, same plan, same CT args), so no
  production case moved; nothing ties or loses that did not before. The new sharded paths cover cells of at most
  32 tiles (ttnn's tests), below the perf-measurement floor.
- Issues encountered: the golden conftest's NATIVE_FALLBACK dependency (see above).
- Tests added: `tests/ttnn/unit_tests/operations/g6_copy/test_g6_copy_ttnn_calls.py` (every call form of
  ttnn's test_copy.py on g6_copy vs ttnn.copy, plus a multi-shard height-sharded TILE -> DRAM case and an
  L1-interleaved copy).
