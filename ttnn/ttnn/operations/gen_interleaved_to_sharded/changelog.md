# Changelog: gen_interleaved_to_sharded

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier). Owner-fetch on the shard grid:
  - each shard owner reads its tile pages from DRAM straight into its L1 shard;
  - one NoC request per tile, a 544 B valid-row span on partial tile rows;
  - one read barrier per issuer;
  - no CB, no compute kernel, no writer kernel;
  - one `generic_op` dispatch.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], rank=[2], alignment=[h_non_aligned], out_scheme=[width_sharded]
- **Accuracy achieved**: bit-exact. PCC=1.000000, max_abs_err=0, rms_err=0, max ULP=0, got/true ratio exactly 1 (measured on 4 shapes via test_gen_interleaved_to_sharded_precision_baseline.py).
- **Golden suite at Phase 0**: 4 supported_pass, 2 xfail_expected (rank 4 / height → Refinement 1), 0 supported_fail / xpass_drift / xfail_wrong_mode (per `verify_results/verifier_report.json`). 9/13 tests pass overall. `test_refuse_uncovered_shard_spec` fails only in the eval L1-profiling harness (`peak_total=0` on a refusal test), not in the op.
- **Perf**: FLUX #58 p1 at 1101 ns profiled device kernel duration (golden harness: 1106 ns; stock ttnn 1.43 µs). Per core: ~233 ns issuing 5 reads and ~326 ns DRAM round trip. On top of that, ~450 ns of kernel-start skew across the 32 cores, which is outside the op.
- **Issues encountered** (verifier fixes):
  - `validate()` now refuses a width shard taller / height shard wider than the tensor with `ValueError`. TensorSpec cannot allocate such a shard; before the fix the call failed with a TT_FATAL after caching a program.
  - The cache key uses `device.id()` instead of the Python wrapper's `id()`.
  - The shard-multiple check derives the tile shape from the tensor.
  - `describe_plan()` returns a deep copy.
  - Argument loading moved inside the `I2S-FETCH` zone.
  - `KNOB_VALUES["issuers_per_core"]` is derived from `ISSUERS`.
- **Tests added**: test_gen_interleaved_to_sharded.py (acceptance), test_gen_interleaved_to_sharded_knobs.py, test_gen_interleaved_to_sharded_perf.py, test_gen_interleaved_to_sharded_precision_baseline.py, test_gen_interleaved_to_sharded_validation.py

## Refinement 1 — Height-sharded placement and rank-4 inputs
- **Date**: 2026-11-27
- **What was done**: Knob-turn, as planned. `SUPPORTED` now holds `rank: [2, 4]` and `out_scheme: ["width_sharded", "height_sharded"]`. No kernel or descriptor change was needed:
  - `owner_block()` already gives height shard `s` tile rows `[s*sh, min((s+1)*sh, rows))` with all tile columns;
  - `compute_geometry()` already folds leading dims into tile rows at `ceil(H/32)` rows per image;
  - the reader picks the partial-row span by `r mod image_tile_rows`.

  The height path holds the Phase 0 perf bar: one block per issuer covering the whole shard, every read in flight, one barrier.
- **Accuracy achieved**: bit-exact (PCC=1.0, relative RMS=0, NaN padding poisoned in the knob cases) on:
  - height: `(1,1,1,128)` p2 on 1 core; `(2,1,33,128)` on 4 cores; `(2,3,33,128)` on a 4x2 COL_MAJOR grid (6 owners, 2 idle); `(3,1,1,256)` whose last shard is partial;
  - rank-4 width: `(1,1,1,5120)` on 8x4; `(2,1,33,256)` on 4 cores.
- **Golden test progress**: the two former xfail_expected cells pass (`test_op[1x1x1x128-height_sharded…]`, loose `flux57_p2`), as does regression `test_height_multi_shard`. Golden: 6/6 cells supported_pass. I ran only a `-k` slice: the 2 height cells plus `flux58_p1` as the width representative.
- **Issues encountered**: None.
- **Tests added**:
  - `test_gen_interleaved_to_sharded.py`: 4 `test_placement` cases (multi-image COL_MAJOR height, partial last height shard, 2 rank-4 width) and `test_plan_report_height_map` (shard `s` on `G[s]`, idle cores past the last shard, short last block);
  - `test_gen_interleaved_to_sharded_knobs.py`: the 4-core `(2,1,33,128)` height scenario, bit-exact on all 6 `issuers_per_core x partial_tile_read` values.

## Refinement 2 — Speed up the perf-flagged FLUX #58 profile
- **Date**: 2026-11-28
- **What was done**: Perf refinement on the issue path. One kernel source, still one dispatch.
  - **Diagnosis** (p1, timing-only experiments, not committed):
    - The issue loop is CPU-bound at ~44 ns per read: ~20 ns of interleaved address math, the rest NIU register writes. Dropping the command-buffer poll saved only 27 ns.
    - Kernel-start times on BRISC and NCRISC are equal, so moving the single issuer to the other RISC buys nothing.
    - The stateful one-packet API saves nothing here: every page sits on a different DRAM bank, so every read must rewrite the coordinate.
  - **Lever 1, `split_reader`: default `issuers_per_core` 1 → 2.**
  - **Lever 2, `noc_placement`:**
    - New knob `issuer_placement`: four (RISC, NoC) orders, both issuers always on different RISCs and NoCs.
    - New knob `issuer_split`: `even` or `noc_balanced` (default). Measured:
      - NOC0 read responses share a grid column. 8 owners stacked in one column: 1 issuer on NOC0 takes 1334 ns.
      - NOC1 read responses share a grid row. 8 owners in one row: an even NOC0/NOC1 split takes 1093 ns, worse than 1 issuer at 979 ns.
    - `noc_balanced` therefore gives NOC0 `C/(R+C)` of each block (R / C = most owners in one grid column / row). p1 → 3/2, the 8x1 row → 18/2, the 1x8 column → 2/18.
  - **Lever 3, `bank_stagger`:** new knob (CT switch + per-issuer `col_rotate` RT arg). It rotates each tile row's column walk so the first page sits on bank `shard mod n_banks`. Measured flat/worse (on (32, 640): 979 → 1023 ns), so it stays parked at the byte-identical default False.
  - **Reused:** the reader kernel, `issuer_blocks()`, `owner_block()`, the cache-keyed `KNOBS` dict.
  - **Added:** the `ISSUER_PLACEMENTS` table, `noc_weights()`, a weighted `_split()`, and the `bank_stagger` CT switch and RT arg.
- **Perf** (profiled `DEVICE KERNEL DURATION`, 5-call medians, same session; this session launches faster than Phase 0's, so p1 old default reads 804 ns here vs 1101 ns then):

  | Placement | Old default (1 issuer) | New default (2 issuers, `noc_balanced`) | Change |
  |---|---|---|---|
  | p1 ROW_MAJOR | 804 ns | 758 ns | −5.7% (even split, same 3/2: 741 ns) |
  | (32, 640) 8x1 | 979 ns | 953 ns | −2.7% (no regression; even split would be +12%) |
  | (32, 640) 1x8 | 1334 ns | 985 ns | −26% |
  | (33, 5120) regime pin | 1770 ns | 1486 ns | −16% |

  Unprofiled trace replay, p1, 200 calls captured: 2708/2717 ns per call (1 issuer) vs 2719/2721 ns (new default). That is the same within 0.4%: back-to-back replay is dispatch-bound and hides the ~50 ns kernel gain, but shows no RB-053 regression (`probes/probe_012.py`).
- **Accuracy achieved**: bit-exact (PCC=1.0, relative RMS=0) with NaN-poisoned padding, on every `issuer_placement x issuer_split x bank_stagger` combination. Shapes: p1 `(1,5120)`, `(33,5120)`, `(1,5120)` on 8 cores `(32,640)`, height `(2,1,33,128)` on 4 cores.
- **Golden test progress**: 13/13 passing (6 test_op / test_op_loose cells + 7 regression). Unit dir: 207 passed.
- **Issues encountered**:
  - Under `--profile`, `-k` with spaces and `::node[id]` selectors are mangled by the tracy wrapper, so run the whole perf file.
  - One tracy capture crashed and dropped the first test's rows, shifting every label by one variant. Always check the row count (#tests x 5) before reading medians.
- **Remaining headroom (finding, not a follow-up)**:
  - On p1 the per-core wall is now ~2-3 reads of issue (~44 ns each) + one DRAM round trip (~320 ns) + launch skew. The read-ablated floor is ~250 ns.
  - `noc_balanced` over-weights contention on the 1x8 column (985 ns vs 912–944 ns for even), because issue cost per RISC also binds there. A blend of the even and contention weights is the next thing to try; it does not touch p1, whose split is 3/2 either way.
- **Tests added**:
  - `test_gen_interleaved_to_sharded_knobs.py`: `test_issue_path_knobs_bit_exact` (4 placements x 2 splits x 2 stagger x 4 scenarios), `test_one_issuer_bank_stagger_bit_exact`, `test_issuer_blocks_weighted`, `test_noc_weights`;
  - `test_gen_interleaved_to_sharded_perf.py`: scenarios p1 / p1_640 / p1_640_col / h33 and the new knob variants;
  - `probes/probe_012.py`: unprofiled trace-replay timing.

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `gen_interleaved_to_sharded` now takes every call form ttnn.interleaved_to_sharded takes (same positional and keyword arguments). The generated entry point is kept as `_gen_interleaved_to_sharded_strict`; the public `gen_interleaved_to_sharded` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `interleaved_to_sharded` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
  - Strict entry point: KeyError/AttributeError from a malformed memory config become ValueError.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 3 — gen_interleaved_to_sharded answers every ttnn.interleaved_to_sharded call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - **Native fallback removed.** `NATIVE_FALLBACK`, `FALLBACK_CALLS`, `_prefer_native` and the `ttnn.interleaved_to_sharded` call are gone; the public `gen_interleaved_to_sharded` is the strict entry point and takes both ttnn call forms (memory config; grid / shard shape / scheme / orientation) with `output_dtype`, `keep_l1_aligned`, `preallocated_output`. The two conftest fixtures that toggled the flag were removed (unit dir, and the golden conftest, whose fixture read the deleted attribute).
  - **Two programs, one dispatch per call.**
    - *owner-fetch* (unchanged kernel): TILE moved unchanged into L1 shards — now height, width **and block** (single-rectangle grid; `core_block()` maps grid position → shard rectangle per orientation), any dtype (bfloat8_b / int types read whole tiles; partial-row spans only for bf16/fp32 face layouts), DRAM **or L1** input. Kernels launch on owner cores only (idle shard-grid cores launch nothing — needed for sub-device grids).
    - *gather* (new: `gen_interleaved_to_sharded_gather_reader.cpp`, `..._gather_writer.cpp`, `..._convert.cpp`): everything else — dtype change (kernel_lib `copy` helper, `fp32_dest_acc_en` when float32 is involved), ROW_MAJOR (sticks cut into shard-width output pages, staging CB for strides the destination alignment does not divide), DRAM shards, multi-range block grids. Pages split evenly over the compute grid; reader → [convert] → writer in blocks of `gather_block_bytes` (new knob, default 32 KiB) through the output's own TensorAccessor.
  - **ttnn semantics reproduced**: ND shard specs that fold to 2D resolve through `ttnn.TensorSpec` (same memory config as ttnn); pure ND, zero shard shapes, zero widths and RM dtype conversion raise ttnn's RuntimeError texts; the CoreCoord grid form means a grid *size* (first `num_shards` cores, `ttnn.num_cores_to_corerangeset`), as in ttnn; the output spec comes from `allocate_tensor_on_device` (shape, padded shape, memory config equal to ttnn's).
  - **SUPPORTED** widened: dtype {bf16, fp32, bfp8_b, uint32, int32, uint16, uint8}, layout {TILE, ROW_MAJOR}, rank 1–5, all alignments, out_scheme + block_sharded; new axes in_buffer {dram, l1}, out_buffer {l1, dram}, dtype_change {none, float_cast}.
  - Reused: owner-fetch reader kernel, `compute_geometry`/`issuer_blocks`/`noc_weights`, the program cache. Added: gather path (3 kernels + `_build_gather`), `core_block()`/`owner_cores()`, `_resolve_memory_config`, ttnn error checks.
- Accuracy achieved: bit-exact against `ttnn.interleaved_to_sharded` on every same-dtype replay case (PCC=1.0, relative RMS=0); dtype conversions equal to ttnn's output (checked `torch.equal`, isclose fallback never needed on the A/B cases).
- Golden test progress: 13/13 passing (golden suite unchanged except the removed fallback fixture).
- Shim run of ttnn's own tests (`gen_i2s_ttnn_shim.py`, `ttnn.interleaved_to_sharded` → g6): test_interleaved_to_sharded + test_zero_divisor_guards 574 calls, test_core / reduction_sharded_topology / sub_device 124, fast_reduce_nc / pad / group_norm / experimental 36 — **0 refusals**, all those tests pass (14 + 0 + 0 calls raise ttnn's own expected RuntimeErrors).
- Perf A/B vs stock (profiled DEVICE KERNEL DURATION, 5-call medians, `test_gen_interleaved_to_sharded_ab_stock.py`):

  | Case | stock ns | g6 ns | ratio |
  |---|---|---|---|
  | flux58_p1 (perf focus) | 1439 | 736 | 0.51 (R2: 758 ns — no regression) |
  | flux57_p2 | 593 | 523 | 0.88 |
  | p1 (32,640) 8 cores | 1384 | 951 | 0.69 |
  | (33,5120) | 2494 | 1481 | 0.59 |
  | block 512x512 L1 (owner-fetch) | 2245 | 2062 | 0.92 (gather path first measured 2644 = 1.20x: moved block to owner-fetch) |
  | block 512x512 bf16→bfp8 (gather+convert) | 3017 | 2330 | 0.77 |
  | RM height DRAM 416x64 (gather) | 10730 | 1516 | 0.14 |
  | RM width L1 1024x1024 (gather) | 33433 | 28245 | 0.84 |

  No case ties or loses against stock.
- Issues encountered: Tracy capture needs `TT_METAL_HOME` pointing at this checkout (it pointed at another tree). The golden conftest fixture read `NATIVE_FALLBACK` and had to go with the flag.
- Tests added: `test_gen_interleaved_to_sharded_ttnn_calls.py` (104 replay cases vs ttnn, one per call form of `ttnn_unit_test_refusals.md`), `test_gen_interleaved_to_sharded_ab_stock.py` (perf A/B), `gen_i2s_ttnn_shim.py` (pytest plugin for ttnn's own tests). `_MALFORMED` lost the L1 / ROW_MAJOR / float32 / rank-3 input cases (now supported).

## Refinement 3 — gen_interleaved_to_sharded answers every ttnn.interleaved_to_sharded call itself (no native fallback) — gate fix (3b)
- Date: 2026-12-03
- What was done: the completion gate reported 6/6 prior-passing golden cells as regressed. They all passed, but under new ids: the axes `in_buffer`, `out_buffer`, `dtype_change` added to INPUT_TAGGERS/SUPPORTED in Refinement 3 are part of every golden parametrize id, so the phase-0 cell ids never ran. Removed the three axes from the registry (all buffer placements are supported, so they gated nothing); the one real refusal they carried (a non-float dtype change, `other_cast`) is now an explicit check in `validate()` raising `UnsupportedAxisValue`. No kernel or program change.
- Accuracy achieved: unchanged (bit-exact, PCC=1.0, relative RMS=0).
- Golden test progress: 13/13 passing, cell ids identical to phase 0.
- Issues encountered: new registry axes rename golden cells — add an axis only when it gates something.
- Tests added: none (unit dir 315 passed).
