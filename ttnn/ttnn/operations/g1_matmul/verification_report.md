# Verification Report: g1_matmul

Verifier pass on Phase 0: the g1_matmul API (stock `ttnn.matmul` signature) on the genify_matmul seed, commits `880e3cc` and `c0afcfd`. Blackhole, single chip. Golden results: `generated/g1_matmul_verify/golden2/` (gitignored), including `verifier_report.json`.

## Code Review

**Fixed in this pass**
- **Bare `ValueError` instead of a support refusal** (`g1_matmul.py::_output_memory_config`). A sharded `memory_config` without a shard spec calls the regime's spec picker (`block_sharded_output_memory_config`, …). The picker validates A's shard geometry and raised `BlockShardedLayoutError` (a `ValueError`) *outside* the regime-gate `try`. A COL_MAJOR block-sharded A therefore surfaced as a contract error. It now raises `UnsupportedAxisValue`, matching `_validate_regime_layout`. This fixed 2 golden `supported_fail` cells (`test_matmul_2d_multiple_output_blocks_per_core[True-True-True-…]`); they are now clean refusals, and the capability is queued in Refinement 2.
- **Stale CB comments** (`g1_matmul_program_descriptor.py`): `CB_ACT_SHARD` serves R2 *and* R3, and `CB_OUTPUT_SHARD` serves R2 / R3 / R4 in place, not "R3" / "R4" only.
- **Include path** (`kernels/g1_matmul_writer.cpp`): the one relative `#include "g1_matmul_rx_split.hpp"` now uses the full path, like every other include.
- **L1 ledger currency** (`l1_ledger.md`): see the L1 Ledger Audit below.

**Reviewed, no change needed**
- **Kernel hygiene.** Every kernel uses `void kernel_main()`, `api/dataflow/dataflow_api.h` / `api/compute/*` includes and `TensorAccessor`. There is no `InterleavedAddrGen`. Every multicast and handshake goes through `McastArgs` / `ttnn.Mcast`, with no raw `noc_semaphore_*`. `g1_matmul_rx_split.hpp` splits `ReceiverPipe::receive` into ack / wait on the pipe's own bindings, justified by measurement in its header, and is still used by R1b.
- **Helper usage.** The compute kernel runs `compute_kernel_lib::matmul_block` with packer-L1 accumulation, `LastKBlockInnerDim` for the ragged K-block, `OwnShardSource` (R3) and the `WaitAndRetainOnLastBlock` residency policies. The raw K-walk (`g1_matmul_kwalk.hpp`) is a measured RAW-LLK bypass (text-encoder gate 404 → 379 µs, bit-identical) that the host selects only where the walk is compute-bound. The scope boundary allows it.
- **Blocking-model fidelity / DRY.**
  - Every block knob is a field of `Blocking`: `block_batches`, `block_m/n/k_tiles`, `num_k_blocks`, `last_block_k_tiles`, `sb_h/sb_w`, `depth_act/depth_weight`, `write_batch`. It is passed once as a CT arg.
  - Every CB page count is computed from those fields (`DEPTH_OUT` is the single source of the output depth), and the kernels loop over CT/RT trip counts.
  - No CB capacity scales unconditionally with an op dimension. The only op-sized one, R3's `depth_act = num_k_blocks` under `BS_A_ONE_SHOT` (off), is predicate-guarded by `F ≤ budget` with a streaming fallback: the sanctioned residency fast path.
  - No half-turned splits. Sharded regimes take the whole shard as one block (R2: `block_m = shard_m`, `block_k = K`). Interleaved takes the coarsest block that fits after the grid split (S1).
- **Design conformance.**
  - The work split fills the grid: the H pass runs on 64 cores, the W pass on 110, both via `split_cost`.
  - Both dataflow halves are batched: one barrier per K-block per operand on reads, one per row group on writes, plus the tail write split on both NoCs.
  - Inter-core multicast follows the design's regimes (R1a / R1b / R1e / R2a / R3a / R4).
  - Sharded A is consumed in place (`cb_descriptor_from_sharded_tensor`), never re-read through an accessor from its own core.
  - No K split across cores, so results are deterministic (`test_repeated_calls_bit_identical` passes).

**Prompt rules (eval/prompts/g1_matmul.txt `## Rules`)**

| Rule | Status |
|---|---|
| Split / blocking picked by the op; `program_config` and `core_grid` never read; `fused_activation` → `ValueError` | ✓ |
| Grid, banks and core coordinates come from the device | ✓ (`compute_with_storage_grid_size`, `get_optimal_dram_bank_to_logical_worker_assignment`). *Advisory:* `TAIL_POLICY_TORUS = {"BLACKHOLE": (17, 12)}` is the arch's physical NoC torus size used for hop counts, not a board's harvesting. Core positions are translated through the device, and other arches fall back to `TAIL_NC_PCT`. |
| Sharded A is read where it lives | ✓ |
| The output has exactly the requested `memory_config` | ✓ no violation: specs the regimes cannot write are **refused** (174 `supported_marked_xfail`, Refinement 2), never rewritten |
| 16-bit DEST K partials accumulate in ≥ bf16 | ✓ (`cb_partials` Float16_b, `DEST16_BLOCK_K_MAX = 8`) |
| `{fp32, fp32_dest_acc_en=False}` is an EXCLUSION | ✓ |
| fp32 DEST halves the DEST budget (`dest_limit` 4 / 8) | ✓ |
| Arbitrary M / N / K with bounded L1; no OOM on INPUTS / API_INPUTS / LOOSE_CASES | ✓ (0 OOM cells) |
| Deterministic K accumulation | ✓ |
| Transposes, activations, shared A, K padding | not yet in SUPPORTED. The rules re-arm in Refinements 4 / 5. |

## Registry Conformance
- `INPUT_TAGGERS` (`alignment`, `weight_batch`, both `(inputs, axes)`), `SUPPORTED` (every TARGET axis), `EXCLUSIONS` and `validate()` (SUPPORTED, then EXCLUSIONS, both `NotImplementedError` subclasses) are present and wired.
- The entry point runs the prompt's validation order: contract `ValueError`s, then `validate()`, then the regime layout gates.
- The op file does **not** declare `INVALID`.
- `_classify_placement` / `_classify_output_placement` / `_logical_shape` mirror `eval/golden_tests/g1_matmul/axes.py`.
- No XPASS evidence, so SUPPORTED needed no auto-fix (0 `xpass_drift`).
- **INVALID audit** (`feature_spec.py`): `INVALID = []`. Correct: TILE is the only layout, so the canonical bf8b + ROW_MAJOR entry is vacuous. There are no cross-tensor couplings, and the op is not norm-like. Every not-needed cell is an op-side EXCLUSION. No change requested.

## L1 Ledger Audit
- **Ledger currency.**
  - Code CBs 0, 1, 5, 6, 7, 16, 17, 24 each have a row, and the size expressions match `create_*_program_descriptor`.
  - Fixed: the `cb_act_transposed` (8) row was presented as live, but it is not allocated in Phase 0. It is now marked *planned* (lands with Refinement 4, which must add the `TA` term to `_footprint`).
  - Fixed: the symbol table omitted three depth rules. R1e's one-shot B multicast (`depth_weight` 1), R4's `ds_weight_depth` (`DS_DEPTH_WEIGHT` when it fits) and R3's `BS_A_ONE_SHOT` resident `depth_act` (off, predicate-guarded) are now listed.
- **Capacity vs live set.**
  - Over: none. `cb_partials` is exactly one block (a mechanism cap). `cb_output_tiles` is `DEPTH_OUT · write_batch · sb_h · block_n` (two row groups). The staging CBs are one K-block each, justified (seed Refinement 16).
  - Under: none. Every CB that spans m / n / k scales with `block_m` / `block_n` / `block_k`.
- **Page format vs DEST width.** `cb_partials` is Float32 iff `fp32_dest_acc_en`, else Float16_b. No Float32 page under 16-bit DEST, and no 16-bit page under fp32 DEST.
- **Disjoint lifetime.** Every pair has a stated reason: concurrent matmul operands, partials live with the output on the last K-block, staging vs ring slot pipelining.
- **Bounds / closed form.** `F(block_m, block_n, block_k)` is closed-form, and every non-block symbol has a bound and predicate. Shard-backed CBs add 0 bytes (the tensors are subtracted from `l1_cb_budget`).
- **Data-movement budget.** Present and consistent with the built split: R1 re-reads (`grid_n'·nb_n` for A, `grid_m'·nb_m` for B) are counted, and R1a / R1b / R1e multicast deltas are stated. The cheapest-traffic split is implemented (R1a / R1b / R1e). R1c (split K) and R1f / R1g are `deferred` with positive reasons: R1f is now Refinement 3's experiment.
- **Block-size defaults.** Held: interleaved spreads the split over the grid, then takes the coarsest block (S1). Sharded takes the whole shard. Departures come from measured seed knobs (`DEST16_BLOCK_K_MAX`, `RESIDENT_SPLIT_BLOCKS`, `SINGLE_WALK_K_BLOCKS`), each with its measurement in the descriptor comments.
- **Per-core footprint:**
  `F = depth_act·bm·bk·a + depth_weight·bk·bn·b + TA·bm·bk·t + SL·(bm·bk·a + bk·bn·b) + P·bm·bn·p + O·DEPTH_OUT·write_batch·sb_h·bn·o`
  - A terms scale with (m, k), B with (k, n), partials with (m, n) and the output stream with n.
  - `depth_*` scales the operand terms; `write_batch` scales the output term.
- **Filing.** Nothing larger remained, so no refinement entry carries ledger work except the `cb_act_transposed` fold-in in Refinement 4.

## Precision Baseline

`tests/ttnn/unit_tests/operations/g1_matmul/test_g1_matmul_precision_baseline.py`: 4 shapes × 4 precision cells, 16/16 pass. randn A, B / √K. The reference is fp32 torch on the stored (quantized) operands. PCC uses `comp_pcc`, rel-RMS = RMS error / std(ref), and the ratio is got/true over elements with |ref| > 0.1·std.

| Shape | Cell | PCC | Max Abs Err | Mean Abs Err | Rel RMS | ratio median [p5, p95] |
|---|---|---|---|---|---|---|
| 32×32×32 | bf16·bf16, fp32 DEST, HiFi4 | 0.9999986 | 0.0084 | 0.0012 | 0.0017 | 1.0000 [0.997, 1.003] |
| 32×32×32 | bf8b·bf8b, 16b DEST, HiFi4 | 0.9999693 | 0.0319 | 0.0079 | 0.0098 | 1.0068 [0.982, 1.039] |
| 32×32×32 | fp32·bf16, fp32 DEST, HiFi4 | 0.9999999 | 0.0020 | 0.0004 | 0.0005 | 0.9997 [0.998, 1.001] |
| 32×32×32 | bf8b·bf8b, 16b DEST, LoFi | 0.9998786 | 0.0726 | 0.0134 | 0.0169 | 0.9941 [0.941, 1.052] |
| 384×1536×1024 | bf16·bf16, fp32 DEST, HiFi4 | 0.9999985 | 0.0152 | 0.0012 | 0.0017 | 0.9997 [0.997, 1.003] |
| 384×1536×1024 | bf8b·bf8b, 16b DEST, HiFi4 | 0.9999379 | 0.0773 | 0.0120 | 0.0152 | 1.0107 [0.970, 1.056] |
| 384×1536×1024 | fp32·bf16, fp32 DEST, HiFi4 | 0.9999999 | 0.0049 | 0.0006 | 0.0008 | 0.9994 [0.998, 1.001] |
| 384×1536×1024 | bf8b·bf8b, 16b DEST, LoFi | 0.9998428 | 0.1097 | 0.0142 | 0.0179 | 1.0000 [0.937, 1.067] |
| 64×8192×256 | bf16·bf16, fp32 DEST, HiFi4 | 0.9999985 | 0.0095 | 0.0012 | 0.0017 | 0.9998 [0.997, 1.003] |
| 64×8192×256 | bf8b·bf8b, 16b DEST, HiFi4 | 0.9999017 | 0.0947 | 0.0163 | 0.0209 | 1.0151 [0.965, 1.072] |
| 64×8192×256 | fp32·bf16, fp32 DEST, HiFi4 | 0.9999999 | 0.0036 | 0.0006 | 0.0008 | 0.9994 [0.998, 1.001] |
| 64×8192×256 | bf8b·bf8b, 16b DEST, LoFi | 0.9998300 | 0.0908 | 0.0150 | 0.0191 | 0.9988 [0.933, 1.068] |
| 8×512×128×1024 (H pass, R1d) | bf16·bf16, fp32 DEST, HiFi4 | 0.9999986 | 0.0161 | 0.0012 | 0.0017 | 1.0000 [0.997, 1.003] |
| 8×512×128×1024 | bf8b·bf8b, 16b DEST, HiFi4 | 0.9999569 | 0.0982 | 0.0097 | 0.0125 | 1.0092 [0.980, 1.044] |
| 8×512×128×1024 | fp32·bf16, fp32 DEST, HiFi4 | 0.9999999 | 0.0036 | 0.0004 | 0.0005 | 0.9997 [0.998, 1.001] |
| 8×512×128×1024 | bf8b·bf8b, 16b DEST, LoFi | 0.9998751 | 0.1293 | 0.0135 | 0.0172 | 0.9941 [0.936, 1.056] |

ULP p99 is 4–5 for bf16 outputs. For bfp8 / fp32 outputs the ULP metric is not meaningful (block exponent; fp32 ULP is tiny).

**Assessment.**
- **fp32 DEST is centred and tight:** rel-RMS ≤ 0.0017 (bf16 out) and ≤ 0.0008 (fp32 A). PCC is flat in K: there is no growth from 32 to 8192.
- **The 16-bit DEST cells show a small positive got/true median shift (+0.5–1.5%) that grows with K.**
  - *Scale-vs-precision triage:* this is **not** a scale bug. The spread is broad (p5–p95 ≈ 0.96–1.07), not a tight cluster.
  - A probe on the same operands with only the DEST width and output dtype varied shows the cause:
    - fp32 DEST gives median 0.9997–1.0000 for bf16 / fp32 / bfp8 outputs.
    - 16-bit DEST gives 1.005 at K = 1536 and 1.0085 at K = 8192 even for a **fp32 output**.
    - Host bfp8 quantization of the reference is centred (1.0000).
  - The bias is the rounding of the bf16 datapath: the in-DEST K chain (≤ 8 tiles) plus the Float16_b packer-L1 partials.
  - rel-RMS stays at 0.010–0.021, inside the stock-calibrated gates. helpers.py records stock at 0.0176 for bf8b with 16-bit DEST and the gate at 0.09.

**Recommended tolerances:** the defaults hold (`helpers.TOLERANCES` / `LOW_FIDELITY_TOLERANCES`). The worst bf8b / 16-bit-DEST cell measured 0.0209 against a 0.09 limit, and the worst fp32-DEST bf16 cell 0.0017 against 0.01.

## Verifier CLI Summary (final golden run, `generated/g1_matmul_verify/golden2`)
- supported_pass: **644**
- xfail_expected: **1581**: every one is a TARGET value outside SUPPORTED (queued in Refinements 1, 2, 4 and 5) or a permanent EXCLUSION (fp32 with 16-bit DEST: 120; dram_sharded × batched B: 15).
- invalid_skipped: 0 (`INVALID = []`)
- supported_fail: **2**, both harness artifacts. They pass standalone (`scripts/run_safe_pytest.sh` on the two node ids: 2 passed), so they are not op failures:
  - `test_translated.py::test_matmul_same_shape_but_invalid`: g1_matmul correctly raises `ValueError` (K mismatch), and the test passes standalone. Under the eval runner, the L1-profiling wrapper raises `L1ProfilingError: peak_total=0` because a refused call allocates nothing. The seed's Phase 0 hit the same false negative.
  - `test_translated.py::test_matmul_cache_miss_different_shape`: it passes standalone (N=192 and N=256 each add one cache entry). In the full run, the module-scoped device's program cache already holds both programs: four earlier translated tests (`TestAutoConfig_test_basic_matmul`, `TestReuse_*`, `test_matmul_cache_reuse_same_config`) run the same 1×1×128×256 A shape. So "added 0" is test ordering, not a missing cache key.
- supported_marked_xfail: **174**. These are SUPPORTED-axis cells refused at runtime by the regime layout gates (support refusals, not errors):
  - 172: `dram_sharded builds its own output shard spec`. These are translated DRAM-sharded tests that pass an explicit output shard spec different from R4's.
  - 2: COL_MAJOR block-sharded A.
  - Both are capability gaps (the prompt requires writing exactly the requested spec) and are named in **Refinement 2**'s Done-when.
- xpass_drift: **0**
- xfail_wrong_mode: **0**
- no_axes_found: 59 (regression / numerics tests and translated contract tests that never reach a classified call; they all pass)

**Performance at Phase 0** (golden `device_kernel_ns`, Blackhole):

| Loose case | Device time | Roofline | Stock | × roofline |
|---|---|---|---|---|
| **H pass** bf8b LoFi, B L1 (PERF FOCUS 1) | 65.3–66.2 µs (64 cores) | 43.5 µs | 123.0 µs | 1.50 |
| **W pass** bf8b LoFi, A + out L1 (PERF FOCUS 2) | 10.6–10.7 µs (110 cores) | 5.04 µs | 15.4 µs | 2.11 |
| H pass bf8b, B + out L1 | 36.9 µs | 10.1 µs | — | 3.66 |
| H pass bf8b, 19 ch | 48.6–49.2 µs | 31.6 µs | — | 1.56 |
| W pass bf16 HiFi2 | 39.1–39.6 µs | 23.9 µs | — | 1.66 |
| H pass bf16 HiFi2 / B L1 | 132–135 / 123–124 µs | 100.1 / 81.9 µs | — | 1.35 / 1.51 |

## Recommendations
- **Queue** (`op_requirements.md`):
  1. width_sharded (R4w).
  2. Output placements, every requested shard spec and COL_MAJOR block shards (clears the 174 `supported_marked_xfail`).
  3. **perf**: H pass.
  4. Transposes, shared A, non-aligned K / N.
  5. Activations and fp32 B.
  6. **perf**: W pass.
  7. **perf**: H pass round 2.

  The PERF FOCUS contracts are already fully supported, so the generality work is ordered hardest-first.
- **TARGET − SUPPORTED coverage.** Every missing `(axis, value)` is in a refinement:
  - weight_dtype fp32 → R5
  - placement width_sharded → R1
  - transpose_a / transpose_b True → R4
  - activation relu / silu / gelu → R5
  - alignment k / n non-aligned → R4
  - weight_batch batched_shared_a → R4
  - output_placement interleaved / sharded → R2

  No omissions; there are no INVALID entries.
- **Precision (no lever in scope).** The 16-bit-DEST rounding bias (+0.5–1.5% median, growing with K) could shrink with Float32 `cb_partials` under 16-bit DEST. Packer-L1 accumulation adds at the page format, so this is a mechanism reason, not an "over" page. Seed Refinement 1 measured rel-RMS 0.019 → 0.0145 at K = 16k for +2× partials L1. That is worth re-measuring only if a model call ever approaches the bf16 / 16-bit gate (0.075). Today's worst is 0.021.
- **Harness.** The two remaining `supported_fail` rows are eval-harness artifacts: L1 profiling on a refused call, and a program-cache assertion under a module-scoped device. They are reported here, not silenced. The test files are read-only for agents.
- **L1 pressure.** No OOM, and the L1 solve bounds every regime. The new paths in Refinements 1, 2 and 4 must price their CBs in `_footprint` (R4w's worker rings, routed sinks on sharded regimes, `cb_act_transposed`).
