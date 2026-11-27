# Verification Report: g1_linear

Phase 0 verification, 2026-11-27, Blackhole p300c (11×10 = 110-core grid, 8 DRAM banks). Op state reviewed: the
implementer's commits `d4da9a35e50`..`abcfd674635` on top of the genify_matmul seed.

## Code Review

### Fixed in place

1. **Under-filled grid on small-K weight-streaming shapes (design conformance: "fill the machine").**
   - **What was wrong.** `uses_act_stream()` (the R1b / R1b-bank predicate) required an A K-block ≥ 32 KB
     (`ACT_STREAM_MIN_KBLOCK_BYTES`). A bf16 A with M ≤ 1 tile and K ≤ 15 tiles never reaches that. Those shapes
     fell back to plain R1, which the split cost model put on 16–28 cores.
   - **Visible symptom.** FLUX.2 guidance linear_1 (`(1, 256) × (256, 6144)`, bf16, HiFi2), a LOOSE_CASE, ran at
     14.5 µs on 24 cores. That is *slower* than stock `ttnn.linear` (10.8 µs). Its fp32 twin (timestep linear_1)
     doubles the A K-block bytes, passed the gate, and ran at 9.8 µs on 110 cores.
   - **Fix.** The gate is relaxed to 16 KB (`ACT_STREAM_WIDE_MIN_KBLOCK_BYTES`) when the split spans
     ≥ 48 cores (`ACT_STREAM_WIDE_MIN_CORES`). Narrow splits keep the 32 KB gate. The split cost model still picks
     the winner among the candidates.
   - **Measurement** (device kernel ns, `--profile`, best of the warm calls, base vs new):
     - 56 shapes: 50 whose plan the relaxed gate changes, sampled from a 1800-config sweep (M 1–128,
       K 128–1024, N 512–8192, A ∈ {bf16, bf8b, fp32}, B ∈ {bf16, bf4b}), plus 6 guard shapes.
     - Changed plans: geomean **0.74×**, best 0.51×. FLUX guidance linear_1: 14.4 → 9.5 µs (24 → 110 cores).
     - No regression above +1.8% (noise). Unchanged plans: ±1%.
     - First attempt: relaxing the gate unconditionally gave the same wins, but 9 cases got 6–41% slower, every
       one a flat R1b split on ≤ 16 cores. The core floor removes exactly those.
   - **Golden suite before → after:** geomean device time 0.98×. The plan-changed cells are 0.61–0.68×. Every
     other cell moved by at most +5% on 3–5 µs cells; the same path also measured ±1% under `--profile` (noise).
   - **Bookkeeping.** `op_design.md` (R1b row) was updated. A regime pin (`flux_guidance_l1`) was added to
     `test_g1_linear_regimes.py`.
2. **DRY: R4 operand-ring depths were not a single source of truth.**
   - **What was wrong.** `create_dram_sharded_program_descriptor` sized `cb_act_tiles` and passed the reader /
     writer CT args with the literal `DEPTH_ACT`. It kept the B ring depth in a local `depth_weight` variable,
     while `Blocking.depth_weight` stayed at the default.
   - **Why it matters.** The R1 path reads `blk.depth_act` / `blk.depth_weight`. A refinement that turns the R4
     depth knob would have changed one site and not the others.
   - **Fix.** `ds_weight_depth()` now lands on the `Blocking` (`replace(blk, depth_weight=...)`). Every R4 CB size
     and CT arg reads `blk.depth_act` / `blk.depth_weight`. Values are unchanged (2 / 2), so the output is
     bit-identical.

### Reviewed, no change needed
- **Helper usage.**
  - Compute uses `compute_kernel_lib::matmul_block` + `add_bias_bcast_rows`.
  - Two raw-LLK K-walks (`kw::matmul_accumulate_interm`, `none_raw_walk`) are documented, measured bypasses
    (seed Perf 1 / t2: 466 → 441 µs, 404 → 379 µs). They are kept, as the design specifies.
  - Every multicast goes through `McastArgs` / `ttnn.Mcast`. No raw `noc_semaphore_*` or
    `noc_async_write_multicast` remains in the kernels.
- **API hygiene.**
  - `void kernel_main()` everywhere.
  - `api/dataflow/dataflow_api.h` includes.
  - `TensorAccessor` for every interleaved and sharded access; no `InterleavedAddrGen`.
- **CB sync.** Push / wait counts are balanced per regime. The retained-operand pops on residency walks are
  done by the caller, as the helper's `WaitAndRetainOnLastBlock` contract requires. Every regime runs clean under
  `--dev` (watcher, NoC sanitizer, LLK asserts): 136 / 136 unit tests.
- **Blocking-model fidelity.**
  - Every block knob (`block_*`, `depth_*`, `num_k_blocks`, `sb_*`, `write_batch`, grid / injectors) is computed
    once on the host (`Blocking`, `GridChoice`, `DramShardedTopology`). It reaches the kernels as CT/RT args, and
    kernel loops run over those trip counts.
  - No CB scales unconditionally with a whole-op dimension. The one tensor-sized CB, R1e's resident B, is
    predicate-guarded (`r1_b_mcast`) with a streaming fallback.
  - No per-tile handshake at a block-operation boundary:
    - the reader and the injectors move whole K-blocks (bank runs coalesced);
    - the writer drains row groups;
    - compute runs one helper / raw walk per block.
- **Sharded consumption (R4).**
  - A is read where it lives: rotating senders are A's own shard cores.
  - The output is packed into the output's own L1 shard (`cb_descriptor_from_sharded_tensor`) when the op owns
    the spec and C = 1. Otherwise it is written through the output's sharded accessor to the owning core: a
    genuine cross-core write, not a local re-read.
- **Entry-point order.** The contract `ValueError` checks run *before* `validate()`, so `validate()` is not
  literally the first line. The task prompt's Validation section mandates this order (a wrong-width bias must be
  a `ValueError`, not a refusal). Kept.

### Prompt rules (eval/prompts/g1_linear.txt `## Rules`)

| Rule | Status |
|---|---|
| MUST pick the split / blocking / data movement itself; `program_config` / `core_grid` not inputs | ✓ (`test_perf_hints_ignored`, `test_dram_sharded_ignores_program_config`) |
| MUST derive the grid / banks from the device | ✓ (`compute_with_storage_grid_size`, `dram_grid_size`, optimal bank→worker map) |
| dram_sharded: MUST read A where it lives; output on own spec / exactly the requested spec | ✓ |
| fp32 × `fp32_dest_acc_en=False` MUST be an op-side EXCLUSION | ✓ |
| Subblocks sized against DEST (4 tiles fp32 DEST, 8 for 16-bit) | ✓ (`choose_subblock`, `dest_limit`) |
| Per-core L1 bounded; no OOM on INPUTS / LOOSE_CASES | ✓ (S1–S3 solve; budget from the lowest allocated L1 block). 0 OOM. |
| Bit-identical repeats (no timing-dependent K combine) | ✓ (`test_repeated_calls_bit_identical`; K is never split across cores) |
| Bias / activation in-kernel, before the pack; exact erf GELU | bias ✓; activations not yet in SUPPORTED (Refinement 2) |
| Transposes read in transposed order in-kernel | not yet in SUPPORTED (Refinement 1) |
| Higher-rank bias: only the logical shape gains 1s | ✓ (`test_bias_ranks`) |
| *prefer*: bank-adjacent workers read each bank's weight shard | ✓ (R4 home-row segments) |

## Registry Conformance
- `INPUT_TAGGERS` (`transpose`, `alignment`, `weight_batch`): all take `(inputs, axes)`. Alignment is tagged on the
  logical (transposed) M / K / N.
- `SUPPORTED` declares every TARGET axis. `EXCLUSIONS` holds two cell dicts. `validate()` checks SUPPORTED per
  axis and then EXCLUSIONS, raising `UnsupportedAxisValue` / `ExcludedCell`.
- The op file does **not** declare `INVALID`.
- No SUPPORTED auto-fixes were needed: 0 `xpass_drift`.
- **INVALID audit** (`feature_spec.py`): `{placement: dram_sharded, transpose: a}` and
  `{placement: dram_sharded, transpose: b}`.
  - Both are structural: the dram_sharded placement is defined on untransposed storage. A width shard of a
    transposed operand would split M (A) or K (B).
  - They are not "kernel doesn't support it yet" entries.
  - `placement` describes A and B together, so coupling it with an A- or B-side transpose is not a cross-tensor
    authoring mistake.
  - TARGET's `layout` is TILE only, so the canonical bf8b + ROW_MAJOR entry is moot.
  - Not a norm-like op, so no weight-canonicalization cells apply.
  - No change requested.

## L1 Ledger Audit
- **Ledger currency.**
  - Every declared CB has a row: 0, 1, 2, 6, 7, 16, 17, 24. Row 8 (`cb_act_transposed`) is design-only until
    Refinement 1, and is marked "allocated iff transpose_a".
  - Size expressions match the code, including R1e's `+ row_tail` on `cb_weight_tiles`, the `write_batch` factor
    on `cb_output_tiles`, and `cb_partials` = exactly `block_m·block_n`.
- **Capacity vs live set.**
  - *Over*: none. Capacity above the live set is the pipeline depth on the operand rings and `depth_out`, each
    justified.
  - *Under*: none. `cb_partials` spans m, n and scales with both. The rings span m·k / k·n and scale with them.
- **Page format vs DEST.** `cb_partials` is Float32 iff `fp32_dest_acc_en`, else Float16_b: right in both
  directions. No other compute → compute CB carries a wider page than DEST.
- **Disjoint lifetimes.** Every row has a concrete "Shares with / why not". The staging CBs (6, 7) are private by
  the lockstep landing-zone argument.
- **Bounds.** Every `tensor_*` dimension in a capacity is the predicate-guarded R1e resident B (falls back to
  streaming). The budget is closed-form (`l1_cb_budget`, which deducts L1-resident tensors and fragmentation).
- **Data-movement budget.**
  - Present for both PERF FOCUS shapes and the general R1 / R1a family. Each is consistent with the implemented
    split: R1b-bank crosses DRAM once per tensor, R4 is bank-local.
  - The cheapest-traffic alternative (R1c split-K) is a `deferred` regime row with a positive reason: B is the
    binding stream, and split-K adds 4.5 MB of NoC partials for no DRAM saving.
- **Block-size defaults.**
  - Interleaved: spread over the full grid, then the coarsest block that fits (S1 whole region,
    `block_k = K`). The finer `SINGLE_WALK_K_BLOCKS = 2` default is justified by measurement in the ledger and
    design (overlap with depth-2 rings).
  - R4: the whole A shard per round (`s = 1`), split only for L1 or the 16-bit-DEST chain cap.
- **Per-core footprint.**
  `F = depth_act·bm·bk·a + depth_weight·bk·bn·b + P·bm·bn·p + O·depth_out·write_batch·sb_h·bn·o + has_bias·bn·r
  (+ split-line staging bm·bk·a + bk·bn·b)`.
  - Operand rings scale with `block_k` and the depth knobs.
  - `cb_partials` scales with the output block.
  - The output CB scales with `block_n` and `sb_h`.
  - `transpose_a` will add `bm·bk·t` (Refinement 1).
- **Finding** (fixed, see Code Review 2): the R4 B ring depth lived outside `Blocking`. No ledger findings were
  folded into a refinement.

## Precision Baseline

`tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_precision_baseline.py`.
- The reference uses the operands as stored (bfp quantization applied), in fp32.
- Relative RMS = RMS error / reference std.
- ULP is measured at the output dtype.
- Ratio = got / true over |ref| > 1e-3·max, reported as (median, p5, p95).

| Shape (regime) | A × B, fidelity, DEST | PCC | Max Abs Err | Mean Abs Err | Rel RMS | ULP p99 | Ratio median (p5, p95) |
|---|---|---|---|---|---|---|---|
| (1,1,32,32)×(32,32) | bf16×bf16, HiFi4, fp32 | 0.9999986 | 0.0084 | 0.0012 | 0.0017 | 4.6 | 1.0000 (0.997, 1.003) |
| (1,384,1024)×(1024,1024) (R1a) | bf16×bf16, HiFi4, fp32 | 0.9999985 | 0.0169 | 0.0012 | 0.0017 | 4.1 | 0.9997 (0.996, 1.003) |
| same + row bias | bf16×bf16 (+bf16 bias), HiFi4, fp32 | 0.9999986 | 0.0167 | 0.0016 | 0.0017 | 3.3 | 1.0002 (0.997, 1.003) |
| (1,256,2048)×(2048,1024) | bf8b×bf8b, HiFi4, **16-bit DEST** | 0.99992 | 0.111 | 0.0149 | 0.019 | 155 | 1.015 (0.951, 1.088) |
| (1,256)×(256,6144) FLUX timestep (R1b-bank) | fp32×bf16, HiFi2, fp32 | 0.999994 | 0.022 | 0.0048 | 0.0064 | n/m¹ | 0.995 (0.973, 1.016) |
| (1,128,5120)×(5120,8704) PERF FOCUS 1, A in L1 (R1b-bank) | bf16×bfp4, LoFi, fp32 | 0.999994 | 0.032 | 0.0035 | 0.0046 | 34 | 0.997 (0.979, 1.015) |
| (1,1,1,4352)×(4352,5120) PERF FOCUS 2 (R4) | bf16×bfp4, LoFi, fp32 | 0.999994 | 0.019 | 0.0036 | 0.0047 | 38 | 0.997 (0.979, 1.014) |

¹ fp32-output ULPs under HiFi2 (truncated operands) are not meaningful: millions of fp32 ULPs is just the
fidelity's operand truncation.

**Assessment.**
- HiFi4 + fp32 DEST is at bf16 output rounding (ULP p99 3–5, rel RMS 0.0017).
- LoFi / HiFi2 cells are bounded by operand truncation (rel RMS 0.005–0.006), the same as stock's 0.0046 / 0.0065
  on the model calls.
- The bf8b 16-bit-DEST cell is the loosest (rel RMS 0.019). It writes a bf8b output, and K accumulates across
  K-blocks in a Float16_b `cb_partials`, still well inside its 0.4 limit.
- No scale bug anywhere: every ratio median is within 1.5% of 1.0 with a broad spread.
- The 22 golden LOOSE_CASES all measure PCC ≥ 0.999994, rel RMS 0.0045–0.0067.

**Recommended tolerances.** Defaults hold: `helpers.TOLERANCES` / `LOW_FIDELITY_TOLERANCES` pass with ≥ 3× margin
on every measured cell.

## Verifier CLI Summary

Golden suite after the fixes (`eval/eval_test_runner.sh eval/golden_tests/g1_linear/`): 422 passed, 0 failed,
305 skipped, 0 hangs, out of 2238. `python3 -m eval.verify_supported` gives:

- supported_pass: 403. This includes all 22 LOOSE_CASES and 111 translated stock-test cells.
- xfail_expected: 1511.
  - activation ∈ {relu, silu, gelu} → Refinement 2.
  - transpose ∈ {a, b} → Refinement 1.
  - `{dram_sharded, batched}` EXCLUSION → Refinement 1.
  - `{fp32, fp32_dest_acc_en=False}` EXCLUSION: permanent by the prompt's MUST rule (see Omissions below).
- invalid_skipped: 288 (dram_sharded × transpose).
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 36. These are `test_regression.py` numerics tests, all passed.
- The other 17 skips are `test_translated.py` cases the translator itself skips: 9 Wormhole-only shapes, and
  8 dram_sharded multishard cases marked "in1 CB alone exceeds the L1 budget; the model-side width rules never
  pick this".

Unit tests: `tests/ttnn/unit_tests/operations/g1_linear/` 136 / 136 under `--dev`. That is 109 acceptance tests,
13 regime pins, 7 precision baseline and 7 perf probe.

### LOOSE_CASES after the fixes (device kernel µs, one golden run)

| Call | Placement | A | g1_linear | cores | stock | roofline | ×roofline |
|---|---|---|---|---|---|---|---|
| **PERF FOCUS 1** prefill gate_up 128×5120×8704, A L1 | interleaved | bf16 | 72.2 | 110 | 105.4 | 59.2 | 1.22 |
| **PERF FOCUS 2** decode down 1×4352×5120 | dram_sharded | bf16 | 29.0 | 100 | 36.9 | 27.2 | 1.07 |
| decode GDN in_proj 1×5120×4608 | dram_sharded | bf16 | 29.6 | 91 | 37.5 | 28.8 | 1.03 |
| decode qkvg 1×5120×3584 | dram_sharded | bf16 | 23.6 | 100 | 29.2 | 22.4 | 1.05 |
| decode out_proj 1×1536×5120 | dram_sharded | bf16 | 11.1 | 110 | 15.3 | 9.6 | 1.15 |
| decode gate_up 1×5120×9216 | dram_sharded | bf16 | 55.1 | 94 | 63.3 | 57.6 | 0.96 |
| decode LM head 1×5120×16384 | dram_sharded | bf16 | 101.5 | 90 | 127.0 | 102.4 | 0.99 |
| decode LM head last 1×5120×12928 | dram_sharded | bf16 | 82.5 | 90 | 104.5 | 80.8 | 1.02 |
| decode gate_up b32 | dram_sharded | bf16 | 55.2 | 94 | 64.0 | 57.6 | 0.96 |
| decode down b32 | dram_sharded | bf16 | 29.8 | 100 | 36.5 | 27.2 | 1.10 |
| decode out_proj b16 | dram_sharded | bf16 | 11.0 | 110 | 15.0 | 9.6 | 1.15 |
| prefill GDN in_proj 128×5120×4160, A L1 | interleaved | bf16 | 49.9 | 110 | 63.6 | 28.3 | 1.76 |
| prefill GDN out_proj 128×1536×5120, A L1 | interleaved | bf16 | 20.1 | 110 | 27.3 | 12.4 | 1.61 |
| prefill MLP down 128×4352×5120, A L1 | interleaved | bf16 | 41.7 | 110 | 58.6 | 30.0 | 1.39 |
| prefill qkvg 128×5120×3584 | interleaved | bf16 | 45.6 | 110 | 52.9 | 27.2 | 1.67 |
| prefill o_proj 128×1536×5120 | interleaved | bf16 | 19.3 | 110 | 25.5 | 13.3 | 1.45 |
| prefill gate_up 128×5120×8704, A DRAM | interleaved | bf16 | 73.8 | 110 | 112.6 | 62.1 | 1.19 |
| prefill down 128×4352×5120, A DRAM | interleaved | bf16 | 44.6 | 110 | 58.6 | 32.5 | 1.37 |
| FLUX timestep linear_1 1×256×6144 | interleaved | fp32 | 9.8 | 110 | 12.8 | 8.6 | 1.14 |
| FLUX timestep linear_2 1×6144×6144 | interleaved | fp32 | 173.0 | 110 | 196.2 | 167.3 | 1.03 |
| FLUX guidance linear_1 1×256×6144 | interleaved | bf16 | **8.8** (was 14.5) | 110 (was 24) | 10.8 | 7.7 | 1.14 |
| FLUX guidance linear_2 1×6144×6144 | interleaved | bf16 | 175.1 | 110 | 192.7 | 165.5 | 1.06 |

Every model call now beats stock. The decode family sits at 0.96–1.15× roofline. The M = 128 prefill family sits
at 1.2–1.76× and is the remaining headroom (Refinements 3 and 5).

## Omissions (TARGET cells with no refinement, and why)
- **`{dtype: float32, fp32_dest_acc_en: False}` (EXCLUSION).** Permanent. The prompt's Rules say this MUST be an
  op-side EXCLUSION (precision convention: an fp32 activation through a 16-bit DEST truncates to bf16 at every
  pack). `feature_spec.py`'s TARGET comment says the same. It covers 288 xfail cells, counting the
  activation / transpose crosses.

## Recommendations
- **Queue.** Transposes + the dram_sharded batched weight (R1), activations (R2), then perf on the two PERF FOCUS
  shapes (R3–R5). See `op_requirements.md`.
- **Activation cells and the raw walks.** `NONE_RAW_WALK` is gated to `activation == none`. A no-bias activation
  therefore falls back to the helper's `Out` walk on the multi-K-block splits where the raw walk was measured
  faster. Refinement 2 should check that this fallback does not cost those splits much: the raw walk's
  streamed identity copy is a natural spot for the packer-side activation.
- **R1c split-K.** It stays deferred, with a positive reason. Its only beneficiary is the deep-K,
  few-output-tile shape (`test_regression.py`, K = 16384). It passes, and no model call reaches it.
- **Seed knobs left parked.** `R1_B_DISTRIBUTED = False`, `SUBBLOCK_MIN_UNPACK = False` and `L1_RESERVE_BYTES = 0`
  are measured-and-parked alternatives with their reasons in-line. They are left as is (removing them is churn
  with no cell to move).
- **Small dram_sharded shapes the translator skips** ("in1 CB alone exceeds the L1 budget"). These are stock-test
  shapes where one bank's B slice per K-block cannot fit beside the A shard. They are outside every model call
  and every golden INPUT. If they ever become a target, the R4 B ring would need `block_k` below the A shard's K
  (s > 1 with `block_m > 1`, now blocked by the A K-block contiguity cap).
