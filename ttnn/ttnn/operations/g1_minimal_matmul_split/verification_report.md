# Verification Report: g1_minimal_matmul_split

Verifier pass on Phase 0 (the genify_matmul seed adapted to the minimal_matmul_split API). Blackhole p300c,
11 × 10 = 110-core grid, 8 DRAM banks. Results directory: `/tmp/g1mms_verify/golden2`. A compact
`verifier_report.json` is next to this file: the summary plus test ids per category; the full per-cell report is
over the repo's 500 KB file limit.

## Code Review

**Fixed in place**
- **DRY: host knobs restated as kernel literals.** `kernels/tail_split.hpp` defaulted `TAIL_NC_PCT` to 50 while the
  host knob `TAIL_NC_PCT` is 36, so the two had already drifted. The reader and writer each also restated
  `GM_LINE_WINDOW = 2` / `GM_LINE_STARTUP = 1`, copies of `R1A_LINE_WINDOW` / `R1A_LINE_STARTUP_SHARE`.
  - The host knob is now the only source. The host passes `GM_LINE_WINDOW` / `GM_LINE_STARTUP` to every reader and
    the writer: the line stream is instantiated, inactive, on every regime.
  - The kernels `#error` when a required value is missing. `TAIL_NC_PCT` errors when `TAIL_SPLIT_MODE` is set
    without it.
  - No behaviour change: the active paths always got the host value. Acceptance 84/84, golden suite unchanged, and
    LOOSE_CASES device time within noise (1105.2 / 283.5 / 948.7 / 1436.2 / 189.8 µs vs 1105.7 / 289.8 / 949.4 /
    1438.5 / 188.6 before).
- **L1 ledger currency** (see the L1 Ledger Audit below): the `cb_weight_tiles` R1e row and the `cb_output_tiles`
  write-batch term now match the allocation code.

**Reviewed, no change needed**
- **Kernel hygiene.** Every kernel uses `void kernel_main()` and `api/...` include paths. The kernels use
  `TensorAccessor` throughout, never `InterleavedAddrGen`.
- **CB sync.** The per-K-block reserve/push in reader and writer matches the helper's / raw walk's wait/pop. The
  bias row is pushed once per block and waited / popped once per block. The swiglu exchange is ordered by
  `cb_xchg_token` / `cb_xchg` credit.
- **Helper usage**, all justified by measurement in the kernel headers:
  - `matmul_block` for the helper walk;
  - `add_bias_bcast_rows` for the bias;
  - `eltwise_chain` with a kernel-local `SwiGluMul` element on the chain's BinaryOp extension point;
  - every multicast (R1a lines, R1b A broadcast, R1e B multicast) through `ttnn.Mcast` + `McastArgs`;
  - raw LLK only where a measured win is documented: the raw K-walk `kw::matmul_accumulate_interm`, and the
    SFPLOADMACRO SwiGLU.
  - The only raw semaphores are point-to-point: the swiglu exchange READY / DATA, and the tail-split mailbox
    used as local words. No helper covers those.
- **Design conformance.** The algorithm, regimes (R1 / R1a / R1b / R1b-bank / R1e), RISC ownership and inter-core
  contracts all match `op_design.md`.
  - Every model call runs on 110 cores except the VAE QKV (72 cores, R1a 9 × 8). The design leaves that choice to
    the cost model ("if the cost model ranks it first") and lamp L7 names it as the open measurement. This is not a
    contract violation, but it is idle silicon on a non-flagged shape: see Recommendations.
- **Blocking-model fidelity.** `block_m/n/k`, `num_k_blocks`, `last_block_k_tiles`, depths, `write_batch` and
  `sb_h/sb_w` are solved once on the host (`choose_blocking`). They go to the kernels as CT args, and every CB page
  count derives from them.
  - No CB scales unconditionally with a whole-op dimension. R1e's resident B is predicate-guarded: `weight_resident`
    only when it fits, with a streaming fallback.
  - The per-core loop runs whole blocks; the default is the whole region, shrunk only by the L1 solve.
  - **Expression check:** reader and writer synchronize per K-block / per row-group batch, never per tile. The
    per-tile loops live inside one block-scoped issue phase with a single barrier.
- **Prompt rules.** Every MUST is honoured: `config` is never read; the grid comes from
  `compute_with_storage_grid_size()` and the DRAM banks from the allocator view plus the optimal-worker map; chunks
  are written straight into their own tensors; `memory_config=None` follows A; L1 is bounded by the solve;
  determinism holds (no K split across cores); the epilogues run in-kernel; the program cache entry is re-patched.
- **Advisory (soft):** `TAIL_POLICY_TORUS = {"BLACKHOLE": (17, 12)}` is the physical NoC torus per arch, not a
  harvesting map. An unknown arch disables the policy, so it is safe; deriving it from the device would be cleaner.

**Deferred**: none. The only architectural items are perf-flagged and filed as Refinements 3–5.

## Registry Conformance
- `INPUT_TAGGERS` (alignment / chunks / chunk_tiles, all `(inputs, axes)`), `SUPPORTED` (every TARGET axis),
  `EXCLUSIONS` and `validate()` (SUPPORTED per axis, then EXCLUSIONS, raising `UnsupportedAxisValue` /
  `ExcludedCell`) are present and wired correctly.
- The entry point runs the stock-ordered contract checks (`ValueError`) first, then `validate()`, before any device
  work. The order is deliberate: the translated validation tests use fp32 operands outside SUPPORTED and must see
  `ValueError`.
- The op file does **not** declare `INVALID`.
- No SUPPORTED auto-fix was needed (0 xpass_drift).
- **INVALID audit** (`feature_spec.py`):
  - The single entry `{"activation": "swiglu", "chunk_tiles": "odd"}` couples an op kwarg with the chunk geometry
    of the same output. It is a structural impossibility (no whole (gate, up) pairs in an odd-tile chunk), and the
    contract check also refuses it.
  - No cross-tensor entries.
  - The bf8b + ROW_MAJOR canonical entry is not applicable: TARGET layout is TILE only.
  - The op is not norm-like.

## L1 Ledger Audit
- **Ledger currency**: every declared CB (0, 1, 2, 6, 7, 16, 24, 25, 26) has a row and every row a CB. Two rows
  disagreed with the code; both are fixed:
  - `cb_weight_tiles` under R1e allocates `1 · block_k · block_n + ceil(block_n · r / b)` pages: one resident slot
    plus the bias row riding the B multicast. The ledger said `depth_weight · …` plus `block_n` tiles.
  - `cb_output_tiles` scales with the solved `write_batch`, not the knob ceiling `OUT_WRITE_BATCH_ROW_GROUPS`.
  - The symbol table and the closed form are updated. The solve's `_footprint()` prices R1e's B ring at depth 2
    (allocated: 1), a one-block over-estimate, now documented in the ledger.
- **Capacity vs live set**: no over- or under-sized CB.
  - `cb_partials` / `cb_xchg` are exactly one block (mechanism cap: in-place packer L1 accumulation; partner writes
    at the same block address).
  - `cb_xchg` with shared rows is half-written, a justified address-uniformity trade.
  - The operand rings' depth is the stated overlap knob.
  - Axis accounting is consistent: the rings span m / k or k / n; the output ring streams m and spans n.
- **Page format vs DEST**: `cb_partials` / `cb_xchg` are `Float32` iff `fp32_dest_acc_en`, else `Float16_b`.
  Operand and output pages follow their tensors: dataflow payloads, and the output ABI. No Float32 page under
  16-bit DEST, no 16-bit page under fp32 DEST.
- **Disjoint lifetimes**: none unjustified. Every row's `Shares with / why not` names the concurrency.
- **Bounds and closed form**: every non-block symbol (depths ≤ 4, `depth_out` 2, `write_batch` ≤ 1, `sb_h` ≤ 8,
  `block_k` ≤ 8 under 16-bit DEST, `l1_cb_budget`) is bounded with its predicate. The total `F` is closed-form.
- **Data-movement budget**: present for all five model calls and consistent with the chosen regimes (R1a QKV,
  R1b-bank prompt QKV / `time_mod`, R1a VAE). The cheapest-traffic line is recorded. Split-K (R1c) is a `deferred`
  regime row with a positive reason: no model call under-fills the grid on its independent axes.
- **Block-size defaults**: interleaved coarsest-first: the whole per-core region, one K-block where it fits, then
  the K-walk. Departures have measured justifications in the descriptor:
  - `SINGLE_WALK_K_BLOCKS`, `MIN_K_BLOCKS`, `DEST16_BLOCK_K_MAX` (precision), the R1a prefetch.
  - One departure on the flagged shape, the S3 shrink of PERF FOCUS 1's 7 × 29 region into two 7 × 15 N-blocks, is
    folded into **Refinement 3** (its fp32 partials and operand rings are the buffers that refinement re-solves).
- **Per-core footprint**: `F = depth_act·bm·bk·a + depth_weight·bk·bn·b + [partials] bm·bn·p
  + depth_out·write_batch·sb_h·obn·o + [bias] bn·r + [split lines] (bm·bk·a + bk·bn·b) + [xchg] bm·bn·p + 16`.
  - The `m·n` terms scale with the output block and bind the compute-bound 2-D splits.
  - The `k` terms scale with `block_k` and bind the weight-streaming splits.

## Precision Baseline

`tests/ttnn/unit_tests/operations/g1_minimal_matmul_split/test_g1_minimal_matmul_split_precision_baseline.py`.
Setup: randn A, B scaled by 1/√K, 3 chunks, every tensor DRAM interleaved. The reference is the fp32 product of the
operands as stored on device. Relative RMS is the RMS error over the reference std, as in `eval.metrics`. The ratio
column is the median got/true over |ref| > 0.1·std, with p5–p95 in parentheses.

| Shape | Config | PCC | Max Abs | Mean Abs | Rel RMS | ULP p99 | got/true median (p5–p95) |
|-------|--------|-----|---------|----------|---------|---------|--------------------------|
| 32×32 · 32×96 | bf16, HiFi4, fp32 DEST | 0.9999986 | 0.0141 | 0.00117 | 0.00168 | 3 | 1.0000 (0.997–1.003) |
| 512×1024 · 1024×1536 (R1a) | bf16, HiFi4, fp32 DEST | 0.9999985 | 0.0154 | 0.00119 | 0.00172 | 4 | 0.9997 (0.997–1.003) |
| 256×1536 · 1536×3072 (R1b-bank) | bf16, HiFi4, fp32 DEST | 0.9999985 | 0.0150 | 0.00119 | 0.00172 | 4 | 0.9998 (0.997–1.003) |
| 1024×4096 · 4096×3072 (R1a) | bf16, HiFi4, fp32 DEST | 0.9999986 | 0.0158 | 0.00117 | 0.00169 | 4 | 1.0000 (0.997–1.003) |
| 1024×4096 · 4096×3072 | bf16, **HiFi2** (model config) | 0.9999942 | 0.0366 | 0.00356 | 0.00460 | 35 | 0.9969 (0.985–1.009) |
| 1024×4096 · 4096×3072 | bf16 A, bfp8 B, HiFi4, **16-bit DEST** | 0.9999242 | 0.1312 | 0.01202 | 0.01583 | 117 | 1.0100 (0.974–1.054) |
| 1024×4096 · 4096×3072 | **fp32 A**, bf16 B → bf16 out, HiFi2 | 0.9999924 | 0.0424 | 0.00554 | 0.00708 | 42 | 0.9941 (0.980–1.008) |
| 1024×4096 · 4096×3072 | bf16, **swiglu**, HiFi4 | 0.9999985 | 0.0381 | 0.00052 | 0.00189 | 7 | 0.9994 (0.996–1.003) |

The full 4-shape × 5-config matrix (19 cases, 1 INVALID skip) passes. The table shows representative rows. The
fp32-DEST rows are shape-independent within ±10 %. The 16-bit-DEST rel-RMS grows with K: 0.0040 (K = 32), 0.0095
(1024), 0.0153 (1536), 0.0158 (4096).

**Assessment**
- **fp32 DEST at HiFi4**: near-exact, with rel-RMS 0.0017 that does not grow with K.
- **HiFi2**: rel-RMS 0.0046 (model cases: 0.0044 QKV, 0.0062 `time_mod`), consistent with operand truncation
  (median ratio 0.997).
- **16-bit DEST**: the error grows with K-blocks, from 0.0093 at K = 256 to 0.016 at K ≥ 1536.
- **Scale/structural triage.** Every config has a broad ratio spread, so no structural bug.
  - The 16-bit-DEST rows carry a systematic +0.4 … +1.1 % magnitude bias: mean signed error ≈ 60 % of the RMS.
  - A black-box run of stock `ttnn.matmul` (16-bit DEST, packer L1 acc) on the same shapes shows the same sign:
    +0.3 %, rel-RMS 0.0093 at K = 1536. So this is bf16 DEST accumulation behaviour, amplified by the op's
    `DEST16_BLOCK_K_MAX = 8` split into more packer-accumulated K-blocks (1.75× stock's RMS).
  - It is not a scale bug, it fails no cell, and it is well inside the (bf16, False) gate of 0.08.

**Recommended tolerances**: defaults hold (`helpers.TOLERANCES` / `LOW_FIDELITY_TOLERANCES`). The worst measured
(bf16, False) rel-RMS of 0.016 is 5× below its gate.

## Verifier CLI Summary
- supported_pass: 256
- xfail_expected: 710
- invalid_skipped: 72
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 14. These are the untagged regression / validation tests (`test_magnitude`, `test_all_positive`,
  `test_repeated_calls_bit_identical`, `test_invalid_*`), all passing.

The run as a whole: 270 passed, 0 failed, 72 skipped, 0 hangs, 710 xfailed. All 5 LOOSE_CASES pass, with
device-kernel time:

| Case | µs | Stock | Roofline |
|------|----|-------|----------|
| single-block QKV | 1105.2 | 1244.6 | 1225.6 |
| prompt QKV | 283.5 | 452.9 | 262.8 |
| double-block QKV | 948.7 | 1216.2 | 1089.4 |
| `time_mod` | 1436.2 | 2310.7 | 1408.9 |
| VAE QKV | 189.8 | 181.5 | 92.8 |

All 9 FEATURE_CASES pass.

**xfail_expected coverage** (every cell has a destination):

| xfail reason | Cells | Destination |
|--------------|-------|-------------|
| activation gelu (alone / with fp32 B / with k_non_aligned / both) | 168 / 84 / 48 / 24 | Refinement 1 (+ Refinement 2) |
| weight_dtype float32 (alone / with k_non_aligned) | 157 / 36 | Refinement 2 |
| alignment k_non_aligned | 78 | Refinement 2 |
| EXCLUSION bias × swiglu | 63 | Refinement 1 |
| EXCLUSION fp32 operand × 16-bit DEST (+ 12 that are also bias × swiglu) | 40 + 12 | permanent EXCLUSION (precision convention): documented omission |

`TARGET − SUPPORTED` = {weight_dtype float32, activation gelu, alignment k_non_aligned} plus the Phase 0 bias ×
swiglu EXCLUSION. All four are queued in two generality refinements. That is below the usual 3–5 because the gap is
four knob-turn / phase-addition values: splitting further would make refinements far smaller than the Phase 0
build. Perf refinements follow on the 2:1 cadence and continue once generality is exhausted.

## Recommendations
- **Order**:
  1. Refinement 1 (epilogues: compute + reader bias column maps + exchange ordering) goes before Refinement 2
     (format widening + a gate removal), as the more invasive change. Neither depends on the other; the gelu ×
     fp32-B / k_non_aligned cells unlock when both have landed.
  2. Refinements 3–5 target the two perf-flagged LOOSE_CASES only. Each phase optimizes that exact config (bf16,
     HiFi2, fp32 DEST, no bias, DRAM): no proxy.
- **VAE mid-block QKV** (not perf-flagged, so not a queue entry): 189.8 µs on 72 cores against a 92.8 µs roofline,
  and 4 % slower than stock.
  - `split_cost` prices every tall-narrow candidate on its DRAM term, so it cannot separate them.
  - R1e is gated on a resident B (786 KB).
  - What would help: a write-rate-aware cost term, and an R1e variant that streams B in K-blocks (seed changelog,
    lamp L7). Pick it up when the flagged cases are exhausted, or if the spec flags this case.
- **16-bit DEST accumulation bias** (no failing cell; lever exists): +1 % magnitude bias and 1.75× stock's RMS at
  K ≥ 1536.
  - Levers: a `DEST16_BLOCK_K_MAX` above 8 trades bias against the precision cliff measured at 16k.
  - Or `Float32` `cb_partials` under 16-bit DEST: the seed measured 0.0145 vs 0.019 at K = 16k. That is a Float32
    page under 16-bit DEST, which the ledger audit treats as a finding unless a measured mechanism reason (the
    cross-K-block packer accumulation) backs it.
  - Revisit only if a model call moves to 16-bit DEST.
- **R1c split-K** stays deferred: it would serve only small correctness cells; no model call under-fills the grid.
