# Verification Report: g1_minimal_matmul

Verifier pass on Phase 0 (seeded from genify_matmul, ported to the stock `minimal_matmul` API). Device: Blackhole
p300c, 11 × 10 compute grid. Date: 2026-11-27.

## Code Review

Each item was fixed in place:

1. **SUPPORTED under-claimed real capability (drift, fixed).**
   - What the probe showed: bias (identity epilogue, #3b), `k_non_aligned` and `n_non_aligned` were all computed correctly behind the `validate()` gate. That covered single-tensor A, a non-aligned concat seam (94 + 20), bfp8 / bfp4 B, folded M with non-aligned K / N, and bias on the R1, R1a, R1b and R1e shapes. Because validate() refused them, the strict xfail could never surface the drift.
   - The fix: `"bias"` → `SUPPORTED["bias"]`; `k_non_aligned`, `n_non_aligned` → `SUPPORTED["alignment"]`.
   - New EXCLUSION `{"bias": "bias", "activation": "swiglu"}`: the fused bias + SwiGLU epilogue is static-asserted unbuilt. It is a structural capability gap, and Refinement 1 removes it.
   - Golden result: `supported_pass` 168 → **224**, 0 loud. Both VAE bias LOOSE_CASES and the `bias_fp32` FEATURE_CASE now pass, so all 36 / 36 LOOSE_CASES pass.
2. **Blocking-model DRY (fixed).**
   - Before: the per-K-block tile counts (`block_m·block_k`, `block_k·block_n`) and the block area (`block_m·block_n`) were restated as inline products in five CB allocations and in `staging_bytes()`.
   - After: `Blocking.act_kblock_tiles`, `weight_kblock_tiles` and `block_tiles` are now the single source for `cb_act_tiles`, `cb_weight_tiles`, `cb_partials`, `cb_xchg`, `cb_act_stage`, `cb_weight_stage` and the staging price.
3. **Dangling perf-tooling hook (fixed).** The descriptor's `ABLATE_DEFINES` comment named a `G1_MINIMAL_MATMUL_KNOBS` env value that nothing read.
   - The hook now lives test-side, in `test_g1_minimal_matmul_loose_perf.py`, which monkeypatches `ABLATE_DEFINES` from that env var. Production builds carry no env-dependent defines.
   - The comment points there.
4. **L1 ledger currency (fixed).** See the L1 Ledger Audit.
5. **Gap tests added.** `dtype=` (the output format) is not a registry axis, so `validate()` never gates it, and the golden suite reaches it only through one FEATURE_CASE (still xfail).
   - `test_g1_minimal_matmul_extended.py` pins bf16 A → fp32 / bfp8 / bfp4 output × identity / swiglu × 2 shapes. All 12 pass, at the output dtype's own `helpers.TOLERANCES`.

Checked and left as is:
- **Prompt `## Rules` (MUST):** every rule holds.
  - `config` is never read.
  - The grid, the DRAM banks and the bank → worker map come from the device. `TAIL_POLICY_TORUS` is a per-arch NoC constant, not harvesting.
  - Every tensor goes through a `TensorAccessor`; sharded operands and outputs are refused; `memory_config=None` gives A's config.
  - Both segments are read in place.
  - The epilogue runs in-kernel.
  - The fp32 + 16-bit DEST EXCLUSION is present.
  - L1 is bounded (closed-form solve, S4 unreachable).
  - Results are deterministic: no split K; `test_repeated_calls_bit_identical` passes.
  - Exactly one `ttnn.generic_op` per call.
  - No soft-rule advisories.
- **Kernel hygiene:** `void kernel_main()`, `api/...` include paths, `TensorAccessor` everywhere (no `InterleavedAddrGen`), multicast through `McastArgs` / `ttnn.Mcast`. The swiglu partner exchange is a point-to-point unicast with a semaphore, which no helper covers.
- **Raw-LLK / raw-SFPI paths** (`kw::matmul_accumulate_interm`, `SwiGluMul`, `rx_split.hpp`): each is justified by measurement in op_design.md's Raw-API table. Per the scope boundary these are mechanism choices and are not flagged.
- **Blocking-model fidelity:**
  - Every block knob is a `Blocking` / `GridChoice` field or module constant, handed to the kernels as CT / RT args.
  - Kernel loops run over `num_blocks` × `KS::n` deliveries.
  - No CB scales unconditionally with an op dimension. `tensor_k_tiles` enters a capacity only on the one-K-block S1 / residency / R1e walks, guarded by the footprint check, with the streaming K-walk as the fallback.
  - The per-core block defaults to the whole region (no half-turned split).
  - The reader handshakes once per delivery and the writer once per row-group batch.
  - The R1e A in-flight cap (`GM_A_INFLIGHT`) is a measured NoC throttle inside one delivery, not a per-unit completion boundary.
- **Design conformance:** algorithm, pipeline topology and inter-core contracts match op_design.md for every built regime. On grid fill and stale design facts, see Recommendations.

## Registry Conformance

- `INPUT_TAGGERS` (`alignment`, `a_input`, `a_batch`, each `(inputs, axes)`), `SUPPORTED` (every TARGET axis), `EXCLUSIONS` and `validate()` (SUPPORTED, then EXCLUSIONS, then placement refusals; all `NotImplementedError` subclasses from `_op_contract`) are present and correctly wired.
- The entry point runs the contract `ValueError`s, then `validate()`, before any device work (op_design.md, Validation order).
- The op file does **not** declare `INVALID`.
- Auto-fixes: see Code Review item 1.
- **INVALID audit** (`feature_spec.py`): one entry, `{"activation": "swiglu", "alignment": "n_non_aligned"}`.
  - It is structural: swiglu needs `N % 64 == 0`, which a non-aligned N never meets.
  - It concerns one operand (B's N) and the op's own kwarg, so there is no cross-tensor coupling.
  - It changes the universe: such a call is a contract `ValueError`.
  - The canonical bf8b + ROW_MAJOR entry is not needed: TARGET's layout is TILE only.
  - This is not a norm-like op, so no no-weight canonicalization applies.
  - No changes requested.

## L1 Ledger Audit

- **Ledger currency.** Every declared CB has a row, and every row is a live CB. Three rows disagreed with the code and are now fixed:
  - `cb_xchg` was listed as `ceil(block_m/2)·block_n`. The code allocates (and `_footprint()` prices) `block_m·block_n`.
  - `cb_weight_tiles` under R1e is depth **1** + `row_tail`, not `depth_weight`.
  - The `F` closed form's exchange term was wrong to match.
- **Capacity vs live set:**
  - `cb_xchg` holds 2× its live set under `BANK_LOCAL_SWIGLU_XCHG_SPLIT`. The reason is now recorded: it is position-addressed like `cb_partials`, and the up core reads its gate tiles at base `GM_SWX_ROWS·block_n`. The shrink needs a row offset in the writer's send and the chain's Strided base. **Folded into Refinement 1**, which reworks this exchange for bias.
  - No under-capacity (collapsed extent) found: every "spans" axis scales with its block extent.
- **Page format vs DEST width:** `cb_partials` / `cb_xchg` are Float32 iff `fp32_dest_acc_en`, else Float16_b. Every other CB is its tensor's format. Clean both ways.
- **Disjoint lifetimes:** every row carries a concrete "why not share" (concurrency, format, or ring-slot ordering, the latter measured in seed Refinement 16). Clean.
- **Bounds:** every non-block symbol in a capacity has a bound and predicate. The total is closed-form.
- **Solve pricing:** `_footprint()` prices `cb_weight_tiles` at depth 2 on R1e walks, which allocate one slot. This over-prices by one B block: conservative, never an OOM. **Folded into Refinement 2**, which touches tile-byte pricing for fp32 B.
- **Block-size defaults:** held. Interleaved runs spread the split over the grid and take the coarsest block that fits (S1 whole region, then S2 / S3). The departures (`SINGLE_WALK_K_BLOCKS`, `MIN_K_BLOCKS`, `RESIDENT_SPLIT_BLOCKS`, the R1b depth trade) each cite a measured device-ns delta in the descriptor.
- **Per-core footprint:**
  `F = depth_act·bm·bk·a + depth_weight·bk·bn·b + P·bm·bn·p + DEPTH_OUT·batch·sb_h·out_bn·o + has_bias·bn·bias + S·(bm·bk·a + bk·bn·b) + X·bm·bn·p`.
  - (m, k) terms scale with `block_m × block_k` and the ring depth.
  - (k, n) terms scale with `block_k × block_n`.
  - The partials / exchange terms scale with `block_m × block_n`.
  - The output term scales with `sb_h × out_block_n × write_batch`.
- **Data-movement budget:**
  - Present and consistent with the code. The implemented split is the cheapest-traffic split (A, B and the output each cross DRAM once on R1a / R1b / R1b-bank; R1e reads B once per rectangle).
  - Two stale statements, corrected in the ledger with measurements:
    - PERF FOCUS 1 runs **R1b-bank on 110 cores**, not the 88-core R1a the R1f argument starts from.
    - R1c's deferral reason ("no case under-fills the grid") is false for FLUX.2 proj_out 2048×3072×128 (44 cores). R1c is an occupancy lever, not a traffic one, so the cheapest-traffic conclusion stands.

## Precision Baseline

`tests/ttnn/unit_tests/operations/g1_minimal_matmul/test_g1_minimal_matmul_precision_baseline.py` (6 passed). The
reference multiplies the operands as stored (after bfp8 / bfp4 quantization). All cases use bf16 A, fp32 DEST and a
bf16 output. Relative RMS is RMS error / reference std, as in `eval/metrics.py`. ULP p99 is at bf16. The "ratio"
column is got / true over the elements where |ref| > 0.1·std.

| Shape (A @ B) | B / fidelity / act | PCC | Max Abs Err | Mean Abs Err | Rel RMS | ULP p99 | ratio median (p5..p95) |
|---|---|---|---|---|---|---|---|
| 1×32×256 @ 256×256 | bf16 / HiFi4 | 0.999999 | 0.0156 | 0.00118 | 0.0017 | 4 | 1.0000 (0.997..1.003) |
| 1×384×4096 @ 4096×1024 | bf16 / HiFi4 | 0.999999 | 0.0150 | 0.00120 | 0.0017 | 4 | 0.9997 (0.997..1.003) |
| 2×3×64×1024 @ 1024×512 (folded) | bfp8 / HiFi2 | 0.999994 | 0.0276 | 0.00353 | 0.0046 | 36 | 0.9969 (0.985..1.009) |
| 1×256×[256 \| 512] @ 768×512 (concat_k) | bf16 / HiFi2 | 0.999994 | 0.0235 | 0.00350 | 0.0045 | 35 | 0.9970 (0.985..1.009) |
| 1×512×3072 @ 3072×2048 | bf16 / HiFi2 / swiglu | 0.999989 | 0.1043 | 0.00250 | 0.0082 | 72 | 0.9947 (0.979..1.009) |
| 1×512×5120 @ 5120×8704 (PERF FOCUS 1) | bfp4 / LoFi | 0.999994 | 0.0365 | 0.00358 | 0.0046 | 35 | 0.9969 (0.985..1.009) |

**Assessment:** HiFi4 is essentially exact against a bf16 output: ULP p99 4, rel-RMS 0.0017, ratio centred on 1.0. At
HiFi2 / LoFi, the operand truncation gives the usual small downward bias. The ratio median is about 0.997 with a
broad p5–p95 spread of ±1.2%, and rel-RMS stays at 0.0045: noise, not a scale bug (a scale bug shows a tight cluster
around a non-1.0 constant). SwiGLU compounds the bias through `silu(gate)·up` (median 0.995) and stays well inside
its gate. The other output dtypes (fp32 / bfp8 / bfp4, `test_g1_minimal_matmul_extended.py`) meet their rows of
`helpers.TOLERANCES`; a bfp4 output is limited by its own format (PCC about 0.976–0.985).

**Recommended tolerances:** the defaults hold (`helpers.TOLERANCES` at HiFi4, `helpers.LOW_FIDELITY_TOLERANCES` at
HiFi2 / LoFi, keyed by output dtype and `fp32_dest_acc_en`). Every measured case sits at least 2× inside its RMS
limit.

## Verifier CLI Summary

Final run: `/tmp/g1mm_verify/golden2/verifier_report.json` (1.5 MB, over the repo file-size limit; committed summary: `verifier_report_summary.json`).

- supported_pass: **224** (Phase 0 as delivered: 168)
- xfail_expected: 2234
- invalid_skipped: 64
- supported_fail: **0**
- xpass_drift: **0**
- xfail_wrong_mode: **0**
- no_axes_found: 43 (`test_regression.py`, all passed; and Wormhole-only bit-exact translated tests, skipped on BH)

Every `xfail_expected` cell maps to a queue entry:
- `activation ∈ {silu, gelu}` and `bias × swiglu`: Refinement 1.
- A `dtype ∈ {bfp8, bfp4, fp32}`, `weight_dtype = fp32`, `fp32_dest_acc_en = False`: Refinement 2.

All TARGET − SUPPORTED values are queued. `bias`, `k_non_aligned` and `n_non_aligned` were closed by this pass.

Acceptance directory: 108 passed under `--dev`: the original 54, plus precision 6, extended 12, and the loose-perf
probe 36.

## Device-time baseline (every LOOSE_CASE, one profiled run, BH 11×10)

| # | Case | dev µs | stock µs | roofline µs | × roofline | × stock |
|---|---|---|---|---|---|---|
| 0 | Qwen 512×5120×8704 (**PERF FOCUS 1**) | 174.9 | 214.4 | 107.2 | 1.63 | 0.82 |
| 1 | Qwen 4096×1536×5120 (**PERF FOCUS 2**) | 226.6 | 298.8 | 151.3 | 1.50 | 0.76 |
| 2–5 | Qwen M = 512, the other projections | 44.3–81.3 | 52.1–111.7 | | 1.46–1.82 | 0.69–0.85 |
| 6–19 | Qwen M = 1024–4096 | | | | 0.98–1.94 (out_proj 1024: 1.94; 2048: 1.69) | 0.74–0.99 |
| 20 | FLUX x_embedder 2048×128×3072 | 48.1 | 62.9 | 30.2 | 1.60 | 0.76 (64 cores) |
| 21–27 | FLUX FF1 / FF2 / single blocks / segments | | | | 0.82–1.06 | 0.59–0.90 |
| 28 | FLUX proj_out 2048×3072×128 | 56.8 | 61.0 | 30.2 | 1.88 | 0.93 (44 cores) |
| 29–33 | FLUX context / text encoder | | | | 0.89–1.38 | 0.55–0.88 |
| 34 | VAE post_quant_conv (bias) | 4.9 | 11.6 | 2.3 | 2.17 | 0.43 |
| 35 | VAE to_out 16384×512×256 (bias) | 71.9 | 94.1 | 55.2 | 1.30 | 0.76 |

Every case beats stock. Probe: `test_g1_minimal_matmul_loose_perf.py`; full table in `agent_logs/verifier_loose_perf_baseline.txt`.

Ablations on the two focus shapes (µs):

| Run | PERF FOCUS 1 | PERF FOCUS 2 |
|---|---|---|
| production | 174.7 | 225.2 |
| DM only (`SKIP_COMPUTE+CKL_ELTWISE_CHAIN_SKIP_COMPUTE`) | 162.0 | 182.4 |
| operand reads stubbed (`GM_ABLATE_A+GM_ABLATE_B`) | 149.8 | 222.1 |

These ablations set Refinements 3 and 4.

## Recommendations

- **Queue order** (`op_requirements.md`):
  1. Refinement 1: epilogue completeness. It is the hardest generality item, and Refinement 2's dtypes extend it.
  2. Refinement 2: numerics (`/numeric-formats-metal`).
  3. Refinement 3: PERF FOCUS 1.
  4. Refinement 4: PERF FOCUS 2.

  There are only two generality refinements. The bundling rules collapse the remaining TARGET gap into exactly these two units, and the verifier closed the knob-turn-only values (bias identity, K / N alignment) in place. PERF FOCUS 1's full config contract was already SUPPORTED at Phase 0, so the anchor rule needs nothing from Refinements 1 and 2.
- **op_design.md has two stale facts** (corrected in the ledger, not in the design):
  - R1f's premise: PERF FOCUS 1 already runs on all 110 cores via R1b-bank.
  - R1c's deferral reason: proj_out 2048×3072×128 runs on 44 of 110 cores, which meets R1c's own `< C/2` predicate.

  The planner should refresh both rows on its next pass.
- **Under-filled narrow shapes** (not queued). Under the flagged-case rule, every perf refinement must target a PERF FOCUS shape. These need a decision once Refinements 3 and 4 land:
  - FLUX proj_out 2048×3072×128 (44 cores, 1.88× roofline; R1c split-K with an in-order combine is the lever, deterministic per `test_regression.py`).
  - x_embedder 2048×128×3072 (64 cores, 1.60×).
  - VAE to_out (64 cores, 1.30×).
- **L1 / memory:** nothing near the OOM boundary on INPUTS / LOOSE_CASES. The solve's S4 is unreachable (minimum footprint under 100 KB). fp32 A / B (Refinement 2) doubles the operand rings; the solve already prices tile bytes from the tensors.
- **Bias-row single slot** (perf lamp, no failing cell): with `nb_n > 1`, the next block's bias read waits for this block's epilogue pop. Measure `depth_bias = 2` in Refinement 1 if the bias guard regresses.
