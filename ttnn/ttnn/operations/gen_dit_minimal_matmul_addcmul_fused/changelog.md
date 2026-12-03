> **Seed.** This file comes from gen_minimal_matmul (tt-metal #66960; tt-op-lib ops/gen_minimal_matmul, after its 2026-12-02 generality pass), copied and renamed to gen_dit_minimal_matmul_addcmul_fused as the starting point of this run. It describes the seed, not yet gen_dit_minimal_matmul_addcmul_fused's API.
> **Seed.** Everything below the `gen_dit_minimal_matmul_addcmul_fused Phase 0` entry comes from genify_matmul (tt-metal #65149 / #65150), copied and renamed as the starting point of this run, and describes the seed's measured history.
# Changelog: gen_dit_minimal_matmul_addcmul_fused

> **This run.** The first entry below (dated 2026-12-03) is this op's own Phase 0; the "Seed." notes above describe
> everything after it.

## gen_dit_minimal_matmul_addcmul_fused Phase 0 (this run) — residual + scalar · (A @ B + bias) · gate on the seed's regimes
- **Date**: 2026-12-03
- **What was done** (op_design.md, Seed port map):
  - Op file: stock `dit_minimal_matmul_addcmul_fused` signature; INPUT_TAGGERS `gate` / `alignment` / `a_batch`;
    SUPPORTED over every TARGET axis (Phase 0: `gate_dtype` bf16, `addcmul_memory` interleaved); contract
    `ValueError`s (residual / gate / bias shapes, per-batch gate, TILE, input and output dtypes, sharded
    memory_config without a spec); `scalar` as its fp32 bit pattern in a compute runtime arg.
  - Compute: the K-walk always lands in `cb_partials` (raw `kw::matmul_accumulate_interm` where expressible, else
    `matmul_block<Interm>`), then ONE `eltwise_chain` per block: `BinaryFpu<Add, Row>` bias (or `CopyTile`) -> D0,
    `UnaryBcast<Row>` gate row / streamed `CopyTile` full gate -> D1, streamed residual -> D2,
    `Addcmul<DF, D2, D0, D1, D0>{scalar_bits}` (SFPU, fp32), `PackTile` per tile row.
  - Reader: bias and broadcast-gate rows per block (same keep rule; R1e: both ride B's multicast tail); residual (+
    full gate) tile rows in the output's own column map (`out_rows::read_row`), prefetched non-blocking after each K
    delivery (trid 11), the rest streamed after the walk while serving posted tail-write batches (no reader / writer
    wait cycle).
  - Host: Geometry / Blocking carry the epilogue operands; S5 `residual_rows`; split cost prices the epilogue compute
    (`EPILOGUE_CYCLES_PER_TILE`), the R / G / row traffic and (knob) the trailing epilogue traffic; the L1 budget counts
    R / G (sharded: the largest shard).
  - Removed: swiglu and its exchange, activations (`unary_sfpu*`, `SiluExact` / `GeluExact`), A as a list
    (`a_segments.hpp`), the epilogue-none walks (chunked finish, NONE_RAW_WALK, DEST16 reload), `add_bias_bcast_rows`.
- **Deviations from op_design.md (measured)**:
  - `PRICE_TRAILING_EPILOGUE = False` (the design prices the trailing epilogue on every call): priced everywhere it
    grows with `block_m` and outweighs the operand line streams the model under-prices, so tall splits took 4-row
    M-blocks that re-deliver B per block (Wan 480p: 12). Off (the seed's scope): Wan 480p 2597 -> 1934 us, 720p
    5872 -> 4395, FLUX.2-dev M = 8192 1806 -> 1358.
  - `BLOCK_K_FLOOR = 4` (design lamp): Qwen wo 655 -> 523 us (one 13 x 12 block instead of two M-blocks).
  - `R1A_PREFETCH_FALLBACK_RATIO = 0.5` (new): fixed-line R1a injector prefetch from 0.5x; klein M = 2048 144.5 -> 140.
  - `EPILOGUE_CYCLES_PER_TILE = 180`, calibrated from the CKL_ELTWISE_CHAIN_SKIP_COMPUTE ablation.
  - The residual / full gate in fp32 go through srcA (tf32), not UnpackToDestFp32 (within the (float32, True) limits).
- **Bottleneck classification** (ablations, device us): every model call is operand-data-movement bound — all compute
  stubbed Qwen wo 654 -> 608, FLUX M = 8192 unchanged; operand reads stubbed Wan 480p 2597 -> 1608.
- **Tests**: acceptance 52/52 (`--dev` and production); regime pins 8/8 (R1a fixed / split, R1b-bank, R1e with the
  gate row in B's tail and with a full gate, R1g, residual_rows < block_m); golden `test_op` 512/512 in-SUPPORTED pass,
  1536 xfail (gate dtypes), loose + feature 72 / 9 xfail, regression + translated 46 / 4 xfail.
- **Device kernel time** (Blackhole p300c 11 x 10; us, vs roofline / stock): Qwen wo 526 (1.63x / 0.73x), FLUX to_out
  2048 377 (1.04x / 0.66x), FLUX prompt 100 (1.04x / 0.52x), FLUX 8192 1356 (0.93x / 0.94x), klein 2048 140 (1.54x /
  1.08x), klein prompt 47.5 (1.73x / 0.75x), klein 8192 460 (1.27x / 0.98x), Wan 480p 1951 (0.97x / 1.12x), Wan 720p
  4350 (0.93x / 0.87x), Qwen w_down 1537 (1.59x / 0.95x).
- **Open**: Wan 480p (1.12x stock) is near its compute-only floor (1767 us at HiFi2): K-walk efficiency, not data
  movement. klein M = 2048 (1.08x) is operand-DM bound on fixed R1a lines (a_line > b_line keeps it off the split
  lines). Qwen wo (1.63x roofline) is DM bound (608 us with compute stubbed). The remote JIT farm fails to LTO-link
  these compute kernels (lltt replay range), as it does the seed-family g1_* ops; the local compile is used.

## gen_dit_minimal_matmul_addcmul_fused Phase 0 — Verification (this run)
- **Date**: 2026-12-03
- **What was done**: verifier pass (code review against op_design.md + the prompt's Rules, golden suite +
  `eval.verify_supported`, L1 ledger audit, precision baseline, device-time baseline, refinement queue). **No code
  changes**: helpers, DRY block knobs, CB sizing, ledger currency, multi-core fill and the prompt's MUST rules all held.
- **SUPPORTED at Phase 0**: dtype / weight_dtype = [bf16, bfp8, bfp4, fp32], gate_dtype = [bf16], layout = [TILE],
  fp32_dest_acc_en = [True, False], bias = [none, bias], addcmul_memory = [interleaved], gate = [broadcast, full],
  alignment = all four, a_batch = [single, folded]. EXCLUSIONS: none.
- **Accuracy achieved**: PCC 0.999981–0.9999998, max_abs_err 0.007–0.104, rel-RMS 0.0008–0.0065, bf16 ULP p99
  2.7–59, got/true ratio median 0.9986–1.0011, measured on 8 shapes / configs via
  `test_gen_dit_minimal_matmul_addcmul_fused_precision_baseline.py`. fp32 operands show a −5e-4 ratio bias (tf32
  srcA path; lever in Refinement 1).
- **Golden suite at Phase 0**: 617 supported_pass; 0 supported_fail / xpass_drift / xfail_wrong_mode; 1549
  xfail_expected (gate dtypes 1540, sharded residual / gate 9); 1 invalid_unexpected (the translated per-batch-gate
  refusal test: the op refuses correctly, the graded L1 profiler raises on its zero allocation); 12 no_axes
  (regression tests). `verifier_report.json` in this directory.
- **Device time (µs)**: Qwen wo 523.6 (roofline 322.8, stock 719.8); FLUX.2-dev to_out 377.8 (363.1 / 570.8); FLUX
  prompt 101.4; klein to_out 137.2 (stock 130.0); klein prompt 47.5.
- **Issues encountered**: none in the op. Harness: the graded L1 capture fails expected-refusal tests (reported).
- **Tests added**: `test_gen_dit_minimal_matmul_addcmul_fused_precision_baseline.py`.
- **Queue** (`op_requirements.md`): R1 gate dtypes (/numeric-formats-metal), R2 sharded residual / gate, R3 perf
  Qwen wo, R4 perf FLUX.2-dev to_out, R5 perf Qwen wo round 2.

## gen_dit_minimal_matmul_addcmul_fused Phase 0 — the stock minimal_matmul API on the seed's interleaved regimes
- **Date**: 2026-11-27
- **What was done** (op_design.md, Seed port map):
  - Op file rewritten for stock `ttnn.experimental.minimal_matmul`'s signature: `input_tensor` (a tensor or
    `[prefix, suffix]`), `weight_tensor`, `bias_tensor`, `fused_activation`, `config` (never read),
    `memory_config` (default: A's), `dtype`, `compute_kernel_config` (default HiFi2 / fp32 DEST / approx off),
    `fuse_swiglu`. Contract `ValueError`s before `validate()`; registry axes exactly feature_spec TARGET's
    (`dtype`, `weight_dtype`, `layout`, `fp32_dest_acc_en`, `bias`, `activation`, `alignment`, `a_input`,
    `a_batch`); sharded operands / outputs refused.
  - Kept the seed's interleaved regimes unchanged in behaviour: R1 (+ operand residency), R1a (fixed staggered
    injectors + prefetch, split lines, head ramp), R1b, R1b-bank (+ swiglu partner exchange), R1e, the tail write
    split, the split cost model, the L1 solve, operand-aware subblocks, the raw K-walk, SwiGluMul.
  - Removed (unreachable under this API): R2 / R2a / R3 / R3a / R4 and their CBs / CT roles / `ds_act.hpp`; batched
    B (R1d: `grid_b`, `block_batches`, `weight_batch_stride`); `chunks` (`out_chunks.hpp` -> `out_rows.hpp`);
    addcmul and bias_relu; the parked distributed R1 B multicast.
  - A = [prefix, suffix]: exactly two segments, `tensor_k_tiles = Σ ceil(K_i / 32)` (each segment tile-padded on
    its own; `B[-2] == pad32(K_p) + pad32(K_s)`).
  - Epilogue CT encoding: `has_bias` + activation code (0 none, 3 swiglu); silu / gelu codes reserved.
- **SUPPORTED**: dtype bf16; weight_dtype bf16 / bfp8 / bfp4; TILE; fp32_dest_acc_en True; bias none;
  activation none / swiglu; alignment tile_aligned / m_non_aligned; a_input tensor / concat_k; a_batch single /
  folded. EXCLUSIONS: (fp32, fp32_dest_acc_en False).
- **Tests**: acceptance 43 passed (`--dev` and production); plan pins 7 passed (R1a both sub-modes, R1b, R1b-bank
  exchange, R1e one-K-block S1, concat seam inside a K-block, folded M padding); golden 83 passed, 64 skipped
  (INVALID), 2208 xfailed, 0 XPASS.
- **Device kernel time** (Blackhole p300c 11×10, one fresh run each; Qwen3.8 prefill call: bf16 A, bfp4 B, LoFi,
  fp32 DEST): 512×5120×8704 **175.2 µs** (stock 214.4, roofline 107.2; 110 cores);
  4096×1536×5120 **225.8 µs** (stock 298.8, roofline 151.3); 512×1536×5120 44.6 µs (stock 52.1, 80 cores);
  2048×5120×8704 425.7 µs (stock 564.5).
- **Helper bypasses**: unchanged from the seed (op_design.md, Raw-API entries): raw K-walk, SwiGluMul,
  rx_split ack/wait.
- **Deferred** (op_design.md): R1f two-zone split (PERF FOCUS 1), R1g B-resident streamed-output walk (PERF FOCUS
  2), R1c split-K; silu / gelu / bias + activation epilogues; bfp8 / bfp4 / fp32 A; 16-bit DEST; K / N
  non-aligned.


## gen_dit_minimal_matmul_addcmul_fused Phase 0 — Verification
- **Date**: 2026-11-27
- **What was done**: verifier pass (code review, golden + `eval.verify_supported`, precision baseline, perf
  baseline, refinement queue). Fixes:
  - **Drift**: bias (identity epilogue), `k_non_aligned` and `n_non_aligned` already computed correctly behind
    `validate()`. They are now claimed in SUPPORTED, with a new EXCLUSION `{bias, swiglu}` (not built; Refinement 1).
  - **DRY**: `Blocking.act_kblock_tiles` / `weight_kblock_tiles` / `block_tiles` are the one source for every CB
    page count and the staging price.
  - **L1 ledger**: corrected the `cb_xchg` capacity (a whole block, position-addressed), the `cb_weight_tiles`
    depth under R1e and the `F` exchange term. Added measured notes: PERF FOCUS 1 runs R1b-bank on 110 cores; R1c's
    "no under-fill" deferral reason is false for proj_out 2048×3072×128.
  - **Perf tooling**: the ablation hook (`GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_KNOBS`) is wired test-side in the loose-perf probe.
- **SUPPORTED at Phase 0 (after verification)**: dtype=[bf16], weight_dtype=[bf16, bfp8, bfp4], layout=[TILE],
  fp32_dest_acc_en=[True], bias=[none, bias], activation=[none, swiglu], alignment=[tile_aligned, m_non_aligned,
  k_non_aligned, n_non_aligned], a_input=[tensor, concat_k], a_batch=[single, folded]. EXCLUSIONS: (fp32,
  16-bit DEST), (bias, swiglu).
- **Accuracy achieved**: PCC 0.999989–0.999999, max_abs_err 0.015–0.104, rel-RMS 0.0017–0.0082, ULP p99 4 (HiFi4)
  to 72 (HiFi2 swiglu), measured on 6 shapes via `test_gen_dit_minimal_matmul_addcmul_fused_precision_baseline.py`.
- **Golden suite at Phase 0**: 224 supported_pass, 0 supported_fail / xpass_drift / xfail_wrong_mode, 2234
  xfail_expected, 64 invalid_skipped (`verifier_report_summary.json`). 36 / 36 LOOSE_CASES pass.
- **Device time** (BH 11×10, every LOOSE_CASE): all beat stock. PERF FOCUS 1: 174.9 µs (roofline 107.2). PERF FOCUS
  2: 226.6 µs (roofline 151.3). Table: `agent_logs/verifier_loose_perf_baseline.txt`.
- **Issues encountered**: the drift above. No kernel bugs found.
- **Tests added**: `test_gen_dit_minimal_matmul_addcmul_fused_precision_baseline.py`, `test_gen_dit_minimal_matmul_addcmul_fused_extended.py` (the
  `dtype=` output override: fp32 / bfp8 / bfp4 × identity / swiglu), `test_gen_dit_minimal_matmul_addcmul_fused_loose_perf.py` (every
  LOOSE_CASE at its model config, for `--profile`, with an ablation hook).
- **Queue**: `op_requirements.md`, Refinements 1–4 (epilogue completeness, numerics, PERF FOCUS 1, PERF FOCUS 2).

## Refinement 1 — Fused epilogue completeness: silu, gelu, and bias with every activation
- Date: 2026-11-27
- What was done (op_design.md, Block Operation Realization #3a / #3b / #3c). Every `bias × activation` cell now runs
  as one fused epilogue that packs the output tile. Block knobs, split, and operand CBs are unchanged.
  - **Op file.** `SUPPORTED["activation"]` += `silu`, `gelu` (exact; param 0 / False). The
    `{bias: "bias", activation: "swiglu"}` EXCLUSION is deleted. The host epilogue is compositional (`make_epilogue`):
    `"none"`, or `"bias"` and/or an activation joined by `+`, e.g. `"bias+gelu"` or `"bias+swiglu"`. The CT encoding
    is the reserved activation code 1 silu / 2 gelu plus `has_bias`.
  - **Compute.**
    - silu / gelu without bias on the helper walk (operand residency): folded into `matmul_block`'s packer-thread
      `Activation` (`SiluActivation` / `GeluActivation<0>`). There is no epilogue pass and no `cb_partials` when there
      is one K-block.
    - silu / gelu without bias on the raw K-walk: the drain chain `CopyTile -> SiluExact / GeluExact -> PackTile`. The
      two kernel-local exact unary elements call `silu_tile` and `gelu_tile<false>`.
    - bias ± silu / gelu: `add_bias_bcast_rows<RowBroadcast, TileRowMajor, NoPostBias, Activation>`.
    - swiglu ± bias: one `swiglu_chain` shared by the in-block pairing and the R1b-bank exchange. With a bias, gate and
      up each load through `BinaryFpu<Add, partials (Strided), bias row (Row broadcast, Offset)>` ahead of
      `SwiGluMul`.
    - `ActivationInitHelper::init()` runs once at boot on the packer-activation paths.
    - The `static_assert`s that refused silu / gelu / swiglu + bias are gone. The raw K-walk and `SwiGluMul` are
      untouched.
  - **Reader.** The bias row is read in exactly B's column order: the gate half then the up half under swiglu. The R1e
    row tail inherits it. Under the exchange (`GM_SWX`) the row is `2 · block_n`: the gate bias (`c & ~1`) then the up
    bias (`c | 1`) of every block column, so both partners add both halves of their pairs.
  - **Writer, the ledger fold-in.** `cb_xchg` shrank from the whole block to the receiver's live rows
    (`GM_SWX_ROWS · block_n`). The sender row-offsets its write (`(r − send_lo) · block_n`), and the up core's chain
    reads the exchange at Strided base 0.
  - **Host.** `Blocking.epilogue_pass` / `kwalk_expressible` mirror the kernel, so `cb_partials` is allocated exactly
    when a pass exists. `cb_bias_row` is ×2 under the exchange, priced in `_footprint`. The solve keeps pricing
    `cb_xchg` at the whole block (see Issues).
- Accuracy achieved: PCC 0.999974–1.000000, relative RMS 0.00169–0.00178, at HiFi4, fp32 DEST, bf16 output, on
  [1×512×2048 @ 2048×1024 (R1a split lines, raw walk), 1×1024×256 @ 256×512 (R1a residency, helper walk / folded),
  1×4096×128 @ 128×128 (R1a residency; swiglu: R1e), 1×128×256 @ 256×4096 (R1b-bank; swiglu: split exchange),
  1×32×1024 @ 1024×2048 (one-sided exchange)] × {silu, gelu, bias+silu, bias+gelu, bias+swiglu}.
- Golden test progress:
  - **Target slice**: 132 / 132 supported cells pass (`activation ∈ {silu, gelu}` or bias + swiglu, bf16 A, fp32
    DEST, bf16 / bfp8 / bfp4 B). The other 48 cells in the slice: 44 xfail on `weight_dtype=float32`
    (Refinement 2) and 4 are INVALID skips.
  - **Prior-path slice**: 57 passed, 3 INVALID skips (bias + identity and swiglu without bias, the same axes).
  - **Translated**: 12 / 12 `test_linear_swiglu` pass, including the six `-bias-` ones.
  - **Unit**: `test_gen_dit_minimal_matmul_addcmul_fused{,_plan,_extended}.py` 62 / 62.
- Device time, guard set (BH 11×10, µs, before → after): R1b-bank 512×5120×8704 174.9 → 174.7. R1a 4096×1536×5120
  226.6 → 225.9. swiglu FLUX FF1 256×6144×18432 524.7 (HEAD, re-measured) → 517.0. FLUX FF1 2048 1848.0 → 1848.0.
  Segments 2048×12288×6144 1189.5 → 1190.3. VAE bias 4.9 → 5.0 and 71.9 → 72.8. All are within noise.
- Issues encountered:
  - The first cut priced the shrunken `cb_xchg` in the L1 solve. The freed L1 let the solve widen FF1's `block_k`
    8 → 9 (22 K-blocks, ragged last 3), which measured 524.7 → 542.3 µs (+3.4 %). The solve now prices `cb_xchg` at
    the whole block: plans are byte-identical and the allocation is still the live set. The freed L1 is recorded
    headroom for the `block_k` perf work (l1_ledger.md, cb_xchg row).
  - No kernel bugs; every regime passed on the first build.
- Tests added: `tests/ttnn/unit_tests/operations/gen_dit_minimal_matmul_addcmul_fused/test_gen_dit_minimal_matmul_addcmul_fused_epilogue.py` (7 regime
  shapes × {silu, gelu, bias, bias+silu, bias+gelu, bias+swiglu, swiglu}, 49 cases; per-column distinct bias so a
  mis-permuted row cannot pass).
- Helper bypasses: none new. `SiluExact` / `GeluExact` are kernel-local chain elements on the documented `UnaryOp`
  extension point, because the chain's `Gelu<>` is the fast approximation and the chain has no SiLU element (op_design.md
  Raw-API table). Every other step uses the named helper.

## Phase 0 — Core Implementation
- **Date**: 2026-11-17
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer →
  verifier). Regime R1 `interleaved_out_split`:
  - an independent M×N output split over the full device grid;
  - per-core blocks solved coarsest-first against the L1 budget;
  - the K-walk accumulated in L1 by the `matmul_block` helper (packer L1 acc, ragged last K-block);
  - one `ttnn.generic_op` dispatch per call.
- **SUPPORTED at Phase 0**:

  | Axis | Values |
  |---|---|
  | dtype | bfloat16 |
  | weight_dtype | bfloat16 |
  | layout | TILE |
  | fp32_dest_acc_en | True |
  | placement | interleaved (DRAM or L1) |
  | epilogue | none |
  | alignment | tile_aligned, m_non_aligned |
  | weight_batch | single |

- **Accuracy achieved**: PCC ≥ 0.9999985, max_abs_err ≤ 0.018, relative RMS 0.0017, ULP p99 3–4.
  Measured on 5 shapes (single tile through 2048×4096×2048 and K = 16384) with
  `test_gen_dit_minimal_matmul_addcmul_fused_precision_baseline.py`. Bit-identical across repeated calls.
- **Golden suite at Phase 0**:
  - 94 supported_pass, 2088 xfail_expected, 0 xpass_drift, 0 xfail_wrong_mode
    (`verifier_report.json`);
  - 1 supported_fail: a harness L1-capture false-negative on a correctly raised `ValueError`.
- **Issues encountered (fixed by the verifier)**:
  - **Grid factorization.** Ranking W strictly first produced DRAM-traffic-pathological splits:
    9472×5120×3456 took 28 ms with every core reading all of A. It is now `choose_split()`: within
    `GRID_W_SLACK` (0.25) of the best W, take the min of aggregate read traffic *including* the
    block re-reads. Measured 0.21–0.46× device time on the mis-split shapes and no regression beyond
    noise on the guard set; golden geomean 0.95×.
  - **L1 CB budget.** It ignored fragmentation (a freed L1 tensor above a live one), which gave a
    CB/L1-buffer clash TT_THROW. It now ends at the lowest allocated L1 block.
  - **DRY.** The duplicate `TILE` constant was removed.
- **Tests added**:
  - `test_gen_dit_minimal_matmul_addcmul_fused_precision_baseline.py`;
  - `test_gen_dit_minimal_matmul_addcmul_fused_extended.py`: output-dtype override, fragmented L1, L1 weight;
  - `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_guard.py`: opt-in device-ns guard set (`GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_PERF=1`).
  - `test_gen_dit_minimal_matmul_addcmul_fused.py` (acceptance, 19 tests) already existed and is unchanged.

## Refinement 1 — Numerical configurability (activation, weight and DEST formats)
- Date: 2026-11-17
- What was done:
  - **SUPPORTED widened.** `dtype` += bfloat8_b, float32. `weight_dtype` += bfloat8_b, bfloat4_b.
    `fp32_dest_acc_en` += False. `{"dtype": float32, "fp32_dest_acc_en": False}` stays the permanent
    EXCLUSION. No new EXCLUSION was needed: every cell this refinement unlocks passed out of the box.
  - **Formats needed no change.** Phase 0 already derived every CB page format and tile size from
    its tensor (A, B, output) and the partials from the DEST width (Float32 / Float16_b), plus
    `dest_limit` 4 / 8. The `matmul_block` helper owns the unpack/pack reconfig, so there is no
    kernel change.
  - **Precision fix: new knob `DEST16_BLOCK_K_MAX = 8`** (program descriptor;
    `Geometry.block_k_cap`).
    - *Problem.* With 16-bit DEST the solve put all of K into one DEST chain. The bf16 running sum
      swamps small addends, so the error grows with K: rel-RMS 0.04 / 0.07 / 0.18 at
      K = 2k / 4k / 16k. Stock ttnn.matmul measures 0.011 / 0.014 / 0.027 on the same shapes.
    - *Fix.* With 16-bit DEST, `block_k` is now capped at 8 tiles. The cross-K-block sum moves to
      the packer: L1 accumulation in `cb_partials`, kept Float16_b as specified.
    - *Effect.* K = 16k drops to rel-RMS 0.019. Cap 2: 0.020. Float32 partials only reached 0.0145,
      a marginal gain, so Float16_b is kept.
    - *Scope.* fp32 DEST is uncapped (`block_k_cap = tensor_k_tiles`), so the bf16 / fp32-DEST
      path's blocking is unchanged.
    - *Perf.* The cap also wins on device time from better read/compute overlap:
      64×16384×256 108 µs vs 143 µs uncapped; 384×1536×1024 89 vs 101 µs; 1×2048×1536 35 vs 41 µs;
      2048×2048×1536 LoFi 363 vs 377 µs. Cap 4 is within noise of 8 on time and slightly worse on
      LoFi, so 8 stays.
- Accuracy achieved (`test_gen_dit_minimal_matmul_addcmul_fused_precision_matrix`, HiFi4, randn; full table in
  `tests/.../gen_dit_minimal_matmul_addcmul_fused/precision_matrix_results.md`):
  - fp32 DEST:
    - bf16 out: PCC 0.999999, rel-RMS ≤ 0.0017;
    - bf8b out: PCC 0.99997, rel-RMS ≤ 0.0085;
    - fp32 out: PCC 1.000000, rel-RMS ≤ 0.00073. The tf32 partials reload (median got/true
      0.9994) stays well inside 0.005, so no `UnpackToDestFp32` was needed.
  - 16-bit DEST: bf16 out rel-RMS ≤ 0.019; bf8b out ≤ 0.025 (gate 0.15).
  - Shapes: 32×32×32, 1×2048×1536, 384×1536×1024, 2·64×4096×512, 64×16384×256.
  - The weight dtype barely moves these numbers, because the reference holds the quantized
    operands.
- Golden test progress, on the cells this refinement targets (interleaved, epilogue none, single
  weight):
  - cartesian: 60/60 supported pass, 12 xfail (the fp32 × acc=False EXCLUSION);
  - loose cases: 27/27 newly unlocked pass. These are the 20 Qwen prefill bf4b, 2 FLUX fp32
    timestep, 4 text-encoder bf8b and the PDL upsample W pass (bf8b, 16-bit DEST, L1 A/out).
  - After the cap change, the 37 cells with 16-bit DEST were re-run and still pass.
- Issues encountered:
  - **Uniform-input metric artifact.** An all-positive `torch.rand` input gives outputs whose
    mean dwarfs their std, so std-relative metrics only measure bf16 output rounding at the mean.
    The matrix uses zero-centred uniform instead.
  - **fp32 out at LoFi.** It measures rel-RMS ~0.025, which is the hardware's LoFi floor. The
    LOW_FIDELITY fp32 row was calibrated at HiFi2, which is what FLUX uses. Per the skill, the matrix
    gates below-HiFi4 cells on PCC only.
  - **Finding (Phase-0 split, not a format regression).** 512×5120×3072 picks grid (1,1,96), so
    every core reads all of A. That costs 1.38 ms in bf16 and 1.33 ms with a bf8b weight, against
    139 µs stock. The 2-D factorizations that would cut A traffic fail `_placement_for`
    (gn = 12 > gx = 11, or gm = 12 > gy = 10). This is Refinement 3's mcast topology / factorization
    co-tune.
  - **Format vs bf16 twin (device ns).**
    - 2048×5120×4160 LoFi: bf4b weight 1.02 ms vs bf16 1.55 ms. The bf4b tiles are 576 B, so the
      solve picks coarser K-blocks.
    - 512×5120×3072 HiFi2: bf8b 1.33 ms vs bf16 1.38 ms.
    - 1×6144×6144 HiFi2: fp32 A 401 µs vs bf16 305 µs. A is read whole by each of the 96 cores,
      so 2× A bytes cost 1.3×.
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_precision_matrix.py`: 540 cases, 5 shapes × A {bf16, bf8b, fp32} ×
    B {bf16, bf8b, bf4b} × acc × {HiFi4, HiFi2, LoFi} × {randn, uniform}. The fp32 × acc=False
    cells assert `ExcludedCell`.
  - `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_guard.py::test_perf_formats`: one representative per new format
    path (bf4b LoFi, bf8b HiFi2, fp32 A, bf8b × bf8b 16-bit DEST ×2, capped 16-bit-DEST K-walk).
    Baseline device ns: 1016036, 1343873, 404437, 20310, 44777, 108567.

## Refinement 2 — Fused epilogues: bias, bias_relu, swiglu, addcmul
- Date: 2026-11-17
- What was done: `SUPPORTED["epilogue"]` is now {none, bias, bias_relu, swiglu, addcmul}. Every
  epilogue runs inside the same single `generic_op` program, on the block accumulated in L1, before
  the output is packed. There is no second pass over the output and no host-side or ttnn-op epilogue.
  - **Reused**: the R1 split and blocking, `cb_partials`, the matmul_block call (now templated on
    `LastBlockTarget`), the writer, and the reader's K-walk.
  - **Compute**: with an epilogue, `matmul_block<…, Interm>` lands the block in `cb_partials` (once
    per batch slice), then `pack_reconfig_l1_acc(0)`, then one epilogue block op:
    - bias / bias_relu: `add_bias_bcast_rows<RowBroadcast, TileRowMajor>`, with PACK_RELU set and
      reset around it for bias_relu;
    - swiglu: `eltwise_chain` over (block_m, block_n/2), Strided gate/up `CopyTile` + a
      kernel-local `Silu` chain element + `MulBinary`;
    - addcmul: `eltwise_chain` with an FPU `Mul` against the row-broadcast gate, then a `CopyTile`
      of the residual and an SFPU `AddBinary` (no DEST reuse ahead of an FPU op).
    - The epilogue-none path is unchanged (`LastBlockTarget::Out`).
  - **Reader**:
    - swiglu gate/up column permutation inside each N-block;
    - the bias / gate N-block row, read once per block and pushed after the first batch's K-walk so
      it never stalls the K-block prefetch;
    - residual row groups (sb_h × block_n, depth 2) after each batch's K-walk.
  - **Host**:
    - `q_n ≥ 2` for swiglu, `out_block_n = block_n/2`, and the writer region in output columns;
    - the `E_bias` / `E_addcmul` / `cb_partials` terms are inside `_footprint`, so the solve
      prices them; `_block_k_max` derives its fixed part from `_footprint`;
    - bias / gate / residual join the tensor list, and the `validate()` gate requires
      interleaved TILE epilogue tensors.
  - **Knobs** (single source in the program descriptor): `DEPTH_RESIDUAL = 2`,
    `EPILOGUE_BLOCK_TILES = 4` (measured flat, 1708 → 1696 µs, kept as a live knob),
    `SWIGLU_FAST_SILU = True` (see below).
- Accuracy achieved (PCC / relative RMS, limit in brackets):
  - PERF FOCUS 1, Qwen prefill 2048×5120×8704 bf16×bf4b LoFi swiglu: 0.999988 / 0.0085 [0.9995 / 0.03].
    The other Qwen prefill and FLUX swiglu cases are the same to 3 digits.
  - FLUX addcmul (128 / 256 / 2048 × 6144×3072, HiFi2): 0.999994 / 0.0037–0.0038.
  - FLUX time_mod 1×6144×52224, fp32 A, bias → bf16: 0.999991 / 0.0060.
  - 384×1536×1024, fp32 out: bias 0.00071, bias_relu 0.00086, swiglu 0.00159, addcmul 0.00077
    [0.99999 / 0.005].
  - 384×1536×1024, bf8b with 16-bit DEST: rms 0.010–0.024 [0.15].
  - 384×1536×1024, bf16×bf4b: rms 0.0017–0.0025 [0.01].
- Golden test progress (slices run):
  - cartesian interleaved epilogue cells: 240/240 pass, 48 xfail (the permanent fp32 × acc=False
    EXCLUSION);
  - interleaved loose epilogue cases: 13/13 pass, among them PERF FOCUS 1 (prefill 2048 swiglu,
    bf4b), PERF FOCUS 4 (FLUX 256 swiglu), the 3 FLUX addcmul cases and the fp32 time_mod bias.
  - The epilogue cells on height / block / dram-sharded placements stay xfail until Refinements 4, 5
    and 7.
  - Unit dir: 611 passed, 42 skipped (env-gated perf guard).
- Perf (device ns, fused vs the epilogue-none twin of the same shape and formats, one fresh run each):
  - swiglu 2048×5120×8704 bf4b LoFi: 1655 µs vs 1572 µs;
  - addcmul 2048×6144×3072 HiFi2: 1773 µs vs 1716 µs;
  - bias_relu 2048×256×512 bf8b: 20.4 µs vs 20.8 µs (noise);
  - bias 384×1536×1024: 102.9 µs vs 101.6 µs.
  - The split and the block are unchanged by the epilogue (11×9, 6×32 on PERF FOCUS 1). The output
    CB is half the size, which gives K-block 9 instead of 8.
  - Ablation with the chain compute stubbed (`CKL_ELTWISE_CHAIN_SKIP_COMPUTE`) gives 1564 µs, the
    same as the twin. The Interm / `cb_partials` plumbing is free, and the remaining overhead is the
    epilogue's own compute, which runs serialized after the matmul on each core.
  - That compute was SFPU-bound: the fp32-precision sigmoid inside silu took ~1.7k cycles per output
    tile. `SWIGLU_FAST_SILU` (bf16-precision sigmoid, applied only to non-fp32 outputs) cut it from
    124 to 83 µs, with swiglu accuracy unchanged at 3 digits.
- Issues encountered: none blocking.
  - The precompile farm's best-effort up-front compile fails on this box with an sfpi toolchain
    mismatch (`__xtt_vector8`). The tests compile locally and are unaffected.
  - **Finding for Refinement 3.** The swiglu epilogue still costs ~5% of PERF FOCUS 1. It sits on
    the critical path because each core runs it after its last K-block. Two levers: overlap it with
    the next block's K-walk (only matters when there are several blocks per core), or fold
    silu·up into the last K-block's PostComputeFn with a subblock-local gate/up permutation. The
    second needs a helper change: the packer would have to pack only half the subblock.
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_epilogue.py`, 40 cases:
    - 4 epilogues × 5 shapes (single K-block, 2-D grid, folded batch, M = 1, deep ragged K);
    - × 3 formats (bf8b with 16-bit DEST, fp32 out, bf16×bf4b with a bf8b bias);
    - × L1 A / out;
    - × a pinned multi-block-per-core walk.
  - `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_guard.py::test_perf_epilogues`: one representative per epilogue
    path at the model config, each with its epilogue-none twin.

## Refinement 3 — Speed up PERF FOCUS 1 (Qwen3.8 prefill gate_up + SwiGLU, 2048 tokens)
- Date: 2026-11-17
- What was done:
  - **Regime R1a `interleaved_2d_mcast`** (scheme-change). R1's region, blocking, CBs and compute
    kernel are unchanged; only the reader's operand source changes.
    - **Reader.** On a 2-D rectangle split, one injector per grid row-line reads each A K-block from
      DRAM and multicasts it into the line's `cb_act_tiles`. One injector per column-line does the
      same for B into `cb_weight_tiles` (`McastArgs` sender/receiver pipes; the handshake is "slot
      reserved"). Every core delivers A then B per K-block, so the two channels cannot deadlock.
    - **Kernel groups.** The injector roles are CT flags (`a_sends`, `b_sends`), one reader kernel
      group per role; R1 attaches both channels as absent.
    - **Uniform walk.** Every core walks the nominal `nb_m × nb_n` blocks, so the CB pointers stay
      in lockstep and the multicast lands at the sender's own slot address. Padded-tail blocks of
      ragged edge regions carry 0 valid tiles (the `block_extent` clamp in the reader and writer).
    - **Host.** `uses_operand_mcast()` predicate (knob `OPERAND_MCAST`); mcast-aware `read_traffic`
      (A once per row-line, B once per column-line), so the split now goes to the W-min 11×10
      rectangle on PERF FOCUS 1. Two `ttnn.Mcast` channels at disjoint semaphore ids; `rect` vs
      `rect_t` picks RowMajor or ColumnMajor lines.
  - **Staggered injectors** (`STAGGER_INJECTORS`, `injector_offsets()`): `Staggered` fixed senders
    with offsets chosen so no core injects both operands. Before this, core (0,0) read and
    multicast both operands every K-block. 494 → 464 µs.
  - **R1a gate** `MCAST_MIN_KBLOCK_BYTES = 32 KB`. Each round serializes injector read → handshake
    → multicast, so tiny K-blocks are latency-bound. 64×16384×256 (16-bit DEST, 64 K-blocks of
    16 KB) measured 119.8 µs under R1a against 107.7 µs under R1, so it stays on R1.
  - **Single-walk K split** (`SINGLE_WALK_K_BLOCKS = 2`, resolves the folded L1-ledger finding). A
    per-core walk of one K-block is split in two: the read overlaps compute, and the depth-2 second
    slot is no longer dead.
  - **Subblock tie-break knob** `SUBBLOCK_MIN_UNPACK = False`. Measured null: 2×2 is 477.8 µs vs
    463.7 µs for 1×4.
  - **Reused**: R1 split / blocking / CBs / compute kernel / writer. **Added**: the reader's mcast
    delivery path, role kernel groups, channel attachment, `block_extent` clamp, and the knobs above.
- Accuracy achieved: PERF FOCUS 1 (2048×5120×8704, bf16×bf4b, LoFi, swiglu): PCC 0.99992 /
  rel-RMS 0.0085 [0.9995 / 0.03]. Unchanged on every unit and golden case run.
- Golden test progress:
  - interleaved single-weight loose cases: 53/53 pass (among them PERF FOCUS 1 and 4, and the
    FLUX addcmul and time_mod cases);
  - cartesian interleaved TILE single-weight cells: 300 pass, 60 xfail (the permanent fp32 ×
    acc=False EXCLUSION), 0 fail, 0 XPASS;
  - unit dir: 618 passed, 42 skipped (env-gated perf).
- Perf (device ns, one fresh run per variant; before = this refinement's starting commit):
  - PERF FOCUS 1 fused: 1673 → 463.5 µs (target 564.5, roofline 428.7). Epilogue-none twin:
    1583 → 481 µs.
  - Guard set, 2-D shapes: 0.22–0.56× (e.g. 2048×9216×6144 HiFi2 4446 → 987 µs; 4096³ HiFi4
    2998 → 1294 µs; bf4b 2048×5120×4160 LoFi 1020 → 266 µs; FLUX addcmul 1804 → 438 µs).
  - 1-D and other R1 shapes: unchanged within ±1%.
  - L1-resident A/out (new guard cases): 128×5120×8704 swiglu 386 → 359 µs; 384×1536×1024
    98.5 → 30.7 µs.
- Bottleneck now (ablation on PERF FOCUS 1):
  - full run: 464 µs;
  - reader stubbed (CB sync kept): 449 µs;
  - epilogue chain also stubbed: 413 µs (the matmul + packer-L1-acc floor);
  - so the serialized swiglu epilogue is ~35 µs and exposed data movement is ~16 µs.
- Next levers (not done here; the target is met and each is its own structural change):
  - fold silu·up into the last K-block's pack (needs a matmul_block change to pack half a subblock);
  - the injector stall-shadow: a trid-tagged read of K-block kb+1 issued before multicasting kb.
    It also unlocks R1a for the tiny-K-block shapes now gated to R1.
  - Finding: 128×5120×8704 (Qwen prefill-128, 4 M-tiles) runs on a flat 68-core R1 split at 359 µs
    against `achievable` 105 µs. It is B-stream bound with B re-read per M-region; R1b / stream
    work (Refinement 9 territory).
- Issues encountered:
  - The precompile farm still fails on this box (sfpi `__xtt_vector8`), best-effort only.
  - `scripts/run_safe_pytest.sh -k "a and b"` splits the expression, so pass explicit test ids.
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_mcast.py` (7 cases):
    - R1a on `rect` and `rect_t`, with empty padded-tail blocks on both axes (bias, swiglu,
      addcmul, none);
    - staggered vs first-core injectors are bit-identical;
    - the single-walk K split.
  - `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_guard.py::test_perf_l1_resident`: L1-resident A/output on the
    R1a path.

## Refinement 4 — dram_sharded placement (regime R4: weight streaming from the DRAM banks)
- Date: 2026-11-17
- What was done:
  - **Op file.** `SUPPORTED["placement"]` now includes `dram_sharded`. `validate()` checks the R4 layout through `dram_sharded_topology()`: A is L1 WIDTH_SHARDED with all padded rows per shard and shards in core order; B is DRAM WIDTH_SHARDED, one column shard per bank (even width for swiglu); a requested output config is L1 WIDTH_SHARDED with no shard spec, or exactly the op's. The entry point allocates the output on the op-built spec, `dram_sharded_output_memory_config()`. The batched EXCLUSION stays.
  - **Host (`create_dram_sharded_program_descriptor`).**
    - Workers: bank w's optimal worker, `get_optimal_dram_bank_to_logical_worker_assignment(device, NOC_0)`, for every bank with a valid column.
    - Blocking (`choose_dram_sharded_blocking`): `block_n` = the bank shard width; `block_k = kw / s`, where `s` is the smallest divisor of the A shard width that fits L1 and the 16-bit-DEST chain cap; `block_m` is the largest divisor of the rows that fits; `s > 1` only with `block_m == 1`, so a sender's K-block is one contiguous run of its shard.
    - CBs: `cb_output_shard` (17) is backed on the output shard, 0 CB bytes. `cb_act_tiles` is also placed on every non-worker core the broadcast writes.
    - The A broadcast is one `ttnn.Mcast` channel: rotating senders = A's shard cores in shard order (one shard: explicit fixed sender); receivers = the workers' bounding rectangle; `handshake_cores` = the workers.
  - **Reused vs added.**
    - Reused: the reader, compute and writer kernels and their CB protocol; the R1 CT-arg lists, now factored into `_reader_ct` / `_writer_ct` / `_compute_ct`; `_footprint`, which gained an `out_in_place` term; `choose_subblock`; `l1_cb_budget`.
    - Added: the R4 descriptor branch; the reader's `dram_sharded` path (one coalesced bank read per K-block issued before the A round, the round's send/receive, and a sender-only path for non-worker A cores); compute `swiglu_natural_pairs` (a flat Strided walk, row stride 2, over natural (gate, up) bank columns); writer `out_in_place` (retire only).
- Accuracy achieved:
  - PERF FOCUS 2, 1×4352×5120 bf16×bf4b LoFi: PCC 0.999994, rel-RMS 0.0047 (gate 0.9995 / 0.03).
  - gate_up 32×5120×9216 swiglu: PCC 0.999988, rel-RMS 0.0085.
  - LM head 1×5120×16384: PCC 0.999994, rel-RMS 0.0047.
  - cartesian 384×1536×1024 bf16 HiFi4: PCC 0.999999, rel-RMS 0.0017 (gate 0.9999 / 0.01).
- Golden test progress:
  - dram_sharded cartesian (single weight): 310/310 pass, plus 60 xfail on the permanent fp32 × acc=False EXCLUSION.
  - dram_sharded batched: 90/90 xfail on the permanent EXCLUSION.
  - Qwen decode / LM-head loose cases: 10/10 pass.
  - Translated DRAM-sharded tests (`test_served_shapes_blackhole`, `test_cores_per_bank`, `test_program_cache_reuses_the_program`): 57/57 pass.
  - Regression net, unit files `test_gen_dit_minimal_matmul_addcmul_fused`, `_epilogue`, `_extended`, `_mcast`: 73/73 pass.
- Perf, first R4 build (device ns, one fresh run each):
  - PERF FOCUS 2: 42.7 µs (achievable 36.9, roofline 27.2);
  - LM head 1×5120×16384: 147.8 µs (127.0);
  - gate_up 32×5120×9216 swiglu: 102.6 µs (64.0);
  - cartesian 384×1536×1024 (48 one-tile A shards, 48 serialized rounds): 136.5 µs.
  - Finding for Refinement 6: the B stream runs at ~64% of DRAM peak on PERF FOCUS 2, because each K-block's bank read waits its own barrier before the next is issued (the trid double-issue lever). Tiny A shards make the run round-latency-bound (one handshake per shard).
- Issues encountered:
  - The mcast helper's rotating sender needs a rectangular receiver group, and its irregular multicast is capped at 3 rectangles. The Blackhole bank workers are 8 scattered single cores (columns 0 and 6), so the receivers are their bounding rectangle with the handshake restricted to the workers.
  - `run_safe_pytest.sh --profile` splits a `-k` "or" expression; profile through the perf guard file instead.
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_dram_sharded.py` (11 cases):
    - decode with 8 / 10 rotating senders;
    - 64 and 32 one-tile shards (M = 1, bias, addcmul);
    - multi-row A (12 and 64 rows; an fp32 M split; swiglu);
    - a single shard (fixed sender) with the 16-bit-DEST K split;
    - a ragged last bank (N = 704) with the output shard order checked;
    - a host plan test pinning the K and M splits.
  - Perf guard `test_perf_dram_sharded` (4 R4 representatives, among them PERF FOCUS 2).

## Refinement 5 — block_sharded placement (regime R3: cross-core A K-slice exchange)
- Date: 2026-11-17
- What was done:
  - **Op file.** `SUPPORTED["placement"]` now includes `block_sharded`. `validate()` runs `_validate_block_sharded()`: B interleaved; A L1 BLOCK_SHARDED, ROW_MAJOR, a rectangular grid of exactly (K shards) × (M shards), whole-tile shards; the output L1 BLOCK_SHARDED on A's grid with A's shard height, ROW_MAJOR, whole-tile width that owns every output column. The requested spec is honoured exactly; with `memory_config=None` the op builds the default (`block_sharded_output_memory_config`: `[shard_h, ceil(out_n_tiles / cols)·32]`). Layout errors map to `UnsupportedAxisValue`.
  - **Host (`create_block_sharded_program_descriptor`).**
    - Topology (`block_sharded_topology`): core (c, r) owns A rows of grid row r × output shard c; K-block kb = the A shard of grid column kb (`num_k_blocks` = grid columns, `block_k` = shard width, a ragged last K shard via `last_block_k_tiles`).
    - Blocking (`choose_block_sharded_blocking`): `block_n` = the output shard's B columns (×2 swiglu), output packed in place (`cb_output_shard`); `block_m` = the largest divisor of the shard rows that fits. Fallback: whole shard rows with an N split, output streamed through `cb_output_tiles` and the writer's (sharded, all-local) accessor.
    - CBs: `cb_act_shard` (index 5) backed on A's shard (zero-copy); `cb_act_tiles` for peer K-slices; `cb_weight_tiles` / `cb_partials` / epilogue rows as R1.
    - Exchange: one `ttnn.Mcast` channel, one group per grid row, `McastRotatingSenderConfig()` (senders rotate in column = K order). Knob `BS_ROW_MCAST` (default True); False = the unicast stepping stone.
  - **Reader** (`block_sharded` branch): per K-block, B's column slice read from DRAM first (R1's per-tile reads, factored into `read_weight`), then the A round. Own turn: push the resident shard rows into `cb_act_shard` (no NoC). R3a: send them from L1 to the row peers' reserved `cb_act_tiles` slot. Peer turn: `receive(kb)`, or (unicast) read the peer's shard tiles through A's sharded accessor (`read_act`). One barrier per K-block. Under the multicast every core also reserves / pushes its own round's slot so the row's CB write pointers stay in lockstep.
  - **Compute**: `OwnShardSource` (`In0SourceFn`) selects `cb_act_shard` for K-block `own_kb`; `RetireOwnRoundSlot` (`PostKBlockFn`) pops the own round's lockstep slot under the multicast. Other regimes pass `own_kb = NO_OWN_KB`.
  - **Reused**: R1 reader A/B read loops (now lambdas shared by R1 and R3), compute kernel and helpers, the writer (in place or accessor), `_reader_ct` / `_writer_ct` / `_compute_ct`, `_footprint`, `choose_subblock`, `l1_cb_budget`, the `ttnn.Mcast` attachment. **Added**: the R3 descriptor branch, topology / blocking / default output config, reader R3 branch (3 CT args, 1 RT arg), the two compute functors (2 CT args, 1 RT arg).
- Accuracy achieved:
  - PDL res4 reduce 8192×512×256 bf8b LoFi bias_relu: PCC 0.99984, rel-RMS 0.021 (gate 0.999 / 0.06).
  - PDL res5 shortcut 2048×1024×2048 (ragged last grid row: 2048 = 9×224 + 32): PCC 0.99988, rel-RMS 0.017.
  - PDL ASPP projection 2048×1280×256 (5-tile K shards): PCC 0.99984, rel-RMS 0.021.
  - cartesian 384×1536×1024 bf16 HiFi4: PCC 0.9999985, rel-RMS 0.0017 (gate 0.9999 / 0.01).
- Golden test progress:
  - `test_golden.py -k block_sharded`: 311 passed, 150 xfailed, 0 failed, 0 XPASS. That is 300/300 single-weight cartesian cells plus all 11 PDL loose cases (res4 / res5 / ASPP 1×1 / ASPP pool / ASPP projection / res4 shortcut). The xfails are 60 cells on the permanent fp32 × 16-bit-DEST EXCLUSION and 90 batched-weight cells (`weight_batch=batched` is not supported yet; Refinement 7).
  - Regression net: unit files `test_gen_dit_minimal_matmul_addcmul_fused`, `_epilogue`, `_extended`, `_mcast`, `_dram_sharded`: 84/84 pass.
- Perf (device ns, PDL configs bf8b LoFi, one fresh run each; perf guard `test_perf_block_sharded`):

  | PDL case | row mcast (default) | unicast stepping stone | stock |
  |---|---|---|---|
  | res5 shortcut 2048×1024×2048 | 79.8 µs | 91.4 µs | 72.4 µs |
  | res4 reduce 8192×512×256 bias_relu | 18.7 µs | 45.8 µs | 16.6 µs |
  | res5 expand 2048×512×2048 | 45.6 µs | 48.0 µs | 24.2 µs |
  | ASPP 1×1 2048×2048×256 bias_relu | 19.6 µs | 52.5 µs | 13.8 µs |

  - The rotating row multicast is 1.05–2.7× faster than unicast, so it is the default.
  - Finding (not done here; the heading scopes B to per-core DRAM reads): the wide-N shapes are B-bound. B crosses DRAM once per grid row (res5 expand: about 11 MB, 10 rows). The next lever is R3a's B column multicast: B is read once per grid column by a fixed or staggered injector and multicast down the column, as in R1a's `weight` line channel. The per-K-block A/B ordering is the same as R1a's, so it stays deadlock-free.
  - Finding: 1-tile K shards (res4 expand, K = 256 on 8 columns) make every round a 1-tile-wide K-block, which is latency-bound per handshake.
- Issues encountered:
  - The rotating sender sits inside its own receiver group, so its multicast loopback-writes its own `cb_act_tiles` slot. Solution: a lockstep slot on the own round, reserved and pushed by the reader and retired unread by compute.
  - The 16-bit-DEST in-DEST K-chain cap (`DEST16_BLOCK_K_MAX`) is not applied to R3, because `block_k` is the shard width. Every golden cell has `shard_k ≤ 8`.
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_block_sharded.py` (12 cases):
    - cartesian-shaped cells across dtypes and epilogues;
    - PDL res5 with a ragged last grid row;
    - ASPP pool (M = 1, 8×1 grid, bf16 → bf8b);
    - a ragged last K shard together with a grid column that owns no output columns;
    - a single K shard (no exchange);
    - unicast vs multicast bit-identical;
    - the default output placement;
    - the M-split and the N-split streamed-output fallbacks under a forced L1 budget.
  - Perf guard `test_perf_block_sharded`: 4 PDL representatives × {mcast, unicast}.

## Refinement 6 — Speed up PERF FOCUS 2 (Qwen3.8 decode MLP down)
- Date: 2026-11-17
- What was done:
  - **Bottleneck first.** Ablation of the Refinement 4 build (42.8 µs) on PERF FOCUS 2 (1×4352 @ 4352×5120 bf4b, LoFi, fp32 DEST): compute stubbed 29.7 µs, B stubbed 40.0, B + A stubbed (compute only) 38.7, all stubbed 10.0 (the A rounds). One worker per bank did 136 × 20 tile-matmuls: **compute-bound**, not B-bound as the R4 finding assumed.
  - **Lever 1 — `cores_per_bank` split** (`DS_CORES_PER_BANK`, auto through `DS_CORE_N_TILES_MIN = 4`). `ds_cores_per_bank()` picks the largest C dividing the bank width into ≥ 4-column slices (whole swiglu pairs) with C · banks ≤ grid; `_ds_bank_cores()` assigns bank w's optimal worker plus its C − 1 nearest free cores. Each worker streams its slice of every K row (`ds_row_reads`: one read per K row; a slice wholly in the last bank's padding reads nothing), computes `block_n = sw / C`, and streams its output through `cb_output_tiles` + the writer's sharded accessor into the bank's output shard on the primary worker. C = 1 keeps the in-place Refinement 4 path. The op-built output placement is unchanged (`primary_ranges`). PF2: C = 5, 40 workers: 42.8 → 34.8 µs (compute-only 10.6 µs; DM-only 32.9 µs now binding).
  - **Lever 2 — A rounds on the writer** (`DS_ACT_ON_WRITER = True`, the `split_reader` idea). Ablation after lever 1: B + compute 30.1 µs, A + compute 14.2 µs, full 35.0 µs — the rounds sat between the reader's B issue and its barrier. The round implementation is now one shared header (`kernels/gen_dit_minimal_matmul_addcmul_fused_ds_act.hpp`: `ActKBlocks`, `worker_round`, `send_only`) used by the reader (knob False) or the writer (knob True, BRISC / NoC1, Mcast `act` channel on `DS_ACT_WRITER_NOC`). The writer produces `cb_act_tiles` per block row, then drains that row's output; non-worker broadcast cores run only the writer. 35.0 → 28.9 µs.
  - **Lever 3 — trid B ring** (`DS_B_AHEAD`, `DS_DEPTH_WEIGHT`, `trid_double_issue`): the R4 reader's B stream became a ring of T K-blocks in flight, each retired by `async_read_barrier_with_trid` (`ds_weight_depth()` sizes `cb_weight_tiles`). Measured T = 1/2/3 at depth 4: 28.9 / 28.9 / 29.0 µs (writer-side A), and +3% on gate_up at T ≥ 2; with reader-side A T ≥ 2 was 3–5% slower. Five slice readers per bank already saturate it (B alone 27.9 µs vs the 27.2 µs roofline), so the knob is parked at T = 1 / depth 2 (no L1 cost) and kept live (unit-tested at T = 2, 3).
  - **Reused**: the R4 descriptor branch, topology, blocking solve, `_footprint` (new `depth_weight` term), the writer's accessor path (R3 fallback) for split slices, the compute kernel unchanged. **Added**: topology fields `primaries` / `cores_per_bank` / `core_n_tiles` / `out_in_place`, `ds_cores_per_bank`, `_ds_bank_cores`, `ds_weight_depth`; reader CT args 27–30 (`ds_row_reads`, `ds_weight_depth`, `ds_b_ahead`, `ds_reader_act`; R3 and accessor CT args shifted); writer CT args 8–15 (the A-round role) and RT arg 12 (A address) under `ds_act`; R1 / R3 writers attach the `act` channel absent.
- Accuracy achieved (LoFi, fp32 DEST, bf16 × bf4b; gate 0.9995 / 0.03):
  - PERF FOCUS 2 1×4352×5120: PCC 0.999993, rel-RMS 0.0050.
  - gate_up 32×5120×9216 swiglu: PCC 0.999984, rel-RMS 0.0088.
  - LM head 1×5120×16384: PCC 0.999993, rel-RMS 0.0049.
- Golden test progress:
  - `test_golden.py -k dram_sharded` (cartesian): 310 passed, 150 xfailed (the permanent EXCLUSIONs).
  - `test_op_loose -k dram_sharded`: 10/10 (Qwen decode, LM head); `-k "block_sharded or PERF FOCUS 1"`: 12/12.
  - `test_translated.py` DRAM-sharded (`served_shapes_blackhole`, `cores_per_bank`, `program_cache_reuses`): 57/57.
  - Unit regression net (`test_gen_dit_minimal_matmul_addcmul_fused`, `_epilogue`, `_extended`, `_mcast`, `_dram_sharded`, `_block_sharded`): 98/98; `_dram_sharded` alone 15/15 after the knob cases were added.
- Perf (device ns, one fresh run each; whole perf guard set new vs the Refinement 5 commit):

  | case | before | after | stock |
  |---|---|---|---|
  | PERF FOCUS 2 1×4352×5120 | 42.9 µs | **29.2 µs** | 36.9 µs |
  | LM head 1×5120×16384 | 148.5 µs | 105.8 µs | 127.0 µs |
  | gate_up 32×5120×9216 swiglu | 103.4 µs | 63.1 µs | 64.0 µs |
  | cartesian 384×1536×1024 (C = 1) | 137.0 µs | 137.0 µs | — |

  Every non-R4 guard row is within ±1% except block_sharded res5 shortcut (+3.0% in the sweep; re-measured 3× each: 79.1 vs 78.5 µs median, +0.8%, noise).
  - Bottleneck now: the B stream (compute-stubbed 28.8 µs ≈ full; B alone 27.9 µs, ~97% of the DRAM roofline). Remaining ~1.5 µs is fixed cost (first K-block's exposed B latency, the output tail); next lever would be a smaller first K-block so compute starts sooner. Not done: within ~6% of the roofline.
- Issues encountered:
  - A non-template `static_assert` inside a discarded `if constexpr` branch still fires (moved the condition into a comment).
  - `run_safe_pytest.sh --profile` with a `-k` containing spaces is split by the Tracy wrapper; select by test id instead.
  - The remote JIT precompile fails on this box (`__xtt_vector8`); it is best-effort and the tests compile locally.
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_dram_sharded.py::test_cores_per_bank_split` (4 knob sets on N = 704 with bias: C = 3 with padding-only slices / C = 1, A rounds on writer / reader, B ring T = 1 / 2 / 3).
  - `test_plan_blocking` now pins the PERF FOCUS 2 split (C = 5, 4-column slices, 40 distinct workers, primaries first).

## Refinement 7 — height_sharded placement + batched weights (local shards, independent batch split)
- Date: 2026-11-17
- What was done:
  - **height_sharded = regime R2, built as R3's single-K-shard case.** `height_sharded_topology()` validates A (L1 HEIGHT_SHARDED, whole-tile shards holding all of K) and the requested output (L1 HEIGHT_SHARDED on A's cores, A's shard height and orientation, the whole output width; `height_sharded_output_memory_config()` is the default when `memory_config` is None). It returns a `BlockShardedTopology` with `cols = 1`, `shard_k = K` and an explicit `core_list` (the shard cores in shard order through `ttnn.corerange_to_cores` with the shard orientation), so any core set works, e.g. PDL's 103 cores = 9 full grid rows plus a partial one. The R3 descriptor (`create_block_sharded_program_descriptor`, now `placement`-aware) runs it unchanged otherwise.
    - **A is consumed in place.** With a single K shard (`topo.act_resident`) the compute kernel's A operand is `cb_act_shard` itself (compute CT arg 0), backed on the resident shard by `cb_descriptor_from_sharded_tensor`. The reader only `cb_push_back`s it, with no NoC read and no TensorAccessor on the own shard, and `cb_act_tiles` is not allocated (`_footprint(..., act_cb=False)`).
    - **Block.** `shard_m_tiles × out_n` with `block_k = tensor_k_tiles` (one K-block). The output is packed in place into `cb_output_shard`. Fallback when B's whole-K × whole-N block does not fit L1: the shard rows with N split, the output streamed through `cb_output_tiles` and the writer's local accessor writes.
    - **`cb_weight_tiles` depth** is 1 when the core's whole walk is one K-block (`_weight_depth`): the second slot could never fill. This frees L1 for the coarser in-place block.
  - **Batched weights = regime R1d.** Interleaved A needed no kernel change: `grid_b > 1` in the factorization (flat placement), `weight_batch_stride` in the reader, `MatmulBlockShape.batch = block_batches` were all already plumbed. SUPPORTED and the gate are widened; B must be interleaved TILE (the existing gate).
    - On R2 / R3, `ShardRows` / `shard_rows()` maps each A shard onto (batch, rows) so that no block straddles two batches. Either the shard lies inside one image (`img_m % shard_m == 0`: per-shard b0 / row0), or it holds whole images (`shard_m % img_m == 0`: `block_batches = shard_m / img_m`, `block_m = img_m`, pushed image by image). Any other shard height is refused through validate().
    - The reader skips B reads for a shard's padded batch slots.
  - **Reused**: R3's topology / blocking solve / descriptor / reader `block_sharded` walk / compute `In0SourceFn` path / writer in-place and accessor paths, R1's batch walk. **Added**: `BlockShardedTopology.core_list` / `core_set` / `act_resident`, `height_sharded_topology`, `height_sharded_output_memory_config`, `ShardRows` + `shard_rows`, `_weight_depth`, `_footprint(act_cb=)`, `plan_block_sharded(placement=)`; one `batch_valid` guard in the reader; op-file `_validate_height_sharded`, `_check_shard_batches`.
- Accuracy achieved (PCC / rel-RMS against gate):
  - PDL HS res2 shortcut 32768×128×256 bias (bf8b, LoFi): 0.99982 / 0.0169 (gate 0.999 / 0.06).
  - PDL HS res2 reduce bias_relu: 0.99916 / 0.0175.
  - PERF FOCUS 3 (batched, bf8b, 16-bit DEST): 0.99939 / 0.0172 (gate 0.997 / 0.15).
  - Batched (1,4,128,128)×(1,4,128,256) bf16: 1.000000 / 0.0017 (fp32 DEST), 0.99998 / 0.0064 (16-bit) on HS, interleaved and block_sharded alike.
  - HS M=1 K=2048 with 16-bit DEST: 0.99964 / 0.039. The one-K-block walk keeps a 64-tile chain in DEST; the gate is 0.15.
- Golden test progress:
  - Cartesian `height_sharded`: 450 passed, 90 xfailed (the permanent fp32 × 16-bit-DEST EXCLUSION).
  - Cartesian batched on interleaved + block_sharded: 150 passed. The batched dram_sharded cells xfail as the permanent EXCLUSION.
  - Loose: 12/12 PDL height-sharded cases plus PERF FOCUS 3.
  - Translated `-k batched`: 2/2 (true bmm cell, batched row-vector bias). `-k "sd_matmul or bert"`: 15 passed, as before.
  - Unit regression net (`test_gen_dit_minimal_matmul_addcmul_fused`, `_epilogue`, `_extended`, `_block_sharded`): 78/78.
- Perf (device ns, one fresh run each; new perf-guard rows `test_perf_height_sharded`, `test_perf_batched`):

  | case | genify | stock |
  |---|---|---|
  | PDL res2 shortcut 32768×128×256, 103 cores | 14.6 µs | 9.8 µs |
  | PDL res3 expand 8192×128×512, 86 cores | 18.7 µs | 8.2 µs |
  | PDL res3 reduce 8192×512×128 bias_relu | 20.2 µs | 6.9 µs |
  | PDL res2 reduce 32768×256×64 bias_relu | 9.7 µs | 5.0 µs |
  | PERF FOCUS 3 batched 32×512×128×1024 | 70.8 µs | 123.0 µs |

  - Finding: R2 is bound by B's DRAM traffic. Every shard core reads the whole K×N B, so res3 reduce moves ≈ 6 MB, ≈ 13 µs at 460 GB/s, against 20.2 µs measured. The fix is the deferred R2a `height_sharded_mcast_b` (B once from DRAM, multicast to the shard cores), which the verifier keeps as a report note (no PDL height-sharded case is perf-flagged).
  - PERF FOCUS 3 already beats `achievable_ns`. That is Refinement 8's baseline.
- Issues encountered: None. Every new case passed on its first device run.
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_height_sharded.py`, 15 cases:
    - cartesian-shaped HS cells across dtypes and epilogues;
    - PDL HS on 103 and 86 cores (ragged last shard, bf16 → bf8b output);
    - batched B with one image per shard, and with whole images per shard (ragged, plus addcmul);
    - batched B on block_sharded swiglu, and on interleaved none / swiglu / addcmul with bf8b and 16-bit DEST;
    - COL_MAJOR orientation together with the default output placement;
    - the N-split fallback under a forced L1 budget;
    - the shard → batch mapping rules.
  - Perf guard: `test_perf_height_sharded` (4 PDL shapes) and `test_perf_batched` (PERF FOCUS 3).

## Refinement 8 — Speed up PERF FOCUS 3 (PDL bilinear upsample, H pass: batched weight)
- Date: 2026-11-17
- What was done:
  - **Bottleneck first.** Ablation of the Refinement 7 build on PERF FOCUS 3 (32 × 512×128 @ 128×1024 bf8b, B in L1, LoFi, 16-bit DEST; split 32×1×3, one 16×12 block per core, one K-block):

    | run | time |
    |---|---|
    | full | 70.5 µs |
    | compute stubbed | 66.8 µs |
    | reads stubbed | 62.7 µs |
    | writes stubbed | 30.8 µs |
    | write-only | 59.9 µs |
    | read-only | 20.3 µs |
    | compute-only | 10.9 µs |
    | all stubbed | 0.7 µs |

    So the output DRAM write stream (17.8 MB) binds. The reads (A re-read 3× from DRAM, 6.6 MB, plus B 4.4 MB from L1) sit before compute as a whole-region prologue and contend with the writes for DRAM. Write-only time does not move with core count (32 / 64 / 96 cores: 62 / 58 / 59–60 µs): it is a DRAM-side limit of ≈ 300 GB/s for 1088 B interleaved tile writes.
  - **Lever 1 — operand residency** (`RESIDENT_SPLIT_BLOCKS = 4`, `_resident_split`). A one-block, one-K-block S1 walk that K cannot split is split along ONE axis. The smaller per-core operand stays fronted in its CB across the blocks: matmul_block `WaitAndRetainOnLastBlock` on it, and the compute kernel pops it after its last use, the lifecycle that policy hands the caller.
    - `act_resident`: A held per M-block across its N-blocks; B streams.
    - `weight_resident`: B held across the M-blocks; A streams.

    The reader reads and pushes, or line-delivers under R1a, the resident operand only on its first block. Every core of an R1a line walks the same nominal sequence, so the skipped deliveries match. The split is refused when it would drop the R1a multicast (a smaller K-block under `MCAST_MIN_KBLOCK_BYTES`: 2048×256×512 bf8b had measured +11%). N-block width sweep on PERF FOCUS 3 (32×2×1): 16 / 8 / 4 columns = 74.9 / 65.0 / 68.5 µs, so 4 blocks.
  - **Lever 2 — L1-discounted split ranking** (`L1_READ_COST = 0.25`, `Geometry.a_in_l1` / `b_in_l1`). The ranking used to count L1-sourced bytes like DRAM bytes, so PERF FOCUS 3 re-read A from DRAM 3× to save L1 B reads. Discounted, it picks 32×3×1 with A resident: A crosses DRAM once, and B is re-read from L1 over NoC0, overlapped with the write stream.

    | split / residency | time |
    |---|---|
    | 32×1×3 none (old) | 69.7 µs |
    | 32×1×3 weight | 70.2 µs |
    | 32×1×3 act | 72.5 µs |
    | 32×3×1 none | 107 µs |
    | 32×3×1 weight | 103 µs |
    | 32×3×1 act | 65.2–65.9 µs |
    | 32×2×1 act | 65.0 µs |
    | 32×1×1 act | 68.7 µs |

    Residency is also counted in `read_traffic` (a resident operand is read once per core).
  - **Lever 3 — output write batching** (`OUT_WRITE_BATCH_ROW_GROUPS`, `Blocking.write_batch`, writer CT arg 16). The writer drains several row groups per wait / flush / pop, and `cb_output_tiles` holds `DEPTH_OUT` batches. Measured 65.0 / 65.7 / 66.0 µs at 1 / 4 / 8: the writer never stalled on its flushes. It is parked at 1 (byte-identical CB size) as a live knob, unit-tested at 4.
  - **Measured and not kept:**
    - two batches per core (`block_batches` co-tune; 16×3×1 / 16×2×1 / 16×1×3): 81.6 / 77.9 / 71.6 µs;
    - writer on NoC0: 107 µs;
    - output bank-stagger (write-only −3.5%, full within noise), N-block start rotation per core, posted writes: all within noise;
    - deeper A (whole region) and B CBs: within noise.
  - **Reused**: R1's blocking solve (S1 branch), `read_traffic`, the reader's R1 / R1a K-block path, compute `run_matmul` (its input policies are now CT-selected), the writer's row-group loop. **Added**: `Blocking.weight_resident` / `act_resident` / `write_batch`, `_resident_split`, `choose_blocking` (write-batch wrapper around `_choose_blocking`), `Geometry.a_in_l1` / `b_in_l1`; reader CT args 20–21 (later args shifted by 2), compute CT args 22–23 and R1 RT arg 2 (`nb_n`), writer CT arg 16 (accessors shifted by 1).
- Accuracy achieved (PCC / rel-RMS):
  - PERF FOCUS 3: 0.99892 / 0.0172 on 32×3×1 with A resident (gate 0.997 / 0.15).
  - 2048×128×3072 bf16 fp32 DEST: 0.99989 / 0.026.
  - Ragged 300×96×320: 0.99990 / 0.026.
- Golden test progress: `test_golden.py -k "(loose and interleaved) or (not loose and interleaved and (A1x1x2048x256 or batched))"`: 204 passed, 30 xfailed (the expected EXCLUSIONs). Unit net: `test_gen_dit_minimal_matmul_addcmul_fused`, `_mcast`, `_extended`, `_epilogue` 73/73; `_height_sharded`, `_block_sharded`, `_dram_sharded` 42/42; new `_residency` 14/14.
- Perf (device ns; median of 5 for the first two rows, median of 3 for the rest):

  | case | before | after |
  |---|---|---|
  | PERF FOCUS 3 (batched upsample H pass) | 70.3 µs | **65.2 µs** |
  | PDL upsample W pass (A / out in L1) | 15.6 µs | **12.7 µs** |
  | 2048×256×512 bf16 HiFi4 / HiFi2 | 15.3 / 14.7 µs | 13.6 / 12.6 µs |
  | 2048×128×3072 bf16 HiFi4 / HiFi2 | 55.0 / 51.0 µs | 52.0 / 49.0 µs |
  | 2048×256×512 bf8b LoFi 16-bit DEST (multicast gate) | 8.89 µs | 8.82 µs |

  The rest of the guard set is unchanged in plan; one run each:
  - PERF FOCUS 1: 465.5 µs.
  - PERF FOCUS 2: 29.7 µs.
  - Block-sharded res5 expand: 45.8 µs.
  - 1×6144×6144: 316.3 vs 321.0 µs.
  - 4096³: 1293 vs 1294 µs.
  - L1 384×1536×1024: 31.1 vs 30.8 µs.
  - HS res3 expand: 18.7 vs 18.9 µs.
  - 32×1024×2048: 24.4 vs 23.9 µs (+2.1%, noise band).
  - Bottleneck now: the interleaved DRAM write stream. Write-only is 59–61 µs; full is 65 µs, which is that floor plus ~5 µs of read prologue (each core reads its resident A and first B block before its first write). A next lever would be a B multicast inside each batch's 3-core group (B is re-read 3× from L1, 13 MB on NoC0) or a staggered start. Not done: it is a scheme change, and the gap is ~8% above a measured write floor.
- Issues encountered:
  - The R1a multicast gate interacts with any block-shrinking lever. A split that drops the line multicast must be refused; added as an explicit check.
  - Device-time noise on this write-bound shape is ±5% run to run, with occasional +10% outliers, so every decision here used medians of 3–5 runs.
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_residency.py`, 14 cases:
    - the PERF FOCUS 3 split under both `L1_READ_COST` settings;
    - weight / act residency on R1a, with every epilogue family and bf8b swiglu;
    - the L1 W pass;
    - ragged M;
    - residency off;
    - the write-batch knob at 4 (with none and swiglu epilogues).
  - Perf guard `test_perf_upsample_w_pass`.

## Refinement 9 — Speed up PERF FOCUS 4 (FLUX.2 prompt-stream FF1 + SwiGLU, 256 tokens)
- Date: 2026-11-17
- What was done: built regime **R1b `interleaved_stream_mcast_a`** and co-tuned it.
  - **Starting point.** PERF FOCUS 4 (A 1×256×6144 bf16 × B 6144×18432 bf16, HiFi2, fp32 DEST, swiglu) ran R1a on an 8×9 split (72 cores): B crossed DRAM once, but only the 9 column injectors read it, ~25 MB each, so those injectors bound the run at 1125 µs.
  - **R1b topology.** A 1-D N split (`grid_m' = 1`, 96 cores, block 8×6, 2×2 subblock). Every core streams its own B columns from DRAM on the reader (NCRISC / NoC0). ONE injector reads each A K-block and multicasts it to every core's `cb_act_tiles` slot. The broadcast runs on the **writer RISC** (BRISC / NoC1), which becomes `cb_act_tiles`' producer on every core (reserve → ack or send → push), so the A handshake never stalls the B stream. The compute kernel is unchanged. Wiring: reader CT 22 is now `operand_mode` (0 R1 / 1 R1a / 2 R1b); writer CT 8 is `act_mode` (0 / 1 R4 rounds / 2 R1b stream), plus CT 17–20 (last K-block, A page size, A residency, injector ahead) and A's accessor after the output's. One `ttnn.Mcast` channel: a fixed in-group sender; a flat split's partial last row makes the receiver set a second rectangle. 1125 → 683 µs.
  - **`Q_N_ROW_AWARE`.** On a 1-D split a core owns all `core_m` rows, so a subblock of height h (largest power of two ≤ 4 dividing `core_m`) needs only `4/h` columns. FF1: `core_n` 8 → 6, 72 → 96 cores, subblock 1×4 → 2×2.
  - **`ACT_STREAM_DEPTH = 4`** (operand rings in K-blocks on an R1b K-walk). Carried in `Blocking.depth_act` / `depth_weight`; the L1 solve and the CB sizes both read it there, and the solve shrinks `block_k` (20 → 10) to pay for it. Every core waits for each K-block's A round, so the slowest core's B read gates the next broadcast; depth gives that coupling slack. Measured FF1 683 / 666 / 633 / 634 µs at depth 2 / 3 / 4 / 5; depth 6 drops the K-block under the R1b gate.
  - **`ACT_STREAM_AHEAD = 2`** (injector stall-shadow). The injector reserves K-block kb+1's slot and issues its reads (read-trid ring) before multicasting kb. Effect: −3 to −4% on the injector-heavy shapes (context_embedder 362.6 → 349.8 µs, text-encoder down 761 → 732 µs); within noise on FF1 (median of 3: 638 at ahead=1, 645 at ahead=2).
  - **Ranking and gates** (`read_traffic`, `uses_act_stream`):
    - R1b counts A once and B per core, capped by the single injector's throughput: `max(A + B, ACT_STREAM_INJECTOR_COST · A)`, cost 18. The B stream runs at ~411 GB/s; one injector's A read + multicast at ~23 GB/s. Without the cap, text-encoder down 512×16384×5120 (A = 19% of B) went R1b at 760 µs against 552 µs under R1a.
    - R1b requires a weight-streaming shape (B bytes ≥ output bytes): the A rounds share the writer RISC with the output drains. Without the gate, x_embedder 2048×128×3072 went R1b at 62.8 µs against 48.5 µs.
    - The existing gates still apply: an A K-block of at least `ACT_STREAM_MIN_KBLOCK_BYTES` = 32 KB, single batch.
  - **Reused:** R1's split, blocking, CBs, compute kernel and block walk; the reader's R1 B path; the writer's block walk; `ttnn.Mcast` + `McastArgs`; the trid helpers. **Added:** `operand_mode()`, `uses_act_stream()`, `_attach_act_stream()`, `_row_subblock_h()`, `_stream_depths()`, the `Blocking` depth fields, the writer's A-stream role, 7 knobs.
- Perf (device ns; one fresh run each unless noted; old = `ACT_STREAM_MCAST = Q_N_ROW_AWARE = False`):

  | case | before | after | stock |
  |---|---|---|---|
  | **PERF FOCUS 4** FF1 256×6144×18432 swiglu | 1125.4 µs | **645 µs** (median of 3; 630–646) | 865.9 µs (roofline 508.6) |
  | its epilogue-none twin 256×6144×9216 | 558.9 µs | **321 µs** | 452.9 µs |
  | guidance linear_2 1×6144×6144 bf16 | 308.3 µs | 206 µs | 192.1 µs |
  | timestep linear_2 1×6144×6144 fp32 | 406.9 µs | 209 µs | 195.4 µs |
  | context_embedder 256×15360×3072 | 2225.8 µs | 351 µs | 405.1 µs |
  | attn out txt 256×6144×3072 addcmul | 887.7 µs | 144 µs | 193.2 µs |
  | attn out 128×6144×3072 addcmul | 526.4 µs | 119 µs | — |
  | FF2 txt 256×9216×6144 | 569.5 µs | 323 µs | 456.2 µs |
  | text-encoder qkv 512×5120×3072 bf8b | 1314.2 µs | 232 µs | 139.2 µs |
  | time_mod 1×6144×52224 fp32 + bias | 1819.9 µs | 1601 µs | 2310.7 µs |
  | timestep linear_1 1×256×6144 fp32 | 19.6 µs | 10.0 µs | 13.1 µs |
  | Qwen prefill-128 gate_up (A / out in L1, bf4b) | 392.9 µs | 114 µs | — |
  | cartesian 32×1024×2048 / 1×2048×1536 | 23.8 / 36.9 µs | 12.9 / 19.7 µs | — |
  | x_embedder 2048×128×3072, text-encoder down 512×16384×5120 | 48.5 / 552 µs | 47.5 / 552 µs (plans unchanged) | 62.9 / 508.6 µs |

  Guard set, plans unchanged (writer / reader CT layout only): PERF FOCUS 1 465.3 µs (465.5), PERF FOCUS 2 29.6 (29.7), PERF FOCUS 3 65.5 (median of 5; 65.2), BS res5 expand 46.1 (45.8), HS res3 expand 18.6 (18.7), 4096³ 1292.5 (1293), W pass 12.8 (12.7), L1 384×1536×1024 31.2 (31.1).
- Bottleneck now (FF1, ablation with hooks in `agent_logs/refinement9_ablation_hooks.patch`):
  - Measured times (depth 4):
    - full: 633 µs
    - compute stubbed (B stream + A broadcast): 578 µs
    - B stream alone, A and compute stubbed: 550 µs (226 MB at ≈ 411 GB/s, interleaved 2 KB tile reads)
    - compute alone: 274 µs
    - everything stubbed: 16 µs
  - So the run is **B-DRAM-stream-bound**; compute overlaps it within ~55 µs.
  - The A lockstep costs ~28 µs on the bare B stream, but helps once compute runs: with compute on and A stubbed, the run takes 744 µs against 688 µs, because the cores drift apart and lose DRAM-row locality.
  - Same-bank coalesced B reads (perf-only ablation) were slower: 627 µs against 578 µs.
- Accuracy achieved (PCC / rel-RMS, HiFi2, fp32 DEST):
  - FF1 swiglu: 0.999990 / 0.0084
  - twin: 0.999983 / 0.0046
  - guidance: 0.999995 / 0.0047
  - timestep fp32: 0.999994 / 0.0067
  - context_embedder: 0.999986 / 0.0046
- Golden test progress: `test_golden.py -k "(loose and interleaved) or (not loose and interleaved and (A1x2048_ or A1x1x32x1024))"`: 204 passed, 30 xfailed (the expected EXCLUSIONs), 0 failed. Unit net (whole `tests/.../gen_dit_minimal_matmul_addcmul_fused/`): 687 passed, 0 failed.
- Issues encountered:
  - The R1b plan change touched every 1-D-split interleaved shape. The plan diff and the per-shape A/B found two regressions, fixed by the injector cost and the weight-streaming gate.
  - `run_safe_pytest.sh --profile` cannot pass a multi-word `-k` through tracy, so the perf file takes a `GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_ONLY` id filter.
  - A perf-only ablation issuing reads on NoC1 from NCRISC hung, as expected: NoC command buffers belong to one RISC. A real split reader needs BRISC to fill half of each B slot under a local handshake.
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_stream_mcast.py` (13 cases):
    - R1b selection + correctness on PERF FOCUS 4, M = 1, ragged M / N, a one-row rectangle and every epilogue family
    - fp32 A
    - A in L1
    - a multi-N-block walk (none / swiglu)
    - A residency
    - each knob off
  - `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_flux.py`: the 4 FLUX cases plus 12 R1b guard cases, with `GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_KNOBS` / `GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_ONLY`.
  - `test_gen_dit_minimal_matmul_addcmul_fused_residency.py` act-resident R1a cases: unchanged and passing again (x_embedder keeps R1a under the weight-streaming gate).
- Next (not done):
  - The B stream itself: 550 µs vs the 508.6 µs roofline. Interleaved 2 KB tile reads from all banks on NoC0 reach ~411 GB/s. A split reader would put half of B on BRISC / NoC1 under a local slot handshake, since the CB still has one producer. It is a structural change, and the gain depends on NoC0 link saturation, which was not measured.
  - The ~55 µs of compute / stream non-overlap at the ends of the walk.
  - A rotating injector for A-heavy shapes, so A reads spread over cores. The helper's rotating mode needs a rectangular receiver set, so it would mean a bounding-rectangle landing zone as in R4.

## Perf 1 — perf tournament round 1 (PERF FOCUS 1: Qwen3.8 prefill gate_up + SwiGLU, 2048 tokens)
- Date: 2026-11-17
- **Focus config (exact golden case):** A 1×2048×5120 bf16 @ B 5120×8704 bfloat4_b, LoFi, fp32_dest_acc_en=True,
  math_approx_mode=False, DRAM interleaved, swiglu, bf16 out. Every knob is in SUPPORTED. Plan: R1a, rect_t 11×10,
  one block per core of 6×28 B-tiles (84 output tiles), subblock 1×4, 14 K-blocks of 12 (last 4).
- **Result: 466.4 → 418.4 µs (−10.3%)**, PCC 0.999917 → 0.999919, rel-RMS 0.00846 → 0.00829. Now below the
  #65148 roofline (428.7 µs) and stock (564.5 µs). All 3 ideas were measured: 2 graduated, 1 null. No regression.
  SUPPORTED is unchanged.

### Instrumentation (permanent)
- `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` is restored as-is from the shared branch
  (`MaybeDeviceZoneScope` = `DeviceZoneScopedN`; compiled out when the profiler is off).
- Zones (one per question; per K-block at most, so the 250-marker budget covers about 25 K-blocks per core):
  - reader: `rd_reserve` / `rd_issue` / `rd_barrier` / `rd_mcast_a` / `rd_mcast_b` (R1 / R1a, per K-block);
    `rd_ds_kblock` (R4) and `rd_bs_kblock` (R3 / R2), per K-block; `rd_row`, `rd_residual`;
  - compute: `cmp_matmul` and `cmp_epilogue`, per block;
  - writer: `wr_wait_out`, `wr_write`, `wr_final_barrier`, `wr_ds_round` (R4), `wr_a_inject` / `wr_a_receive` (R1b).
- The focus run peaks at 144 markers per RISC (under the cap).
- Measurement cost: with the profiler on, the zones add about 0.3 µs on 9–13 µs kernels, which shows up as
  +3 to 5% there. With the zones compiled out those cells are flat (see the guard set below). On the focus shape
  the cost is under 0.2%.
- Tooling:
  - focus bench `tests/.../gen_dit_minimal_matmul_addcmul_fused/perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_focus.py` (`GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_PERF=1`,
    `GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_CHECK=1`);
  - zone parser `agent_logs/perf1_zones.py`;
  - ablation hooks in `agent_logs/perf1_ablation_hooks.patch`, a `GENIFY_ABLATE` env var taking
    reads / mcast / writes / matmul / epi. Perf-only; never commit it applied.

### Measured breakdown (focus, before; device ns, one fresh run each)
- Ablation, peeled cumulatively:

  | run | µs |
  |---|---|
  | full | 466.4 |
  | writes stubbed | 456.8 |
  | swiglu chain stubbed | 428.5 |
  | chain + writes | 370.1 |
  | chain + writes + reads + mcast (matmul only) | 354.8 |
  | everything stubbed (sync / pack-L1-acc floor) | 117.8 |
  | compute only, with the epilogue | 441.5 |
  | data movement only | 284.6 |

- Zones (p50 over 110 cores, sums):
  - compute: `cmp_matmul` 369 µs, then `cmp_epilogue` 85–87 µs;
  - writer: `wr_write` 32 µs (max 58), all at the tail;
  - reader: the kernel ends at 344 µs, after 111 µs blocked in `rd_reserve`.
- **Ranked:**
  1. **Post-matmul tail, ~96 µs.** The swiglu epilogue's own compute is 87 µs, about 1400 cycles per output tile,
     serialized on the math thread. The 17.8 MB output write stream (~58 µs when exposed) is bunched at the end,
     because every core has one block.
  2. **Matmul K-walk.** 354.8 µs against the 318.6 µs FPU floor (168 × 160 tile-K × 16 cycles), plus ~15 µs of
     exposed head read.
  3. **Reader.** Not on the critical path: DM-only is 284.6 µs, and the reader waits on full CBs for 111 µs.
     Roofline gate: no reader-bandwidth idea was floated.

### Portfolio and verdicts (artifacts under `perf_experiments/<slug>/` + `tests/.../gen_dit_minimal_matmul_addcmul_fused/perf_experiments/<slug>/`)
| idea | verdict | before → after (device ns) | domain |
|---|---|---|---|
| `swiglu_epilogue_sfpu`: fused one-pass silu(g)·u SFPU element | **WIN** | isolated focus epilogue 85.3 → 61.8 µs; fp32 out 116.9 → 75.6 µs | every swiglu path (R4 natural pairs 86.6 → 63.7, 16-bit DEST 117.1 → 62.7, bf8b out 85.5 → 61.7); no exceptions; Blackhole only (SFPARECIP) |
| `matmul_kwalk_efficiency`: raw K-walk, DEST advance by address modifier, one partials reserve / push | **WIN** | whole op 466.3 → 441.5 µs; isolated 353.9 → 330.6 µs (16.61 cycles per tile-K, was 17.77); bit-identical | faster on every config measured: HiFi2 −6.3%, HiFi4 −3.3%, 16-bit DEST −7.0%, block_k 8, bfp8 B, 4×8 block |
| `progressive_output_multiblock`: nb > 1 blocks per core so writes overlap the K-walk | NULL | focus 466.6 → 473.4 µs (N2, operand depth 4; flat). Only with the epilogue stubbed: 429.8 → 410.1 | measured regressions: 2048×5120×4160 +20% (N2) / +5.5% (M2), 2048×6144×3072 addcmul +11%, R1b FF1 +5% (N3), focus M2 +5%, M3 +26%. Not graduated |

- **Swiglu menu, also measured** (isolated ns; precision in bf16 ULP):
  - stock-math fusion: 74.3 µs;
  - degree-2 polynomial: 56.2 µs, max ULP 2.72 against 2.39 (baseline) and 2.03 (graduated);
  - `UnpackToDestFp32` on `cb_partials`: 72.0 µs, max ULP 0.53;
  - no-Newton: 68.1 µs, worse precision than baseline.
  - The graduated bf16 grade is the fastest option that is at least as precise as the old chain on every metric.
- **Swiglu, recorded options not graduated:**
  - `UnpackToDestFp32`: a precision gain at +10 µs. The tf32 truncation of the fp32 partials through srcA
    dominates the residual error.
  - The bf16-grade element on fp32 outputs: −14 µs, but +1.5% mean error.
- **Progressive split:** the epilogue already hides all but ~10 µs of the write stream. The split forces a 2×2
  subblock, which costs about as much as it saves. An M-split re-delivers bf4b B and makes the reader the
  bottleneck. It is worth revisiting only if the tail becomes write-bound.

### What graduated (one path; replaced code deleted)
- **`SwiGluMul`** (`kernels/gen_dit_minimal_matmul_addcmul_fused_swiglu_sfpu.hpp`) is the swiglu epilogue's only SFPU step on every
  regime.
  - The precision grade is the existing `silu_fp32_precision && DST_ACCUM_MODE`: fp32 grade for fp32 output on a
    32-bit DEST, bf16 grade otherwise.
  - The local `Silu` element and `MulBinary` in the swiglu chain are deleted. No carve-out.
- **`kw::matmul_accumulate_interm`** (`kernels/gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp`) is the K-walk of every epilogue block
  (LastBlockTarget::Interm).
  - The narrow carve-out, which keeps the helper, covers only what the raw walk cannot express:
    - sb_h > 1 subblocks (e.g. R1b's 2×2 on PERF FOCUS 4);
    - operand residency (`WaitAndRetainOnLastBlock`).
  - The epilogue-none path (LastBlockTarget::Out with the partials reload) also stays on the helper. The raw
    walk has no reload, so it is inexpressible there as written. Extending the walk to that path is the next
    lever: it is the same SETC16 cost on every epilogue-none matmul.
- The zones are extended to the new path (`cmp_matmul` wraps both walks).

### Whole op before / after and guard set
- Focus: **466.4 → 418.4 µs** (zones compiled out: 417.4 µs).
- Guard set: the full `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_guard.py` (62 cells: every regime × layout × placement
  representative) and `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_flux.py` (16 cells), new vs the pre-round kernels, one fresh
  run each. Tables: `agent_logs/perf1_guard_cmp.txt`, `agent_logs/perf1_flux_cmp.txt`.
- Wins:
  - FLUX addcmul 2048×6144×3072: 439.2 → 414.1 µs (−5.7%);
  - Qwen prefill-128 gate_up with A in L1: 116.0 → 107.9 (−6.9%; FLUX-file twin 114.4 → 108.4);
  - FLUX attn-out 128×6144×3072 addcmul: 123.0 → 118.0 (−4.1%);
  - PERF FOCUS 4 FF1 (R1b, helper walk + `SwiGluMul`): 636.6 → 624.4 (−1.9%, within noise);
  - W pass: 12.9 → 12.5.
- Every epilogue-none and sharded cell is unchanged within noise.
- Cells over +3% in one run were re-measured 3× (medians):

  | cell | before | after | note |
  |---|---|---|---|
  | 1×6144×6144 HiFi2 | 206.9 | 205.6 | |
  | fp32 1×6144×6144 | 210.9 | 208.2 | |
  | block_sharded res5 expand | 45.7 | 45.3 | |
  | bias_relu 2048×256×512 fused | 9.66 | 9.73 | zones off |
  | bias_relu twin (epilogue none) | 8.81 | 8.79 | zones off |
  | 256×6144×9216 none | 322.4 | 321.9 | zones off |
  | fp32 1×256×6144 | 10.13 | 10.23 | zones off |
  | 32×1024×2048 | 13.11 | 13.42 | zones off; +2.4%, noise band |

- No material regression, so no carve-out was earned by measurement.

### Golden suite
- `test_golden.py`, all 1887 cells in four placement chunks: 1512 passed, 375 xfailed (the permanent
  EXCLUSIONs), 0 failed.
- `test_translated.py` + `test_regression.py`: 212 passed, 20 skipped, 80 xfailed, 14 failed.
  - The 14 failures are all `test_matmul_1d_multiple_output_blocks_per_core`: `num_program_cache_entries` delta 0
    instead of 1. Its parametrizations differ only in reference-op knobs that gen_dit_minimal_matmul_addcmul_fused ignores, so later
    cases hit the program cache.
  - They are pre-existing: the same 14 fail on the pre-round kernels. They are not numerical, and not caused by
    this round.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::matmul_block` (and the LLK `matmul_block` / `matmul_block_no_mop` / `llk_math_matmul` under it) | capability | (1) Every flavour writes the DEST offset (SETC16 via `set_dst_write_addr`) before each output tile's MVMUL sequence. That is ~1 FPU cycle on a 16-cycle LoFi tile-K, and no API offers a multi-tile matmul that advances DEST with an address modifier on the last MVMUL. (2) With `packer_l1_acc` + TileRowMajor + Interm, the helper drains `cb_partials` per K-block on the UNPACK thread (wait / pop per row group), so the unpacker waits for the packer every K-block. Its `caller_owns_pack_target` mode fixes (2) alone (−3.9 µs). | 466300 (whole op); 353910 (isolated K-walk) | 441500; 330641 | `kernels/gen_dit_minimal_matmul_addcmul_fused_compute.cpp:313` → `kernels/gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp:126` |
| no helper covers this (eltwise_chain SFPU binary elements: no `silu(a)*b`) | capability | No fused silu(a)·b element. The chain's binary SFPU path (`SFPU_BINARY_CALL`) passes DEST indices at runtime, but the fully unrolled body with two rows interleaved needs compile-time row offsets from the gate slot. The best pure fusion with the stock sigmoid math was 74307 ns. The chain itself is kept (init / DEST / CB / reconfig). | 85317 (isolated, `silu_tile` + `MulBinary`) | 61810 | `kernels/gen_dit_minimal_matmul_addcmul_fused_compute.cpp:252` → `kernels/gen_dit_minimal_matmul_addcmul_fused_swiglu_sfpu.hpp:202` |

### Next levers (not done)
- Extend the raw K-walk to the epilogue-none `Out` target (add a reload, or a final partials → output pass),
  and to sb_h > 1 subblocks (R1b).
- With the epilogue at 62 µs, the focus tail is the epilogue plus the write stream again (~1:1). A
  progressive split becomes interesting only once the tail is write-bound.

## Perf 2 — perf tournament round 2 (PERF FOCUS 1: Qwen3.8 prefill gate_up + SwiGLU, 2048 tokens)
- Date: 2026-11-17
- **Focus config (exact golden case, all in SUPPORTED):**
  - A 1×2048×5120 bf16 @ B 5120×8704 bfloat4_b → bf16 out;
  - LoFi, fp32_dest_acc_en=True, math_approx_mode=False;
  - DRAM interleaved, swiglu.
  - Plan (unchanged): R1a on rect_t 11×10; one 6×28 block per core; subblock 1×4; block_k 12 × 14 K-blocks (last 4).
- **Result: 418.3 → 391.9 µs (−6.3%).**
  - PCC 0.999919 and rel-RMS 0.00829, both unchanged.
  - Every idea was measured, and all 3 graduated (one of them only as a pair).
  - No regression; SUPPORTED unchanged.

### Measured breakdown (focus, before; device ns, one fresh run each)
- Ablation, peeled cumulatively. Hooks: `agent_logs/perf1_ablation_hooks.patch`, applied only for the runs.

  | run | µs |
  |---|---|
  | full | 418.3 |
  | epilogue stubbed | 405.9 |
  | epilogue + writes stubbed | 347.0 |
  | + reads / mcast stubbed (matmul only) | 331.7 |
  | compute only (no DM) | 393.3 |
  | DM only | 259.8 |
  | everything stubbed (sync / pack-L1-acc floor) | 86.5 |

- Zones (p50 over 110 cores):
  - `cmp_matmul` 345.8 µs, then `cmp_epilogue` 62.2 µs;
  - `wr_write` 31.8 µs (in 3 µs bursts, one per epilogue row);
  - the reader ends at 338 µs;
  - the first K-block of both operands lands 15.7 µs after kernel start on every core.
- **Ranked:**
  1. **Tail, ~72 µs, balanced: the epilogue (62 µs) runs in parallel with a DRAM write wall (~59 µs).**
     - Stubbing the epilogue alone saves only 12 µs. Stubbing the writes after it saves another 59 µs.
     - The whole 17.8 MB output goes out in the last ~60 µs, from all 110 cores on NoC1, at ~300 GB/s. The spec is 460.8 GB/s, a 38.7 µs floor.
     - Both halves have to drop to move the wall.
  2. **K-walk head, 15.7 µs.** It is the K-walk's entire exposed data movement: 345.8 µs with DM, 330.0 µs without.
     - K-block 0 is 3.45 MB chip-wide, read by all 21 injectors at once, against a ~7.5 µs DRAM floor.
     - In steady state the reads are hidden: the reader sits blocked on full CBs for 88 µs.
  3. Raw K-walk overhead, ~12 µs over the 318.6 µs FPU floor. Round 1 graduated this; it was not re-floated.
- **Roofline gate (`/perf-ceiling-dm`):**
  - The write stream is at 65% of DRAM peak, so it has headroom. The skill's Step 4b says a both-NoC split can approach peak.
  - The `noc_estimate` CLI is not built on this box (it needs `--build-tests`). The gate therefore uses the DRAM spec cap instead of the NPE bracket.

### Portfolio and verdicts
Artifacts: `perf_experiments/<slug>/` and `tests/.../gen_dit_minimal_matmul_addcmul_fused/perf_experiments/<slug>/`.

| idea | verdict | before → after (device ns) | domain |
|---|---|---|---|
| `swiglu_epilogue_loadmacro`: SFPLOADMACRO-pipelined SwiGluMul | **WIN** (isolated); REGRESSION on the whole op if graduated alone | isolated epilogue 61,827 → 46,648. Whole op alone 418.4 → 434.3 µs: the epilogue stops pacing the output and the write wall gets congested. With writes stubbed, 408.6 → 394.5 µs | every swiglu path: R4 natural pairs 63.7 → 48.8; 16-bit DEST 62.7 → 45.3; bf8b out 61.8 → 46.9; fp32 grade 75.7 → 54.9; no exceptions. Blackhole only |
| `tail_writes_both_nocs`: the idle reader writes 36% of the last block's rows on NoC0 | **WIN** | write stream 60.1 → ~44 µs (with the epilogue stubbed, 405.7 → 388.8 µs). Whole op alone 418.2 → 415.5 µs (−0.65%) | R1 descriptor (R1 / R1a / R1b, any epilogue, DRAM- or L1-interleaved output). Measured: 2048×5120×4160 −5.3%, FLUX addcmul −1.6%, R1b flat |
| `kwalk_head_ramp`: short first K deliveries [4, 6, 8, 10, 12×11] | **WIN** (focus within noise; material elsewhere) | focus 418.2 → 409.6 µs (−2.05%, 3 stable repeats). 384×1536×1024 bias 35.6 → 33.1 (−7.2%); 8192×4096×64 R1 291.2 → 282.2 (−3.1%) | R1 and the R1a raw walk. Inexpressible elsewhere (see the carve-outs below) |

- **Swiglu menu (isolated focus epilogue).**
  - Every option has identical precision: PCC 0.999999, rel-RMS 0.00163, max 2.03 / mean 0.275 bf16 ULP.

    | option | ns | note |
    |---|---|---|
    | baseline | 61,827 | |
    | tuned | 55,133 | hand-ordered stream; bit-identical |
    | tuned_k2c | 53,637 | bit-identical |
    | lm | 50,330 | |
    | **lm2** | **46,648** | **graduated** |
    | lm3 | 48,107 | replay buffer |

  - Binding thread: the SFPU pass is 56.1 of the 61.8 µs; unpack and pack together are ~6 µs.
  - lm2 runs at 19 cycles per SFPU row, against ~28 for the round-1 element.
  - lm2 changes the product order to (g·r)(1+e)·u. On the bf16 focus block, 2 of 86,016 elements differ from the old order, both at ~2e-38.
- **Tail split menu (NoC0 share; whole op with the epilogue stubbed):**

  | NoC0 share | µs |
  |---|---|
  | 0% (baseline) | 405.7 |
  | 15% | 398.2 |
  | 25% | 396.3 |
  | 30% | 390.8 |
  | **36% (graduated)** | **388.9** |
  | 43% | 392.0 |
  | 50% column cut | 399.7 |
  | 50% alternating tiles | 402.2 |
  | 100% NoC0 | 451.1 (NoC0 writes pile up on the DRAM-column links) |

  Per-core shares were no better than the uniform cut.
- **Head ramp menu (whole focus):**

  | variant | µs | note |
  |---|---|---|
  | ragged block first [4, 12×13] | 418.8 | NULL: the next 12-wide block lands 10 µs late |
  | [4, 8, 12×12, 4] | 414.1 | |
  | [2, 4, 6, 8, 12×11, 8] | 412.7 | |
  | [3, 5, 8, 12×12] | 410.5 | |
  | **auto [4, 6, 8, 10, 12×11]** | **409.6** | **graduated** |
  | auto with B-only compaction | 412.2 | |

  Delivery time grows faster than linearly in its width, so each ramp step lands before compute finishes the previous one.

### What graduated (one path each; replaced code deleted)
- **`SwiGluMul` (lm2)** replaces the round-1 SFPI body in `kernels/gen_dit_minimal_matmul_addcmul_fused_swiglu_sfpu.hpp` outright.
  - It is the only swiglu SFPU step on every regime and both precision grades. No carve-out.
  - The result now lands in the up slot (D1); the chain packs from `SwiGluMul::out_slot`.
- **Tail write split** (`kernels/tail_split.hpp` plus the reader, writer and host).
  - It is the R1 descriptor's only write path, and it is unconditional: the patch's on/off host knob was removed.
  - The output CB keeps a single consumer: the writer posts each last-block batch to the reader through three local semaphores, and pops only after the reader's share has left L1.
  - Under addcmul, the reader serves output batches inside its residual loop, so the depth-2 residual ring cannot deadlock.
  - Domain: R1, R1a, R1b.
    - **Carve-out (inexpressible):** R4 in-place output has nothing to write.
    - **Not extended:** the R2 / R3 / R4 descriptors with a non-in-place output. Their readers have a different tail state (R4 streams B to the end; R3 exchanges A shards), so the split needs separate reader integration there. This is recorded as the next lever, not claimed.
- **Head ramp** (`kernels/gen_dit_minimal_matmul_addcmul_fused_kschedule.hpp`).
  - The reader, the raw K-walk and the helper walk (via `LastKBlockInnerDim` and `MatmulBlockShape`) all follow one delivery schedule.
  - With `GM_K_RAMP` off, the schedule is the identity; a `static_assert` checks this, so the legacy cells keep the same code.
  - Host `k_head_ramp()` is a carve-out predicate (`if (cannot) legacy`). Every carve-out is inexpressible, none is merely unmeasured:
    - R1b: the writer's A stream has its own nominal K loop;
    - residency walks;
    - one-K-block walks: a ramp there would *introduce* packer L1 accumulation where K accumulates wholly in DEST, which changes precision rather than speed;
    - R1a walks on the matmul_block helper (epilogue none, sb_h > 1): the helper strides A rows by block_k, so A cannot be compacted, and a short head still multicasts a full A slot. The ramp's mechanism is gone there; measured flat to +2.3%.
  - `GM_COMPACT_A` (A laid out with the delivery's row stride) is on the raw walk only, enforced by a `static_assert`.
  - B multicasts only its valid `kv·block_n` prefix whenever the ramp is on.
- **Instrumentation** extended (permanent):
  - `rd_tail_write` on the reader. It is occupancy: it includes the wait for the writer's post.
  - `wr_tail_wait_reader` on the writer.
  - The per-K-block reader zones now run once per delivery.
  - The focus run peaks at 168 markers per RISC, under the cap.

### Whole op before / after
- **Focus: 418.3 → 399.9 µs** (SwiGluMul + tail split) **→ 391.9 µs** (+ head ramp).
- Zones after: `cmp_matmul` 337.6 µs (was 345.8: the head), `cmp_epilogue` 46.7 µs (was 62.2). The writer ends ~7 µs after compute.
- Still ahead of stock (564.5 µs) and below the #65148 roofline (428.7 µs).

### Guard set (no regression)
- Coverage: the full `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_guard.py` (62 cells: every regime × layout × placement representative) and `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_flux.py` (16 cells).
- Method: new vs the pre-round kernels, one fresh profiled run each. Table: `agent_logs/perf2_guard_cmp.txt`.
- Wins:
  - focus −6.4%; its epilogue-none twin −6.8%;
  - 2048×5120×4160 bf4b −5.2%;
  - 384×1536×1024 bias fused −8.0%;
  - batched (PDL H pass) 75.4 → 69.5 µs (−7.9%);
  - Qwen prefill-128 swiglu with A in L1: −3.5%;
  - 4096³ HiFi2 −2.5%; FLUX 1×6144×6144 −3.3%.
  - Everything else is within ±3%.
- Four cells were over +3% in one run. Each was re-measured 3× for base and new with the zones compiled out; medians, µs:

  | cell | base | new |
  |---|---|---|
  | 256×9216×6144 HiFi4 | 367.7 | 367.1 |
  | 256×6144×9216 HiFi2 | 323.2 | 321.7 |
  | bias_relu 2048×256×512 fused | 9.84 | 9.85 |
  | bias_relu none | 8.80 | 8.93 (+1.5%, noise) |
  | FLUX fp32 1×6144×6144 | 207.8 | 207.1 |
  | FLUX 256×6144×9216 | 332.3 | 324.4 |

- No material regression, so measurement earned no carve-out.

### Golden suite and unit tests
- `test_golden.py`, all 1887 cells in 8 chunks: 1512 passed, 375 xfailed (the permanent EXCLUSIONs), 0 failed. Identical to round 1.
- `test_translated.py` + `test_regression.py`: 212 passed, 20 skipped, 80 xfailed, 14 failed.
  - The 14 failures are the same pre-existing `test_matmul_1d_multiple_output_blocks_per_core` program-cache-count asserts recorded in Perf 1. They are not numerical.
- Unit dir: 687 / 687 passed, including the mcast, residency, stream, sharded, epilogue and precision-matrix tests.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (eltwise_chain SFPU binary elements: no `silu(a)*b`; SFPI has no load-macro scheduling) | capability | (1) No kernel_lib element computes silu(a)·b. (2) Neither SFPI nor any LLK API exposes SFPLOADMACRO, the facility that lets a load also schedule a MAD, round, store or SWAP on an otherwise idle SFPU sub-unit. (3) SFPI does not software-pipeline across SFPU rows, so dependent SFPMADs and per-face drains leave ~4 bubbles per row. The raw stream issues 18 + 1 cycles per row instead of ~28. A helper that let an element declare "load X also issues op Y on sub-unit Z after N" would cover this. The chain itself is still used (init, DEST / CB sync, reconfig, pack). | 61,827 (isolated focus epilogue, round-1 SFPI element, itself already a round-1 bypass) | 46,648 | `kernels/gen_dit_minimal_matmul_addcmul_fused_compute.cpp:262` → `kernels/gen_dit_minimal_matmul_addcmul_fused_swiglu_sfpu.hpp:272` |

- The round-1 `kw::matmul_accumulate_interm` bypass is unchanged in kind. It now also takes a per-delivery inner width and an A row stride, so `compute_kernel_lib::matmul_block` gains one more missing capability: **a per-K-block A row stride**. The helper strides in0 rows by the nominal `block_k`, which is why the head ramp cannot compact A on the helper walk (the R1a epilogue-none carve-out above).
- The tail split and the head ramp are dataflow-only and bypass no helper.

### Next levers (not done)
- Extend the raw K-walk (or give `matmul_block` a per-K-block A stride) to the epilogue-none and sb_h > 1 walks. That would lift the R1a head-ramp carve-out and round 1's SETC16 cost there.
- Extend the tail split to the R2 / R3 / R4 descriptors with non-in-place output.
- Focus tail now: epilogue 46.7 µs, then ~7 µs of write drain. The K-walk is 337.6 µs against the 318.6 µs FPU floor.

## Refinement 10 — Weight multicast for sharded A (R2a height_sharded, R3a block_sharded): PDL 1×1 convs
- Date: 2026-11-17
- What was done:
  - **Breakdown first (/perf-measure).** Baseline zones: R2 reads all of B on every shard core (res3 reduce: 6 MB of the same 64 tiles from 86 cores); R3 reads its column slice once per grid row.
  - **R2a / R3a weight channel** (scheme-change, the designed successors). B does not vary along the shard rows, so every core of a *B group* needs the same B K-blocks. A B group is a grid column in R3; in R2 it is all of A's shard cores, R2 being R3's single-column case. One code path covers both:
    - **Injector.** A fixed injector per group (`ttnn.Mcast` `weight` channel, `McastFixedSenderConfig(SHARDED_B_INJECTOR, Staggered)`, so R3's column injectors sit on different grid rows) reads each B round from DRAM once. It multicasts the round into every group core's reserved `cb_weight_tiles` slot. The slot address is the same everywhere because the walk is uniform, so the CB pointers stay in lockstep.
    - **Rounds.** A B round carries `g` K-blocks (`SHARDED_B_ROUND_BYTES` = 32 KB, `g | num_k_blocks`, shrunk until the 2g-deep weight CB fits L1). The g slots are reserved together and pushed one per K-block.
    - **Stall-shadow and ordering.** The injector issues the round's reads before the A round. Every core runs A round → B round per K-block, so the two channels cannot deadlock.
    - **Where the channel is off.** Batched B (it varies along the rows), single-core groups, and R2 core sets the multicast cannot cover (more than 3 rectangles: `_sharded_b_channel` catches the helper's refusal) keep the per-core reads.
  - **First bias / gate row on the B channel.** Every core reading the same row tiles was a DRAM bank hotspot (~2.4 µs after the K-walk, which the epilogue waited on). The injector now reads the row beside B (its own transaction id) and multicasts it in one row round right after the first B round, overlapping the matmul. Later blocks of a multi-block walk keep the per-core row read, because `cb_row` holds one row.
  - **R3 traffic gate** (`BS_B_MCAST_MIN_SAVED_BYTES` = 3 MiB). In R3 the B round shares the reader's serial chain with the A row exchange. It pays only when the B re-reads it saves, `(rows − 1)·K·N·b`, are large. Measured: 0.97–2.1 MB saved ran 0–9% slower (res4 reduce / expand, ASPP projection); 3.9 MB and up ran 3–61% faster. R2 has no A exchange and wins at every size, so it is ungated.
  - **Knobs parked at their measured best.**
    - `SHARDED_B_MAX_CHUNKS = 1`. The chunked, trid-pipelined round (read chunk c+1 while sending chunk c) stays live, but each chunk is a full handshake + write-ack round (~1.2 µs on 86 cores). res3 reduce measured 6.9 / 10.3 / 15.1 µs for 1 / 4 / 8 chunks.
    - `SHARDED_B_ROUND_BYTES`: one all-K round lost on res4 expand (compute waits for all of B); per-K-block rounds lost on res4 reduce5 and ASPP projection. Both shapes are now gated off.
  - **Reused**: R3's walk, topology, blocking, CBs and compute kernel; R1a's line-delivery pattern (fixed sender, lockstep slot); R4's trid read tagging; the `ttnn.Mcast` attachment.
  - **Added**:
    - reader CT args 36–39 (`bs_b_mcast`, `b_chunks`, `b_chunk_k`, `b_round_kblocks`) and two small face templates;
    - host `_sharded_b_channel`, `sharded_b_round`, `sharded_b_chunks`, `_sharded_b_depth`, and four knobs;
    - zones `rd_b_issue`, `rd_b_round`, `rd_row_round`.
- Accuracy achieved: bit-identical to the per-core-read stepping stone, since only where B's bytes come from changes. `test_gen_dit_minimal_matmul_addcmul_fused_sharded_b_mcast.py` checks `torch.equal` with the multicast on and off for every case. All PDL sharded golden loose cases pass at their gates (bf8b LoFi: 0.999 / 0.06).
- Golden test progress:
  - `-k "(test_op_loose and (height_sharded or block_sharded)) or (test_op and not loose and (height_sharded or block_sharded) and (bias_relu or addcmul))"`: 323 passed, 60 xfailed (the permanent fp32 × 16-bit-DEST EXCLUSION), 0 failed. Re-run after the R3 gate: loose sharded + block_sharded bias cells, 173 passed, 30 xfailed.
  - Unit regression net: `test_gen_dit_minimal_matmul_addcmul_fused`, `_mcast`, `_dram_sharded`, `_epilogue`, `_extended`, `_residency`, `_stream_mcast`, `_height_sharded`, `_block_sharded`, `_sharded_b_mcast`: 152/152.
- Perf (device ns, AICLK 1350 MHz = the reference clock, so `achievable_ns` is unscaled; one fresh run each; `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_sharded.py`, every PDL sharded LOOSE case, multicast on (`mc1`) / off (`mc0`)):

  | PDL case | before | after | achievable | after / before | after / achievable |
  |---|---|---|---|---|---|
  | HS res2 shortcut 32768×128×256 | 18.9 | 10.7 | 9.8 | 0.57× | 1.09 |
  | HS res2 reduce 32768×128×64 | 6.3 | 4.9 | 4.0 | 0.78× | 1.23 |
  | HS res2 expand 32768×64×256 | 13.2 | 8.9 | 8.7 | 0.67× | 1.02 |
  | HS res2 reduce 32768×256×64 | 9.9 | 6.1 | 5.0 | 0.62× | 1.22 |
  | HS res3 reduce 32768×256×128 | 16.7 | 10.3 | 9.4 | 0.62× | 1.10 |
  | HS res3 expand 8192×128×512 | 23.5 | 9.9 | 8.2 | 0.42× | 1.21 |
  | HS res3 reduce 8192×512×128 | 20.5 | 8.4 | 6.9 | 0.41× | 1.22 |
  | HS decoder skip 8192×512×64 | 9.3 | 5.9 | 4.7 | 0.63× | 1.26 |
  | HS decoder skip 32768×256×32 | 5.7 | 4.4 | 3.6 | 0.77× | 1.22 |
  | HS semantic logits | 5.8 | 4.4 | 3.6 | 0.76× | 1.22 |
  | HS heads 32768×32×32 | 5.3 | 4.3 | 3.5 | 0.81× | 1.23 |
  | HS res3 shortcut 8192×256×512 (bf16 A) | 41.3 | 15.7 | 13.1 | 0.38× | 1.20 |
  | BS res4 reduce 8192×512×256 | 19.0 | 18.9 | 16.6 | 0.99× (gated) | 1.14 |
  | BS res4 expand 2048×256×1024 | 13.2 | 13.0 | 13.6 | 0.98× (gated) | 0.96 |
  | BS res4 reduce 2048×1024×256 | 12.1 | 12.2 | 9.4 | 1.01× (gated) | 1.30 |
  | BS res5 shortcut 2048×1024×2048 | 78.0 | 30.4 | 72.3 | 0.39× | 0.42 |
  | BS res5 reduce 2048×1024×512 | 19.3 | 14.9 | 10.6 | 0.77× | 1.41 |
  | BS res5 expand 2048×512×2048 | 44.5 | 24.0 | 24.2 | 0.54× | 0.99 |
  | BS res5 reduce 2048×2048×512 | 40.5 | 22.9 | 16.1 | 0.57× | 1.42 |
  | BS ASPP 1×1 2048×2048×256 | 19.8 | 18.4 | 13.8 | 0.93× | 1.33 |
  | BS ASPP pool 1×2048×256 (1 grid row: no group) | 9.4 | 9.4 | 6.9 | 1.00× | 1.36 |
  | BS ASPP projection 2048×1280×256 | 18.6 | 18.5 | 16.8 | 0.99× (gated) | 1.10 |
  | BS res4 shortcut 2048×512×1024 (bf16 A) | 17.6 | 17.2 | 16.2 | 0.98× | 1.06 |

  - **Guard set (old = commit a75cc721cfa's kernel + descriptor, same session).**
    - PERF FOCUS 1: 392.1 / 392.1 µs.
    - PERF FOCUS 2: 29.9 / 29.9.
    - PERF FOCUS 3: median of 3, 69.7 → 67.0; the first single run read 67.3 → 71.0, which was noise.
    - PERF FOCUS 4 (256×6144×18432 swiglu): 622.4 → 616.9.
    - Upsample W pass: 12.8 / 12.9.
    - 2048×256×512 (5 variants) and 4096³ (2): all within ±1%.
- **Remaining gap (measured floors).**
  - **HS (1.02–1.26×).** Two handshake rounds on the critical path: B, then the first row, ~1.4 µs each on a 103-core group (102 serialized acks to the injector, the multicast, the loopback write barrier). Plus the injector's serial issue of B's tile reads: 2.0 µs for 64 tiles. heads (1-tile B) is 4.3 µs: B round done at +1.7, row round at +3.2, epilogue +0.5.
  - **R3, ablation on the multicast build.** res5 reduce 2: full 22.8 µs; A payload stubbed (sync kept) 17.1; matmul skipped (`SKIP_COMPUTE`) 20.9; both 14.6. So the A row exchange's bytes (~5.7 µs) and handshakes, plus 4 B rounds on the same reader chain (3.3 µs), bind it.
  - **res4 reduce** stays at 16.0 µs with the matmul and the A bytes both stubbed. block_k = shard width = 2 tiles, so every K-block pays a full fp32 partials pack of the 32×1 block, plus an A round. B is not on its critical path, which is why the multicast does not move it.
  - **ASPP pool** has one grid row, so there is no group to multicast to.
- **Next (not done; each is its own structural change).**
  - Move the B channel onto the writer RISC (BRISC / NoC1), so B rounds overlap the A rounds instead of queueing behind them on NCRISC. That is the R1b / R4 split-reader pattern, and it would also lift the R3 gate. It needs the writer to produce `cb_weight_tiles` and `cb_row`.
  - Pipeline the A exchange: two rounds in flight on the depth-2 `cb_act_tiles`.
  - Coarser R3 K-blocks: several peer shards per K-block, to cut the per-K-block partial packs.
- Issues encountered:
  - `if constexpr` inside `kernel_main` does not discard `->` on the `int` placeholder of an absent pipe face; moved into small templates.
  - Bias / gate early-issue attempts each regressed one side:
    - under the K-block barrier, the hotspot latency gated the push;
    - on the per-core path, it lost its overlap with the matmul;
    - issued early by every core, it collided with the injector's B reads.

    Hence the row round.
  - An R2 M split is never chosen: splitting a single-K-block walk double-buffers B. The multi-block test uses R3 for the M split.
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_sharded_b_mcast.py` (10 cases, multicast on/off bit-identical, with spies on the descriptor's decisions):
    - HS on PDL's 86-core 2-rectangle set with bias_relu;
    - HS addcmul and swiglu;
    - R3 res5 with multi-K-block rounds;
    - a ragged last K shard with empty grid columns, at one and at all K-blocks per round;
    - L1-forced multi-block walks (HS N split, R3 M split, R3 N split);
    - a 4-rectangle scattered HS set that falls back;
    - the R3 traffic gate on both sides.
  - Perf bench `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_sharded.py`: every PDL sharded LOOSE case × {mc1, mc0}, with ids `hs_<case>` / `bs_<case>` and a `GM_KNOBS` override hook for sweeps. It is the guard representative of the new path.

## Refinement 11 — Interleaved split for narrow N and mid M (FLUX.2 proj_out, text-encoder projections, single-block projections, mid-M prefill)
- Date: 2026-11-17
- What was done:
  - **Measured breakdown first** (`/perf-measure`; bench `tests/.../perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_r11.py`, 15 model cases at their own config). The plans showed the split ranking, not the kernels, as the main gap: proj_out on a 64×1 R1 split re-reading all of B per core (50 MB); text-encoder qkv on R1b capped by its single A injector (5.2 MB at ~23 GB/s ≈ 230 µs); the FLUX single blocks on 81–90 cores with padded 12-wide blocks (7×20 regions computed as 7×24).
  - **Split cost model** (`SPLIT_COST_MODEL`, `split_cost` / `split_cost_terms`, `tile_k_cycles`, `padded_work`; knobs `FPU_CYCLES_PER_TILE_K`, `UNPACK_CYCLES_PER_TILE`, `DRAM_BYTES_PER_CYCLE`, `CORE_READ_BYTES_PER_CYCLE`, `CORE_WRITE_BYTES_PER_CYCLE`). Every candidate is blocked and ranked by max(padded K-walk, DRAM stream, busiest core's reads, busiest core's writes); W-ordered with an early stop. Math fidelity joins `Geometry` (`plan(..., math_fidelity=)`). Candidates also use `q_n_min`; the S3 block search minimizes the same cost (padding vs re-reads). The legacy ranking is `SPLIT_COST_MODEL = False`.
  - **R1a K-walk granularity** (`MIN_K_BLOCKS = 8`): a plain R1a helper walk (no head ramp) of fewer K-blocks is re-split, staying above the R1a gate. Not applied under the raw walk's head ramp (384×1536×1024 bias +5% with both) nor to R1b (it broke R1b's 32 KB gate on M = 1 shapes).
  - **R1a injector stall-shadow** (`R1A_INJECTOR_AHEAD = 2`, `R1A_PREFETCH_DEPTH = 3`, `R1A_PREFETCH_MIN_RATIO = 2`; reader `GM_R1A_AHEAD` / `GM_R1A_DEPTH`): the injector reserves two slots and issues K-block kb+1's reads under trid `(seq % 2) + 1` before retiring and multicasting kb. Gated to walks whose busiest-core read term is ≥ 2× the K-walk.
  - **Epilogue-none raw K-walk** (`NONE_RAW_WALK`, `NONE_RAW_WALK_MIN_RATIO = 1.25`; compute `GM_NONE_RAW_WALK`): `kw::matmul_accumulate_interm` into `cb_partials` + an identity `CopyTile → PackTile` chain, replacing `matmul_block<Out>`'s last-K-block reload; gated to compute-bound splits.
  - Reused: R1 / R1a descriptor, CBs, `kw::matmul_accumulate_interm`, the eltwise chain, the multicast channels, the trid read helpers. Added: host cost model + 4 knob families, a reader prefetch branch, a compute identity-epilogue branch. No new CB, kernel file or descriptor branch.
- Device ns (before → after; stock): proj_out 160.5 → 57.2 (61.0); te qkv 232.7 → 111.4 (139.2); te o_proj 96.1 → 85.2 (79.4); te down 541.6 → 524.7 (508.6); te gate 509.5 → 500.2 (501.0); single QKV 1381.7 → 1116.9 (1244.6); single out 1977.6 → 1426.1 (1688.5); single FF1 2588.0 → 2155.2 (2398.2); Qwen qkvg 4096 409.4 → 372.5 (371.9); in_proj 1024 147.1 → 137.2 (139.0); M = 512: in 113.4 → 100.2 (108.8), out 54.0 → 52.1 (52.1), gate_up 200.8 → 194.3 (214.4), down 120.9 → 101.2 (111.7), qkvg 109.6 → 94.8 (101.3).
- Measured nulls / regressions kept as gated knobs: the prefetch at depth 3 everywhere (te o_proj +4.6%, te gate +4.5%, Qwen M = 512 +4..8%, te down flat — its read issue blocks the multicasting RISC); the epilogue-none raw walk on DM-bound splits (+2–4%).
- Remaining gap (floor): te o_proj / down, DM-only 82.3 / 509.5 µs (compute-only 60.3 / 405.2, sync 14.7 / 37.9): the R1a line injector chain. Next lever: the B-line injection on the writer RISC.
- Guard set (140 cells, `agent_logs/r11_guard_cmp.txt`, base = this phase's start via `GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_KNOBS=SPLIT_COST_MODEL=False,MIN_K_BLOCKS=1`, which reproduces the old plans): geomean 0.93×, worst +2.9% (identical-plan R1b / M = 1 cells, noise); 4096³ −16% / −11%, 9472×5120×3456 −8% / −6%, FLUX addcmul 2048×6144×3072 −8% / −15%, 2048×5120×4160 bf4b −10%, 384×1536×1024 −13..−22%; PERF FOCUS 1–4 within ±1%.
- Accuracy achieved: PCC ≥ 0.99974, relative RMS ≤ 0.0089 on the 15 model shapes against the quantized-weight reference (`GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_CHECK=1`).
- Golden test progress: interleaved slice (`test_golden.py -k interleaved`) 429 passed / 75 xfailed / 0 failed; `test_translated.py` + `test_regression.py` 212 passed, 20 skipped, 80 xfailed, 14 failed (the pre-existing `test_matmul_1d_multiple_output_blocks_per_core` program-cache-count asserts, unchanged since Perf 1). Unit: interleaved 650/650, sharded 52/52.
- Issues encountered: the first cost model under-priced few-core R1 splits (per-core read rate) and the 32-core PERF FOCUS 3 split (per-core write rate) — both added as terms; `MIN_K_BLOCKS` initially pushed R1b K-blocks under the R1b gate (restricted to R1a). Plan-pinning unit tests (R1a orientation / padded tail, single-walk split, PERF FOCUS 3 split) now pin those plans under the legacy ranking, which still builds them.
- Tests added: `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_r11.py` (15 model cases; `GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_FORCE` / `_PLAN` / `_CHECK`), `perf/conftest.py` (`GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_KNOBS` / `GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_TRACE` for the whole perf dir); `test_gen_dit_minimal_matmul_addcmul_fused_mcast.py`: `test_r1a_min_k_blocks`, `test_split_cost_model_r1a` (proj_out, te qkv), `test_none_raw_walk` (both walks).

## Refinement 12 — Hang: bf16 batched-weight matmul (PDL upsample H pass in bf16)
- Date: 2026-11-17
- What was done: root-caused and fixed the dispatch-timeout hang of `gen_dit_minimal_matmul_addcmul_fused(A (1,32,512,128) bf16, B (1,32,128,1024) bf16 batched)`. Triage: every writer in `tail_split::wait_at_least`, every reader in `cb_reserve_back`. The Perf 2 tail write split held the core's whole LAST block's output batches until the reader served its NoC0 share, but the reader serves only after its K-walk. In bf16 the split chooser plans R1a with `block_batches = 32` (one 32-batch block per core), so the writer held batch 0 while the reader still had batches 1..31 to read: the output CB (DEPTH_OUT row groups) filled, compute stalled, the input CBs never drained, deadlock. bfp8 plans `block_batches = 1` (the tail starts after the walk) and so ran. The hang is a property of `block_batches > 1` with any CB depth / K-blocking / dtype, not of this shape. Fix (writer + reader, no host change): the split now covers only the tail block's LAST batch, whose output is produced only after the reader's final K-block push, so the reader can always serve it. Earlier batches of a multi-batch tail are written by the writer alone. The residual-loop mid-walk serve is unchanged (it now only serves batches of that last block-batch).
  Reused: the tail-split handshake, its semaphores and the `serve_one` / `serve_before` walk. Added: the `bi + 1 == block_batches` scope (writer) and the `t_bi` constant (reader).
- Accuracy achieved: helpers.TOLERANCES pass (run_gen_dit_minimal_matmul_addcmul_fused) on the H pass bf16 / bfp8 × B DRAM / L1, the R1a multi-K multi-batch (1,8,512,512)² and the plain-R1 multi-batch (1,128,64,128)@(1,128,128,64) shapes under none / bias / addcmul.
- Golden test progress: the two target cases (`test_op_loose[...dtype=BFLOAT16...]`, `test_op_feature[..._weight_l1...]`) pass, plain and `--dev`. Golden slice `-k "batched and interleaved"`: 78 passed, 15 xfailed, 0 failed. Unit regression (test_gen_dit_minimal_matmul_addcmul_fused / residency / mcast / stream_mcast / epilogue / extended): 105/105.
- Perf: bfp8 H pass (`test_op_loose` bfp8), A/B on one box, 4 fresh runs each: base 66.8 / 65.7 / 67.0 / 66.3, fix 67.9 / 67.2 / 67.2 / 68.2 us (medians 66.6 -> 67.6, +1.5%: inside the noise band; same handshake at block_batches = 1). bf16 H pass: hang -> 136.0 us. That is about 2x bfp8; its R1a 32-batch plan has not been profiled (left for perf rounds).
- Issues encountered: none beyond the root cause. For multi-batch tails the NoC0 share now covers 1/block_batches of the last block, which matters only for the tail of multi-batch blocks.
- Tests added: `tests/ttnn/unit_tests/operations/gen_dit_minimal_matmul_addcmul_fused/test_gen_dit_minimal_matmul_addcmul_fused_tail_split.py`: the H pass (bf16 / bfp8 × B DRAM / L1; asserts the bf16 plan is multi-batch), and multi-batch tails on R1a (2 K-blocks) and plain R1 × none / bias / addcmul (asserting block_batches > 1 and the walk mode). 10 cases.

## Refinement 13 — Split output: `chunks` (FLUX.2 QKV ×3, time_mod ×17)
- Date: 2026-11-18
- What was done: `gen_dit_minimal_matmul_addcmul_fused(..., chunks=c)` returns a list of `c` tensors, chunk i = columns [i·w, (i+1)·w) of epilogue(A @ B), w = N_out / c, each with `memory_config` and `dtype`. The same single program writes every chunk directly: no full-width intermediate, no extra op. Host: the entry point checks the contract (`chunks` an int ≥ 1, N_out % c == 0, w % 32 == 0, else `ValueError`), raises `UnsupportedAxisValue` for `chunks > 1` on a sharded placement, allocates the c tensors and passes them all last to `generic_op`. The R1 descriptor plans on the logical output (`_geometry` sums the chunk widths; `l1_cb_budget` counts every chunk). Chunk 0 stands in for the per-tensor properties (dtype, page size, accessor args). Every chunk's address goes to the writer and to the reader (tail share) RT args, and `GM_OUT_CHUNKS` is defined on both. Kernels: the new `kernels/out_chunks.hpp` (`Table`, `locate`, `write_row`) maps output tile column gc to chunk gc / w, local column gc % w. It locates the chunk once per block and writes a straddling block row as one run per chunk, through one `TensorAccessor` per run. The writer's store loop and the reader's tail-share loop both call `write_row`. The split choice, blocking, CBs and compute kernel are unchanged. R3 / R4 writers compile `GM_OUT_CHUNKS = 1`, which is the old page arithmetic.
  Reused: the R1 / R1a / R1b / R1d descriptor and both dataflow kernels' store paths, the tail-split handshake, the output accessor args. Added: `out_chunks.hpp`, the chunk address table (RT), `_out_list` / `_check_chunks`, and the `GM_OUT_CHUNKS` define. No new CB, kernel or descriptor branch.
- Accuracy achieved: per chunk, double QKV img / txt and single QKV PCC 0.999994, relative RMS 0.0044–0.0046; time_mod ×17 PCC ≥ 0.999991, RMS ≤ 0.0062; 384×1536×3072 ×3 / bias ×2 PCC 0.999999, RMS 0.0017.
- Golden test progress: the six `test_op_feature[..._chunksN-...]` cases pass (6/6). Unit regression (every file except the 540-cell precision matrix and the new one): 172/172.
- Perf (device ns, the same call without `chunks` = its LOOSE_CASES entry, one profile run each): double QKV img 963.9 → 962.8 us; single QKV 1122.1 → 1121.1 us; time_mod 1602.7 → 1605.5 us (+0.2%). Double QKV txt varied by run: unsplit 319.8 / 325.4 / 328.4 us, `chunks` 335.5 / 321.4 / 328.8 us. Medians 325.4 vs 328.8 us (+1.0%) sit in the same 320–336 us noise band. Every FLUX.2 `chunks` case is within 2% of its unsplit call: the split is free.
- Issues encountered: `run_safe_pytest.sh --profile` cannot take a multi-word `-k` (Tracy's shell splits it). Pass explicit node ids instead.
- Tests added: `tests/ttnn/unit_tests/operations/gen_dit_minimal_matmul_addcmul_fused/test_gen_dit_minimal_matmul_addcmul_fused_chunks.py` (23 cases): every epilogue × chunks {2, 3, 16}; chunk width 1 tile (every block row straddles chunks); M = 1; folded leading dims; batched weight (R1d); a large multi-block walk; time_mod's fp32-A / bf16-bias / bf16-out mix ×17; L1 A + output; the `ValueError` contract and the chunks = 1 / > 1 return types.

## Refinement 14 — A as a list of K segments (FLUX.2 single-block out = [attention | MLP])
- Date: 2026-11-18
- What was done: `gen_dit_minimal_matmul_addcmul_fused([A_0, .., A_{s-1}], B, ...)` computes epilogue(concat(A_i, dim=-1) @ B) in the same single program, without building the concatenation. Host: `_check_segments` enforces the contract (same leading dims / M, dtype, layout and memory config; K_i % 32 == 0; Σ K_i == B[-2]; else `ValueError`); a one-element list is the single-tensor call; a sharded segment list raises `UnsupportedAxisValue`. `validate()` / `_check_contract` see the logical concat shape (`_logical_a_shape`), segment 0 stands in for the per-tensor axes. The R1 descriptor plans on the logical A (`_a_list`: `_geometry` sums the segment widths, `l1_cb_budget` counts every segment), appends the segment table `[kt_0 .. kt_{s-1}, addr_1 .. addr_{s-1}]` to the reader RT args (after `own_kb`) and to the R1b writer's A-stream args, and defines `GM_A_SEGMENTS` on both. Kernels: the new `kernels/a_segments.hpp` (`Table`, `locate`, `read_row`) maps K tile kt to its segment and local tile; `read_act` (R1 / R1a / R1d, residency and head-ramp walks) and the R1b injector's A read locate the segment once per K-block and read a straddling row as one run per segment. Without the define both keep their old loops verbatim. Split, blocking, CBs, compute unchanged.
  Reused: the R1 / R1a / R1b / R1d descriptor, `read_act`, the R1b injector read, A's accessor args (segment 0's). Added: `a_segments.hpp`, the segment table (RT), `GM_A_SEGMENTS`, `_a_list` / `_a_segment_table` / `_check_segments` / `_logical_a_shape`. No new CB, kernel or descriptor branch.
- Accuracy achieved: all three golden `concatK` cases within helpers.TOLERANCES (bf16, HiFi2 / HiFi4, fp32 DEST); unit cases on every epilogue, R1 / R1a / R1b / R1d, fp32 A, L1 A, with chunks.
- Golden test progress: the three `test_op_feature[..._concatK...]` cases pass (3/3). Unit regression (test_gen_dit_minimal_matmul_addcmul_fused, chunks, stream_mcast, mcast, epilogue, height_sharded, tail_split): 132/132.
- Perf (device ns, one profile run each, vs the same shape's single-tensor LOOSE call): single out M = 2304, [3072 | 9216] x 6144: 1425.9 vs 1426.4 us; final block M = 2048: 1202.3 vs 1201.7 us. Both within 0.05%: the concat is free. Perf guard: `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_flux.py::test_perf_flux_segments` (segmented + single twin).
- Issues encountered: None.
- Tests added: `tests/ttnn/unit_tests/operations/gen_dit_minimal_matmul_addcmul_fused/test_gen_dit_minimal_matmul_addcmul_fused_segments.py` (19 cases): every epilogue; one-tile edge segments, one segment per K tile (8), a one-element list; M = 1; folded leading dims; batched weight (R1d); a large multi-block walk; R1a (asserted) and R1b (asserted, none + swiglu); fp32 A; L1 A + output; segments with chunks; the `ValueError` contract.

## Refinement 15 — Small-M weight streaming at the DRAM roofline (Qwen3.8 M = 128, FLUX.2 prompt stream, M = 1)
- Date: 2026-11-18
- What was done:
  - **Breakdown first** (`/perf-measure`, new `ABLATE_DEFINES` host knob: SKIP_COMPUTE / GM_ABLATE_A / GM_ABLATE_A_SEND / GM_ABLATE_B payload stubs).
    - Qwen M = 128 gate_up, 109 µs: no-A 107, no-B 69, B alone 93, A alone 59, sync floor 10. The B stream binds: 25 MB of 576 B bfp4 tile reads at ~300 GB/s.
    - Per-core B finish times spread 3–4× by grid row, whichever bank the core read. Coalesced reads alone gave 78 µs; NoC1 reads 174 µs.
    - The flat 68-core split is two multicast rectangles, so the injector sent A twice (multicast 41 µs, reads 23 µs).
  - **R1b bank-local split** (`ACT_STREAM_BANK_LOCAL`, the `bank` split candidate).
    - Interleaved DRAM page p is in bank p % 8, so B columns n, n+8, ... of a K row are consecutive pages of one bank. Each core owns a run of such units (B columns; swiglu (gate, up) pairs), read as one bank run per K row (`GM_BANK_STRIDE` / `GM_BANK_RUNS`).
    - The output (and the bias / gate / residual reads) follow the same stride (`GM_OUT_STRIDE`, `out_chunks::write_row(stride)`).
    - Placement `BANK_LOCAL_PLACEMENT = "row"`: a bank's units go to the cores of its NoC0 home row (the optimal reader's row), so responses never turn into a column. Down's B stream: 34 µs (~430 GB/s) vs ~95 µs with "near" / "spread" placements.
    - `BANK_LOCAL_ROW_FILL`: the spare rows join the most loaded class. Banks 0 / 4 share a home row; time_mod 2037 → 1363 µs with fill.
    - The split is the whole grid, one rectangle, so A is multicast once.
    - Priced in `choose_split` by its own DRAM rate, injector cost, the busiest core's B stream and a per-round A floor (`BANK_LOCAL_*`).
    - swiglu stays on the flat split (`BANK_LOCAL_SWIGLU = False`): a pair spans two banks with different home rows.
  - **Rotating A injectors** (`ACT_STREAM_INJECTORS = 3`, `GM_ACT_INJECTORS`, bank split only): `McastRotatingSenderConfig`, K-block r from injector r % 3.
    - An injector issues its next turn's read before sending r when the slots are free, else after. Issuing it after the send held its ack of r + 1: 13.6 µs rounds. Issuing it before with a blocking reserve stalled sends on compute: FLUX attn 107 → 135.
    - Down 46 → 41 µs, attn 113 → 107, ctx 260 → 251.
  - **Reused / Added.**
    - Reused: the R1b reader / writer / `act` channel / CBs / compute, `out_chunks::write_row`, the split cost model, the R4 optimal-reader map.
    - Added: the column-stride defines, `bank_layout` / `bank_candidates` / `bank_core_columns`, the rotating-injector branch of the writer's A stream, the `wr_a_barrier` / `wr_a_send` / `wr_a_issue` / `wr_a_rotate` zones.
    - No new CB, kernel file or descriptor branch.
- Accuracy achieved: PCC 0.99998–1.000000, relative RMS 0.0044–0.0083 on every R15 shape (GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_CHECK) [128×{5120×8704 swiglu, 5120×4160, 4352×5120, 1536×5120, 5120×3584} bfp4 LoFi; 256×{6144×9216, 6144×3072 addcmul, 6144×18432 swiglu, 9216×6144, 15360×3072} HiFi2; 1×6144×6144 bf16 / fp32 A; 1×6144×52224 bias; 1×256×6144; 2048×128×3072; 2048×3072×128].
- Golden test progress:
  - Interleaved cartesian slice: 375 passed, 75 xfailed.
  - R15 loose slice (M = 128 / 256 / 1, te_gate, x_embedder, proj_out): 19/19.
  - Feature (chunks / segments): 10/10.
- Perf, device µs before → after (roofline):
  - Qwen M = 128: gate_up 109.1 → 106.8 (56.8), in_proj 63.6 → 48.2 (28.3), down 55.9 → 41.5 (30.0), out_proj 22.9 → 22.8 (12.4), qkvg 81.0 → 49.8 (27.2).
  - FLUX.2 M = 256: QKV 331 → 283 (263), attn + addcmul 148 → 107 (96), FF1 631 → 614 (509), FF2 332 → 278 (263), ctx 352 → 251 (225).
  - FLUX.2 M = 1: linear_2 fp32 / bf16 205 / 209 → 168 / 173 (167 / 166), time_mod 1600 → 1352 (1409), linear_1 10.5 → 10.5 (7.7).
  - x_embedder 47.7 → 47.5 (30.2), proj_out 58.3 → 58.1 (30.2).
  - Also: text-encoder gate 504 → 479.
  - Guard: perf_guard / R1b guard / R11 cells show no regression beyond ±3%. 64×16384×256 (16-bit DEST) needed the round floor in the cost model and the bank-only rotation: it was 134, then 92, now back to 84.
- Issues encountered:
  - The helper's rotating senders need a rectangular receiver group (flat splits keep the fixed injector).
  - The remote JIT farm's SFPI mismatched (`__xtt_vector8`), so all runs compiled locally.
  - The NoC0 per-row B-rate effect is a measured property; its root cause (arbitration vs. response routing) was not established.
- Tests added:
  - `tests/ttnn/unit_tests/operations/gen_dit_minimal_matmul_addcmul_fused/test_gen_dit_minimal_matmul_addcmul_fused_bank_local.py` (14 cases): selection + correctness on bfp4 / bf16, 130 columns (not a bank multiple), ragged M / N, every row-epilogue, fp32 A, L1 A, the "near" / "spread" placements, injectors 1 / 2, fill off, swiglu under its knob.
  - `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_r15.py`: the 16 R15 cases at their golden configs, the perf-guard extension for the new path.
  - `test_r1b_act_resident` now pins the flat split, since the bank split takes that shape.

## Refinement 16 — Mid-M compute efficiency (text encoder at 512 tokens, Qwen3.8 prefill M = 512 / 1024)
- Date: 2026-11-18
- What was done:
  - **Breakdown first** (`/perf-measure`; bench `tests/.../perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_r16.py`, the 15 listed cases at their golden configs; new `GM_ABLATE_DM` stub = reads + line deliveries replaced by reserve / push, beside `SKIP_COMPUTE`). Before (full / data-movement-only / compute-only): q512 in_proj 101.6 / 97.3 / 60.5 µs, te o_proj 86.6 / 82.0 / 61.5, te down 525.5 / 510.3 / 405.2, q1024 down 134.4 / 129.1 / 110.7: the R1a operand lines bound the mid-M walks. Zones: a B-line injector spent 50 µs of the 97 issuing its line's 1920 bfp4 tile reads (~35 RISC cycles each), and every core's reader received A(kb) before it could ack B(kb).
  - **R1a split lines** (`R1A_SPLIT_LINES`, `kernels/line_stream.hpp`). The A row lines move to the writer RISC (BRISC / NoC1, `cb_act_tiles`' producer, writer `act_mode = 3`); the B column lines stay on the reader. Both use rotating injectors (`McastRotatingSenderConfig` over the line: round r from line core r % length). An injector reads its turn into a one-K-block staging CB (6 / 7) in K-row chunks over the `R1A_LINE_WINDOW = 2` rounds before it, with round 0 read alone at round 0 (`R1A_LINE_STARTUP_SHARE = 1`), then multicasts staging → the ring slot (loopback into its own slot).
    - Measured on the way (q512_in): reading turns into the depth-2 ring slot 84 µs (the slot frees too late); all turns at once 107 (round 0 landed at ~40 µs behind the whole prefetch); whole turn 2 rounds ahead 89 (it delays the ack); chunks over every round between turns 86; window 2 + round 0 alone 78.5; + startup share 75.6.
  - **Head ramp on the split walks** (`R1A_SPLIT_RAMP`): the Perf 2 schedule on the helper walk too (the writer's A line follows it; compact A on the raw walk). q1024 down 132 → 126, q512 gate_up 167 → 161, flat elsewhere.
  - **Gates** (`_r1a_split_shape`): `0.7 ≤ busiest-core read / K-walk < 2.0`, A line ≤ B line, staging fits without shrinking the output block.
    - out_proj M ≥ 1024 (0.52–0.55) measured flat to +3 %; Qwen qkvg M = 4096 (0.65) +6 %.
    - FLUX proj_out at HiFi4 (1.95, A line 6× B) 69 → 84 µs.
    - The staged solve shrank out_proj M = 4096's block (226 → 268 µs) until the same-block rule.
  - **R1b ring fallback** (`ACT_STREAM_MIN_DEPTH = 3`): text-encoder gate (PERF FOCUS 1, bank split) solved two 8-row M-blocks at ring depth 4, streaming its 89 MB of bfp8 B twice. Depth 3 keeps one 16-row block: 477 → 404 µs, the roofline.
  - **Operand-aware subblocks** (`SUBBLOCK_UNPACK_AWARE`): cost per tile-K = max(FPU, unpack(A)/sb_w, unpack(B)/sb_h), unpack(t) = bytes/100 + 3 cycles, in the R1 subblock choice and the split ranking. Calibrated on compute-only runs (bf16 A, LoFi): 2×1 subblocks ~24 cycles per tile-K, 3×1 23.6, against 17.5 for 1×4. q512 qkvg 77 → 73 µs (8×10 split, 1×4), q2048 out_proj 136 → 129 µs (1×3 instead of 4×1).
  - **Reused / Added.**
    - Reused: the R1a descriptor / walk / CBs / compute; R1b's writer-produces-`cb_act_tiles` structure; the Mcast helper's rotating senders; the kschedule head ramp; `_choose_blocking` / `split_cost_terms`.
    - Added: `line_stream.hpp`, two staging CBs, the writer's `act_mode = 3` branch, the reader's B-line branch, knobs `R1A_SPLIT_LINES` / `R1A_SPLIT_MIN_RATIO` / `R1A_SPLIT_RAMP` / `R1A_LINE_WINDOW` / `R1A_LINE_STARTUP_SHARE` / `ACT_STREAM_MIN_DEPTH` / `SUBBLOCK_UNPACK_AWARE`, and `GM_ABLATE_DM`.
    - No new kernel file beside the header, no new descriptor branch.
- Device µs, before → after (roofline; ×roofline after):

  | Group | Case | Before | After | Roofline | × roofline |
  |---|---|---|---|---|---|
  | Text encoder | gate | 478.6 | 403.1 | 403.5 | 1.00 |
  | Text encoder | down | 525.5 | 430.1 | 403.5 | 1.07 |
  | Text encoder | qkv | 113.3 | 93.7 | 75.7 | 1.24 |
  | Text encoder | o_proj | 86.6 | 68.9 | 50.4 | 1.37 |
  | Qwen3.8 M = 512 | in_proj | 101.6 | 75.1 | 51.2 | 1.47 |
  | Qwen3.8 M = 512 | gate_up + SwiGLU | 195.7 | 161.0 | 107.2 | 1.50 |
  | Qwen3.8 M = 512 | down | 102.6 | 81.8 | 53.6 | 1.53 |
  | Qwen3.8 M = 512 | qkvg | 96.3 | 72.9 | 44.1 | 1.65 |
  | Qwen3.8 M = 512 | out_proj | 53.0 | 45.0 | 24.4 | 1.84 |
  | Qwen3.8 M = 1024 | out_proj | 76.2 | 75.7 | 39.2 | 1.93 |
  | Qwen3.8 M = 1024 | qkvg | 120.9 | 107.2 | 88.3 | 1.21 |
  | Qwen3.8 M = 1024 | in_proj | 139.6 | 125.0 | 102.4 | 1.22 |
  | Qwen3.8 M = 1024 | down | 134.4 | 125.2 | 107.2 | 1.17 |
  | out_proj | M = 2048 | 136.4 | 129.0 | 75.7 | 1.70 |
  | out_proj | M = 4096 | 226.4 | 226.2 | 151.3 | 1.50 |
- Measured floors after (compute-only = `GM_ABLATE_DM` / data-movement-only = `SKIP_COMPUTE`, µs):

  | Case | Compute-only | Data-movement-only |
  |---|---|---|
  | te down | 413 | 291 |
  | te qkv | 82 | 64 |
  | te o_proj | 63 | 49 |
  | q512 in | 62 | 64 |
  | q512 gate_up | 139 | 118 |
  | q512 down | 68 | 69 |
  | q512 qkvg | 61 | 59 |
  | q512 out | 38 | 39 |
  | q1024 out | 69 | 71 |
  | q1024 qkvg | 94 | 85 |
  | q1024 in | 114 | 87 |
  | q1024 down | 114 | 96 |
  | q2048 out | 121 | 102 |
  | q4096 out | 213 | 183 |

  - Every case runs within 1.05–1.2× of its larger floor.
  - What keeps the floors above the roofline:
    - M = 512 (16 tile rows) caps the 2-D split at 80–88 cores; the roofline assumes 110. On 88 cores the K-walk alone is ~1.25× the roofline.
    - out_proj (K = 48 tiles, output 2–3× the operands) writes its whole output after the last K-block. Splitting the region into M-blocks to overlap the writes measured worse (q1024 out 2×16 blocks 90.5, 1×16 152 vs 75.9 µs): the B re-reads cost more than the overlap.
  - Both are findings for the perf rounds, not open work: a non-rectangular split filling 110 cores at M = 16 tiles; an out_proj walk with B resident across M-blocks, delivered in K-blocks during the first.
- Guard (knobs off = before; `agent_logs/r16_guard.sh`): perf_guard 62 ops, perf_r11 15, perf_r15 17, perf_flux 20, perf_sharded 46, perf_focus 1. No op slower beyond ±3 % on re-run (single-run flags on 5–12 µs cells and two R1b shapes whose plans did not change came back within noise). 10 R11 / FLUX cells −15 … −26 %, 384×1536×1024 −14 … −35 %, PERF FOCUS 1 (Qwen gate_up 2048) unchanged.
- Accuracy achieved: PCC ≥ 0.99988, relative RMS ≤ 0.0086 on all 15 R16 shapes (`GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_CHECK`). The split lines with the ramp off are bit-identical to the fixed-injector walk; the pacing knobs are bit-identical to each other.
- Golden test progress:
  - interleaved loose + feature (`test_op_loose and interleaved or test_op_feature`): 65/65 passed.
  - Interleaved cartesian slice: 375 passed, 75 xfailed (unchanged).
  - Unit (every file but the 540-cell precision matrix): 242/242.
- Issues encountered:
  - A profiler zone-hash collision (16-bit hash of file:line:name) after kernel line numbers shifted made `--profile` runs throw at teardown (`profiler.cpp:321`). `agent_logs/r16_zone_hash_check.py` checks the op's zones against every known location.
  - The writer's K schedule must be the identity for writers whose K args are placeholders (R4 / absent A role).
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_split_lines.py` (14 cases): the split plan asserted + helpers.TOLERANCES on every epilogue, ragged M / K, folded lead dims, bfp4 LoFi and bfp8 HiFi2; bit-identity vs the fixed injectors; pacing-knob invariance; segments + chunks.
  - `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_r16.py`: the 15 cases.
  - `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_r11.py`: `GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_BLOCK` (force an output blocking).

## Refinement 17 — Decode weight streaming (dram_sharded) at the DRAM roofline
- Date: 2026-11-18
- What was done:
  - **Breakdown first** (`/perf-measure`; bench `tests/.../perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_r17.py`: the 10 Qwen3.8 decode cases at their golden config, `GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_CSWEEP` forces cores_per_bank per run; `agent_logs/r17_sweep.sh`, `r17_core_ends.py` per-core reader end times on the grid). The `ABLATE_DEFINES` stubs now reach R4 too (`GM_ABLATE_B` in the B ring, `GM_ABLATE_A_SEND` 32-byte rounds, new `GM_ABLATE_A_ROUND` = no round at all).
    - qkvg (PERF FOCUS 3) at the Refinement 6 split (C = 2, 7-column slices, 16 workers): compute stubbed 23.9 µs, B + A payload stubbed (compute only) 30.4 µs — compute-bound (1120 tile products per core with 1×1 subblocks).
    - A cores_per_bank sweep (C = 2 … 13) showed the B stream alone varies ±8 % with C, and fewer slice readers per bank stream fastest (LM head compute-stubbed: C = 3 98 µs, C = 4 106).
    - The C = 3 cliff (lm_last 101 µs, lm_head 119) was placement: logical row 9 holds banks 0 (col 0) and 4 (col 6); the old "nearest" placement put bank 4's third slice reader at col 5, whose NoC0 responses wrap the row through bank 0's links; row 9's cores ended 86–98 µs vs ~78 elsewhere.
  - **Ragged bank slices**: `cw = ceil(sw / C)`, C any value whose slices are all non-empty (was: C divides `sw`). The reader fetches only a slice's valid columns per K row (`cols_valid`, also for the last bank's padding); the CB slot keeps the `cw` stride, the stale tail columns are never written out. `worker_cols` clips to the bank boundary.
  - **Home-row segment placement** (`DS_PLACEMENT = "segment"`, `"near"` = Refinement 6): a bank's slice readers fill its home row from the primary in NoC0's +x direction up to the row's next bank primary; beyond it, the nearest free cores.
  - **Compute-hiding cores_per_bank rule** (`DS_COMPUTE_SHARE = 0.65`, `DS_COMPUTE_FIXED_CYCLES`, `DS_BANK_BYTES_PER_CYCLE`): the smallest C whose per-core compute (K · M · cw at `tile_k_cycles` for the plan's fidelity and subblock) + fixed cost is ≤ 0.65 × the busiest bank's stream, within the segment cap (5 on this board) when one qualifies; else the cheapest. `plan_dram_sharded` takes `math_fidelity` (the descriptor passes the compute config's; HiFi4 when absent). `DS_COMPUTE_SHARE = None` restores the narrowest-slice rule.
  - **Reused / Added.** Reused: the R4 descriptor, reader B ring, writer A rounds, compute, CBs, `tile_k_cycles` / `choose_subblock`. Added: topology field `core_n_tiles`, `_ds_segment_cap`, the cost rule in `ds_cores_per_bank`, knobs `DS_PLACEMENT` / `DS_COMPUTE_SHARE` / `DS_COMPUTE_FIXED_CYCLES` / `DS_BANK_BYTES_PER_CYCLE`, R4 ablation defines. No new CB, kernel file or descriptor branch.
- Device µs, before → after (roofline; × roofline after):

  | Case | Before | After | Roofline | × | C, slice |
  |---|---|---|---|---|---|
  | qkvg 1×5120×3584 (PERF FOCUS 3) | 31.9 | 24.2 | 22.4 | 1.08 | 4, 4 |
  | LM head last chunk 1×5120×12928 | 100.9 | 83.9 | 80.8 | 1.04 | 3, 17 |
  | GDN in_proj 1×5120×4608 | 33.1 | 30.3 | 28.8 | 1.05 | 3, 6 |
  | out_proj 1×1536×5120 | 11.3 | 11.6 | 9.6 | 1.21 | 5, 4 |
  | MLP down 1×4352×5120 | 29.5 | 29.3 | 27.2 | 1.08 | 4, 5 |
  | gate_up + SwiGLU 1×5120×9216 | 62.4 | 60.1 | 57.6 | 1.04 | 3, 12 |
  | LM head 1×5120×16384 | 104.1 | 100.7 | 102.4 | 0.98 | 3, 22 |
  | gate_up batch 32 | 62.0 | 60.3 | 57.6 | 1.05 | 3, 12 |
  | down batch 32 | 30.1 | 29.6 | 27.2 | 1.09 | 4, 5 |
  | out_proj batch 16 | 11.3 | 11.2 | 9.6 | 1.17 | 5, 4 |

  - out_proj's floor (measured): compute + A payload stubbed 10.8 µs, B stubbed 10.9, every payload stubbed 9.3 (the 8 handshaked A rounds + launch), 3.5 with no rounds. The B stream, the rounds and compute each take ~10–11 µs alone; the 11.2–11.6 µs run is within ~5 % of the B-stream floor.
  - `DS_B_AHEAD = 2` (two K-blocks in flight) on the new splits: qkvg 23.6, in_proj 29.9, lm_last 89.3 (+6 %), lm_head 103.8 (+3 %): parked at 1.
  - Guard (`test_perf_dram_sharded`, before → after): PERF FOCUS 2 29.0 → 29.1, LM head 104.4 → 100.6, gate_up batch 32 62.3 → 61.2, cartesian 384×1536×1024 bf16 HiFi4 137.2 → 63.6 (C = 4 one-column slices; was one core per bank). No other regime touched.
- Accuracy achieved: PCC 0.999989–0.999996, relative RMS 0.0046–0.0088 on all 10 decode cases (`GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_CHECK`).
- Golden test progress: `test_golden.py -k dram_sharded`: 310 passed, 150 xfailed (the permanent EXCLUSIONs); `test_op_loose and dram_sharded` 10/10; `test_translated.py` DRAM-sharded 57/57.
- Issues encountered: the per-bank stream rate depends on where its slice readers sit and how many there are (±8 % compute-stubbed); the rule takes the smallest hiding split rather than modeling it. The root cause of the remaining spread (e.g. bank 4's primary in row 9 finishing last even with "segment") was not established.
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_dram_sharded.py`: `test_cores_per_bank_split` gains a ragged split (C = 2 over 3-column banks); `test_plan_blocking` pins PERF FOCUS 2 at LoFi (C = 4, 5-column slices, every slice reader in its bank's row) and qkvg (14 columns → 4, 4, 4, 2).
  - `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_r17.py`: the 10 decode cases.

## Refinement 18 — PDL: sharded 1×1 convs and the bilinear upsample
- Date: 2026-11-18
- What was done:
  - **Fixed cost first** (`/perf-measure`, per-core zone timelines; scripts in this phase's commits). PDL heads (32768×32×32, 103 cores, 1-tile B): the B round ended at +1.9 µs, the bias-row round at +3.4 µs, the epilogue at +4.0 µs. Both rounds were handshake + multicast. Dropping only the handshake (counter signal) left the receivers' arrival times unchanged: the cost was the injector's serial sends (two rectangles one after another, then a second delivery for the row), not the 102 acks.
  - **R2 one-shot weight channel** (`SHARDED_B_ONE_SHOT`, reader `GM_BS_ROW_TAIL`). A walk of exactly one B round in one chunk (every PDL HS conv) lands in slots no core has used, so the channel runs handshake-free with one linked-flag delivery per walk. The first bias / gate row rides in that delivery from `cb_weight_tiles`' tail (`row_tail` extra pages), and every core copies it L1 → L1 into `cb_row`. A counter signal (two deliveries) needs a write barrier per rectangle: measured 0.9–4.7 µs slower.
  - **Injector early push**: the injector hands its landed K-block to compute before multicasting it (the send only reads the slot). The injector had been the op's last core.
  - **R2 B groups** (`SHARDED_B_RECT_GROUPS`, `sharded_b_groups`): each rectangle of the HS core set is its own B group with its own `ttnn.Mcast`, injector and reader `KernelDescriptor`, all multicasting concurrently. Before, one injector sent B to the rectangles in turn: res3's 9-core partial row got B 1.35 µs after the 77-core block. `SHARDED_B_GROUP_ROWS` (bands of 1 / 2 / 4 rows) measured worse (more injectors contend for DRAM), so it is parked at `None`.
  - **R2a B-read helper** (`SHARDED_B_READ_HELPER`, reader `GM_BS_ROLE 3` + `GM_BS_B_HELPER_SEM`). The injector's B read issue is RISC-serial (~27 ns a tile: 2.2 µs for res3 expand's 80 tiles before the first byte goes out). A reader instance on the injector's BRISC, which has no writer work since the output is in place, issues the last floor(K / 2) K rows into the same slot and posts a local semaphore.
  - **R3 split roles** (`BS_B_ON_WRITER`, reader `GM_BS_ROLE 1 / 2`). This is the R10-recorded next lever. On in-place R3 walks a second reader instance on BRISC / NoC1 runs the B half (B rounds or reads, the bias / gate row), and NCRISC keeps the A row exchange and the residual. The writer is not placed. Under the split:
    - one K-block per B round (`BS_SPLIT_B_ROUND_BYTES = 1`; 32 KB / 64 KB / all-K measured worse);
    - R10's 3 MiB traffic gate lifted (`BS_SPLIT_B_MCAST_MIN_SAVED_BYTES = 0`; res4 reduce 1024 → 256: 12.2 → 9.7 µs);
    - without a channel, the split only for heavy A rounds or a single grid row (`BS_SPLIT_MIN_A_ROUND_BYTES = 64 KB`, `BS_SPLIT_SINGLE_ROW`; res4 expand / res4 reduce5 per-core on NoC1 were +6 / +4 %);
    - the per-core B half issues the block's row with its first K-block.
  - **Measured and parked (correct, live knobs, unit-tested):**
    - `BS_A_ONE_SHOT`: the whole R3a A exchange at once on a counter. ASPP pool 9.3 → 15.9 µs; eight concurrent multicasts over one 1×8 row serialize on its links, and the matmul loses its overlap.
    - `BS_SPLIT_B_DEPTH` / `BS_SPLIT_B_LOOKAHEAD`: per-core B read-ahead on the split, flat on ASPP pool.
  - **Reused / Added.**
    - Reused: the R2 / R3 walk, CBs, compute kernel, `ttnn.Mcast` channels, `tail_split`'s local-word helpers, the reader kernel itself (its other instances run the B half / the helper).
    - Added: reader defines `GM_BS_ROW_TAIL`, `GM_BS_ROLE`, `GM_BS_A_ONE_SHOT`, `GM_BS_B_HELPER_SEM`, `GM_BS_B_AHEAD`; host `sharded_b_one_shot`, `sharded_b_groups`, and the knobs above; zones `rd_b_helper`, `rd_b_ahead`, `rd_a_exchange`.
    - No new kernel file, no new CB index.
- Device µs (one fresh run each; before = this phase's start; stock `achievable_ns`):

  | Case | Before | After | Stock |
  |---|---|---|---|
  | HS res2 shortcut | 10.7 | 10.0 | 9.8 |
  | HS res2 reduce 128→64 | 4.9 | 3.8 | 4.0 |
  | HS res2 expand | 8.9 | 8.2 | 8.7 |
  | HS res2 reduce 256→64 | 6.1 | 5.1 | 5.0 |
  | HS res3 reduce 32768×256×128 | 10.3 | 9.3 | 9.4 |
  | HS res3 expand | 9.9 | 8.3 | 8.2 |
  | HS res3 reduce | 8.4 | 6.6 | 6.9 |
  | HS decoder skip 8192×512×64 | 6.0 | 4.7 | 4.65 |
  | HS decoder skip 32768×256×32 | 4.4 | 3.4 | 3.6 |
  | HS semantic logits | 4.4 | 3.4 | 3.6 |
  | HS heads | 4.4 | 2.8 | 3.5 |
  | HS res3 shortcut (bf16 A) | 15.7 | 12.6 | 13.05 |
  | BS res4 reduce 512→256 | 18.9 | 18.4 | 16.6 |
  | BS res4 expand | 13.1 | 12.9 | 13.6 |
  | BS res4 reduce 1024→256 | 12.1 | 9.7–10.0 | 9.4 |
  | BS res5 shortcut | 30.3 | 28.7 | 72.4 |
  | BS res5 reduce 1024→512 | 14.9 | 11.6 | 10.6 |
  | BS res5 expand | 24.0 | 22.8 | 24.2 |
  | BS res5 reduce 2048→512 | 23.0 | 16.6 | 16.1 |
  | BS ASPP 1×1 | 18.4 | 13.9–14.1 | 13.8 |
  | BS ASPP pool | 9.3 | 8.8–9.4 | 6.9 |
  | BS ASPP projection | 18.6 | 16.7 | 16.8 |
  | BS res4 shortcut (bf16 A) | 17.2 | 14.2 | 16.2 |
  | upsample H pass (×3) | 66.6 | 66.8 | 123.0 (roofline 43.5) |
  | upsample W pass (×3) | 12.4 | 12.7 | 15.4 |

- **Measured floors for what is still above stock / roofline:**
  - **H pass.** Write-only (reads + compute stubbed, all sync kept) is 62.6 µs vs 67 µs full: 17.8 MB of 1088 B tile writes at ~285 GB/s. The 1.2× roofline target (52 µs) is below that floor. Every write lever measured flat or worse:
    - writing all output over both NoCs (single block + tail split at 25 / 36 / 50 %): 65–82 µs;
    - more cores, NoC0, bank stagger, batching: Refinement 8.
  - **R3 (ablation: compute stubbed / B stubbed / both, handshakes kept).**
    - res4 reduce 512→256: 18.5 / 18.5 / 15.9. The handshaked A row exchange alone is 15.9 (stock 16.6), and it overlaps imperfectly with the 32×16-tile-K matmul.
    - res5 reduce: 11.7 / 10.1 / 9.0.
    - res5 reduce 2: 16.7 / 14.9 / 12.3.
    - res4 reduce 1024→256 (before the gate lift): 12.1 / 9.9 / 9.9.
    - ASPP pool: 9.2 / 6.7 / 6.5. Its A rounds alone run 6.5 µs (stock 6.9); with B traffic in flight they stretch from ~0.6 to ~1.0 µs each (contention, not B latency: read-ahead measured flat).
  - **HS.** Within 1–3 % of stock on res2 shortcut / reduce 256→64, res3 expand and decoder skip 8192: injector read issue (now split over two RISCs) + multicast + an FPU-bound LoFi matmul + the bias epilogue pass.
- Guard (base = this phase's start commit's descriptor + reader, same session; `/tmp` harness swapping the two files):
  - perf_guard 62 ops: worst +4.0 % on 2048×256×512 HiFi2, which re-ran 3× at −2.2..+2.0 % (noise); PDL sharded rows −6..−25 %.
  - r17 (R4) worst +0.9 %, r15 (R1b) +1.8 %, r16 (R1a split lines) +2.0 %, r11 +1.4 %, PERF FOCUS 1 0.0 %.
  - ASPP pool's single-reader path measured +4 % from reader codegen alone (host descriptor byte-identical); the single-row split restored it.
- Accuracy achieved: every multicast, split-role, one-shot and helper path is bit-identical to the per-core-read single-reader walk (`torch.equal`, `test_gen_dit_minimal_matmul_addcmul_fused_sharded_b_mcast.py`). Golden PDL loose cases pass at their helpers.TOLERANCES gates (bf8b LoFi).
- Golden test progress: `test_golden.py -k "(test_op_loose and (height_sharded or block_sharded)) or (test_op and not loose and (height_sharded or block_sharded) and (bias_relu or addcmul or bias)) or (batched and interleaved)"`: 551 passed, 105 xfailed (the permanent EXCLUSIONs), 0 failed. Unit: every file but the precision matrix, 252/252.
- Issues encountered:
  - `static_assert` inside `if constexpr` in `kernel_main` (non-template) is still evaluated; hoisted as a conditional assert.
  - The test spy recorded only the last `_sharded_b_channel` call. R2 now builds one channel per group, so the spy records "any group multicasts" plus a channel count.
  - The B-read helper first assumed a core list on R3 single-K-shard grids (ZeroDivisionError). It is R2-only.
- Tests added (`test_gen_dit_minimal_matmul_addcmul_fused_sharded_b_mcast.py`):
  - `test_hs_one_shot_rect_groups` (heads, res3 expand, addcmul, swiglu: channel count per rectangle, one-shot + row tail);
  - `test_bs_split_roles` (res5 reduce, ASPP pool, addcmul × lookahead 0 / 2: both halves present, bit-identical);
  - `test_bs_a_one_shot_parked` (ASPP pool, res5 reduce);
  - `test_bs_traffic_gate` now pins the gate on one reader and the multicast under the split.

## Perf 1 (tournament 2) — PERF FOCUS: text-encoder MLP gate, 512 tokens
- Date: 2026-11-18. This is round 1 of the second perf tournament. The earlier `## Perf 1` / `## Perf 2` entries belong to the first tournament.
- **Focus** (`LOOSE_CASES` attention #1, exact config): A (1, 512, 5120) bf16 @ B (5120, 16384) bfloat8_b, epilogue none, HiFi2, fp32 DEST, every tensor DRAM interleaved, bf16 out. Roofline 403.5 µs; stock 501 µs.
- **Plan:** R1b bank-local 1×110. Every core computes 16×5 output tiles as one block: block_k 9, 18 K-blocks, 4×1 subblock on the helper `matmul_block<Out>`.
- **Bench:** `agent_logs/r16_run.sh te_gate "<knobs>"`.
- **Analysis tools:** `agent_logs/t2p1_zone_summary.py` (per-zone first / last / total across cores), `agent_logs/t2p1_guard.sh` (whole perf file, base vs new), `agent_logs/t2p1_ab.sh` (alternating base / new reps of single ids).

### Measured breakdown (before: 404.1 / 404.4 / 405.8 µs, one fresh run each)
- Ablation, cumulative (µs):
  - full: 405
  - compute stubbed (`SKIP_COMPUTE`, data movement only): 262.5
  - compute-only (A reads, A multicast payload and B reads stubbed): 391.9
  - B stubbed: 403.5
  - A stubbed: 397.7
  - compute + B stubbed: 229.6
  - compute + A stubbed: 245.0
  - everything stubbed: 124.4
- Compute-bound. Data movement is hidden except at the head and the tail.
- Zones:
  - The A ring finishes on every core at 312–314 µs.
  - `wr_write` starts at ~338 µs on every core and ends at 351–404 µs. The end time rises smoothly with physical x and y; the far corner (x 14, y 9 / 10) is last.
  - The same gradient appears in `cmp_matmul`'s end (the pack thread waits on `cb_output_tiles`). It persists with `SKIP_COMPUTE`, so it is **the end-of-walk output write stream, not compute speed**: 16.8 MB at ~260 GB/s, serialized after the K-walk.
  - The flat 1×103 split (`FORCE="1,103"`) measured 392.7 / 393.9 µs with a 48 µs write tail, against the bank split's 66 µs.
- K-block count is not a lever. Compute-only, 18 / 20 / 40 K-blocks measured 374.2 / 381.9 / 389.4 µs (flat split): ~0.4 µs per K-block.
- **Ranked:**
  1. The output write tail: 48–66 µs, write-bound.
  2. The K-walk: ~37–41 cycles per tile-K against 35 modeled. It runs on the helper because sb_h > 1 is a carve-out of the raw walk.
  3. N quantization to 5 columns: 80 output tiles per core against an average of 74.5 (at most 7%; not floated).

### Portfolio (4 experiments, one perf-part-optimizer each) and verdicts
| idea | stage | verdict | focus µs (base → candidate) | domain / notes |
|---|---|---|---|---|
| `t2_progressive_nsplit`: the core's N range as ≥ 2 N-blocks, A re-broadcast per N-block, so block i's writes overlap block i+1 | tail | **REGRESSION** | 405.1 → 433.2 (best: 3+2 with a ragged last block, 1×3) | Each extra N-block is a full A broadcast pass (~165 µs at ~32 GB/s). The tail fell 67 → 27 µs, but the K-walk's end moved 338 → 406 µs. R1b M ≥ 128: +9..+81 %; M = 1 flat. Not graduated. |
| `t2_msplit_b_resident`: M-blocks (8-4-4) with B L1-resident (delivered during M-block 0) and B reads paced behind the A rounds | tail | WIN alone, **not graduated** | 404.3 → 382.7 (bit-identical variant at block_k 9: 396.9) | Measured regression on DRAM / A-stream-bound R1b (f256 qkv / ff2 / ctx +12 / +26 / +36 %), so it needs a compute-bound gate. R1a is inexpressible. Its compute rides matmul_block's hook points, which conflicts with the raw h×w walk below on the same walk. Its pacing reads another RISC's CB counter. Its tail gain overlaps the tail policy's. The two graduated ideas together beat it (360 vs 383). Recorded as a round-2 candidate on top of them. |
| `t2_tail_write_stream`: de-hotspot the tail writes | tail rate | **WIN** | 404.0 → 380.4 (hop policy, default endpoints) / 376.4 (+ writer addressing the NoC0 endpoint) / 389.6 (NoC0 share 80 %) | The gradient: on the bank-local split each core writes ONE bank, and that bank's NoC1 endpoint sits in another grid row than its cores. The writer's NoC1 share (64 %) climbed 2–11 rows and merged with other rows' streams on the endpoint rows. Coalescing same-bank pages: flat (407.1). Bit-exact output. |
| `t2_raw_kwalk_hxw`: the raw K-walk (`kw::matmul_accumulate_interm`) for sb_h × sb_w subblocks, plus the epilogue-none identity copy streamed per row group during the last K-block | K-walk | **WIN** | 404.1 → 379.1 (isolated: 35.63 → 33.06 cycles per tile-K) | Isolated −4.9 … −9.3 % on every subblock shape tried (3×1, 2×2, 2×4, 8×1, HiFi4, LoFi bfp4). Whole op: q512 gate_up (swiglu 2×2) −2.6 %, BS bias_relu 4×1 −11 %, FLUX addcmul −5 %, compute-bound epilogue-none sb_h = 1 walks −1..−4 % (streamed copy). Exception: sb_h > sb_w > 1 (16-bit DEST only) measured incorrect, so it keeps the helper. |

Precision: no option traded precision.
- The raw walk is bit-identical to the existing raw walk + identity copy class. Against the helper's `Out` reload it differs by ≤ 1 bf16 ulp, with slightly lower error. Focus PCC 0.999883 → 0.999886, rel-RMS 0.00489 → 0.00468.
- The tail policy is bit-exact.
- msplit's 1-ulp variant was not graduated.

### Graduated (aggregate: the two composable WINs; msplit dropped as conflicting / superseded)
1. **Raw h×w K-walk** (`kernels/gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp`, `kernels/gen_dit_minimal_matmul_addcmul_fused_compute.cpp`).
   - `kwalk_expressible` is now `(sb_w >= sb_h || sb_w == 1)`. The `sb_h == 1` carve-out is deleted, and every epilogue walk and gate-open epilogue-none walk with sb_h > 1 takes the raw walk.
   - The epilogue-none raw walk streams its identity copy inside the walk (`stream_out`), replacing the separate after-walk `eltwise_chain` copy. That code is deleted.
   - Remaining helper cases, unchanged from before except the first:
     - a multi-column column walk: `sb_h > sb_w > 1`, 16-bit DEST only; measured incorrect, guarded by a `static_assert`;
     - operand residency;
     - epilogue-none walks the host's `NONE_RAW_WALK_MIN_RATIO` gate leaves on `LastBlockTarget::Out`.
   - That gate was kept as it is. The subagent measured opening it: wins on data-movement-bound cells (te_down −6.5 %, te_qkv −4.4 %), but q128 2×2 epilogue-none cells +3..+7 %. Re-gating is left as a round-2 lever.
   - Instrumentation: `cmp_matmul` now includes the streamed copy, and a new PERMANENT zone `cmp_out_tail` (inside the walk, once per block, the budget of the old per-block `cmp_epilogue`) times the serialized last row group's copy. Zone-hash check: no collisions.
2. **Tail write policy** (`TAIL_POLICY`, host `bank_tail_policy`, reader / writer / `tail_split.hpp` `GM_TAIL_POLICY`).
   - On the bank-local split with a DRAM interleaved output, the host prices each core's NoC0 path (reader → the bank's NoC0 endpoint) and NoC1 path (writer → its NoC1 endpoint) in torus hops. The whole tail goes on the shorter one; ties keep `TAIL_NC_PCT`.
   - Each RISC addresses the bank through its own NoC's endpoint.
   - **Deliberately NOT graduated:** the subagent's best variant had the writer address the bank's NoC0 endpoint from NoC1 (376.4 µs, bit-exact on this board). That is cross-NoC endpoint use. Its mirror (NoC0 into the NoC1 endpoints) corrupted 1,760 output tiles, and the NoC0 endpoint is CMFW's DRAM-telemetry port (`blackhole_140_arch.yaml`, SYS-1419). The ~4 µs it would add is not worth a firmware-dependent correctness risk.
   - Where it applies: the bank split exists only on R1b. The guard is not an allow-list. The policy has no meaning elsewhere: there, a core does not write one bank, and the policy needs the NoC torus size (Blackhole only).
   - Elsewhere `TAIL_NC_PCT` is unchanged.
- **Whole op, focus:** 404.1 / 404.4 / 405.8 → **360.1 / 360.5 / 359.8 / 360.0 / 360.3 µs (−11 %)**. That is 0.89× the 403.5 µs roofline and 0.72× stock.
  - Raw walk alone (`TAIL_POLICY=False`): 379.1.
  - After: `wr_write` ends at 327–360 µs (was 351–404), and the write tail is 10–42 µs.
  - What is left: the write gradient (some cores' `cmp_out_tail` waits up to 26 µs on `cb_output_tiles`) and the K-walk at ~33 cycles per tile-K. These are the round-2 targets, together with msplit on top of the new base.

### Guard (no regression)
- Method: base = HEAD's descriptor + kernels (git stash), same session, one fresh run per cell. Files: perf_r16 (15), r11 (15), r15 (17), r17 (10), flux (20), focus (1, Qwen gate_up 2048 R1a), guard (62), sharded (46). This covers one or more cells per kernel path × layout × placement.
- Faster beyond 3 %:
  - te_gate −10.9 % (r16 and r11)
  - q512 gate_up −3.1 %
  - q128_out −10.6 %, q128_qkvg −4.9 %
  - f256_attn addcmul −3.1 %, te_qkv_bf16_hifi4 −3.2 %
  - guard: 9472×5120×3456 −4.1 %, 9472×3456×5120 HiFi2 −4.1 %, 4096³ −3.3 %, 2048×5120×8704 −4.4 %, formats 2048×5120×4160 −5.3 %, 2048×6144×3072 addcmul fused / none −4.4 / −4.0 %
  - BS 8192×512×256 bias_relu −11.6 % / −12.2 %, bs_aspp_1x1 −3.9 %
  - FLUX 256×6144×3072 addcmul −3.1 %
  - Every other cell within ±3 %.
- Flagged slower and re-run (alternating base / new, 3 reps each): every one is noise or within the band.
  - flux 1×256×6144 fp32: 10.0 / 10.6 / 10.8 base vs 10.0 / 10.3 / 10.4 new.
  - guard 256×6144×9216: 287.6 / 291.0 / 291.6 vs 288.1 / 288.4 / 291.8.
  - bs_aspp_pool: 9.0 / 9.4 / 9.6 vs 8.9 / 9.0 / 9.2.
  - f1_lin2_fp32 (1×6144×6144, bank R1b, 1×2 subblock): 168.0 / 169.0 / 169.8 vs 169.5 / 173.1 / 174.5, a median of +2.4 %. With `TAIL_POLICY` off / on: 170.1 / 170.6 vs 173.2 / 171.5. That is within the 2–3 % noise band, not a material regression, so no carve-out.
- Correctness:
  - `test_golden.py`: 1523 passed, 375 xfailed (the permanent EXCLUSIONs), 0 failed.
  - `test_regression.py`: 10/10.
  - `test_translated.py`: 69 failed / 202 passed. These are the identical failing set on the base: host-side n-non-aligned `ValueError`s and program-cache count asserts, all pre-existing.
  - Unit (tail split, bank-local, stream mcast, split lines, epilogue, segments, chunks, main, extended, mcast, residency, block / height / dram sharded, sharded B mcast, precision baseline): 255 passed, re-run after the zone change: 61 passed.
  - After the zone change, `test_op_loose or test_op_feature`: 98 passed.
- Artifacts: the experiment dirs `perf_experiments/t2_*` (raw profiler dumps dropped). The shims at `tests/.../perf_experiments/t2_{raw_kwalk_hxw,msplit_b_resident}/` exist because the benches cannot be collected from inside the ttnn package.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::matmul_block` (LLK `_llk_math_matmul_` under every flavour) | capability | (1) No multi-tile MVMUL sequence that advances DEST by address modifier instead of writing the DEST offset (SETC16) before every output tile, for any rt_dim × ct_dim: ~2.5 cycles per HiFi2 tile-K on a 4×1 subblock. (2) No "accumulate in an L1 partials block, emit to the output row group by row group during the last K-block" target. `LastBlockTarget::Out` reloads the partials into DEST per subblock, with a data-format reconfig + `copy_init` + `matmul_block_init` per subblock (20× per block on the focus). `Interm` leaves the whole block for an after-walk copy. | 404100 (whole op); 337900 (isolated K-walk, 35.63 cyc/tile-K) | 379100; 313400 (33.06 cyc/tile-K) | `kernels/gen_dit_minimal_matmul_addcmul_fused_compute.cpp:320`, `:367` → `kernels/gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp:189` |

## Perf 2 (tournament 2) — PERF FOCUS: Qwen3.8 prefill MLP gate_up + SwiGLU, 128 tokens, A in L1
- Date: 2026-11-18. Round 2 of the second perf tournament. The earlier `## Perf 2` entry belongs to the first tournament.
- **Focus** (`LOOSE_CASES` attention #1, exact config):
  - A (1, 128, 5120) bf16, L1 interleaved; B (5120, 8704) bfloat4_b, DRAM interleaved; bf16 output in DRAM.
  - swiglu, LoFi, fp32 DEST, math_approx off.
  - Roofline 56.8 µs; stock 105.4 µs.
  - Every knob is in `SUPPORTED`.
- **Before:** 106.4 / 106.6 µs on the flat R1b split. 1×68 cores, each owning 4 B columns (2 (gate, up) pairs); sb 1×4; 5 K-blocks of 32; one fixed A injector. The 68 cores form two multicast rectangles, so A goes out twice.
- **Bench:**
  - `agent_logs/t2p2_run.sh <id> "<knobs>"` runs one case.
  - `agent_logs/t2p2_coremap.py <csv> <zone>` prints a per-core zone-end map.
  - `agent_logs/t2p2_guard.sh` runs the base-vs-new guard.

### Measured breakdown (cumulative ablation, µs)
- full 106.5
- compute stubbed: 93.0
- B stubbed: 69.5
- A stubbed: 108.5
- **B stream alone** (compute and A stubbed): **94.3**
- A stream alone (compute and B stubbed): 60.8
- compute alone (A and B stubbed): 38.8
- everything stubbed: 10.5

What the per-core zones show:
- **B stream:** the end of `rd_issue` follows the NoC0 row. Logical rows 0–1 finish at ~88 µs, row 4 at ~55, rows 5–6 at ~27. This is the Refinement-15 effect: responses that cross grid rows are slow.
- **A stream on the flat split:** `wr_a_inject` takes 58.8 µs: ~20 µs of A reads serialized with 39 µs of sends (two rectangles).
- **Existing knob `BANK_LOCAL_SWIGLU=True`** (pair units):
  - With row fill: 113.6 µs.
  - Home rows only: 98.8 µs. Here B alone is 75.7 and A alone 47.5. Compute alone is 62.1, because cores get 6 columns.
  - Pair units span banks 2s / 2s+1. On this board their NoC0 home rows are (9, 0), (7, 3), (9, 1), (6, 4).

Ceilings (the analytic Step-4b numbers; the `noc_estimate` CLI is not built on this checkout):
- B: 25.07 MB at 460.8 GB/s → 54.4 µs.
- A ingress: 1.31 MB at 64 B/cycle × 1.35 GHz → 15.2 µs.
- Compute: ~33 µs.

**Ranked:**
1. B stream: 94 µs against a 54 µs floor.
2. A multicast: 61 µs flat, 47.5 µs bank split, against a 15 µs floor.
3. Tail (epilogue + write after the last MAC): ~5–8 µs.
4. Compute: near its roofline; not floated.

### Portfolio (4 experiments, one perf-part-optimizer each) and verdicts
| idea | stage | verdict | focus µs (base → candidate) | domain / notes |
|---|---|---|---|---|
| `t2p2_swiglu_bank_exchange`: bank-local split on ONE-column units (every core streams one bank on its home row); gate and up columns on different cores, exchanged after the K-walk | B stream | **WIN** | 107.6 → 69.5 (split exchange); 73.9 one-sided | Bit-identical on the focus. B alone 92.8 → 59.4 µs (~420 GB/s). Domain: every swiglu cell whose split is R1b. f256_ff1 −17 %, Qwen M=256 −26 %, M=32 −22 %. Measured regression on R1a cells when forced (q512 gate_up 156.2 → 206.1: every core streams all 16 A rows) → carve-out. Inexpressible (falls back to flat R1b): no interleaved-DRAM bank-run B, N not a multiple of the banks, chunked output, a core's columns over more than one N-block. |
| `t2p2_swiglu_pair_placement`: keep pair units; place them to avoid the NoC0 +y torus seam and cap 2 pairs per core; add a seam term to the split cost | B stream | WIN, **superseded** | 107.5 → 77.6 | Bit-identical. Mutually exclusive with the exchange (both are the swiglu bank split); the exchange is 8 µs faster. Its finding (NoC0 responses that wrap the +y seam deliver ~26 B/cycle; the x wrap is cheap) is the round-3 lever for the exchange's fill-row cores, below. Not graduated. |
| `t2p2_act_stream_rounds`: R1b rotating injectors: split the pipe's receive into ack / wait so an injector acks round r+1 right after its send and issues its next turn's reads one tile per poll | A stream | **WIN** (isolated, composes) | Whole op flat on the old base (B-bound); A alone 47.4 → 41.6 | Bit-identical. f256_ctx 248.4 → 230.7. Domain: every rotating-injector (bank split) cell, no exceptions; the flat split's fixed injector is untouched. Not graduated: "ack one round ahead" (38.7 µs A alone), which is safe only by a timing margin (a violation would hang). |
| `t2p2_swiglu_stream_epilogue`: stream silu(gate)·up per row group inside the last K-block | tail | **NULL** | 108.0 → 107.8 | Bit-identical. The SFPU passes run on TRISC1, the same thread as the FPU walk, which is saturated on LoFi bfp4 (17.7 cycles/tile-K), so the work is only reordered. r11 s_ff1 −2.8 % is inside the 2–3 % noise band, so it is not a win. Not graduated: no raw-LLK bypass for a noise-level gain. |

Precision: no option traded precision. Every candidate was bit-identical to HEAD on the focus. The exchange's f256_ff1 had 59 of 2.36 M elements off by 1 bf16 ulp, from a different K-blocking (8×24 vs 10×20 block_k × K-blocks); PCC and rel-RMS match to 6 digits.

### Graduated (aggregate: exchange + A-stream rounds; placement superseded, epilogue streaming null)
1. **Swiglu partner exchange.**
   - Changes: `gen_dit_minimal_matmul_addcmul_fused_program_descriptor.py` (`BANK_LOCAL_SWIGLU_XCHG`, `xchg_plan`, `xchg_partners`, `_attach_xchg`, `CB_XCHG = 25`, two semaphores) and the reader / writer / compute kernels under `GM_SWX`.
   - Split: under swiglu the bank split uses one-column units, 8 classes, "row" placement plus row fill. Each up core's writer sends the gate partner its K-accumulated up block straight from `cb_partials` (partials format, fp32 under fp32 DEST) over NoC1 into `CB_XCHG`, with a READY / DATA semaphore handshake.
   - Shared rows (`BANK_LOCAL_SWIGLU_XCHG_SPLIT`, even block_m): the gate core keeps rows [0, M/2) and sends its other gate rows to the up core, which keeps [M/2, M). Both cores run the existing SwiGluMul `eltwise_chain` epilogue on half the rows.
   - Where it applies: every swiglu cell whose own split choice is R1b. That flat 1-D N split is the code it replaces; it remains only as the fallback for the inexpressible cases above.
   - **Carve-out** (`BANK_LOCAL_SWIGLU_XCHG_SCOPE = "r1b"`): cells whose split is R1a keep R1a. Earned by a measured regression: q512 gate_up 156.2 → 206.1 µs when forced, and the cost model mis-ranks it (115.9 vs 118.3 estimated).
   - Instrumentation (PERMANENT): `wr_swx_ready`, `wr_swx_wait_partials`, `wr_swx_wait_ready`, `wr_swx_send`, `wr_swx_wait_data`. The zone-hash check finds no collisions, and on the focus the zones cover the whole kernel span.
   - The old pair-unit bank swiglu (`BANK_LOCAL_SWIGLU`, default False, never production) is still an off knob.
2. **A-stream rounds** (`kernels/gen_dit_minimal_matmul_addcmul_fused_rx_split.hpp`, writer's rotating-injector branch).
   - It is the only rotating-injector path, with no guard and no dual path; the old "issue before send when slots are free" ordering is deleted.
   - New PERMANENT zone `wr_a_wait`.
- **Whole op, focus:** 106.4 / 106.6 → **68.8 / 70.3 / 68.8 µs (−35 %)**, then 70.2 in the guard run. That is 1.21× the 56.8 µs roofline and 0.66× stock. PCC 0.999991, rel-RMS 0.00831, unchanged.
  - Exchange alone: 69.5. Adding the A rounds moves the A stream's end from 49.7 to 43.8 µs and the median core's K-walk end from 54.3 to 48.5 µs. It does not move the wall yet.
  - **What binds now:** the fill-row cores (logical rows 2 / 5 / 8, home to no bank) stream banks homed on other rows. Their K-walk ends at 58–64 µs against 48.5 for the median core. Home rows only (`BANK_LOCAL_ROW_FILL=False`) measured 95.2 µs, so fill stays.
  - Round-3 lever: seam-aware fill-row assignment / weighting on the one-column layout, from the placement experiment's finding.

### Guard (no regression)
- **Method:** base = HEAD's descriptor and kernels (checked out), new = graduation, same session, one fresh run per cell. Files: r15 (17), r16 (15), r17 (10), r11 (15), flux (20), focus (1), sharded (46), guard (62).
- **Faster beyond 3 %:**
  - q128 gate_up: r15 107.4 → 70.2, flux L1-out 107.2 → 69.2, guard 108.5 → 70.6.
  - f256_ff1: 629.7 → 518.1 (r15) and 627.7 → 521.6 (flux).
  - f256_ctx: 248.6 → 228.2 / 248.4 → 229.7.
  - te_qkv_bf16_hifi4: 175.3 → 150.1.
  - f256_attn: 103.8 → 98.3 / 104.2 → 98.9 / 95.9 → 92.0.
  - guard 256×9216×6144: −6.9 %; 256×15360×3072: HiFi4 −4.1 %, HiFi2 −8.6 %.
  - hs_res2_expand: −3.8 %.
  - Every other cell within ±3 %.
- **Flagged slower and re-run** (alternating base / new, 3 reps each; every cell is over 32 tiles). All are noise, so no carve-out:

| cell | new µs | base µs | read |
|---|---|---|---|
| hs_res2_reduce | 6.2 / 6.2 / 6.4 | 6.2 / 6.2 / 6.2 | equal |
| bs_res5_reduce2 | 40.5 / 39.8 / 39.0 | 40.5 / 38.7 / 40.2 | equal |
| bs_aspp_pool | 8.8 / 9.2 / 9.6 | 9.3 / 8.8 / 8.7 | ranges overlap; neither patch changes this path's behaviour |
| guard 32×1024×2048 | 11.8 / 12.0 / 12.1 | 12.0 / 12.2 / 11.8 | equal |
| q128_in | 49.3 / 50.2 / 50.5 | 50.5 / 50.6 / 51.4 | new faster |

- **Correctness:**
  - Golden `test_golden.py`: 1425 passed + 375 xfailed (the permanent EXCLUSIONs) for the cartesian, run per epilogue (swiglu, addcmul, bias + bias_relu, none). Loose + feature: 98 passed.
  - `test_regression.py`: 10/10.
  - Unit (bank_local, stream_mcast, sharded_b_mcast, epilogue, mcast, tail_split, segments, chunks, main, extended, residency, block / height / dram sharded, split_lines, precision_baseline): 255 passed.
- **Artifacts:** `perf_experiments/t2p2_{swiglu_bank_exchange,swiglu_pair_placement,act_stream_rounds,swiglu_stream_epilogue}/`, each with its graduation patch, plus the shim tests under `tests/.../gen_dit_minimal_matmul_addcmul_fused/perf_experiments/t2p2_*`.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `dataflow_kernel_lib::ReceiverPipe::receive(round)` (mcast pipe, `mcast_pipe.inl`) | capability | `receive()` fuses "ack round r's sender" (consumer_ready.up) with "wait for / clear round r's data-ready flag" in one call. A rotating injector therefore cannot ack round r+1 and THEN spend its idle time issuing its next turn's reads: the work sits either before its own send or before its ack (which gates the next sender). Needed: `receive_ack(round)` / `ready(round)` (non-blocking poll) / `receive_wait(round)` as separate calls. Also: a data-ready flag carrying the round number, so acking one round ahead would be safe by construction (it is not today, so that faster option was left out). | 47400 (A stream alone, focus, bank split); 248400 (f256_ctx whole op) | 41600; 230700 | `kernels/gen_dit_minimal_matmul_addcmul_fused_writer.cpp:300` → `kernels/gen_dit_minimal_matmul_addcmul_fused_rx_split.hpp` |

The exchange itself uses no raw LLK: standard dataflow API (`noc_async_write`, semaphores) and the existing `eltwise_chain` SwiGluMul epilogue.

## Refinement 19 — Interleaved tall, narrow matmuls on all cores (PDL 1×1 convs read in place)
- Date: 2026-11-18
- **Type:** perf. No SUPPORTED change.
- **Bench:** `tests/.../perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_r19.py` (the ten `placement=interleaved` PDL LOOSE_CASES at PDL's config: bfp8 × bfp8 → bfp8, bfp8 bias, LoFi, fp32 DEST, L1 output). Knobs: `GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_KNOBS`, `_ONLY`, `_PLAN`, `_CHECK`, `_FORCE="grid_m,grid_n[,placement]"`. Scripts: `agent_logs/r19_run.sh`, `r19_timeline.py` (per-core zone timeline), `r19_guard.sh` (all perf files, base vs new).

### Measured breakdown (before)
- **decoder res2** (32768×256×32, A in L1) on the chosen 49-core flat split: 25.0 µs.
  - The reader sat in `rd_barrier` 12.7 µs. A arrived at ~9 GB/s per core and ~425 GB/s across the grid.
  - Forcing all 103 cores did not help (25.9 µs). Every core's first K-block barrier ended at the **same instant** (~17 µs), so this was not a per-core limit.
  - Ablations at 103 cores:
    - A reads off: 10.3 µs.
    - A, B and bias reads all off: 4.3 µs.
    - A read from the core's own L1 (zero distance): 10.6 µs.
    - Barrier every 8 A tiles: **16.1 µs**.
  - Conclusion: when the whole grid bursts its K-block reads at once, the all-to-all L1-interleaved reads collapse the NoC.
- **res3.0 conv1** (32768×256×128, A in DRAM) on 27 cores: 41.2 µs.
  - At 103 cores (45.1 µs) the first K-block's issue and barrier ranged from 3 to 32 µs per core.
  - Stubbing the B and bias reads took 17 µs off.
  - Cause: every core read the same 32 B tiles (4 pages per bank), and re-read the same 4 bias tiles on every M-block. These are bank-serialized DRAM hot spots of ~450 KB per bank each.
- `choose_split` priced the L1 output as DRAM traffic and every core's B read as aggregate traffic. It therefore preferred 27–49 cores.

### What landed (all R1, plain mode 0; new regime row R1e in op_design.md)
1. **B multicast per rectangle** (`R1_B_MCAST`, `rect_groups`, `_attach_r1_b_mcast`, reader `GM_R1_B_MCAST`).
   - Applies to an M-only split (`grid_b = grid_n = 1`, single B) with B resident.
   - The walk is forced weight-resident ahead of S1's K split, in M-blocks of `RESIDENT_SPLIT_BLOCKS`.
   - One fixed injector per rectangle of the split reads B plus the bias / gate row into `cb_weight_tiles`' tail, then multicasts both in one handshake-free delivery. This reuses the R2a one-shot channel.
   - A one-core rectangle reads its own B.
2. **Row kept across M-blocks** (R1 family, `nb_n == 1`). `cb_row` holds exactly one row, so the re-reserved slot still holds it. Only a reserve / push, no re-read.
3. **A in-flight cap** (`R1_A_INFLIGHT_TILES = 4`, reader `GM_A_INFLIGHT`).
   - A two-chunk trid ring (trids 13 / 14), so at most 8 A tiles per core are on the NoC.
   - Gated to M-only splits of at least `R1_A_INFLIGHT_MIN_CORES = 64` cores. Below that it costs:
     - dec res3 on 37 cores: 12.4 → 16.8 µs at 2.
     - The batched guard (32×2×1, A resident): 67 → 71 µs.
   - Swept on dec res2 / res3.0 conv1 / dec res3 (µs):

     | cap | dec res2 | res3.0 conv1 | dec res3 |
     |---|---|---|---|
     | 2 | 13.8 | 28.0 | 10.9 |
     | **4** | **12.1** | **27.5** | **9.9** |
     | 8 | 12.3 | 29.6 | 15.1 |
     | off | 21.7 | 30.0 | 20.3 |

   - The plain issue loop is kept byte-for-byte wherever the cap and stagger are off. A multiply-per-tile version cost the R1a guard 2048×256×512 +0.2 µs.
4. **DRAM bank stagger** (`R1_A_STAGGER`, reader `GM_A_STAGGER`, on the capped walk).
   - Row r's K tiles start at `row % K`. With K a multiple of 8 every row starts on bank 0 (master.md `bank_stagger`).
   - res4.0 conv1 21.6 → 20.6 µs; the rest flat.
5. **Split cost model.**
   - An L1 output's bytes weigh `L1_READ_COST` in the DRAM term (`Geometry.out_in_l1`).
   - An R1e split reads B once per group (`R1_B_MCAST_GROUPS = 2`).
   - The busiest core is the injector (its A plus all of B). Pricing it as half of B picked a 64-core split for ASPP 1×1 with a 557 KB B (35.5 µs against 28.5 on R1a); priced correctly, R1a is kept.

**Parked (correct, at a byte-identical default):** `R1_B_DISTRIBUTED = False`.
- Up to `GM_R1_B_SLICES` group cores each read a K-row slice of B and multicast it (rotating senders, Counter signal, sends in slice order).
- Every setting loses to the one injector:
  - Every core sending at once: res4.0 conv1 20.6 → 57 µs. Concurrent multicasts into one rectangle serialize, as Refinement 18 found for row multicasts.
  - Ordered 2 / 4 slices: 23.9 / 25.0 µs.
- Covered by `test_tall_split_knobs[distributed_b]`.

### Results (device µs, one fresh run per variant, base = the queued commit cd1da55)

| case | base | now | cores | achievable / 1.5× roofline | verdict |
|---|---|---|---|---|---|
| res3.0 conv1 32768×256×128 | 41.6 | **27.6** | 27 → 64 | 9.4 / 29.1 | **within 1.5× roofline** |
| res4.0 conv1 8192×512×256 | 27.4 | **20.6** | 88 → 64 | 16.6 / 15.0 | floor below |
| res5.0 conv1 2048×1024×512 | 17.4 | 17.3 | 88 (R1a) | 10.6 / 9.2 | unchanged (R1a) |
| res5.0 shortcut 2048×1024×2048 | 33.9 | 33.5 | 110 (R1a) | **72.4** / 30.3 | **under achievable** |
| decoder res2 32768×256×32 | 22.6 | **12.1** | 49 → 79 | 3.6 / 2.0 | floor below |
| decoder res3 8192×512×64 | 12.3 | **9.8** | 37 → 86 | 4.65 / 2.0 | floor below |
| ASPP 1×1 2048×2048×256 | 28.5 | 28.6 | 88 (R1a) | 13.8 / 7.5 | unchanged (R1a) |
| ASPP projection 2048×1280×256 | 18.9 | 18.9 | 88 (R1a) | 16.8 / 4.8 | unchanged (R1a) |
| res3 shortcut 8192×256×512 (bf16 A) | 20.0 | **16.8** | 88 → 86 | 13.1 / 7.5 | floor below |
| res4 shortcut 2048×512×1024 (bf16 A) | 16.8 | 16.6 | 88 (R1a) | 16.2 / 7.5 | +2.4 % over achievable (noise band) |

- **In-model total** (with the call counts): about 322 → 271 µs per inference for these ten convs (bench numbers × call counts).
- **Also faster:** the guard's PDL upsample W pass (L1 output), 12.8 → 11.3 µs. The L1-output cost term moved it from 64 to 110 cores.

**Measured floors** (cumulative ablation on the new plans; A = `GM_ABLATE_A_RD`, C = `SKIP_COMPUTE`, B = `GM_ABLATE_B`), µs:

| case | full | −C | −A | −A−C | −A−C−B |
|---|---|---|---|---|---|
| res3.0 conv1 | 27.6 | 26.1 | 14.0 | 11.1 | 10.0 |
| res4.0 conv1 | 20.7 | 18.0 | 16.8 | 11.3 | 7.9 |
| decoder res2 | 11.9 | 11.4 | 5.7 | 4.5 | 4.3 |
| res3 shortcut | 16.8 | 13.7 | 16.6 | 13.9 | 10.6 |

- With every operand payload and the compute stubbed, what remains is the L1-interleaved output write plus sync: 4.3–10.6 µs. That floor alone is above decoder res2's 3.6 µs achievable. Stock's number reads A from its own shard and writes the output in place.
- **decoder res2 / res3:** the rest is the all-to-all L1-interleaved A read. The local-read floor is ~6 µs under it at 103 cores.
- **res4.0 conv1:** binds on the A DRAM stream at ~300 GB/s (4.46 MB), plus the B delivery (+3.4 µs: one core reads 139 KB while 63 cores stream A).
- **res3 shortcut:** binds on the output-write floor plus the B delivery (~3 µs); A is free.

### Not moved: the M = 2048 R1a cases
- ASPP 1×1 / projection, res5.0 conv1, res4 shortcut.
- Their walks are 4–8 serialized line-multicast rounds (ASPP 1×1: ~3.2 µs per round, A K-block of 52 KB read from L1 and multicast).
- No existing knob moved them: split lines forced on (`R1A_SPLIT_MIN_RATIO = 0`) were flat, and turning the injector prefetch off cost +2–8 %.
- The M-only alternative needs all of B (0.35–0.56 MB) per core from one injector. Measured 35.5 µs on ASPP 1×1.
- These need either a B delivery that is not single-core-read-bound without concurrent multicasts, or a deeper R1a round pipeline.

### Guard (no regression)
- All 196 perf cases were run, base vs new, same session.
- Beyond ±3 % (slower):
  - The sharded ASPP-pool pair: #40 −7.5 % / #41 +7.1 %. This pair is known-noisy, and the path is untouched: the row reuse is R1-family only.
  - The R1a guard 2048×256×512 bias_relu: +3.0 %. Re-measured 3× alternating: 9.8 / 9.8 / 9.8 base vs 9.9 / 9.8 / 9.9 new, same plan.
  - Earlier flags re-measured 3× alternating, all overlapping ranges or noise:
    - q128_down: 41.9 / 42.4 / 41.0 base vs 40.8 / 43.6 / 43.2 new.
    - flux r1b_guard: 455.7 / 431.5 / 430.7 base vs 431.5 / 431.8 / 429.8 new.
- Faster beyond 3 %:
  - All six moved R19 cells.
  - Upsample W pass −11.7 %.
  - Guard 256×9216×6144 −4.4 %, r17 #6 −5.2 %. Both are noise-level and on untouched paths.

### Accuracy and tests
- **Accuracy achieved:** unchanged math (same K order per output tile; only the issue order and the B / row source changed). R19 bench PCC:

  | case | PCC |
  |---|---|
  | res3.0 conv1 | 0.999865 |
  | res4.0 conv1 | 1.000000 |
  | decoder res2 | 0.999994 |
  | decoder res3 | 0.999774 |
  | res3 shortcut | 0.999796 |

  Golden tolerances hold (below).
- **Golden test progress** (slices):
  - `test_op_loose or test_op_feature` plus the interleaved `A1x1x2048x256` cartesian cells plus `A1x384x1536` interleaved bias cells: 213 passed, 21 xfailed (the permanent EXCLUSIONs).
  - Earlier, loose + feature alone: 108 / 108.
- **Unit:** every `test_gen_dit_minimal_matmul_addcmul_fused*.py` except the precision matrix: 268 passed. The new file: 13 passed.
- **Tests added:**
  - `tests/ttnn/unit_tests/operations/gen_dit_minimal_matmul_addcmul_fused/test_gen_dit_minimal_matmul_addcmul_fused_tall_split.py`:
    - Plan pins: M-only split, B resident and multicast, cap on.
    - Numerics for every epilogue family: A in DRAM / L1, ragged M, addcmul gate row.
    - The parked / alternate knobs.
    - A split whose last rectangle is one core.
  - `perf/test_gen_dit_minimal_matmul_addcmul_fused_perf_r19.py` (perf guard representative of the new path).

### Issues encountered
- Concurrent multicasts from every core of a rectangle serialize (distributed B: 57 µs); parked.
- The cap measured differently on DRAM A and L1 A, and by core count; hence the M-only, ≥ 64-core gate.
- An A/B script restored the descriptor and reader from HEAD over uncommitted edits once. They were re-applied from the session's patches and re-verified: the same R19 numbers and the tall-split tests 13 / 13. Every later A/B ran only on committed trees.

### Helper bypasses
None. The B delivery uses `dataflow_kernel_lib` `McastArgs` faces (one-shot fixed sender; parked: rotating + Counter). A uses `TensorAccessor` plus `set_read_trid` / `async_read_barrier_with_trid`. Compute is unchanged.

## Refinement 2 — Numerical configurability: A dtypes, fp32 weights, 16-bit DEST
- Date: 2026-11-27
- What was done:
  - **Op file.** `SUPPORTED["dtype"]` gained bfloat8_b, bfloat4_b and float32. `SUPPORTED["weight_dtype"]` gained
    float32, and `SUPPORTED["fp32_dest_acc_en"]` gained False. The permanent `{float32, fp32_dest_acc_en=False}`
    EXCLUSION stays. No new EXCLUSION was needed.
  - **Already format-generic.** These were knob-turns with no kernel change:
    - `cb_act_tiles`, the A staging / stream CBs and `cb_weight_tiles` take their tensor's format.
    - The L1 solve and the split cost price every operand at `ttnn.tile_size(dtype)`.
    - `cb_partials` / `cb_xchg` are Float16_b under 16-bit DEST, with `dest_limit = 8` and `block_k ≤ DEST16_BLOCK_K_MAX`.
    - The default output dtype is A's, and the SwiGluMul grade follows the output and the DEST width.
  - **16-bit DEST precision fix** (`DEST16_NO_RELOAD` → `GM_DEST16_NO_RELOAD`; diagnosed by the expert debugger, commits
    5cc0e0d / 6af8a78).
    - The failure: translated `test_linear_dtype_compute_config[bf8b-fp16_acc-HiFi2|HiFi4-without_bias]` measured
      rel-RMSE 0.0221 against a 0.02 limit.
    - Cause: `matmul_block<LastBlockTarget::Out>` reloads the partials into DEST on the last K-block and keeps
      accumulating there. That is bit-identical to one in-DEST chain over all of K, so the `DEST16_BLOCK_K_MAX` cap does
      nothing on that walk. A 16-bit DEST add also rounds ties away from zero, which is a magnitude bias that grows with
      the running sum. bfp8 operands hit ties often.
    - Fix: under 16-bit DEST, every K-block of a multi-K-block walk folds into `cb_partials` by packer L1 accumulation.
      The raw walk is used wherever it is expressible; otherwise `matmul_block<Interm>` plus an `eltwise_chain` identity
      copy. silu / gelu without bias run in the epilogue chain instead of the folded Out-pack.
    - fp32 DEST: no define, so kernels, plans and outputs are byte-identical.
  - **Ledger fold-in** (`R1E_EXACT_PRICE`, `R1E_MAX_B_SHARE`).
    - The solve now also admits R1e at its exact allocation: one resident B slot plus the bias row tail and an M-block
      of A.
    - It is path-gated to slabs ≤ 0.5 of the CB budget, because pricing alone moved FLUX proj_out 2048×3072×128 onto
      R1e: 57.7 → 62.2 µs.
    - Of 836 plans, the only one that changes is VAE to_out 16384×512×256 + bias with fp32 B: R1a 88 cores → R1e 64
      cores, **106.2 → 79.4 µs**.
- Accuracy achieved (rel-RMSE vs torch, 16-bit DEST): bf8b 512³ bfp8 out HiFi2 / HiFi4 0.0221 → 0.0176. bf16 512³
  HiFi2 0.0101 → 0.0072. bf8b silu 512³ 0.0275 → 0.0219. New unit pins: 16-bit DEST bf16 / bfp8 / bfp4 A ×
  {none, silu, bias+gelu, swiglu, bias+swiglu} on 256×1024×512, all within PCC ≥ 0.999 and rel-RMS ≤ 0.06. The
  R1e fp32-B + bias case meets PCC ≥ 0.9999 and rel-RMS ≤ 0.015.
- Golden test progress:
  - New-axis `test_op` cells: 1630 / 1632 passed before the fix, and the 2 near-misses are fixed. The expert debugger's
    full golden run after the fix had 2000 passed, 0 failed.
  - The only xfails are the 32 + 6 `{float32, 16-bit DEST}` cells, a permanent EXCLUSION.
  - FEATURE `out_bfp8` passes. Translated `test_linear_dtypes`, `test_linear_dtype_compute_config` and
    `test_linear_swiglu_bf16_dest` pass, as do the translated and regression files overall (187 passed).
  - The unit directory passes (178 + 16 new).
- Device time:
  - **Guard set** (BH 11×10, µs, Refinement 1 → now):
    - R1b-bank 512×5120×8704: 174.7 → 174.5
    - R1a 4096×1536×5120: 225.9 → 226.3
    - FF1 swiglu 256: 517.0 / 524.7 → 529.2 (within its ±2 % band; the fp32-DEST kernels are byte-identical)
    - segments 2048×12288×6144: 1190.3 → 1189.2
    - proj_out 2048×3072×128: 56.8 → 56.7
    - VAE bias: 5.0 → 4.8 and 72.8 → 73.8
  - **New paths next to their twins** (`test_gen_dit_minimal_matmul_addcmul_fused_numerics_perf.py`, µs / cores):
    - Qwen gate_up 512×5120×8704 (bfp4 B, LoFi): fp32 DEST 175.6 / 110; 16-bit DEST 132.3 / 88 (the no-reload fix gave
      −6 %); bfp8 A 134.4 / 110; fp32 A 162.0 / 80.
    - Qwen out_proj 4096×1536×5120: fp32 DEST 225.2 / 110; 16-bit DEST 240.1 / 100; fp32 A 305.6 / 80 (A doubles to
      25 MB).
    - 2048×4096×2048 HiFi2: bf16 fp32 DEST 184.6 / 110; 16-bit DEST 191.3 / 110; bfp8 16-bit DEST 147.8 / 110; fp32 B
      203.4 / 88.
    - FF1 swiglu 16-bit DEST: 527.0 / 110.
    - FEATURE out_bfp8: 10.4 µs.
  - Every path keeps the batched dataflow halves of its regime.
- Issues encountered:
  - The 16-bit DEST seam precision issue above. A rejected lever was `DEST16_BLOCK_K_MAX` 8 → 4: it fixed the cell but
    cost +13 % / +23 % on the 2048² 16-bit DEST walks and flipped a regime. Another was Float32 partials under 16-bit
    DEST: no change at 2 K-blocks.
  - The R1e exact-price regression on proj_out, path-gated as above.
- Findings for later work:
  - fp32 A on Qwen gate_up picks an 80-core split that beats the bf16 A twin's 110-core R1b-bank (162.0 vs 175.6 µs).
    The split cost model's ranking at this shape is worth re-checking in Refinement 3.
  - 16-bit DEST out_proj (240 µs on 100 cores) trails its fp32-DEST twin (225 µs). Its K-blocks of 8 change the R1a
    walk.
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_numerics.py`: R1e fp32-B + bias exact-price plan and numbers, plus 16-bit DEST ×
    {bf16, bfp8, bfp4} A × 5 epilogues on a multi-K-block walk.
  - `test_gen_dit_minimal_matmul_addcmul_fused_numerics_perf.py`: the `--profile` probe with knob overrides.
  - `test_gen_dit_minimal_matmul_addcmul_fused_dest16_debug.py` (expert debugger).

## Refinement 3 — Speed up PERF FOCUS 1: Qwen3.8 prefill MLP gate_up at 512 tokens
- Date: 2026-11-27
- What was done:
  - **Measured breakdown first** (LOOSE_CASES[0], 512×5120×8704, bf16 × bfp4, LoFi, fp32 DEST, DRAM; Phase 0's R1b-bank
    1 × 110 at 174.6 µs): every payload stubbed 75 µs (that floor is the per-K-block fp32 partial packs, 20 × 48, which
    `SKIP_COMPUTE` keeps), B stream only 78 µs, A stream only 160.7 µs, compute with no operand traffic 129 µs. The A
    broadcast binds: each of the 110 cores receives all 5.24 MB of A, and its injector DRAM reads and the multicasts
    interfere on NoC1 (each stubbed alone saves 13 / 5 µs, both together 40 µs).
  - **Knob-turns (all flat or worse, not shipped):** `ACT_STREAM_DEPTH` 3 (bigger `block_k`, 14 rounds) 179.0,
    `ACT_STREAM_INJECTORS` 2 184.4, `ACT_STREAM_AHEAD` 1 / 3 175.0 / 174.6.
  - **Ranking fix (the shipped win):** `BANK_LOCAL_A_STREAM_BYTES_PER_CYCLE = 25` prices the bank split's A stream into
    every core (calibrated on the A-only ablation). PERF FOCUS 1 now plans R1a split lines 8 × 10 (2 × 28 per core,
    `block_k` 18): **158.7 µs** (−9.1%). Host plan-diff over all 75 golden INPUTS (4 dtype / epilogue combos each) /
    LOOSE / FEATURE cells: L0 is the only plan that changes.
  - **Per-injector A channels on R1b-bank** (`ACT_STREAM_CHANNELS = True`, writer `GM_ACT_CHANNELS`): the 3 rotating
    injectors each own a fixed-sender `ttnn.Mcast` channel ("act", "act1", "act2"; round r on channel r % 3). With one
    rotating-sender channel a core could ack round r + 1 only after it consumed round r's flag, so each round's handshake
    sat in series with the multicast before it. Per channel a flag is reused every 3 rounds, so a core now acks up to 2
    rounds ahead as its ring slots free (`ack_ahead`). `rx_split.hpp` gains `FixedSplitReceiver` and a `Rotating`
    dispatcher. Measured: the bank split of PERF FOCUS 1 174.6 → 168.7 µs, FLUX FF1 256-token swiglu exchange 532.6 →
    522.8, the other bank cells (L24, L29, L32) flat (L29 medians 226.2 vs 226.5). A Counter-signal variant was tried
    first and measured 270 µs (non-posted multicast atomics), so it was dropped.
  - **R1f two-zone split built, parked** (`R1F_TWO_ZONE = False`): `Zone`, `two_zone_split()` (zone 1 = R1a rect over
    rows [0, um1) and every column, zone 2 = the cheapest rect of the rest of N on the remaining rows, priced by
    `zone_cost_terms` / `zones_cost` with `LINE_INGEST_BYTES_PER_CYCLE`). `create_program_descriptor` is now plan +
    `_build_program(…, zone)`: every zone is a full R1 / R1a program of its sub-problem on its own rows / N range, and
    the zones are merged with `ttnn.merge_program_descriptors` (one dispatch). No kernel change is needed: the B / out
    pitches stay global. Correct (PCC check), but slower: zone 1 alone 121.4 µs and zone 2 alone 111.7, together 164.4
    (8 × 11 2 × 21 + 2 × 11 8 × 4: 161.7; the ranking's own 4 × 11 + 6 × 9: 169.3) against R1a's 158. The zones contend
    for DRAM (DM-only 147 µs vs 102 / 90 alone, ~300 GB/s) and A is read twice. The ranking would also hand it L26
    (1404 → 1421 µs) and L33 (429 → 510 µs), so it is off by default.
  - Perf tooling: `test_gen_dit_minimal_matmul_addcmul_fused_loose_perf.py` takes `G1MM_PD_SET="KNOB=value,…"` (descriptor constants per
    run); new `test_gen_dit_minimal_matmul_addcmul_fused_zone_probe.py` (skipped unless `G1MM_ZONE` is set) runs a forced split or forced
    two-zone split, with an optional PCC check (`G1MM_ZONE_CHECK=1`).
- Accuracy achieved: unchanged numerics paths (PCC ≥ 0.999 on the forced R1f / R1b-bank channel probes of
  512×5120×8704); the golden slice passes under helpers.TOLERANCES.
- Golden test progress: targeted slice (LOOSE 0, 2, 22, 24, 29, 32 + the one-tile-row bfp4 cartesian cells) 110 passed,
  8 xfailed (pre-existing strict xfails); unit suite (acceptance, plan, epilogue, extended, numerics) 127 passed.
- Issues encountered: R1f's occupancy premise does not survive the DRAM contention, and the stubbed-payload floor of the
  bank split is the partial packs, not the handshakes (pipelining the handshakes left it at 76 µs). Remaining headroom on
  L0 (158.7 vs 107.2 µs roofline): R1a 8 × 10 is balanced (compute-only 138, DM-only 130 µs). Next lever: bank-run
  coalescing of the R1a B column-line reads plus a 110-core walk.
- Tests added: `test_gen_dit_minimal_matmul_addcmul_fused_zone_probe.py` (perf / R1f tooling, env-gated); `G1MM_PD_SET` in the LOOSE perf
  probe.

## Refinement 4 — Speed up PERF FOCUS 2: Qwen3.8 prefill o_proj / GDN out_proj at 4096 tokens
- Date: 2026-11-27
- What was done:
  - **Measured breakdown first** (LOOSE_CASES[1], 4096×1536×5120, bf16 × bfp4, LoFi, fp32 DEST, DRAM; R1a 10 × 11,
    13 × 15 per core, 6 K-blocks): 226.0 µs ≈ the 121 µs K-walk plus a ~105 µs output tail. The whole region is one
    block, so its 42 MB output is written only after the last K-block.
  - **R1g `interleaved_b_resident_stream_out` built (host only, as the design planned).** The reader and compute
    already ran R1a with `weight_resident`. `_r1g_blocking` offers it after S1 fails and before S2:
    - one-row M-blocks (`R1G_BLOCK_M_TILES = 1`; 2 and 4 measured worse) of all of K;
    - `Blocking.depth_weight = 1`, the single source for the slab CB and its price; `Blocking.r1g` marks the walk;
    - `R1G_MIN_TAIL_RATIO`: taken only when the output tail it hides is at least the slab start it adds (the golden
      384×4096×1024 cells regressed 47 → 85 µs without the gate);
    - `R1G_PLACEMENTS = ("rect",)`: transposed R1g measured 201.5 / 119.4 µs, with the lines beside the DRAM columns
      pacing.
  - **Both-NoC writes on every R1g block** (`R1G_SPLIT_WRITES`). `tail_split.hpp` gains `TAIL_SPLIT_BLOCKS`
    (1 = the last block, unchanged; 0 = every block). The reader serves block b − 1's NoC0 share right after pushing
    block b's operands; ordering argument in the header. Measured: R1g alone 212–217 µs → 190–197 µs.
    - Ablation behind it: output-only on NoC1 139 µs (~300 GB/s), compute-only 129.6 µs, compute + output 233.7 µs.
      The congested cores' output CBs stalled compute, and the fixed A line's lockstep spread the stall to whole rows.
  - **Ranking:**
    - `_r1g_slab_cycles` adds R1g's slab start to its walk term.
    - `SPLIT_TRAILING_OUTPUT` (`Geometry.price_trailing_output`, set in `plan()` by `prices_trailing_output`): on
      R1g-walkable output-heavy shapes, the walk term pays the last block's output.
    - Result: the focus shape now picks 10 × 11 (13 × 15) over 10 × 10 (13 × 16): 169 vs 196–202 µs, 15- vs
      16-column cores.
    - Unscoped, the trailing-output term moved 17 of 75 plans and regressed Qwen gate_up M = 4096 857 → 1076 µs, so
      it is scoped. The plan diff over all 75 LOOSE / FEATURE / INPUT cells (4 dtype / epilogue combos each) now
      changes exactly L1, L7 and L12.
  - **Write bank stagger** (`R1G_WRITE_STAGGER`, `out_rows.hpp` `GM_OUT_ROTATE`): each row's writes start at column
    `(row + column region) % width`. Focus 170.9 → 165.2 µs, M = 2048 flat.
  - **Parked (correct, default False, covered by test_gen_dit_minimal_matmul_addcmul_fused_r1g.py):**
    - `R1G_B_BANK_ORDER`: the slab read stripe by stripe with stateful bank reads. Issue time stayed 18 µs, because
      one core's read bandwidth binds, not address math; whole op 202–209 µs.
    - `R1G_READ_STAGGER`: A / B injector bank stagger (`GM_A_STAGGER`, new `GM_B_STAGGER`). Flat.
  - Knob-turns measured flat or worse: `DEPTH_OUT` 4 / 8, `DEPTH_ACT` 3, `TAIL_NC_PCT` 19 / 25 / 50. 19% makes the
    top grid rows fast and the middle rows slow, 25 – 36% the reverse: each NoC is congested on its own rows.
  - Perf tooling: `GM_ABLATE_OUT` (output writes stubbed, `out_rows.hpp`).
- Accuracy achieved: PCC ≥ 0.9998, relative RMS 0.0044 on R1g's [4096, 2048, 1024, 4000 (ragged)] × 1536 × 5120 (bfp4,
  LoFi) and bias + silu; unchanged on every other path.
- Golden test progress: targeted slice (LOOSE 0, 1, 3, 7, 12, 28) 6 / 6 passed; INPUT shapes 0 and 3 across every
  dtype / epilogue cell 449 passed, 64 xfailed (pre-existing strict xfails). Unit suite (acceptance, plan, epilogue,
  extended, numerics, zones) 129 passed; test_gen_dit_minimal_matmul_addcmul_fused_r1g.py 13 passed.
- Device µs (one run each, BH 11×10; before → after):

  | Cell | Before | After |
  |------|--------|-------|
  | L1 (focus) | 226.5 | 165.3 |
  | L7 | 75.4 | 70.3 |
  | L12 | 127.8 | 100.0 |

  Guard set, flat (before → after): L0 158.1 → 158.6, L3 44.0 → 44.7, L22 523.1 → 517.9, L24 283.6 → 268.7,
  L26 1403.2 → 1402.0, L27 1189.9 → 1189.6, L28 57.1 → 57.0, L29 227.1 → 230.7, L32 356.6 → 357.2, L34 5.0 → 5.0,
  L35 72.7 → 71.9. Focus-shape runs: 165.2 – 174.7 µs.
- Issues encountered: the 16-column slowdown is not bank hot-spotting. Neither the write rotation nor the read stagger
  removed it; same-placement 8 × 10 vs 8 × 11 scales with the per-core work. The remaining gap between 10 × 10 and
  10 × 11 is data movement (DM-only 178 vs 159 µs), and the ranking now avoids it.
- Remaining headroom (finding, not a follow-up): ~166 µs against 151.3 µs roofline. Compute 122 µs and the output hide
  under it; the walk start is ~40 µs (one injector reads the 415 KB slab at ~24 GB/s, plus its multicast). The next
  lever is a slab read spread over the column line (rotating senders, chunked receive).
- Tests added:
  - `test_gen_dit_minimal_matmul_addcmul_fused_r1g.py`: plan pinned to R1g, numerics including ragged M and bias + silu, and the parked
    levers.
  - `test_gen_dit_minimal_matmul_addcmul_fused_r1g_perf.py`: `--profile` probe of the cells R1g re-plans or gates, with `G1MM_PD_SET`.

## Refinement 4b — Speed up PERF FOCUS 2: Qwen3.8 prefill o_proj / GDN out_proj at 4096 tokens (debug: fix gate violations)
- Date: 2026-11-27
- What was done: fixed the gate failure in `test_gen_dit_minimal_matmul_addcmul_fused_dest16_debug.py::test_dest16_reload_equals_one_chain`.
  - Root cause: Refinement 4's `SPLIT_TRAILING_OUTPUT` ranking re-planned the test's one-chain 512³ walk (16-bit DEST,
    fp32 output, so output-heavy) from 8 × 8 / 2 × 2 blocks to an 8 × 8 act-resident split with 1-wide N blocks.
  - The test monkeypatches `choose_subblock` to force 2 × 2. On a 1-wide block that is an illegal blocking (sb_w does
    not divide block_n), and the device output was garbage in the later rows.
  - The production `choose_subblock` always divides the block, and the new plan is correct with it: rel-RMS 0.0143,
    the same as the reload walk.
  - The test now pins `SPLIT_TRAILING_OUTPUT = False`, the split ranking its bit-identity comparison was written
    against.
  - No device or host op code changed.
- Accuracy achieved: unchanged. Rel-RMS on the 512³ bf8b one-chain plan is 0.0143 (fp32 output, against the
  quantized-operand matmul).
- Golden test progress: the full suite ran to completion. 2183 passed, 96 skipped, 286 xfailed, 0 failed, 0 hangs.
  Unit directory: 213 passed, 1 skipped.
- Issues encountered: a debug test whose forced subblock ignores block divisibility breaks silently whenever the split
  ranking changes. `choose_subblock` is also called while costing candidate splits that are never chosen, so asserting
  divisibility inside the monkeypatch is too strict.
- Tests added: none. `test_gen_dit_minimal_matmul_addcmul_fused_dest16_debug.py` was edited to pin the knob.

## Perf 1 — perf tournament round 1 (gen_dit_minimal_matmul_addcmul_fused; PERF FOCUS: Qwen3.8 prefill MLP gate_up, 512 tokens)
- Date: 2026-11-27
- Focus (LOOSE_CASES[0], flagged): A (1, 512, 5120) bf16, B (5120, 8704) bfloat4_b, no bias / activation, bf16 DRAM output,
  LoFi, fp32 DEST. Every knob is in SUPPORTED; nothing was added to SUPPORTED. Roofline 107.2 µs, stock 214.4 µs.
  Device kernel µs, Blackhole p300c at 1350 MHz, one fresh run each unless noted.
- **Measured breakdown (start of round).** Plan: R1a split lines, 8 × 10 = 80 cores, 2 × 28 tiles per core, one block,
  block_k 18 (9 K-blocks), 1 × 4 subblocks, epilogue-none helper walk (`matmul_block<Out>`; the raw walk is gated off by
  NONE_RAW_WALK_MIN_RATIO). Cumulative ablation (`GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_KNOBS`):

  | run | µs |
  |---|---|
  | full | 158.3 |
  | output writes stubbed | 149.1 |
  | + operand DM stubbed (compute only) | 122.1 (raw walk forced: 112.7) |
  | + compute stubbed (everything stubbed) | 27.9 |
  | DM only (SKIP_COMPUTE) | 127.4 |
  | DM reads only (+ output stubbed) | 116.0 |
  | reads only, B DRAM reads stubbed (multicasts kept) | 49.1 |
  | output only | 47.8 |
  | full, B DRAM reads stubbed | 143.4 (raw walk 137.5; + output stubbed 117.7) |
  | forced 8 × 11 at 2 × 26 / 2 × 2 subblocks, compute only | 115.3 |

  Zones: TRISC `cmp_matmul` 145 µs median of 158 (compute stalls on data). Compute and data movement are balanced
  (122 / 127 µs), so the full op is their imperfect overlap. Ranked by measured headroom: (1) the B DRAM reads, one
  576 B bfp4 tile per read, 25 MB at ~216 GB/s, 67 µs on top of the A / multicast path; (2) the output tail: the
  region is one block, so its 8.9 MB is written after the last K-block, ~20 µs exposed once compute binds (137.5 vs
  117.7); (3) compute: 80 of 110 cores, 17.0 cycles per tile-K on the raw walk. Neither stage sits at a roofline:
  39 MB of DRAM traffic is 85 µs at 460 GB/s, and the LoFi compute at 80 cores is ~106 µs at 16 cycles per tile-K.
- **Portfolio (3 experiments, one perf-part-optimizer each):**
  - E1 `b_bank_run_reads`: coalesce the split-lines B reads into per-bank contiguous runs (bank-permuted columns
    inside the block), with the writer twin: coalesced output writes in the same permutation.
  - E2 `out_tail_overlap`: overlap the output tail with compute. Menu: N-split the region with A re-delivered, keep
    A resident, or finish the block chunk by chunk.
  - E3 `ragged_subblock_88core`: let the raw K-walk use mixed-width 1-row subblocks, so the focus can run on
    8 × 11 = 88 cores at 2 × 25 per core.
- **Verdicts:**
  - **E1: NULL.** Correct everywhere it ran.
    - The reads get faster: reads-only DM 117 → 88 µs. The full focus op stays flat: 158.1 → ~157.
    - Measured regressions: LOOSE 3 +6.6%, 5 +4.1%, 8 +4.7%. The coalesced reads are burstier and interfere with
      the compute-paced line rounds.
    - The write twin is slower: output-only +15%. Per-tile writes spread over the 8 banks beat 6–8 KB single-bank runs.
    - Not graduated. The artifacts stay as a measured null.
  - **E2: WIN** (isolated, on the old 8 × 10 plan): focus 158.7 → 150.9 µs; with B reads stubbed, 143.0 → 127.6 µs.
    - Mechanism: chunk-major partials; the last 2 deliveries are walked column chunk by column chunk (wavefront lag
      1); each final chunk is copied out at once; the ragged K remainder moves right after the head ramp
      (`tail-full`).
    - The other options lose: the N-split with A re-delivered measured 172.2 µs (the 2 × 2 subblock plus double A);
      A resident does not fit in L1.
  - **E3: WIN.** Equal-width split 4·4 + 3·3 on 8 × 11 at 2 × 25.
    - Focus 157.8 → ~144.3 µs (median of 3).
    - Compute only 112.7 → 101.2 µs; cycles per tile-K 16.98 → 17.07.
    - Domain: the raw walk with 1-row subblocks. Exceptions (cannot express): a bias epilogue, residency walks,
      sb_h > 1.
- **Aggregation.** E2 and E3 touch the same raw K-walk. E2 had to be generalized to mixed-width chunks.
  - Mixed widths give chunk sizes that differ, which a CB push may not wrap across. So the chunked finish pushes
    the output one column unit at a time (block_m tiles). The writer and reader drain groups of at most one chunk,
    with each unit's address taken mod the output ring.
  - Integration bugs found by measurement:
    - The tail share must split every drained group by tile (`reader_owns_unit_tile`). A column cut handed whole
      leading chunks to the reader: focus 150.8 → 141.4 µs after the fix.
    - The units must be drained row by row. A unit's rows share one DRAM bank when Nt % 8 == 0.
  - Combined on the focus: 141.4–141.8 µs vs E3 alone 142.9–143.0. E3 makes the focus DM-bound (DM-only 125.7 µs),
    so most of E2's overlap is absorbed there. E2 still wins elsewhere (below).
- **What graduated:**
  - **E3 (commit 9d311c71c8b, mixed-width N subblocks)** is the one path for every raw K-walk with 1-row subblocks.
    - `kw::NSplit` (now `gm_ks::NSplit` in kschedule.hpp, shared with the dataflow kernels) is used by
      `matmul_accumulate_interm` and by the chunked finish.
    - `choose_subblock` offers (1, w) with w not dividing block_n when it is strictly cheaper than every dividing
      subblock; `split_cost_terms` prices the walk per width (`blk_tile_k_cycles`).
    - Carve-outs, all "cannot":
      - a bias epilogue (`add_bias_bcast_rows`' BiasAddShape needs a dividing subblock);
      - operand-resident, R1g and R1e walks (the helper walk);
      - subblocks taller than one row.
    - Nothing was replaced; the old dividing-subblock path is the same code with one width.
  - **E2 (chunked finish)** is now the epilogue-none multi-K-block walk on every R1, R1a split-lines and R1b walk the
    raw walk expresses.
    - No cost gate. NONE_RAW_WALK_MIN_RATIO no longer applies there.
    - `GM_TAIL_FULL` on R1 / R1a. R1b keeps its K schedule: its writer's A stream walks nominal K-blocks, which
      E2 measured incorrect under tail-full (PCC 0.044).
    - **Carve-out (measured material regression):** R1a with fixed lines (`operand_mode 1`, not `r1a_split`) keeps
      tournament 2's row-group stream_out walk (`matmul_accumulate_interm<stream_out>`) and its NONE_RAW_WALK cost
      gate. Measured under the chunked finish, E3 → E3+E2:

      | cell | E3 | E3 + E2 | change |
      |---|---|---|---|
      | L7 | 69.9 | 75.9 | +8.6% |
      | L11 | 206.6 | 215.0 | +4.1% |
      | L13 | 425.8 | 448.3 | +5.3% |
      | L14 | 225.6 | 249.7 | +10.7% |
      | L15 | 189.6 | 210.1 | +10.8% |
      | L17 | 855.5 | 890.8 | +4.1% |
      | L26 | 1401.6 | 1482.6 | +5.8% |

      - On L14, compute-only is unchanged (163.8 / 165.0) but DM-only rises 196.0 → 217.1. On these walks the
        reader injects both operands on NoC0, and the early output writes contend with the operand reads.
      - Neither tail-full off nor 2-chunk drain groups removed it (L14: 250.8 / 236.9).
      - NONE_RAW_WALK = False still puts every epilogue-none walk on the helper. This is debug tooling for
        `test_gen_dit_minimal_matmul_addcmul_fused_dest16_debug.py`.
- **Whole op (LOOSE sweep, same session, HEAD → E3 → final):**

  | cell | HEAD | E3 | final | final vs HEAD |
  |---|---|---|---|---|
  | **L0 focus** | 158.3 | 142.9 | **141.6** | **−10.5%** (80 → 88 cores) |
  | L4 | 80.8 | 80.8 | 78.3 | −3.1% |
  | L5 | 73.1 | 68.7 | 66.7 | −8.8% |
  | L6 | 123.9 | 111.7 | 103.8 | −16.2% |
  | L10 | 106.7 | 106.4 | 103.5 | −3.0% |
  | L11 | 222.6 | 206.6 | 206.9 | −7.1% |
  | L30 | 93.0 | 93.4 | 87.1 | −6.3% |
  | L31 | 69.0 | 69.8 | 65.4 | −5.2% |
  | L33 | 429.5 | 431.9 | 398.8 | −7.1% |
  | L32 (R1b) | 356.9 | 357.0 | 350.7 | −1.7% |

  - Every other cell is within ±2%.
  - L8 is the one borderline cell: 229.9 / 227.4 / 228.3 / 229.2 on E3 vs 233.9 / 232.5 / 233.1 final, about +2%. That
    is inside the 2–3% noise band, so it earns no carve-out and keeps the chunked finish.
  - The focus is 1.32× its roofline (was 1.48×).
- **Guard set / correctness:**
  - Golden `test_golden.py`: 2344 cells (40 loose / feature passed; test_op passed with only the pre-existing xfails /
    skips). `test_regression.py` + `test_translated.py`: 183 passed, 32 skipped, 6 xfailed. Unit directory: 213
    passed, 1 skipped. Each suite ran on both E3 and the final tree.
  - Focus precision: PCC 0.999994, rel-RMS 0.0044 vs the quantized-operand matmul.
  - The kernel paths are covered by the LOOSE sweep: R1a split lines, R1a fixed lines (carve-out), R1a prefetch, R1b
    bank, R1g, swiglu / exchange, segments, bias R1 / R1e.
- **Instrumentation (permanent):**
  - New compute zones `cmp_finish` (the chunked phase, once per block) and `cmp_chunk_copy` (per final chunk; includes
    the reserve on cb_output_tiles). `cmp_out_tail` stays on the carve-out walk.
  - Writer `wr_wait_out` / `wr_write` / `wr_tail_wait_reader` also cover the chunked drain.
  - All of them were verified in a profile of L8 + L13.
- **Remaining headroom on the focus** (141.6 vs 107.2 µs roofline): data movement now binds. E3 + E2 DM-only is about
  126–132 µs vs compute-only 103.5. The B DRAM reads are still the largest DM term. E1 showed that faster read issue
  alone does not convert; a paced or capped coalesced read is the untested follow-up.
- Tests: `test_gen_dit_minimal_matmul_addcmul_fused_dest16_debug.py`'s forced-subblock stub takes the new `ragged` keyword.
- Artifacts: `perf_experiments/{ragged_subblock_88core, out_tail_overlap, b_bank_run_reads}` (benches, results.txt).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| compute_kernel_lib::matmul_block | capability | Requires `block_n == in1_num_subblocks * sb_w`: one subblock width per block. There is no per-subblock ct_dim, so a 25-wide block cannot be covered by 1 × 4 / 1 × 3 subblocks. Every 1-row width keeps the same reuse direction, so only the unpack / math ct_dim would have to vary. | 158300 (focus, 8 × 10 at 2 × 28 on the helper walk; the helper cannot express 2 × 25) | 142900 (8 × 11 at 2 × 25) | kernels/gen_dit_minimal_matmul_addcmul_fused_kschedule.hpp:125 (`NSplit`), kernels/gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp:227 / :348 |
| compute_kernel_lib::matmul_block | capability | No mode that finishes a block column chunk by column chunk over its last K deliveries. It visits every subblock once per K-block, so no output tile is final before the last K-block's walk reaches it, and there is no hook to emit final output units mid-walk. Its two-operand ring handling also cannot address a delivery that is not at the CB read pointer, which the chunked walk does with a ring-slot offset. | 431900 (L33 text-encoder down, pre-chunked walk) | 398800 | kernels/gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp:348 (`matmul_accumulate_chunked`), kernels/gen_dit_minimal_matmul_addcmul_fused_compute.cpp:482 |

## Perf 2 — perf tournament round 2 (gen_dit_minimal_matmul_addcmul_fused; PERF FOCUS: Qwen3.8 prefill MLP gate_up, 512 tokens)
- Date: 2026-11-28
- Focus (LOOSE_CASES[0], flagged): A (1, 512, 5120) bf16, B (5120, 8704) bfloat4_b, no bias / activation, bf16 DRAM
  output, LoFi, fp32 DEST. Every knob is in SUPPORTED; nothing was added to SUPPORTED. Roofline 107.2 µs.
  Device kernel µs, Blackhole p300c at 1350 MHz, one fresh run each. Only cells over 32 tiles were measured (all LOOSE
  cases but L34).
- **Measured breakdown (start of round, HEAD 78607064a6a).** Plan: R1a split lines, 8 × 11 = 88 cores, 2 × 25 tiles
  per core, 11 B rounds (head ramp), mixed-width subblocks + chunked finish (Perf 1). Cumulative ablation
  (`GEN_DIT_MINIMAL_MATMUL_ADDCMUL_FUSED_KNOBS`, `perf_experiments/_round2_breakdown/run.sh`):

  | run | µs |
  |---|---|
  | full | 141.7 |
  | output writes stubbed | 137.2 |
  | + operand DM stubbed (compute only) | 103.5 |
  | + compute stubbed (everything stubbed) | 24.7 |
  | DM only | 137.8 |
  | DM reads only (output stubbed) | 123.4 |
  | full, B DRAM reads stubbed | 112.9 (+ output stubbed 108.9) |
  | DM, lines only (no B DRAM reads, output stubbed) | 47.1 (no A reads either: 44.4) |
  | DM only, B DRAM reads stubbed | 62.4 |
  | knob check: `R1A_LINE_WINDOW` 3 / 4 / 7 | 155.0 / 155.9 / 168.7 (worse) |

  - Zones: TRISC `cmp_matmul` spans 135 µs; NCRISC `line_recv` (waiting for B rounds) 74 µs median. B round delivery
    ends (median over cores): 15.4, 23.7, 32.2, 41.3, 51.3, 61.2, 71.2, 81.1, 91.0, 100.9, 109.3 µs. One 259 KB B round
    lands every ~10 µs (~26 GB/s per column line, ~290 GB/s over 11 lines), against ~9.4 µs of compute per round.
  - **Ranked bottleneck:** (1) the B column-line DRAM reads. DM-only ≈ full, and B reads add 76 µs on top of the line
    floor. (2) The output tail, ~4.5 µs. (3) Compute: compute-only 103.5 µs against the 88-core LoFi ceiling of ~95 µs
    (8000 tile-K × 16 cycles), so compute was not targeted.
  - Ceiling: 39.2 MB of DRAM traffic is ~85 µs at 90% of 512 GB/s; DM-only ran at 62% of it. The `noc_estimate` CLI
    is not built in this tree (no test targets), so this is the analytic bound.
- **Portfolio (3 experiments, one perf-part-optimizer each, all on the B line):**
  - P2E1 `b_bank_runs_paced`: bank-run coalesced B reads on the current walk, with pacing variants and the writer twin
    re-checked. This re-floats round 1's E1 null, because the focus is now DM-bound.
  - P2E2 `b_dual_noc_reads`: B injector reads striped over NoC0 and NoC1.
  - P2E3 `b_coop_rounds`: each round's B read split over several line cores, each multicasting its slice.
- **Verdicts:**
  - **P2E1: WIN.** Option m3a: focus 141.0 → 125.1 µs; DM-only 138.6 → 104.2 µs. Output is bit-identical to the
    baseline.
    - Why round 1's E1 was null: the reads always got faster. The loss came from the output writes. First, the tail
      split owned tiles by slot, so each RISC's share landed on 3–5 banks; it now owns them by natural column (L13
      out-only 201 → 172 µs). Second, every column line's chunked-finish drain hit the same bank at once; each block's
      run layout is now rotated per line, with the multiplier chosen by a host drain-load model (`perm_lrot`).
    - Menu (focus µs):

      | option | µs |
      |---|---|
      | m3a | 125.1 |
      | m3r, fixed rotation (L6 +7.2%, L5 +3.6%) | ~125 |
      | m1, in-block runs (L3 +5%, L10 +6%) | 125.3 |
      | m2, bank-major columns | 129.6 |
      | 2-tile pieces | 134.1 |
      | in-flight caps 4 / 8 / 16 | 138.2 / 133.6 / 128.8 |
      | line window 1 / 3 | 126.8 / 127.7 |

  - **P2E2: guarded WIN, and BLOCKED as briefed.**
    - NCRISC reads on NoC1 need `DM_DYNAMIC_NOC`. The kernel_lib mcast pipes `static_assert` against that mode, and
      with a workaround it hung on NoC1's command buffers. NoC1 is also a slower DRAM route: the B line takes 183 µs
      with every B read on NoC1, against 119 µs on NoC0.
    - Working variant: BRISC issues 1/3 of each B turn's K rows through an L1 mailbox. Focus 141.3 → 133.1 µs, but
      L6 +14.4% and L10 +11.3%, so it would need a guard.
    - Finding: the B line is bound by NCRISC's per-read issue cost. 20 extra cycles per tile read moved the full op
      142 → 229 µs.
  - **P2E3: NULL.** Best option c2_s1: 141.6 → 140.3 µs (flat). L3 regressed +5.8% and L4 +3.6%.
    - Round 0 now lands at ~6 µs instead of 15.4, but body rounds slow to 11–13 µs.
    - Handshake cost grows with the number of cooperators: B reads stubbed, 112.9 → 127.1 µs at 4 and 156.8 at 8.
    - It cannot be expressed on transposed (`rect_t`) placements.
- **Aggregation.** P2E1 and P2E2 relieve the same bound, NCRISC's per-tile read issue: P2E1 issues one read per bank
  run instead of per tile, and P2E2 moves a third of the issuing to BRISC. With P2E1 in, DM-only (104.2) already
  matches compute-only (103.5). The combination was not measured. P2E2 also needs a guard, five semaphores and a
  cross-RISC handshake, so it is not graduated (superseded). P2E3 is a null.
- **What graduated: P2E1 m3a (commit 751a85357a6)**, `kernels/bank_perm.hpp`.
  - Every block's columns sit in their L1 slots in DRAM-bank-run order, so a B or bias K row takes one NoC read per
    run instead of one per tile (`read_row_runs`).
  - The output is still written one tile per write, at the permuted column (`out_rows.hpp` `write_row` /
    `write_group`).
  - Compute is unchanged, because a column permutation inside a block is transparent to the walk.
  - It is the one B-read path wherever it can be expressed; mode 1, unrotated runs, is used when block_n > 64 (the
    mode-3 slot table size).
  - Deleted from the experiment before graduating: mode 2, the in-flight cap, run splitting and slot-order writes.
    `perm_lrot` is memoized.
  - **Carve-outs, all "cannot as built"; none was measured slower:**
    - swiglu and the swiglu exchange: their gate / up slot order needs pair-level runs, which are not built;
    - R1b bank placement and R1f zones: B is already read as bank runs, or by zone-local columns;
    - R1g's parked stagger / slab reads (off by default);
    - a B or bias that is not DRAM-interleaved with page == tile (no bank runs);
    - a non-interleaved output.
- **Whole op (LOOSE sweep, same session; `BANK_PERM_MODE=0` vs graduated):**

  | cell | before | after | change |
  |---|---|---|---|
  | **L0 focus** | 140.4 | **125.9** (post-format re-run 124.3) | **−10.3%** |
  | L2 | 74.5 | 72.2 | −3.1% |
  | L3 | 44.3 | 38.7 | −12.6% |
  | L4 | 77.9 | 72.1 | −7.4% |
  | L9 | 123.0 | 112.9 | −8.2% |
  | L12 | 100.5 | 97.3 | −3.2% |
  | L7 | 69.5 | 68.0 | −2.2% |
  | L8 | 232.7 | 228.2 | −1.9% |

  - Every other cell is within ±2%. The largest increases are L20 +1.9% and L6 +1.8% (P2E1 measured L6 +1.6% as a
    median of 3). Both are inside the noise band, so neither earns a carve-out.
  - The focus is now 1.17× its roofline (was 1.32×). DM-only 103.6 µs ≈ compute-only 103.5 µs: the op is balanced,
    and the next lever is occupancy (88 → 110 cores) or overlap, not B bandwidth.
- **Guard set / correctness:**
  - Golden `test_golden.py`: test_op 2304 cells in nine input-shape chunks, all passed apart from the pre-existing
    strict xfails / skips; loose + feature 40 passed.
  - `test_regression.py` + `test_translated.py`: 183 passed, 32 skipped, 6 xfailed.
  - Unit directory: 213 passed, 1 skipped.
  - Focus precision: PCC 0.999994, rel-RMS 0.0044, bit-identical to before.
  - The LOOSE sweep covers every kernel path: R1a split lines, R1a fixed lines, R1g, R1b bank, swiglu / exchange,
    segments, and bias R1.
- **Instrumentation:** the new reads run inside the existing `line_issue` / `rd_issue` zones, and the permuted writes
  inside `wr_write` / `rd_tail_write`, so no new zone was needed. All zones from earlier rounds are kept.
- Artifacts: `perf_experiments/{_round2_breakdown, b_bank_runs_paced, b_dual_noc_reads, b_coop_rounds}` (benches,
  results.txt, diffs; logs are gitignored).

### Helper bypasses — none
The graduated path replaces raw `noc_async_read` / `noc_async_write` tile loops with raw run reads and permuted
per-tile writes. No kernel_lib helper covered these loops before or after, and no helper was bypassed.

For the helper library, from the non-graduated experiments:
- P2E3: the `McastArgs` channel has one active sender per round, and `ReceiverPipe::receive(round)` acks and waits in
  one call. A multi-sender round needs an ack-only call, or per-sender data-ready words.
- P2E2: the mcast pipe's source fence `static_assert`s against `DM_DYNAMIC_NOC`.

## 2026-12-01, in the op library: the native compute config is taken

`compute_kernel_config` took a `ttnn.ComputeConfigDescriptor` only; a model passes the native
`ttnn.DeviceComputeKernelConfig` (`ttnn.init_device_compute_kernel_config`) to the ttnn call this op stands for, and
`ttnn.KernelDescriptor` refused that object with a TypeError, so every such call was refused (found with FLUX.2-dev on
a 2 x 2 mesh: 91 of 91 `minimal_matmul`, 16 of 16 `linear`, 19 of 19 `minimal_matmul_split` calls). `_resolve_compute_config`
now builds the descriptor from the native object's `math_fidelity`, `fp32_dest_acc_en`, `math_approx_mode` and
`dst_full_sync_en`; `packer_l1_acc` and `throttle_level` do not reach the compute kernel. A descriptor is taken as
given and `None` gives the default, as before: no program of a call that passed before changes.
Test: `tests/unit/test_gen_dit_minimal_matmul_addcmul_fused_native_compute_config.py`.

## 2026-12-01, in the op library: choose_split keeps its search (host time of a call)

The split search (`choose_split`: every grid factorization with its blocking, 1e4 to 1e5 Python steps on a large
plan) ran on every call of the op. Found with gen_matmul's copy of the same search in Panoptic-DeepLab dispatched op by op (13.5 ms of host time per call).
A traced model pays it once, at capture; a model that dispatches op by op pays it before every program.
`choose_split` now keeps the search's result per (geometry, grid size, L1 budget, the values of this module's
upper-case knobs): a repeated call plans without searching, a changed knob searches again, `_search_split` is the
search itself. Host time of one warm call on a TT-QuietBox 2 (median of 8, one chip), search on every call -> kept:
[1,128,5120] x [5120,8704]: 2.25 -> 1.29 ms; the native call returns in 0.01 ms.
What is left (0.4 to 1.3 ms a call) is the program descriptor, built on every call: the op has no descriptor cache
that only patches the buffer addresses, as the library's other ops have. That is open.
No plan changes: the kept (grid, blocking) is the search's own (`tests/unit/test_gen_dit_minimal_matmul_addcmul_fused_split_memo.py`).

## 2026-12-01, in the op library: STREAM_GUARD (a co-bound split gives way)

Found with FLUX.2-dev's VAE decoder on a 2 x 2 mesh, where this op was 0.84x of the stock call on one of the four
`minimal_matmul` forms of the decoder: the up-block conv_shortcut, x [1, 256, 512, 256] @ W [256, 256] + bias per chip
(M 131072, K 256, N 256, bf16, HiFi2), 436.4 us stock and 520.2 us here. The call is DRAM-bound and every split's DRAM
term is about 336 us; the ranking took a 10 x 4 R1a split by 0.1 us whose A-line injectors each read for 332 us. With
two streams binding the split had no headroom and ran 1.55 times its cost; splits of the same cost on 82 to 108 cores
measure 335 to 343 us.

`stream_guard` (`_search_split`): the ranking and its key are unchanged. When its winner is co-bound -- the DRAM
stream and the busiest core's own read or write stream both at least STREAM_GUARD_RATIO (0.9) of its cost -- it gives
way to the split of most per-core headroom among the splits within STREAM_GUARD_BAND (2 %) of its cost that at least
halve that core's stream (STREAM_GUARD_RELIEF 0.5) and are not co-bound. Only R1 and R1a walks on a plain placement
take part: a bank-local or an R1b split prices its per-core cost elsewhere. The search evaluates splits up to the band
past the best cost; the two-zone split (R1f) keeps the ranking's cost as its bound. STREAM_GUARD = False is the
ranking alone.

Measured first and rejected: pricing the busiest core's reads and writes as one stream (read + write instead of the
larger) moved the plans of 313 golden calls of this op and about 690 over the four ops, and the moved plans measured
slower about as often as faster (gen_dit_minimal_matmul_addcmul_fused_split: 35 faster, 17 slower, 0.78x to 1.39x); the guard without
the relief condition moved 37 calls, with losses on calls under 20 us and on a bank split of gen_linear (15.9 -> 18.7
us).

Plans that change, the old and the new ranking compared on every call of the golden suite, the unit suite and the
regression and translated tests (11 x 10 grid): the VAE call, `test_linear_block_padding[8-8-8-2-2-96-96-4096]`
(4096x96x96) and the epilogue tests' 4096x128x128 (5 cells). No model case of the record changes its plan. Device
kernel time of the old and the new plan in one process (median over 2 x 11 launches each, stage zones compiled out;
bh-qbge-20 chip 0, tt-metal 33bde179040 with the four matmul ops placed):
- VAE conv_shortcut 131072 x 256 x 256 + bias: 40 -> 108 cores, 520.7 -> 338.1 us; stock minimal_matmul 440.4 us in
  the same process as the new plan (335.6 us there): 0.84x -> 1.31x of stock
- block padding 4096 x 96 x 96: rect 30 -> flat 64 cores, 9.75 -> 5.85 us
- epilogue 4096 x 128 x 128: rect 40 -> flat 64 cores; none + silu 24.29 -> 16.57, none + gelu 39.26 -> 24.06, bias
  10.65 -> 9.13, bias + silu 25.46 -> 17.30, bias + gelu 40.44 -> 24.79 us

The decoder's other three forms keep their plans: post_quant_conv 4.9 us (stock 11.5), the mid-block attention's
to_out 71.9 us (stock 93.4), the up-block conv_shortcut 524288 x 128 x 128 644.5 us (stock 1166.2).

Tests (same machine and setup): unit suite 228 passed, 1 skipped, with
`tests/unit/test_gen_dit_minimal_matmul_addcmul_fused_stream_guard.py` (8 tests: the selection on stand-in splits, and on the 11 x 10
grid the VAE call's plan and its output against torch, PCC 0.999993); the golden suite's regression and translated
tests 183 passed, 32 skipped, 6 xfailed. The golden cells keep their plans, so their programs are those of the
verification of 2026-11-30.

## 2026-12-02, in the op library: every call the stock op takes
The op now accepts, and computes as stock does, every call stock `ttnn.experimental.minimal_matmul` takes at the pin
(ttnn's own tests of the native op with this op swapped in, and a stock-parity sweep, below). Three changes:

- **fp32 with a 16-bit DEST.** The EXCLUSION {dtype float32, fp32_dest_acc_en False} (a task rule of the run, not a
  kernel limit) is gone: the kernels already ran those cells. The golden suite's 280 cells of that combination pass;
  stock runs out of L1 on 62 of them. Golden row (float32, False) = (0.9995, 0.05): stock's worst 0.999839 / 0.0192,
  the op's 0.999841 / 0.0187.
- **Every memory layout.** validate() no longer refuses sharded tensors (it was a placement policy: the reader and
  writer address A, B, the bias row and the output through TensorAccessors built from the tensors, and the
  interleaved-DRAM-only choices -- bank runs, bank-local placement, the tail-write policy -- already turned off for
  any other layout). DRAM / L1 interleaved and L1 height / width / block sharded A, B, bias and output all run.
- **Every fused_activation.** silu, exact gelu and swiglu keep their tuned epilogues. Any other activation is the
  generic epilogue (act code 4, epilogue "unary"): `unary_sfpu.py`, a port of ttnn's unary `get_defines` (checked
  byte for byte against the C++ on 324,210 cases), gives the compute kernel `SFPU_OP_INIT_ACTIVATION` /
  `SFPU_OP_FUNC_ACTIVATION` for the output dtype -- the mechanism stock uses for its fused_activation --, and
  `kernels/unary_sfpu_act.hpp` runs them on the MATH thread on the accumulated tiles in DEST before their pack: a
  chain element on the epilogue pass without a bias, add_bias_bcast_rows' PostBiasFn after the bias add. A generic
  activation always takes the epilogue pass (`epilogue_pass`). SUPPORTED["activation"] lists every name whose
  defines build for a float output (GENERIC_ACTIVATIONS); the defines for the call's output dtype and params are
  checked before the output is allocated (a refusal there is stock's refusal too).

The tuned paths compile to the same code (act 0-3 take none of the new branches), so the model cases keep their
programs and times.

Tests (bh-qbge-20, tt-metal 33bde179040 with the four ops placed):
- ttnn's tests of minimal_matmul with this op swapped in (tests/ttnn/nightly/unit_tests/operations/experimental/
  test_minimal_matmul.py and test_minimal_matmul_block_bitexact.py): 185 passed, 4 failed, 340 skipped (stock: 189
  passed). The 4 test stock's internals: two program-cache-hit checks across row counts, the exception type of a
  refusal both ops make, and a utilization ceiling the op exceeds.
- `tests/unit/test_gen_dit_minimal_matmul_addcmul_fused_stock_parity.py` (new): 387 passed, 15 skipped (stock refuses) -- 24 layouts,
  160 dtype / DEST combinations, every UnaryOpType as a fused_activation with and without a bias (where_tss and
  mac_tss read other DEST tiles and are left out; tan, digamma and polygamma are compared elementwise, their poles
  amplify sub-bf16 differences in the K accumulation order).
- Golden suite: 2497 passed (2308 cells of test_golden, 11 regression, 178 translated), 96 skipped (64 INVALID cells,
  32 translated tests), 0 failed (was 2000 of 2280 cells plus exclusions; the 6 translated tests that were expected
  failures pass), with 28 new FEATURE_CASES (9 generic activations with and without a bias, sharded A / B / output,
  everything in L1 block shards); the fast GELU's case carries its own limit (stock reaches RMS 0.0186 on it, as does
  the op).
- A as [prefix, suffix] placed apart: stock reads each segment through its own accessor, so the two may sit in
  different buffers or shard specs. The op read both through the prefix's accessor (a_segments.hpp): it refused
  segments of different buffer types, and two sharded segments ran and gave wrong values (max error 4.5 against
  stock's 0.025 on [1,128,96] + [1,128,160] @ [256,192], found by a wider stock probe after the first verification).
  Now, when the suffix's TensorAccessorArgs differ from the prefix's, the host appends the suffix's after each
  kernel's last accessor and sets GM_A_SEG_OWN_ACC; the reader and the A-streaming writer read each segment through
  its own (a_segments::read_row_any). Segments placed alike keep the shared accessor and their programs (the model
  cases with A as two DRAM segments included). Every mix of DRAM / L1 interleaved and height / width / block
  sharded segments matches stock (test_segments_placed_apart, 18 cases).
- A sharded memory_config without a shard spec (ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG and the like) is refused with a
  ValueError before anything is allocated; stock fails the same call ("bad optional access" when it allocates the
  output). Unit tests: test_refusals keeps the refusals stock shares (ROW_MAJOR A, RELU with a param, that
  memory_config); test_formerly_refused checks a generic activation, the fast GELU and a sharded output. The model
  cases' program descriptors are identical to before (36 of 36, compared field by field through the golden suite's
  runner), and the bench gives their numbers again within run-to-run spread.

## Refinement 1 — Gate dtypes: bfloat8_b, bfloat4_b, float32 (fp32 gate multiplied at fp32)
- Date: 2026-12-03
- What was done:
  - `SUPPORTED["gate_dtype"]` = [bfloat16, bfloat8_b, bfloat4_b, float32]. Out of the box (SUPPORTED widened only, no
    kernel change) the 96 bf16-operand gate-dtype cartesian cells already passed: `cb_gate_row` / `cb_gate_tiles` take
    the gate's format, the L1 solve and the R1e row tail price `g_tile_bytes`.
  - Precision surface (`/numeric-formats-metal`), host predicate `epilogue_to_dest(fp32_dest_acc_en, residual, gate)`:
    - float32 full gate under fp32 DEST: `cb_gate_tiles` tagged `UnpackToDestFp32`; its only consumer is `CopyTile`, so
      no kernel change -- the gate reaches the SFPU `Addcmul` at fp32 instead of srcA tf32.
    - float32 broadcast gate under fp32 DEST: the reader materializes the broadcast tiles in `cb_gate_row`'s own pages
      (`GM_GATE_ROW_REPLICATE`: row 0 doubled inside faces 0 / 1 in 4 rounds, then the top half copied onto faces
      2 / 3; local L1 -> L1 NoC copies, once per block, on every row path: plain read, R1e B-tail copy, kept row needs
      none). `cb_gate_row` is tagged `UnpackToDestFp32` and compute reads it with `CopyTile<in_gate_row>` (Row mapping)
      instead of `UnaryBcast<Row>` (`GM_GATE_ROW_TO_DEST`). Under 16-bit DEST the srcB `UnaryBcast` path stays.
    - float32 residual under fp32 DEST: `cb_residual_tiles` tagged `UnpackToDestFp32` (consumed by `CopyTile` only),
      removing Phase 0's documented srcA-tf32 deviation.
    - Any other dtype / DEST width: the compute config object is passed through unchanged and no define is set, so
      the bf16 perf-focus programs are the same as before (no new reconfig in their chain).
  - Reused: the existing CBs, the epilogue chain (one more `if constexpr` branch), the reader's row paths. Added: the
    `replicate_gate_rows` lambda (reader), the `epilogue_to_dest` / `_epilogue_compute_config` host helpers.
- Accuracy achieved (precision baseline, HiFi4, fp32 DEST; got/true ratio median before -> after):
  - fp32_gate_bcast (256x512x384, bias): PCC 0.9999986, rel RMS 0.00168; ratio 0.99976 -> 0.99991
  - fp32_gate_full (1024x512x256): PCC 0.9999986, rel RMS 0.00172; ratio 0.99954 -> 0.99978 (= the bf16-gate case)
  - fp32_full (fp32 A / B / residual, bf16 gate): rel RMS 0.00080 -> 0.00072; ratio 0.99948 -> 0.99979
  - fp32_all_bcast_gate / fp32_all_full_gate: rel RMS 0.00095 -> 0.00072; ratio 0.9994 -> 0.9998
  - bfp8_gate_full / bfp4_gate_bcast: PCC 0.9999986, rel RMS 0.0017
- Golden test progress: targeted slices only (the harness runs the full suite): 96/96 bf16-operand gate-dtype cells,
  256/256 cells covering the fp32-to-DEST paths (fp32 gate with fp32 / bf16 operands, bfp8 A x bfp4 B x every new
  gate dtype), 4/4 translated `*fp32_gate*` tests, translated program-cache tests green.
- Perf (device kernel, BH p300c, bf16 path unchanged): Qwen wo 523.6 -> 524.4 µs (+0.15 %), FLUX.2-dev to_out
  377.8 -> 378.7 µs (+0.24 %): noise.
- Issues encountered: None. (The precompile farm's remote JIT link errors are the farm's; the real pass compiles
  locally.)
- Tests added: precision baseline +8 gate-dtype cases (fp32 gate bcast / full / deep-K / 16-bit DEST, all-fp32 with
  both gate kinds, bfp8 full gate, bfp4 broadcast gate); `test_regime_gate_dtype` (12 cases: the R1e B-tail row with
  the bias and gate in different dtypes incl. bfp8 B / bias + fp32 or bfp4 gate, R1e full gate, R1b-bank, R1g, R1a
  split lines, R1a multi-K-block, each asserting its regime).

## Refinement 2 — Sharded residual / gate (`addcmul_memory = sharded`)
- Date: 2026-12-03
- What was done: `SUPPORTED["addcmul_memory"]` widened to `["interleaved", "sharded"]`. No kernel or descriptor change
  was needed. The reader already builds the residual and gate `TensorAccessor`s from the tensors (`TensorAccessorArgs`
  CT args + address RT), and `out_rows::read_row` addresses a folded tile row by page id (`trow · n_tiles + col`), so a
  sharded page resolves to its owning core: a real cross-core gather. That is the accepted mechanism, because the op's
  split is independent of the caller's shard grid. Confirmed on device under every regime path that maps residual /
  gate columns differently: R1a multi-K-block (residual_rows < block_m), R1a full gate deep K, R1a split lines,
  R1b-bank (strided column map + bank_perm slot order, broadcast and full gate), R1e (the B-tail gate row, broadcast
  and full gate), R1g. Each plan asserts its regime tag.
  - L1 budget: `_l1_tensor_bytes_per_core` already counts a sharded L1 tensor's largest shard. `all_l1_block` (A,
    residual, gate, output block-sharded in L1, B / bias L1 interleaved) passes, and model-sized sharded residuals
    (4096 × 4096 bf16 block-sharded over 64 cores, 512 KB per core) still solve and keep their regime.
  - DRAM-only choices: bank runs / bank-local placement (`_bank_run_banks(b)`, `_bank_homes(b)`) key on B only, and
    the tail-write policy (`bank_tail_policy`) keys on the output only. None of them looks at the residual / gate
    placement, so a sharded residual / gate cannot turn one on. The split ranking prices an L1 residual / gate at
    `L1_READ_COST` (`r_in_l1` / `g_in_l1`), which is right for an L1 shard.
  - Zero-copy shard-backed CBs stay the design's deferred regime row, as the refinement directs.
  - Reused: the whole accessor path (reader rows code, the CBs, the L1 budget). Added: the SUPPORTED value and a
    regime-pinned test.
- Accuracy achieved (HiFi4, fp32 DEST, bf16, 256×512×384, scalar −0.75): PCC 0.999998–1.000000, relative RMS
  1.68e-3–1.70e-3 on residual_l1_{height,width,block}, gate_l1_{height,width}, gate_full_l1_{height,width,block},
  all_l1_block. These match the interleaved baseline (~1.7e-3).
- Golden test progress: 9/9 sharded `test_op_feature` cells pass (`residual_l1_*`, `gate_l1_*`, `gate_full_l1_*`,
  `all_l1_block`). The interleaved paths are byte-identical (only a SUPPORTED list changed), so the prior golden
  baseline and the perf-focus device time are unchanged by construction.
- Issues encountered: None.
- Tests added: `test_regime_sharded_addcmul` in `test_gen_dit_minimal_matmul_addcmul_fused_regimes.py`: 8 cases, with
  the residual and / or the gate height / width / block sharded over up to the whole grid, on R1a multi-K-block, R1a
  full gate, R1a split lines, R1b-bank (2), R1e (2) and R1g.

## Refinement 3 — Speed up PERF FOCUS 1: Qwen-Image 2.1 attention-out wo (4096 × 4096 × 4096, LoFi)
- Date: 2026-12-03
- What was done:
  - **Measured breakdown first** (device zones, BH p300c 11 × 10, Phase 0 plan R1a fixed lines 10 × 11, one 13 × 12
    block, 22 K-blocks of 6): 526.0 µs = K-walk 385 µs (every core) + tail 141 µs (epilogue p50 95 / max 140, paced by
    the reader's residual stream of 8/13 of R, then its tail-write share). Compute-only (`GM_ABLATE_DM`) walk: 263 µs.
    The walk was the larger gap: the readers never waited on CB space (`rd_reserve` 1 µs) while the fixed-line R1a
    walk serializes each K-block's A round, then its B round, on the one reader RISC of every core (~17.5 µs per
    K-block against 12 µs of compute). The tail (~55 MB: the output + the un-prefetched residual) runs at ~400 GB/s,
    i.e. DRAM-bound with nothing to hide under.
  - **Graduated: the split lines on more R1a walks** (op_design.md regime R1a, `kernels/line_stream.hpp`, no kernel
    change). Two gate knobs in `_r1a_split_shape`: `R1A_SPLIT_MIN_RATIO` 0.7 -> 0.4 and new `R1A_SPLIT_A_LINE_MAX` = 5
    (was hard-coded `a_line <= b_line`; the A line, which moves to the writer RISC / NoC1, may now be up to 5x the B
    line). Qwen wo (ratio 0.50, A / B 1.08) now walks the split lines: 32 K-blocks of 4 (the staging buffers come out
    of `block_k`), walk 385 -> 321 µs (compute-only at `block_k` 4: 270 µs), tail unchanged.
  - **Measured, parked as live knobs at a byte-identical default** (each correct: Qwen wo PCC 0.999754, rel RMS
    0.01896, identical to the default plan):
    - `RESIDUAL_FIRST_K_FLOOR` (0 = off; lamp (a), S5 before S2): narrows `block_k` down to the knob to buy residual
      rows. Fixed lines, all of R (`block_k` 4): 555 µs (walk +73, tail −44). Split lines, `block_k` 3 (11 of 13 rows):
      452.4 / 448.7 / 451.0 µs vs 458.0 / 459.4 / 460.3 — −1.8 %, inside the noise band; `block_k` 2 (all of R): 540 µs.
      The walk pays per K-block about what the tail saves.
    - `MIN_M_BLOCKS` (1 = off; lamp (b), `nb_m = 2`): 549 µs (the split moves to 10 × 10, 7 × 13 blocks; B crosses
      DRAM twice per column line, walk 436+ µs).
    - `R1A_PREFETCH_RAW_WALK` (False = off): lets the R1a injector prefetch (`R1A_INJECTOR_AHEAD`) run on the raw
      1 × sb_w K-walk by dropping its head ramp. On the fixed lines 526 -> 521 µs (flat: the read barrier left the walk,
      `rd_barrier` 143 -> 6 µs, but the A -> B round alternation stayed). Superseded on Qwen wo by the split lines.
  - `TAIL_NC_PCT` re-swept on the split-line plan (lamp "Residual stream RISC"): 0 / 20 / 36 / 45 % -> 474 / 471 /
    458 / 467 µs; 36 stays. The line-stream knobs too (`R1A_LINE_WINDOW` 1 / 3: 461 / 466, `R1A_SPLIT_RAMP` False 465,
    `R1A_LINE_STARTUP_SHARE` 0: 462): defaults stay.
  - Reused: the whole split-lines regime (kernels, staging CBs, the L1 solve's staging price). Added: two gate knobs,
    three parked knobs (`_residual_first`, the S2 `MIN_M_BLOCKS` extent, the `k_head_ramp` carve-out), a guard perf
    test.
- Device kernel time (µs, one fresh run each; Qwen wo median of 3), before -> after:
  - **Qwen-Image wo 4096³ LoFi: 526.0 -> 459.4 (−12.7 %)** (roofline 322.8, stock 719.8).
  - Other model calls whose plan flipped to the split lines: FLUX.2-dev to_out 2048 378.1 -> 359.0, klein to_out 2048
    140.5 -> 121.2, Qwen w_down 1514.5 -> 1278.0, FLUX.2-dev M = 8192 1358.6 -> 1329.4, klein M = 8192 462.1 -> 429.8.
    Unchanged plans: Wan 480p / 720p (A line 5.9x B), the bank-local prompt calls.
  - Guard set (`test_..._guard_perf.py`, old gate -> new): R1a 16-bit DEST Qwen wo 543.6 -> 494.5 (now split);
    R1a mid M HiFi4 full gate + bias 1024 × 2048 × 2048 108.6 -> 110.4 (prefetch -> split, +1.7 %: noise band, three
    runs each); unchanged plans within noise: full gate Qwen wo 624.3 / 623.4, A in L1 201.4 / 197.3, R1b-bank
    100.2 / 101.0–104.8 (same program; that cell jitters), R1e 95.8 / 95.5, R1g 233.3 / 233.5.
- Accuracy achieved: Qwen wo (LoFi, fp32 DEST) PCC 0.999754, relative RMS 0.0190 — unchanged by the blocking (the split
  lines only change who reads and multicasts). Golden `test_op_loose` 10/10 pass.
- Golden test progress (targeted slices; the harness runs the full suite): loose 10/10, feature + regression 83/83,
  translated 38/38, `test_op` bf16 / fp32-DEST cells 32/32; unit dir (main + regimes) 80/80.
- Bottleneck now: the tail. After the walk (321 µs) every core still moves its 13 × 12 output and 8 of 13 residual
  rows (~55 MB) with no compute to hide under, ~135 µs at ~400 GB/s. L1 is the limit on prefetching R: `cb_partials`
  (fp32, 624 KB) is 43 % of the budget, and the split lines' staging takes the rest of the slack. Next: Refinement 5's
  output-streaming walk (the output and residual move under the walk).
- Issues encountered: the remote JIT farm still fails to LTO-link these compute kernels (precompile reports compile
  errors); the real runs compile locally and pass.
- Tests added: `test_gen_dit_minimal_matmul_addcmul_fused_guard_perf.py` (7 regime / layout / placement guard cases
  with a plan print and a PCC check, knob overrides through the environment as in the loose perf probe).

## Refinement 4 — Speed up PERF FOCUS 2: FLUX.2-dev attention to_out (2048 × 6144 × 3072, HiFi2)
- Date: 2026-12-03
- What was done:
  - **The headroom gate first** (device zones, BH p300c 11 × 10; plan R1a split lines 11 × 10 `rect_t`, one 6 × 10
    block, 20 K-blocks of 10 + the head ramp = 21 deliveries, `sb = 2 × 2`, all 6 residual rows prefetched). Full
    363.8 µs; compute-only (`GM_ABLATE_DM`) 323.8 (walk 281 µs, against a 273 µs FPU floor at 16 cycles × 2 HiFi2
    phases: the 2 × 2 subblock is at 97 % of the FPU, so the subblock and `block_k` levers had nothing to win; L1 is full
    at `block_k` 10 anyway: rings 640 KB + staging 320 KB + fp32 partials 240 KB). DM-only 232.9. So the walk was not at
    its FPU floor, and the gap was data movement.
  - **Where the walk lost it** (a temporary per-delivery zone on compute's A / B waits, not committed): from delivery 5
    on, compute never waited (14.6 µs per K-block). All ~40 µs of exposed DM was in the **operand fill**, deliveries 0-4,
    which also carried the residual prefetch (one row per delivery, 6 rows, 2.2 MB chip-wide per delivery). With the
    residual reads stubbed (`GM_ABLATE_RES`) the run took 335.6 µs.
  - **Graduated: `RESIDUAL_PREFETCH_FROM` = 5** (reader `GM_PREFETCH_FROM`; new `RESIDUAL_PREFETCH_SPREAD`, parked).
    No residual row is issued before delivery 5 (the head ramp's 4 short deliveries plus the first full one). The reader
    clamps the start so every prefetchable row still fits the walk, so a short walk keeps its old schedule. FLUX to_out
    362.6 -> 335.4 µs. 8: 335.7. SPREAD alone: 346.9. FROM 5 + SPREAD: 335.5.
  - **Graduated: `R1A_LINE_STAGGER` = True** (`line_stream.hpp`: one virtual round offset per line, its region index,
    `col0 / core_n` on the B column lines and `row0 / core_m` on the A row lines). The rotating channel maps a round to
    its sender only as `round % span`, so a line-wide offset is consistent. Before, every round's A injectors sat on one
    physical row and its B injectors on one column, sharing NoC links. The walk's core skew went from max 302.8 / p50
    295 µs to max 293.5 / p50 292. 335.4 -> 332.6 µs.
  - **Measured, parked as live knobs at a byte-identical default** (both correct: guard PCC with them on, plus
    `test_regime_r4_knobs`):
    - `TAIL_BANK_ROUTE` (False; `bank_route_policy`, tail_split `GM_TAIL_POLICY` 2, a per-core bank mask). It routes
      each tail tile on the NoC with fewer hops to its own bank. The slow epilogues (writer back-pressure, 30-39 µs vs 18)
      sit at x >= 10, mid / high y. Routing by hop count moved the hot spot to the top-left instead: 336.8-337.6 vs 332.6.
      The bound is link congestion, not hops. The route uses a new adjacent-DRAM-column endpoint model
      (`TAIL_POLICY_DRAM_COLS`); the measured bank-local `bank_tail_policy` keeps its own model.
    - `EPILOGUE_TWO_SLOT` (False; compute `GM_EPI_TWO_SLOT`, op_design.md lamp "Epilogue DEST lanes"). This is the
      2-slot chain (MulBinary gate, MulUnary scalar skipped for 1.0, AddBinary residual) with the residual / full gate
      PerBlockSize, so 2 lanes run per fp32 half-sync window. The epilogue went 17.9 -> 20.9 µs (output writes stubbed).
      The epilogue is SFPU-bound (~400 cycles per fp32 tile, mostly the SFPU pass), not per-lane init / sync, so a second
      SFPU pass costs more than the lanes save.
    - Existing knobs re-swept on the new plan, defaults stay: `R1A_LINE_STARTUP_SHARE` 0 / 3 / 8 (334.4 / 333.1 /
      334.6), `R1A_LINE_WINDOW` 1 / 3 (373.7 / 339.4), `R1A_SPLIT_RAMP` False (342.0), `TAIL_NC_PCT` 20 / 50 (337.9 /
      340.4), `OUT_WRITE_BATCH_ROW_GROUPS` 3 (332.7), `MIN_M_BLOCKS` 2 (408.1: 8 × 11 on 88 cores, B twice).
  - Reused: the reader's `epi_prefetch`, the split line streams, the tail split's `GM_TAIL_POLICY` runtime-arg slot,
    the bank hop model (factored into `_bank_hops`), the eltwise chain. Added: five knobs, a prefetch schedule, a line
    offset, the bank route policy, a 2-slot epilogue chain.
- Device kernel time (µs, one fresh run each, old defaults -> new; BH p300c):
  - **FLUX.2-dev to_out 2048 × 6144 × 3072 HiFi2: 363.8 -> 332.6 (−8.6 %)**. Other runs: 365.7 -> 331.9 and
    362.6 -> 332.7. Roofline 363.1 (now 0.92x), stock 570.8.
  - The other model calls (loose perf set, old -> new): Qwen wo 462.8 -> 451.5, FLUX prompt 102.6 -> 99.0, FLUX
    M = 8192 1330.7 -> 1315.7, klein to_out 2048 120.9 -> 104.7 (−13 %), klein prompt 47.5 -> 46.9, klein M = 8192
    424.0 -> 408.0, Wan 480p 1942.0 -> 1921.8, Wan 720p 4342.9 -> 4260.4, Qwen w_down 1286.0 -> 1262.1.
  - Guard set (old -> new): wo_dest16 497.4 -> 486.7, wo_full_gate 623.2 -> 626.8 (median of 3 each, +0.6 %: noise
    band), a_l1_1024 201.3 -> 191.3, mid_full_bias 109.7 -> 88.5 (−19 %), r1b_bank 104.1 -> 99.2, r1e_tall 95.7 ->
    95.5, r1g_shortk 233.4 -> 233.4.
- Bottleneck now (FLUX to_out, 332.6 µs): walk ~292 µs, against 281 compute-only (~10 µs is round 0's DRAM read: with
  the operand reads stubbed the first delivery lands in 2.3 µs instead of ~10 and the walk is 283), plus a ~39 µs tail.
  The tail is ~30 µs of output write drain (12.6 MB; epilogue math stubbed: 323.9 µs total) plus ~9 µs of epilogue
  pacing (18 µs of SFPU-bound fp32 addcmul for 60 tiles). The drain is set by NoC link congestion on the east half of
  the grid. Next: a congestion-aware tail split (balance the per-link load, not the hops), a finer head-ramp first
  delivery (1-2 K-tiles) for the round-0 read, and an FPU gate multiply in the epilogue to take load off the SFPU.
  Not done here: each is worth ≤ 3 % on this shape, and the first needs a NoC link model the op does not have.
- Accuracy achieved: unchanged math on the default path (only the order of DM changed). FLUX to_out golden
  `test_op_loose` passes. Unit dir (main + regimes + precision baseline) 96/96 pass. Precision baseline unchanged:
  PCC ≥ 0.99998, rel RMS ≤ 0.0065.
- Golden test progress (targeted slices; the harness runs the full suite): loose + feature 81/81, regression 12/12,
  translated 38/38.
- Issues encountered: the remote JIT farm still fails to LTO-link these compute kernels (precompile reports compile
  errors). The real runs compile locally and pass. `PREFETCH_ROWS_PER_DELIVERY` was never wired to the kernel's
  `GM_PREFETCH_ROWS` (it is still 1 on both sides). Left as is.
- Tests added: `test_regime_r4_knobs` in `test_gen_dit_minimal_matmul_addcmul_fused_regimes.py` (5 cases: the
  pre-Refinement-4 defaults on the split lines, `TAIL_BANK_ROUTE`, `EPILOGUE_TWO_SLOT` on the split lines, the
  fixed-line full-gate walk and a multi-K-block walk with `RESIDUAL_PREFETCH_SPREAD`).

## Refinement 5 — Speed up PERF FOCUS 1 (round 2): Qwen-Image wo, epilogue overlapped with the walk
- Date: 2026-12-03
- What was done:
  - **Measured breakdown first** (device zones, BH p300c 11 × 10; plan R1a split lines 10 × 11, one 13 × 12 block,
    32 K-blocks of 4, 5 of 13 residual rows prefetched). 449.8–454.7 µs = walk 311 µs (every core within 2 µs) +
    a tail of 46–138 µs by core. The tail is 31 % of the time, above the refinement's 15 % bar, so the structural
    question was open. Tail ablations: output writes stubbed 387.6 µs, residual reads stubbed 400.6, both 351.4 (the
    SFPU epilogue alone: 46 µs, ~400 cycles per fp32 tile). So the tail is the trailing DRAM bytes (the output
    33.5 MB + 8/13 of R, 20.6 MB) at ~400 GB/s. The y-gradient over the grid (bottom row 46 µs, top row 137 µs) is NoC0
    read-response routing: the top rows are served last.
  - **The candidate structure, measured and not built**: the output-streaming walk (block b's output and residual
    under block b + 1's walk) is `MIN_M_BLOCKS` = 2 on this shape, which gave **535.4 µs** (10 × 10, 7 × 13 blocks, walk
    479). It cannot win here: B crosses DRAM once per M-block (167 MB vs 134), a ~404 µs DRAM floor, above the ~395 µs
    floor of the one-block walk with all of R read during it (walk ~305 + the output's ~84 µs tail).
  - **Graduated: `STAGE_IN_OUTPUT_CB` = True** (`stage_in_output`, `output_cb_pages`, `staging_bytes(…, grid)`). On a
    split-lines walk of one block per core, the reader's B-line staging buffer is the base of `cb_output_tiles`
    (sized to the larger of the two) instead of its own CB: staging is dead after the reader's last B turn, and compute
    packs the first output tile only after the last round landed. The 48 KB it frees goes to S5: Qwen wo 5 -> 7
    residual rows. Alone: 445.2 µs (the walk +7 µs: the 2 extra rows were issued in the post-fill burst).
  - **Graduated: `RESIDUAL_PREFETCH_SPREAD` = True** (Refinement 4's parked knob). The rows are paced evenly over the
    deliveries after `RESIDUAL_PREFETCH_FROM`, not one per delivery right after the fill. Alone: walk 311 -> 305 µs,
    445.3 µs. Both together: the walk stays at 305 with 7 rows and the tail max drops 138 -> 125: **430.5 / 431.3 /
    430.8 µs**.
  - **Measured, parked at a byte-identical default** (correct: `test_regime_r5_knobs`):
    - `RESIDUAL_STREAM_INFLIGHT` (1; reader `GM_RES_INFLIGHT`): the trailing residual stream keeps N rows in flight,
      one trid each (GM_RES_TRID, 3..9), retired oldest first (cumulative reserves, ring addresses off the write
      pointer). The Phase 0 stream was one row per round trip. At 4: 454.7 µs, flat; with the alias + SPREAD at 3:
      434.8 vs 430.8. The per-row latency is not the bound; the aggregate DRAM bytes are.
    - `RESIDUAL_STREAM_EAGER_SERVE` (False; `GM_RES_EAGER_SERVE`): the stream serves a posted tail-write batch on every
      pass, not only while it waits for space. 450.0 µs: flat.
    - `TAIL_ROW_NC_PCT` (None; `row_tail_policy` -> `GM_TAIL_POLICY` 1): the reader's tail-write share as a linear
      gradient over the grid rows (the top rows' readers ran ~108 µs of residual and then ~23 µs of writes while their
      writers waited ~95 µs). (0, 60) / (10, 50) / (0, 36): 439.3 / 436.7 / 439.1 vs 430.8 with a uniform 36 %. The work
      moved, but the bytes did not.
    - Re-checked on the new plan, defaults stay: `RESIDUAL_FIRST_K_FLOOR` 3 (all 13 rows fit with the alias, tail
      48–97 µs, but at `block_k` 3 the walk is bound by the fp32 L1-accumulation pack: 357 µs; 455.4 total),
      `RESIDUAL_PREFETCH_FROM` 0 (435.3), `TAIL_NC_PCT` 50 (451.6).
  - Reused: the split lines' staging, `cb_output_tiles`, the reader's residual stream and prefetch schedule, the tail
    split's `GM_TAIL_POLICY` runtime-arg slot. Added: the alias (3 host helpers, one define value), the trid ring
    in the reader's residual stream, `row_tail_policy`, 5 knobs.
- Device kernel time (µs, one fresh run each, old defaults -> new; BH p300c):
  - **Qwen-Image wo 4096³ LoFi: 449.8 -> 430.8 (−4.2 %)** (runs 430.5 / 431.3 / 430.8 vs 449.8 / 453.8). Refinement 3
    recorded 459.4, Refinement 4 451.5. Roofline 322.8 (now 1.33x), stock 719.8.
  - The other model calls: FLUX.2-dev to_out 332.0 -> 329.8, FLUX prompt 100.3 / 100.4, FLUX M = 8192 1323.8 /
    1323.3, klein to_out 104.7 / 105.1, klein prompt 47.3 / 47.1, klein M = 8192 407.4 -> 400.0 (16 -> 20 rows), Wan
    480p 1920.3 / 1919.4, Wan 720p 4258.4 / 4253.6, Qwen w_down 1259.7 -> 1225.5 (−2.7 %).
  - Guard set: wo_dest16 487.0 -> 471.9 (10 -> 14 rows), wo_full_gate 626.9 -> 621.9, a_l1_1024 184.7 -> 178.2,
    mid_full_bias 90.7 -> 88.9, r1b_bank 99.2 / 101.2 / 100.4 -> 101.5 / 101.9 / 99.6 (same plan; that cell jitters),
    r1e_tall 96.0 / 95.6, r1g_shortk 234.7 / 234.6.
- Bottleneck now (Qwen wo, 430.8 µs): walk 305 µs (compute-only 270: the line streams leave ~35 µs exposed) + a tail
  of 46–125 µs. That tail is the output plus 6/13 of R (~49 MB) at ~400 GB/s, under which the 46 µs SFPU epilogue
  hides. Each residual row moved into the walk is worth ~6.5 µs, and the rest of R needs ~144 KB more L1 at
  `block_k` 4. L1 is full: `cb_partials` fp32 624 KB, rings 400 KB, A staging 104 KB. Next, not done here: halve the
  line turns' staging (a turn multicast in two K-halves, about 2 rows; it puts a DRAM read on the turn's critical
  path), and the walk's own ~35 µs of exposed delivery.
- Accuracy achieved: unchanged math (only when R lands and where the B line stages). Qwen wo golden `test_op_loose`
  passes. Unit dir (main + regimes + precision baseline) 101/101, plus the 5 new tests.
- Golden test progress (targeted slices; the harness runs the full suite): loose + feature 81/81, regression 12/12
  (bit-identical repeat calls).
- Issues encountered: the remote JIT farm still fails to LTO-link these compute kernels (precompile reports compile
  errors); the real runs compile locally and pass.
- Tests added: `test_regime_r5_knobs` (4 cases: the pre-Refinement-5 program, and the parked stream / tail knobs on
  the one-block split-lines walk, the small split-lines case and the fixed-line full-gate walk) and
  `test_regime_stage_in_output` (the alias is on for the 4096³ plan, the output CB holds the B staging, and it is
  priced below separate staging), in `test_gen_dit_minimal_matmul_addcmul_fused_regimes.py`.

## Perf 1 — perf tournament round 1 (PERF FOCUS: Qwen-Image 2.1 wo, 4096 × 4096 × 4096, LoFi, fp32 DEST)
- Date: 2026-12-03. BH p300c 11 × 10, 1350 MHz. Exact focus config: LOOSE_CASES[0] (bf16 A / B / residual / gate in
  DRAM, broadcast gate, scalar 1.0, LoFi, fp32_dest_acc_en, packer_l1_acc). All in SUPPORTED.
- **Measured breakdown** (plan R1a split lines 10 × 11, one 13 × 12 block per core, block_k 4, 32 K-blocks, sb 1 × 4,
  7 of 13 residual rows prefetched; existing permanent zones; one fresh run per variant, cumulative peel):
  | variant | whole op µs | walk (cmp_matmul) | tail (cmp_epilogue min / p50 / max) |
  |---|---|---|---|
  | full | 432.8 | 305 | 46 / 83 / 127 |
  | residual reads stubbed (GM_ABLATE_RES) | 400.9 | 304 | 46 / 46 / 97 |
  | output writes stubbed (GM_ABLATE_OUT) | 373.6 | 306 | 46 / 57 / 68 |
  | out + res stubbed | 351.7 | 305 | 46 / 46 / 46 |
  | out + res + epilogue math stubbed | 308.0 | 304 | 3 |
  | epilogue math stubbed (solo) | 415.7 | 306 | 6 / 55 / 103 |
  | operand DM stubbed (GM_ABLATE_DM, solo) | 399.2 | 270 | 46 / 85 / 127 |
  | GM_ABLATE_DM + epilogue math stubbed | 382.3 | 270 | 8 / 53 / 102 |
  | GM_ABLATE_DM + out + res | 316.6 | 270 | 46 |
  | compute stubbed (DM only) | 321.0 | 200 | 15 / 62 / 104 |
  | everything stubbed (whole op) | 187.6 | — | the fp32 L1-accumulation pack alone (183 µs on TRISC1/2: SKIP_COMPUTE keeps the packs) |
  Ranked by measured headroom: (1) the tail's DRAM bytes — the output (33.5 MB) + 6/13 of R at ~430 GB/s, chip-wide
  DRAM-bound (no per-core lever); only moving R into the walk (DRAM runs ~210 GB/s there) can shrink it: ceiling −32 µs;
  (2) the walk's exposed operand delivery, 33.6 µs (walk 305 vs 270 compute-only; DM alone 200); (3) the epilogue's
  compute, 46 µs per core, 17 µs of it on the critical path. Roofline gate: the walk's DM is not saturated (200 < 270);
  the tail is at the DRAM bound, so its output part cannot move at this blocking.
- **Portfolio (3 experiments, hard cap)**, one perf-part-optimizer each, `perf_experiments/<slug>/`:
  1. `residual_whole_block` — reclaim L1 so more residual rows prefetch during the walk (output packed over the
     consumed residual, chunked line staging, …). **WIN.**
  2. `epilogue_sfpu_fast` — a faster fp32 addcmul epilogue at identical precision. **WIN.**
  3. `walk_delivery_exposure` — attribute and remove the walk's 33.6 µs of exposed delivery. **NULL.**
- **Verdicts** (each subagent's own runs; the op numbers are theirs, re-measured below after graduation):
  - residual_whole_block, WIN. Options (residual rows of 13, whole op µs vs op 430.4–432.6): 2-chunk A and B turns,
    1 staging slot: 11 rows, 415.2 / 416.3 (walk 305 -> 310, tail max 125 -> 105); 4-chunk 2-slot: 11 rows, 413.6;
    output packed over the residual (`cb_output_tiles` aliasing the consumed residual slots) + 4 chunks: 13 rows,
    413.5 (walk 332: the 4-chunk turns cost what the tail saves); 13-chunk A: 440.2 (regression). Output-over-residual
    alone buys 0 rows (B staging then needs its own CB). Chunking where the whole residual already fits is a measured
    regression: klein to_out 104.7 -> 107.4, Qwen w_down 1221.8 -> 1250.7 (medians of 3). Bit-identical outputs.
  - epilogue_sfpu_fast, WIN. The epilogue was **not SFPU-bound** (Refinement 4's note was a misdiagnosis): the chain
    costs 392.6 cycles/tile and still 320 with no SFPU pass at all — the per-tile re-init of three heterogeneous chain
    elements plus two srcA format switches. Menu (single-core bench, 13 × 12 fp32 block, cycles / tile; precision
    PCC / rel RMS vs fp64): chain 392.6; raw loop + library addcmul_tile 343.5; + gate in LREGs 334.8; + R reusing Z's
    copy init 294.6; **+ SFPLOADMACRO pass (mode 1) 226.5**; + reader-materialized bf16 gate row (mode 2) 201.9 — all
    0.9999986 / 0.00168, max diff 0 vs the chain; FPU ELWMUL accumulate HiFi4 169.6 (rel RMS 0.00175, max diff
    0.0625) / HiFi2 159.5 (0.00364) — precision-trading, **not graduated** (the FPU product is not exact). Whole op
    (mode 2): Qwen wo 432.6 -> 421.7, FLUX to_out 329.2 -> 326.5; mode 1: Qwen wo 431.0 -> 423.5.
  - walk_delivery_exposure, NULL. Attribution (temporary per-delivery zones in its copy): round 0 ~8.2 µs (the first
    delivery's A column sits in one DRAM bank because K = 128 tiles is a multiple of the 8 banks; ~1.5 µs recoverable);
    the remaining ~26 µs is compute running slower while operands land (each full delivery 9.02–9.15 µs vs 8.19
    compute-only: ~0.65 µs per delivery from the multicast payload landing in L1, ~0.2 µs from the DRAM reads), on
    every core alike — not a delivery-latency problem. Six delivery variants (serial head, poll backoff, head-ramp
    widths, deferred startup reads, B ack delay) were flat or worse (B ack delay +10 µs). Only levers left: fewer operand
    bytes per FLOP (bigger blocks: L1) or compute-side changes.
- **Graduated (both, non-conflicting: L1 / data movement vs the compute epilogue):**
  1. **Chunked line staging** (`kernels/line_stream.hpp` CHUNKS / SLOTS; writer `a_line_read_rows` with M-row units,
     reader K-row units; host `Blocking.line_chunks`, `a_stage_tiles` / `b_stage_tiles`, `_chunk_line_staging`,
     `LINE_CHUNKS = 2`). Domain: every split-lines walk. The chunk count is part of the S5 solve, not a shape guard:
     the walk takes 2 chunks exactly when the halved staging buys residual rows; where the whole residual already fits
     it stays at 1 chunk — the carve-out earned by the measured regression above (klein to_out +2.6 %, w_down +2.4 %).
     `CHUNKS = 1` compiles to the previous stream byte for byte. The output-over-residual alias was not graduated (ties
     2 chunks and adds a CB alias). Not applicable (no line staging): R1, fixed-line R1a, R1b, R1b-bank, R1e, R1g.
  2. **Raw-loop epilogue, mode 1** (`addcmul_epilogue_fast` in the compute kernel, `kernels/epi_sfpu.hpp`) as the
     op's **one** epilogue on every path: bias / no bias, broadcast / full gate, fp32 gate (GM_GATE_ROW_TO_DEST), fp32
     residual, 16-bit DEST (sfpi LREG-gate pass with RNE stores), any scalar. **Deleted**: the eltwise_chain epilogue,
     Refinement 4's parked `EPILOGUE_TWO_SLOT` 2-slot chain (and its compute define), `EPILOGUE_BLOCK_TILES` (compute
     CT args renumbered). Mode 2 (reader-replicated bf16 gate row, 201.9 vs 226.5 cycles / tile, whole op ~2 µs, inside
     the noise band) was not graduated: one path over a second gate layout for a noise-band gain. `CKL_ELTWISE_CHAIN_SKIP_COMPUTE`
     still ablates the epilogue (copies + SFPU stubbed, handshakes and pack kept); `cmp_epilogue` zone unchanged.
  - Graduation fix: the subagent's loop reused Z's srcA copy init for R, which hangs when the residual's CB is
    `UnpackToDestFp32` (fp32 residual under fp32 DEST: `test_precision_baseline[fp32_all_full_gate]`, untested in the
    bench). Host define `GM_RESIDUAL_TO_DEST` makes R take its own copy init there.
- **Whole op, same session, old (HEAD 05d16e825bb) -> new, µs** — every LOOSE model case (all > 32 tiles):
  | case | old | new | |
  |---|---|---|---|
  | **Qwen-Image wo 4096³ LoFi (focus)** | 431.2 | **405.1** | −6.0 % (fresh-cache run: 406.0; rows 7 -> 11) |
  | FLUX.2-dev to_out 2048 × 6144 × 3072 | 329.9 | 327.0 | flat |
  | FLUX.2-dev prompt 256 | 106.1 | 101.1 | −4.7 % (a jittery cell) |
  | FLUX.2-dev to_out 8192 | 1319.6 | 1270.3 | −3.7 % |
  | klein to_out 2048 | 104.7 | 102.8 | flat |
  | klein prompt 256 | 47.4 | 46.5 | flat |
  | klein to_out 8192 | 398.7 | 383.2 | −3.9 % |
  | Wan2.2 480p | 1902.4 | 1898.6 | flat |
  | Wan2.2 720p | 4248.8 | 4227.2 | flat |
  | Qwen w_down 4096 × 12288 × 4096 | 1225.7 | 1209.7 | flat (−1.3 %) |
  Focus now 1.25x its 322.8 µs roofline, 0.56x stock (719.8). Focus zones after: walk 311 µs (chunked turns +6),
  epilogue min 26 (was 46) / p50 67 / max 93 (was 127).
- **Guard set** (`test_..._guard_perf.py`, one per kernel path × layout × placement, same session, old -> new µs):
  wo_dest16 473.8 -> 453.9, wo_full_gate 623.5 -> 625.9 (flat), a_l1_1024 181.1 -> 171.9, mid_full_bias 88.7 -> 88.6,
  r1b_bank 101.1 -> 99.0, r1e_tall 95.6 -> 87.6, r1g_shortk 234.6 -> 190.4. **No regression.**
- Accuracy: both graduations are bit-identical to the previous op on every shape the subagents compared (focus PCC
  0.999885 / rel RMS 0.01886 on their inputs). Precision baseline 16/16, unit + regime tests 92/92.
- Golden suite (12 slices of `eval/golden_tests/gen_dit_minimal_matmul_addcmul_fused/`): **2179 passed, 0 failed.**
- Tests: `test_regime_line_chunks` (the solved 2-chunk plan, `LINE_CHUNKS = 1` on the same regime, and the
  block-sharded residual whose chunked plan now holds the whole residual); `test_regime_sharded_addcmul` pins
  `LINE_CHUNKS = 1` for its rows < block_m case (chunking would fit the whole sharded residual: 8 -> 13 rows);
  `test_regime_r4_knobs` drops the removed `EPILOGUE_TWO_SLOT`.
- Open: `EPILOGUE_CYCLES_PER_TILE` (180, split pricing) was calibrated on the chain epilogue; the epilogue is now ~1.7x
  cheaper — re-calibrate before trusting the split ranking's epilogue term. Next lever on the focus: the walk's compute
  slowdown under operand traffic (~26 µs) and the fp32 L1-accumulation pack (183 µs pack-only floor at block_k 4).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::eltwise_chain` (with `CopyTile`, `UnaryBcast<Row>`, `BinaryFpu<Add, Row>` elements) | capability | the chain re-runs every element's unpack + math MOP init on every tile when the elements' math setups differ (copy / row-broadcast / bcast add), so heterogeneous inits cannot be hoisted out of the tile loop; and it cannot reuse one copy init for two CBs that differ only in srcA data format (Z fp32, R bf16) — ~300 of the 393 cycles per tile were inits / format switches, not math | 45,400 (392.6 cyc/tile, 156-tile block, bench) | 39,700 (343.5 cyc/tile: raw loop, library `addcmul_tile`) | `gen_dit_minimal_matmul_addcmul_fused_compute.cpp:205` (`addcmul_epilogue_fast_loop`) |
| `Addcmul` element / `addcmul_tile` (SFPU) | capability | no way to declare an operand row-constant within a face (a row-broadcast gate), so it re-loads the gate from DEST on every SFPU row and multiplies by the scalar per row (6 issued instructions per row); no SFPLOADMACRO / replay-buffer pass. Raw: gate (pre-scaled once) in LREGs, one SFPLOAD + one SFPLOADMACRO per row | 34,000 (294.6 cyc/tile, raw loop with the per-row sfpi pass) | 26,200 (226.5 cyc/tile) | `kernels/epi_sfpu.hpp:144` (`addcmul_macro`), `:184` (`addcmul_macro_full`) |

## Perf 2 — perf tournament round 2 (PERF FOCUS: Qwen-Image 2.1 wo, 4096 × 4096 × 4096, LoFi, fp32 DEST)
- Date: 2026-12-03. BH p300c 11 × 10, 1350 MHz. Exact focus config: LOOSE_CASES[0] (bf16 A / B / residual / gate in
  DRAM, broadcast gate, scalar 1.0, LoFi, fp32_dest_acc_en, packer_l1_acc), all in SUPPORTED. The 2nd flagged case,
  FLUX.2-dev to_out (LOOSE_CASES[1], HiFi2), was measured alongside. Only cells > 32 tiles measured.
- **Measured breakdown** (round 1's graduations in; plan unchanged: R1a split lines 10 × 11, one 13 × 12 block per
  core, block_k 4, 32 K-blocks, sb 1 × 4, 11 of 13 residual rows prefetched, 2-chunk line staging; existing permanent
  zones; one fresh-cache run per variant, peeled cumulatively; logs in `perf_experiments/r2_breakdown/logs/`):
  | variant (`ABLATE_DEFINES`) | whole op µs | walk (`cmp_matmul`) | tail (`cmp_epilogue` min / p50 / max) |
  |---|---|---|---|
  | full | 409.1 (405.6 in the all-cases run) | 311 | 26.5 / 61.5 / 96.6 |
  | output writes stubbed | 348.1 | 312 | 26.4 / 31.9 / 35.1 |
  | + residual reads | 337.0 | 309 | 26.4 |
  | + epilogue math | 316.7 | 308.5 | 3.0 |
  | + operand DM (compute walk alone) | 276.7 | **269.5** | 3.0 |
  | residual reads stubbed (alone) | 398.3 | 308.5 | 26.5 / 51.6 / 87.6 |
  | compute stubbed (DM only) | 340.1 | 208 (TRISC1) | — |
  | compute + out + res stubbed (walk DM + pack) | 217.9 | 208.5 | — |
  | everything stubbed | 191.0 | 183.5 (the fp32 L1-acc pack: 49.6 cycles / tile) | — |
  - Math floor of the walk: 19,968 tile-K × 16 LoFi cycles = 236.7 µs. Per subblock pass (1248 per core): math 256
    cycles, compute-only 291.5, with DM 336.
  - The tail has a smooth spatial gradient. Bottom grid row (y = 11) finishes at ~340 µs; top-left (x = 1, y = 2) at
    ~409. There the reader (NoC0) streams the 2 trailing residual rows (~49 µs), then writes its output share
    (~53 µs), while the writer idles in `wr_tail_wait_reader` (up to 72 µs).
  - FLUX.2 to_out: 326.8 µs. Walk 292, compute-only walk 280.6 against a ~273 µs HiFi2 math floor (math-bound,
    0.90x its roofline). Tail ~25 µs, output writes only (all residual rows prefetched).
  - Knob probe: `BLOCK_K_FLOOR` 5 / 6 flips the focus to fixed lines at block_k 6 (513–515 µs). Bigger K-blocks are
    not reachable at this L1.
  - **Ranked headroom:**
    1. The walk, 311 µs: 33 µs of compute overhead (269.5 vs 236.7) plus 41.5 µs of DM interference (311 vs 269.5).
       Not DM-bound (DM-only 208 < compute 269.5).
    2. The tail's output writes, ~60 µs on the critical path at the DRAM write rate (~414 GB/s). The tail knobs were
       exhausted in Refinements 4–5 / Perf 1. The only lever left is starting the writes earlier.
    3. The trailing residual, ≤ 9 µs.
    4. The epilogue compute, 26 µs per core, hidden behind the writes except row 0.
- **Portfolio (3 experiments, hard cap)**, one perf-part-optimizer each, `perf_experiments/<slug>/`:
  1. `kwalk_pass_overhead`: trim the raw K-walk's per-pass / per-K-step fixed costs at the same blocking.
     **NULL on the focus** (a small FLUX win, inside the noise band alone).
  2. `kwalk_unpack_balance`: mix 1 × 4 row-walk and 4 × 1 column-walk passes so both unpackers stream. **NULL.**
  3. `epilogue_in_last_kblock`: run row group m's epilogue right after its last-K-block passes. **WIN off-focus**
     (focus flat).
- **Verdicts** (the subagents' own runs, whole op through op copies; the graduated numbers are re-measured below):
  - **kwalk_pass_overhead — NULL on the focus.**
    - Attribution: per pass, 23.7 fixed cycles (commit drain ~7.4, pack alongside ~7.4, ZEROACC ~1.8, semaphores and
      config ~7) plus ~3 cycles per K-step. The per-K-step cost is srcA data, not call overhead: zero-filling the srcA
      unpack saves 10.9 µs compute-only, while dropping the per-tile address bump or the replay changed nothing.
    - In the full op, zero-filling srcA recovers **39.5 of the 41.5 µs DM interference**: the walk is bound by
      unpacker 0's L1 reads of bf16 B. The packer's L1-acc read costs 17.3 µs under DM.
    - Menu (Qwen wo / FLUX to_out µs):
      | option | Qwen wo | FLUX to_out | note |
      |---|---|---|---|
      | baseline | 407.0 / 407.1 / 408.1 | 327.4 (median of 3) | — |
      | fold the reuse row's SETRWC into its last MVMUL (`clr_tile \| clr_row`) | 406.7 / 405.8 (flat) | 322.8 (median of 3, −1.4 %) | bit-identical |
      | commit without the drain stall | 406.0 (flat) | — | bit-identical only by timing margin, no sync guarantee: rejected |
      | merged commit stall + no redundant SETC16 | flat (compute-only 270.3) | 326.6 | — |
      | one 4-tile pack MOP per pass | — | — | compute-only 285.2 µs vs 269.8: regression |
    - Out of contract: 8 K-steps per pass (two K-blocks per DEST accumulation) would save ~12 cycles per pass and
      halve the L1-acc reads, but it needs both K-blocks' A and B resident (no L1). Not built.
  - **kwalk_unpack_balance — NULL.**
    - Isolated bench (110 cores, operands resident, focus block), cycles per tile-K:
      | | compute-only | under 16 B/cycle loopback NoC writes |
      |---|---|---|
      | full walk | 18.22 | 21.72 |
      | unpack only | 17.13 | 21.39 |
      | math only | 17.17 | 17.18 |
      | bfp8 B (diagnostic only) | 17.18 | 17.19 |
    - So the walk is partly unpack-bound. The streamed unpacker is the only unit that L1 contention slows, and fewer
      B bytes remove both the compute-only excess and the contention.
    - Mixing shapes cannot use this: every pass shape streams one tile per MVMUL tile through one unpacker, and each
      source register has only 2 banks, so the idle unpacker cannot prefetch for a later pass.
    - Mixes of 4 / 8 / 12 rows as 4 × 1 column passes measured 18.18–18.32 (±0.5 %), bit-identical. The column
      walk alone was +1.6–1.9 %.
    - Lever left (not tested): fewer L1 port conflicts between landing multicast writes and unpacker 0.
  - **epilogue_in_last_kblock — WIN off-focus, focus flat.**
    - Pure reordering, bit-identical on 28 cases. They cover all LOOSE, the 7 guard paths, ragged N, multi-M-block,
      R1b, sb 3 × 1 / 4 × 1 / 2 × 4 / 2 × 2, one-K-block walks, bias with scalar ≠ 1, full / fp32 gate, fp32
      residual, 16-bit DEST and bfp8. `--dev` is clean on 3 of them.
    - Qwen wo: 405.3 → 403.3 (median of 3, −0.5 %). The first output write moves from 314.6 to 309.2 µs, but the
      top-left core's tail is the reader's residual-then-output chain, which an earlier start does not shorten.
    - FLUX to_out: 326.7 / 326.7 / 327.1 → 317.7 / 317.7 / 318.0 (−2.75 %). Klein to_out: −2.7 %. Every other LOOSE
      case was flat.
    - The DEST-fed variant (b) is infeasible: the 1 × 4 subblock fills the 4-tile fp32 half-DEST, and an FPU
      accumulate onto unpacked partials is not bit-identical.
- **Aggregation.** Ideas 1 and 3 do not conflict (an MVMUL flag vs the last K-block's sequencing). Measured together
  (`combo_all`): FLUX to_out 326.9 → 313.9 (−4.0 %), past the noise band, where each alone sits at its edge. Both
  graduate as one change. Idea 2 is null.
- **Graduated: both, as the op's one raw-walk path. No knob, no define, no carve-out.**
  1. **Row-end release folded into the MVMUL** (`kernels/..._kwalk.hpp` `math_call`). The reuse row's last MVMUL
     carries `clr_tile | clr_row` (`AM_ADVANCE` mid-pass, `AM_RESET` at the pass end); the two `TTI_SETRWC` row ends
     are deleted. Domain: every raw K-walk (row walks and one-column walks, every fidelity and DEST mode). The
     dynamic-throttle fallback is untouched.
  2. **The epilogue rides the last K-block** (`kw::matmul_accumulate_interm`'s required `LastRowHook`; compute
     `EpilogueRowHook`). The walk runs K-blocks 0 … n−2 as before. In the last K-block, each row group is walked,
     pushed (`rg_tiles`) and handed to the epilogue (`addcmul_epilogue_fast` over that row range) before the next one.
     The matmul state is re-armed per row group. The operand rings pop before the last row group's epilogue.
     Domain: every raw-walk block, including one-K-block walks and multi-block cores.
     - **Deleted**: the unhooked raw-walk call in the compute kernel, and the subagent's
       `EPI_IN_LAST_KBLOCK` / `GM_EPI_IN_LAST_KB` knob and define (never committed).
     - The `matmul_block` helper walk (operand-resident R1e / R1g, sb_h > sb_w > 1) keeps the whole-block epilogue
       after the walk. That is a **cannot**, not a carve-out: the helper has no per-row-group hook inside its last
       K-block.
  - **Instrumentation.** Still two zones per block on every path. `cmp_matmul` covers K-blocks 0 … n−2. On the raw
    walk, `cmp_epilogue` covers the whole last K-block (its passes, ~1/n of the walk) plus every row group's epilogue.
    The subagent's per-row-group zones (2 × row groups × blocks markers per TRISC) were collapsed, because they would
    silently overrun the 250-marker budget on multi-block cores. Wan 720p (6 blocks): 28 markers per TRISC.
    Pre-existing and unchanged: BRISC / NCRISC sit at the 254-marker cap on that walk (the per-K-block `line_recv`
    zones), so their late zones are dropped there.
- **Whole op, same session, old (HEAD adaf943f215, stashed) → new, µs, every LOOSE model case (all > 32 tiles):**
  | case | old | new | |
  |---|---|---|---|
  | **Qwen-Image wo 4096³ LoFi (focus)** | 406.1 | **404.0** | flat (−0.5 %; fresh zone run 406.7) |
  | **FLUX.2-dev to_out 2048 × 6144 × 3072 (2nd focus)** | 327.2 | **314.4** | **−3.9 %** (combo run 313.9) |
  | FLUX.2-dev prompt 256 (R1b-bank) | 98.8 | 100.8 | flat (+2.0 %, a jittery cell; combo run 99.1) |
  | FLUX.2-dev to_out 8192 | 1268.8 | 1254.4 | −1.1 %, flat |
  | klein to_out 2048 | 103.7 | **99.2** | **−4.3 %** (combo run 100.6) |
  | klein prompt 256 | 46.7 | 46.6 | flat |
  | klein to_out 8192 | 382.6 | 380.2 | flat |
  | Wan2.2 480p | 1900.1 | 1886.2 | flat |
  | Wan2.2 720p | 4223.5 | 4209.7 | flat |
  | Qwen w_down 4096 × 12288 × 4096 | 1213.5 | 1218.7 | flat |
  - FLUX to_out is now 0.87x its 363.1 µs roofline and 0.55x stock (570.8). The focus is unchanged at 1.25x its
    322.8 µs roofline.
  - Focus zones after: `cmp_matmul` (31 K-blocks) 305.3; `cmp_epilogue` (last K-block + epilogue)
    37.2 / 64.7 / 100.5.
- **Guard set** (`test_..._guard_perf.py`, one per kernel path × layout × placement, same session, old → new µs):
  wo_dest16 455.1 → 456.9, wo_full_gate 623.3 → 625.4, a_l1_1024 172.2 → 172.1, mid_full_bias 88.7 → 88.2,
  r1b_bank 98.2 → 100.8 (+2.6 %, a known jittery cell), r1e_tall 87.1 → 88.2, r1g_shortk 189.1 → 190.1 (helper path).
  **No regression beyond the noise band. No carve-out.** The guard PCC asserts pass.
- **Accuracy**: bit-identical to the previous op (subagents: `torch.equal` on 10 + 6 and 28 cases).
- **Tests**: unit + regime + precision-baseline files pass (`--run-all`). Golden suite
  (`eval/golden_tests/gen_dit_minimal_matmul_addcmul_fused/`, 9 slices): **2179 passed, 0 failed** (test_op 2048,
  feature + loose 81, regression + translated 50).
- **Open**:
  - The focus walk is bound by unpacker 0 streaming bf16 B from L1, and it loses ~40 µs to multicast writes landing
    in L1 while it reads. Untested lever: when / where the payload lands relative to the unpacker's reads.
  - The focus tail is the top-row readers' residual-then-output chain on NoC0.
  - A two-K-block DEST accumulation would halve the L1-acc pack reads, but needs ring L1 that the residual
    prefetch currently holds.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::matmul_block` (and the LLK `_llk_math_matmul_` MOP under it) | capability | the row end of a reuse walk is a separate `SETRWC` after the row's last MVMUL; nothing folds the operand release into that MVMUL's clear bits. The helper / LLK also still write the DEST offset (SETC16) per output tile (the seed's bypass reason) | — (the walk was already raw; seed: helper 466,300 vs raw 441,500 on its focus). This round, previous raw walk: FLUX to_out 327,400 | 322,800 (fold alone, median of 3) | `kernels/gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp:133` (`math_call`) |
| `compute_kernel_lib::matmul_block` (`LastBlockTarget::Interm`) | capability | no hook per row group inside the LAST K-block: `NoPostKBlock` runs only after a whole K-block, so the caller cannot consume a row group's final partials (and run its epilogue) while the rest of the block is still being walked | — (helper path not measured: the walk was already raw). Previous raw walk with the whole-block epilogue: FLUX to_out 327,200 | 314,400 (with the fold, same session) | `kernels/gen_dit_minimal_matmul_addcmul_fused_kwalk.hpp:201` (`matmul_accumulate_interm` last K-block), `kernels/gen_dit_minimal_matmul_addcmul_fused_compute.cpp:303` (`EpilogueRowHook`) |

## Refinement 6 — Refuse a per-batch gate the way stock does
- Date: 2026-12-03
- What was done: `_check_contract` now refuses a gate tagged `per_batch` (dim -2 == 1 with an upper dim > 1) with a
  `RuntimeError` whose message is `gen_dit_minimal_matmul_addcmul_fused: fused_ternary_input_b broadcasts over the rows
  only when every upper dim is 1; a per-batch gate [...] is refused` — stock's type and sentence, still before any
  device work. Every other contract refusal stays a `ValueError`; SUPPORTED / EXCLUSIONS / kernels / program descriptor
  untouched. op_design.md Validation order updated to match. Reused: the existing `tag_gate` contract branch / Added:
  only the exception type and message.
- Accuracy achieved: n/a (host-side refusal; no numerical path changed)
- Golden test progress: unchanged (per-batch gates are `INVALID` in feature_spec.py, so no golden cell reaches the
  refusal; last full run 2179 passed, 0 failed). Translated `test_fused_ternary_per_batch_gate_refused` passes.
- Issues encountered: None
- Tests added: `test_stock_per_batch_gate_refused` in `test_gen_dit_minimal_matmul_addcmul_fused.py` — stock's exact
  operands (A (2,1,256,512), B (512,1024), residual (2,1,256,1024), gate (2,1,1,1024)), its HiFi2 / fp32-DEST compute
  config and `MinimalMatmulConfig(8,8,8,2,2)`, with `ttnn.experimental.dit_minimal_matmul_addcmul_fused` monkeypatched to
  this op, checked with `expect_error(RuntimeError, "fused_ternary_input_b broadcasts over the rows only when every
  upper dim is 1")`. The existing `test_contract_refusals[gate_per_batch]` (accepts ValueError or RuntimeError with the
  op-name prefix) still passes.

## Refinement 7 — Wan2.2 self-attention to_out: at or below stock's device time
- Date: 2026-12-03. BH p300c 11 × 10, 1350 MHz. Cases: LOOSE_CASES Wan2.2 480p (A 1×1×16384×5120) and 720p
  (1×1×37824×5120) @ B 5120×2560 + bias, broadcast gate, bf16, HiFi2, approx, fp32 DEST, packer_l1_acc. Logs and
  scripts: `perf_experiments/wan_to_out/` (`run.sh`, `run_guard.sh`, `per_block.py`, `fw_skew.py`).
- **Measured breakdown (before)**: 480p ran R1a fixed lines on 11 × 10, 47 × 8 tiles per core as **two 24 × 8 M-blocks**
  at block_k 4 (40 K-blocks, sb 1 × 4). `cb_partials` (24 × 8 fp32, 768 KB) left room for only 5 of 24 residual rows
  and a 2-row output CB. 720p ran six 18-row blocks at block_k 7, with 3 residual rows prefetched. 480p zones: walk
  (`cmp_matmul`) 1569 µs p50, `cmp_epilogue` (last K-block + epilogue) 258 p50 / 325 max for 2 blocks, of which only
  ~36 µs is the last K-blocks and ~64 µs the epilogue math. The rest is the epilogue waiting on DRAM: all 110 cores
  finish a block together, then stream its 19 unprefetched residual rows and drain its output through a 2-row CB.
  - Ablations on a 3 × 16-row plan: output writes stubbed 1819 → 1610 µs; + residual 1598; + operand DM (compute
    alone) 1578.
  - The compute-only walk is at 93.5–95.7 % of the HiFi2 FPU floor (48 padded rows × 8 × 160 tile-K × 32 cycles).
    The FPU itself was not what kept the op at ~75 %.
  - Stock's plan (8 × 8 blocks, 6 per core) keeps every block's epilogue small and its traffic under the next block's
    walk.
- **What was done — `OVERLAP_EPILOGUE`** (host only; knob-turn on exposed parameters, no kernel or CB changes):
  - A post-solve step (`_overlap_epilogue`) re-blocks the chosen split's raw K-walk along M whenever it has more than
    one M-block per core. Each block then holds its whole residual (`residual_rows = block_m`) and its whole output
    (new `Blocking.out_depth` = `block_m / sb_h` row groups, `cb_output_tiles`' depth; `DEPTH_OUT` elsewhere), at
    `block_k >= OVERLAP_BLOCK_K_MIN` (6).
  - The epilogue no longer waits on DRAM, and block b's output drains under block b + 1's walk.
  - `block_m` is chosen by `_overlap_estimate`: the padded walk + one B column line per M-block at
    `LINE_INGEST_BYTES_PER_CYCLE` + the epilogue traffic all cores wait on together. The re-block is kept only when
    it beats the solved blocking's own estimate.
  - It runs on the chosen split only (`_split_and_overlap`, inside the `choose_split` memo). Run inside the split
    search, it moved the ranking by noise-level terms: 480p took 10 × 10 (1874 µs), Qwen w_down two N-blocks
    (+2.6 %).
  - The estimate reproduces every measured 480p ordering: 12-row blocks 1718 µs vs 8-row 1905, 10-row (50 padded
    rows) 1832, 16-row at block_k 4 1979. It also reproduces keeping FLUX.2-dev M = 8192 and Qwen w_down as solved
    (re-blocked they measured 1274 vs 1255 and 1393 vs 1221 µs). Ranking on padded rows alone picked 1-row blocks
    (6233 µs).
  - New plans: 480p → four 12 × 8 blocks at block_k 7 (23 K-blocks); 720p → nine 12 × 8 blocks at block_k 7.
  - Reused: S2 / S3 / S5, the residual prefetch, the generic `cb_output_tiles` paging, `blk_tile_k_cycles`.
    Added: `out_depth`, `_overlap_estimate`, `_overlap_epilogue`, `_split_and_overlap`, `out_pace_cycles`; knobs
    `OVERLAP_EPILOGUE`, `OVERLAP_BLOCK_K_MIN`, `OUT_PACE_SHARE`.
- **Measured null, parked — `OUT_PACE_SHARE`** (writer `GM_OUT_PACE_CYCLES`, compiled out at 0, the default):
  - The idea: pace every non-last block's drain over a share of the next walk.
  - Per-block walks on 480p are 391 / 398 / 391 / 380 µs, against 390 / 380 / 379 / 367 with the output writes
    stubbed. So the drain costs blocks 1–3 about 43 µs.
  - Spreading it did not recover that: share 0.3 gave 1721 µs (walk 392 / 400 / 395 / 378), share 0.6 1739 µs. The
    cost is the drain's total L1 / NoC traffic during the walk, not its burst.
- **Whole op, device kernel µs** (one fresh-cache run each; old = HEAD 570f6992930, same session):

  | case | old | new | target / stock |
  |---|---|---|---|
  | **Wan2.2 480p** | 1888.0 | **1721.2** (runs: 1718.1, 1724.4, 1727.2) | **1748** |
  | **Wan2.2 720p** | 4223.6 (4207.0) | **3839.9** (3850.8, 3837.7) | **3968** |
  | Qwen-Image wo | 405.2 | 406.8 | flat |
  | FLUX.2-dev to_out 2048 / 256 / 8192 | 314.0 / 99.2 / 1255.3 | 315.0 / 100.8 / 1256.6 | flat (plans unchanged) |
  | klein to_out 2048 / 256 / 8192 | 99.6 / 46.7 / 381.5 | 99.9 / 46.8 / 382.1 | flat (plans unchanged) |
  | Qwen w_down | 1220.8 | 1206.7 | flat (plan unchanged) |

- Guard set (`test_..._guard_perf.py`, `OVERLAP_EPILOGUE` False → True, same session):
  - Every existing path is unchanged: wo_dest16 456.9 / 457.0, wo_full_gate 620.4 / 621.3, a_l1_1024 172.5 / 172.8,
    mid_full_bias 89.8 / 90.1, r1b_bank 99.5 / 98.4, r1e_tall 86.4 / 86.7, r1g_shortk 189.9 / 189.7.
  - New overlap cases: `overlap_fixed` (16384 × 2560 × 2560, fixed lines) 1149.5 → 1091.8; `overlap_split`
    (12288 × 5120 × 2560, split lines, same blocks, whole output CB) 1315.6 → 1287.2. PCC asserts pass.
- **After**: 480p walk 1561 µs (per block 391 / 398 / 391 / 380). Compute-only walk 1455; the walk's own floor at
  48 padded rows is ~1393. Epilogue zone 118 µs for 4 blocks (last K-blocks + epilogue math). Trailing output ~38 µs.
- Accuracy achieved: PCC = 0.99999 / relative RMS = 0.00315 (480p) and PCC = 1.00000 / 0.00312 (720p) against fp32
  torch, with Wan's operands (bias, broadcast gate, HiFi2, approx). Repeat calls are bit-identical on both.
- Golden test progress:
  - Both Wan `test_op_loose` cells pass. The other LOOSE cells' plans are unchanged.
  - `test_regression.py` (12) passes, together with the unit `regimes` / main / `precision_baseline` files: 121
    passed.
  - Full golden suite not re-run: no other cell's plan reaches the new step unless it is a multi-M-block raw walk the
    estimate re-blocks. The harness's full run is the record.
- Issues encountered:
  - Ranking `block_m` on padded rows alone picked 1-row blocks (6233 µs). It is now the estimate above.
  - Re-blocking inside the split search changed the chosen split. It now runs after the search.
  - The ops-CSV duration of one ablation run (`GM_ABLATE_OUT` on the 4 × 12 plan, 1777.8 µs) disagreed with that
    run's device log (kernels end at 1652). Ablation totals were read from the device log's zones, not the CSV.
- Tests added: guard cases `overlap_fixed` and `overlap_split` in `test_gen_dit_minimal_matmul_addcmul_fused_guard_perf.py`
  (the overlapped plan on fixed and split lines, PCC-checked; the print now shows `out_depth`).
- **Remaining headroom on 480p** (a finding, not a follow-up):
  - ~43 µs: the output drain's interference with the next walk (pacing does not remove it).
  - ~30 µs: one padded row. 47 rows walk as 4 × 12; a ragged last M-block would need nominal-count changes in all
    three kernels.
  - ~38 µs: the last block's trailing output.
  - ~27 µs: operand DM on block 0's walk.
