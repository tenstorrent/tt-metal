> **Seed.** This file comes from genify_matmul (tt-metal #65149 / #65150), copied and renamed to g1_linear as the starting point of this run. It describes the seed, not yet g1_linear's API.
# Changelog: g1_linear

## g1_linear Phase 0 — the ttnn.linear API on the seed (tt-metal #66960)
- **Date**: 2026-11-27
- **What was done** (op_design.md, "Phase 0 delta from the seed"):
  - **Signature** = stock `ttnn.linear`'s (`bias`, `transpose_a/b`, `memory_config`, `dtype`, `program_config`,
    `activation`, `compute_kernel_config`, `core_grid`). `program_config` / `core_grid` never reach the plan; only
    `program_config.fused_activation` is read (it is the activation).
  - **Contract (ValueError) → validate() → layout gates**, in that order. New taggers `transpose` (inputs[2]),
    `alignment` on the logical (transposed) M/K/N, `weight_batch`; the A-and-B placement rule; the `bias` axis
    (`row` = interleaved (N,) / (1, …, 1, N), rank ≤ 4).
  - **Output shape** = `broadcast_shapes(A'[:-1] + (N,), bias.shape)` (a higher-rank bias prepends 1s; same pages).
  - **dram_sharded requested output spec** honored exactly: a spec other than the op's own selects the accessor-write
    path (`cb_output_tiles` + the output's sharded `TensorAccessor`); in place (`cb_output_shard`) only for the op's
    own spec with one worker per bank.
  - **Epilogue CT args**: `has_bias` (reader + compute) and `activation` (compute; enum `ACTIVATIONS`) replace the
    seed's `epilogue` enum. Phase 0 runs (0, none) and (1, none); the (1, relu) arm is the seed's bias_relu code.
  - **Seed code removed** (unreachable by this API): swiglu / addcmul epilogues (`g1_linear_swiglu_sfpu.hpp`, the
    swiglu bank exchange `GM_SWX` / `CB_XCHG`, `cb_gate_row`, `cb_residual_tiles`), split output (`out_chunks.hpp`
    → a single-tensor `out_row.hpp`), A as K segments (`a_segments.hpp`), R2 / R2a `height_sharded`, R3 / R3a
    `block_sharded` (`cb_act_shard`, own_kb, the sharded-B channels and every `GM_BS_*` / `BS_*` / `SHARDED_B_*`
    knob). Reader / compute CT layouts renumbered (reader 30 scalar args + A, B, bias accessors; compute 19).
  - Kept unchanged: R1, R1a (+ split lines), R1b, R1b-bank, R1d, R1e, R4, the split cost model, the raw K-walk, the
    head ramp, the tail-write policy.
  - `select_regime()` (op_design.md, Regimes) + `test_g1_linear_regimes.py` pin the acceptance shapes' regimes
    (host planner only).
- **SUPPORTED**: dtype {bf16, bf8b, fp32}, weight_dtype {bf16, bf8b, bf4b}, layout TILE, fp32_dest_acc_en {T, F},
  placement {interleaved, dram_sharded}, bias {none, row}, activation {none}, transpose {none}, alignment
  {tile_aligned, m_non_aligned}, weight_batch {single, batched}. EXCLUSIONS: fp32 × 16-bit DEST; dram_sharded ×
  batched.
- **Tests**: `test_g1_linear.py` 109 / 109 (both `--dev` and production timing); `test_g1_linear_regimes.py` 12 / 12.
- **Golden suite** (`test_golden.py` + `test_regression.py`): 311 passed, 288 skipped (INVALID), 1458 xfailed
  (activation / transpose cells outside SUPPORTED), 0 failed, 0 xpass.
- **Perf probe** (`test_g1_linear_perf_probe.py`, `--profile`, DEVICE KERNEL DURATION, one fresh run; stock =
  feature_spec `achievable_ns`):

  | Call | Regime | Cores | g1_linear | stock |
  |---|---|---|---|---|
  | Qwen prefill MLP gate_up 128×5120×8704, A in L1 | R1b family | 110 | 72.5 µs | 105.4 µs |
  | Qwen prefill out_proj 128×1536×5120, A in L1 | R1b family | 110 | 20.3 µs | 27.3 µs |
  | Qwen prefill qkvg 128×5120×3584, A in DRAM | R1b family | 110 | 46.0 µs | 52.9 µs |
  | Qwen decode MLP down 1×4352×5120 | R4 | 100 | 29.6 µs | 36.9 µs |
  | Qwen decode GDN in_proj 1×5120×4608 | R4 | 91 | 31.7 µs | 37.5 µs |
  | Qwen decode out_proj 1×1536×5120 | R4 | 110 | 11.5 µs | 15.3 µs |
  | FLUX timestep linear_1 1×256×6144 fp32, HiFi2 | R1b | 110 | 9.8 µs | 12.8 µs |

- **Not in Phase 0** (designed, refinements): activations relu / silu / gelu (Epilogue table), transposes a / b
  (page maps + `transpose_act_kblock`, `cb_act_transposed`).
- **Planner note**: decode-shaped (1, 1, 32, 1024) × (1024, 2048) bf4b with A in DRAM plans flat R1b, not R1b-bank
  (the bank candidate loses `split_cost` there); the regime pin accepts either A-broadcast regime.

## g1_linear Phase 0 — Verification (verifier)
- **Date**: 2026-11-27
- **What was done**: code review, registry conformance, L1 ledger audit, golden suite + `eval.verify_supported`,
  precision baseline, refinement queue (`op_requirements.md`, `verification_report.md`).
- **SUPPORTED at Phase 0**:
  - dtype = [bf16, bf8b, fp32];
  - weight_dtype = [bf16, bf8b, bf4b];
  - layout = [TILE];
  - fp32_dest_acc_en = [True, False];
  - placement = [interleaved, dram_sharded];
  - bias = [none, row];
  - activation = [none];
  - transpose = [none];
  - alignment = [tile_aligned, m_non_aligned];
  - weight_batch = [single, batched].
  - EXCLUSIONS: fp32 × 16-bit DEST (permanent, prompt rule); dram_sharded × batched (Refinement 1).
- **Accuracy achieved** (`test_g1_linear_precision_baseline.py`, 7 shapes):
  - HiFi4 + fp32 DEST: PCC = 0.9999985, max_abs_err ≤ 0.017, rel RMS = 0.0017, ULP p99 3–5.
  - LoFi / HiFi2 model shapes: PCC = 0.999994, rel RMS 0.0046–0.0064.
  - bf8b × 16-bit DEST: PCC = 0.99992, rel RMS = 0.019.
  - No scale bug: got / true ratio medians are within 1.5% of 1.0.
- **Golden suite at Phase 0**:
  - 403 supported_pass (incl. all 22 LOOSE_CASES), 0 supported_fail / xpass_drift / xfail_wrong_mode,
    1511 xfail_expected (activation, transpose, the two EXCLUSIONS), 288 invalid_skipped.
  - Every model call now beats stock `ttnn.linear`.
- **Issues encountered (fixed by the verifier)**:
  - **Under-filled grid on small-K weight-streaming shapes.** The R1b A-broadcast gate (A K-block ≥ 32 KB) kept
    bf16 M ≤ 1-tile, K ≤ 15-tile shapes on plain R1 at 16–28 cores. FLUX.2 guidance linear_1 ran at 14.5 µs on
    24 cores, slower than stock's 10.8 µs.
    - New `ACT_STREAM_WIDE_MIN_KBLOCK_BYTES = 16 KB` applies when the split spans ≥ `ACT_STREAM_WIDE_MIN_CORES = 48`.
    - On 50 plan-changed shapes from a 1800-config sweep: geomean 0.74×; guidance linear_1 9.5 µs on 110 cores.
    - No regression beyond noise. The unconditional relaxation regressed 9 narrow flat-R1b splits by 6–41%; the
      core floor excludes them.
  - **DRY: R4 operand-ring depths.** The CB sizes and CT args used the literal `DEPTH_ACT` and a local
    `depth_weight`. They now read `blk.depth_act` / `blk.depth_weight`, with `ds_weight_depth()` folded into the
    `Blocking`. Values are unchanged, so the output is bit-identical.
- **Tests added**:
  - `test_g1_linear_precision_baseline.py`;
  - a `flux_guidance_l1` regime pin in `test_g1_linear_regimes.py`.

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
  `test_g1_linear_precision_baseline.py`. Bit-identical across repeated calls.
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
  - `test_g1_linear_precision_baseline.py`;
  - `test_g1_linear_extended.py`: output-dtype override, fragmented L1, L1 weight;
  - `perf/test_g1_linear_perf_guard.py`: opt-in device-ns guard set (`G1_LINEAR_PERF=1`).
  - `test_g1_linear.py` (acceptance, 19 tests) already existed and is unchanged.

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
- Accuracy achieved (`test_g1_linear_precision_matrix`, HiFi4, randn; full table in
  `tests/.../g1_linear/precision_matrix_results.md`):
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
  - `test_g1_linear_precision_matrix.py`: 540 cases, 5 shapes × A {bf16, bf8b, fp32} ×
    B {bf16, bf8b, bf4b} × acc × {HiFi4, HiFi2, LoFi} × {randn, uniform}. The fp32 × acc=False
    cells assert `ExcludedCell`.
  - `perf/test_g1_linear_perf_guard.py::test_perf_formats`: one representative per new format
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
  - `test_g1_linear_epilogue.py`, 40 cases:
    - 4 epilogues × 5 shapes (single K-block, 2-D grid, folded batch, M = 1, deep ragged K);
    - × 3 formats (bf8b with 16-bit DEST, fp32 out, bf16×bf4b with a bf8b bias);
    - × L1 A / out;
    - × a pinned multi-block-per-core walk.
  - `perf/test_g1_linear_perf_guard.py::test_perf_epilogues`: one representative per epilogue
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
  - `test_g1_linear_mcast.py` (7 cases):
    - R1a on `rect` and `rect_t`, with empty padded-tail blocks on both axes (bias, swiglu,
      addcmul, none);
    - staggered vs first-core injectors are bit-identical;
    - the single-walk K split.
  - `perf/test_g1_linear_perf_guard.py::test_perf_l1_resident`: L1-resident A/output on the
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
  - Regression net, unit files `test_g1_linear`, `_epilogue`, `_extended`, `_mcast`: 73/73 pass.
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
  - `test_g1_linear_dram_sharded.py` (11 cases):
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
  - Regression net: unit files `test_g1_linear`, `_epilogue`, `_extended`, `_mcast`, `_dram_sharded`: 84/84 pass.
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
  - `test_g1_linear_block_sharded.py` (12 cases):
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
  - **Lever 2 — A rounds on the writer** (`DS_ACT_ON_WRITER = True`, the `split_reader` idea). Ablation after lever 1: B + compute 30.1 µs, A + compute 14.2 µs, full 35.0 µs — the rounds sat between the reader's B issue and its barrier. The round implementation is now one shared header (`kernels/g1_linear_ds_act.hpp`: `ActKBlocks`, `worker_round`, `send_only`) used by the reader (knob False) or the writer (knob True, BRISC / NoC1, Mcast `act` channel on `DS_ACT_WRITER_NOC`). The writer produces `cb_act_tiles` per block row, then drains that row's output; non-worker broadcast cores run only the writer. 35.0 → 28.9 µs.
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
  - Unit regression net (`test_g1_linear`, `_epilogue`, `_extended`, `_mcast`, `_dram_sharded`, `_block_sharded`): 98/98; `_dram_sharded` alone 15/15 after the knob cases were added.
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
  - `test_g1_linear_dram_sharded.py::test_cores_per_bank_split` (4 knob sets on N = 704 with bias: C = 3 with padding-only slices / C = 1, A rounds on writer / reader, B ring T = 1 / 2 / 3).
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
  - Unit regression net (`test_g1_linear`, `_epilogue`, `_extended`, `_block_sharded`): 78/78.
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
  - `test_g1_linear_height_sharded.py`, 15 cases:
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
- Golden test progress: `test_golden.py -k "(loose and interleaved) or (not loose and interleaved and (A1x1x2048x256 or batched))"`: 204 passed, 30 xfailed (the expected EXCLUSIONs). Unit net: `test_g1_linear`, `_mcast`, `_extended`, `_epilogue` 73/73; `_height_sharded`, `_block_sharded`, `_dram_sharded` 42/42; new `_residency` 14/14.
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
  - `test_g1_linear_residency.py`, 14 cases:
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
- Golden test progress: `test_golden.py -k "(loose and interleaved) or (not loose and interleaved and (A1x2048_ or A1x1x32x1024))"`: 204 passed, 30 xfailed (the expected EXCLUSIONs), 0 failed. Unit net (whole `tests/.../g1_linear/`): 687 passed, 0 failed.
- Issues encountered:
  - The R1b plan change touched every 1-D-split interleaved shape. The plan diff and the per-shape A/B found two regressions, fixed by the injector cost and the weight-streaming gate.
  - `run_safe_pytest.sh --profile` cannot pass a multi-word `-k` through tracy, so the perf file takes a `G1_LINEAR_ONLY` id filter.
  - A perf-only ablation issuing reads on NoC1 from NCRISC hung, as expected: NoC command buffers belong to one RISC. A real split reader needs BRISC to fill half of each B slot under a local handshake.
- Tests added:
  - `test_g1_linear_stream_mcast.py` (13 cases):
    - R1b selection + correctness on PERF FOCUS 4, M = 1, ragged M / N, a one-row rectangle and every epilogue family
    - fp32 A
    - A in L1
    - a multi-N-block walk (none / swiglu)
    - A residency
    - each knob off
  - `perf/test_g1_linear_perf_flux.py`: the 4 FLUX cases plus 12 R1b guard cases, with `G1_LINEAR_KNOBS` / `G1_LINEAR_ONLY`.
  - `test_g1_linear_residency.py` act-resident R1a cases: unchanged and passing again (x_embedder keeps R1a under the weight-streaming gate).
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
  - focus bench `tests/.../g1_linear/perf/test_g1_linear_perf_focus.py` (`G1_LINEAR_PERF=1`,
    `G1_LINEAR_CHECK=1`);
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

### Portfolio and verdicts (artifacts under `perf_experiments/<slug>/` + `tests/.../g1_linear/perf_experiments/<slug>/`)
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
- **`SwiGluMul`** (`kernels/g1_linear_swiglu_sfpu.hpp`) is the swiglu epilogue's only SFPU step on every
  regime.
  - The precision grade is the existing `silu_fp32_precision && DST_ACCUM_MODE`: fp32 grade for fp32 output on a
    32-bit DEST, bf16 grade otherwise.
  - The local `Silu` element and `MulBinary` in the swiglu chain are deleted. No carve-out.
- **`kw::matmul_accumulate_interm`** (`kernels/g1_linear_kwalk.hpp`) is the K-walk of every epilogue block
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
- Guard set: the full `perf/test_g1_linear_perf_guard.py` (62 cells: every regime × layout × placement
  representative) and `perf/test_g1_linear_perf_flux.py` (16 cells), new vs the pre-round kernels, one fresh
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
    instead of 1. Its parametrizations differ only in reference-op knobs that g1_linear ignores, so later
    cases hit the program cache.
  - They are pre-existing: the same 14 fail on the pre-round kernels. They are not numerical, and not caused by
    this round.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::matmul_block` (and the LLK `matmul_block` / `matmul_block_no_mop` / `llk_math_matmul` under it) | capability | (1) Every flavour writes the DEST offset (SETC16 via `set_dst_write_addr`) before each output tile's MVMUL sequence. That is ~1 FPU cycle on a 16-cycle LoFi tile-K, and no API offers a multi-tile matmul that advances DEST with an address modifier on the last MVMUL. (2) With `packer_l1_acc` + TileRowMajor + Interm, the helper drains `cb_partials` per K-block on the UNPACK thread (wait / pop per row group), so the unpacker waits for the packer every K-block. Its `caller_owns_pack_target` mode fixes (2) alone (−3.9 µs). | 466300 (whole op); 353910 (isolated K-walk) | 441500; 330641 | `kernels/g1_linear_compute.cpp:313` → `kernels/g1_linear_kwalk.hpp:126` |
| no helper covers this (eltwise_chain SFPU binary elements: no `silu(a)*b`) | capability | No fused silu(a)·b element. The chain's binary SFPU path (`SFPU_BINARY_CALL`) passes DEST indices at runtime, but the fully unrolled body with two rows interleaved needs compile-time row offsets from the gate slot. The best pure fusion with the stock sigmoid math was 74307 ns. The chain itself is kept (init / DEST / CB / reconfig). | 85317 (isolated, `silu_tile` + `MulBinary`) | 61810 | `kernels/g1_linear_compute.cpp:252` → `kernels/g1_linear_swiglu_sfpu.hpp:202` |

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
Artifacts: `perf_experiments/<slug>/` and `tests/.../g1_linear/perf_experiments/<slug>/`.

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
- **`SwiGluMul` (lm2)** replaces the round-1 SFPI body in `kernels/g1_linear_swiglu_sfpu.hpp` outright.
  - It is the only swiglu SFPU step on every regime and both precision grades. No carve-out.
  - The result now lands in the up slot (D1); the chain packs from `SwiGluMul::out_slot`.
- **Tail write split** (`kernels/tail_split.hpp` plus the reader, writer and host).
  - It is the R1 descriptor's only write path, and it is unconditional: the patch's on/off host knob was removed.
  - The output CB keeps a single consumer: the writer posts each last-block batch to the reader through three local semaphores, and pops only after the reader's share has left L1.
  - Under addcmul, the reader serves output batches inside its residual loop, so the depth-2 residual ring cannot deadlock.
  - Domain: R1, R1a, R1b.
    - **Carve-out (inexpressible):** R4 in-place output has nothing to write.
    - **Not extended:** the R2 / R3 / R4 descriptors with a non-in-place output. Their readers have a different tail state (R4 streams B to the end; R3 exchanges A shards), so the split needs separate reader integration there. This is recorded as the next lever, not claimed.
- **Head ramp** (`kernels/g1_linear_kschedule.hpp`).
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
- Coverage: the full `perf/test_g1_linear_perf_guard.py` (62 cells: every regime × layout × placement representative) and `perf/test_g1_linear_perf_flux.py` (16 cells).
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
| no helper covers this (eltwise_chain SFPU binary elements: no `silu(a)*b`; SFPI has no load-macro scheduling) | capability | (1) No kernel_lib element computes silu(a)·b. (2) Neither SFPI nor any LLK API exposes SFPLOADMACRO, the facility that lets a load also schedule a MAD, round, store or SWAP on an otherwise idle SFPU sub-unit. (3) SFPI does not software-pipeline across SFPU rows, so dependent SFPMADs and per-face drains leave ~4 bubbles per row. The raw stream issues 18 + 1 cycles per row instead of ~28. A helper that let an element declare "load X also issues op Y on sub-unit Z after N" would cover this. The chain itself is still used (init, DEST / CB sync, reconfig, pack). | 61,827 (isolated focus epilogue, round-1 SFPI element, itself already a round-1 bypass) | 46,648 | `kernels/g1_linear_compute.cpp:262` → `kernels/g1_linear_swiglu_sfpu.hpp:272` |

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
- Accuracy achieved: bit-identical to the per-core-read stepping stone, since only where B's bytes come from changes. `test_g1_linear_sharded_b_mcast.py` checks `torch.equal` with the multicast on and off for every case. All PDL sharded golden loose cases pass at their gates (bf8b LoFi: 0.999 / 0.06).
- Golden test progress:
  - `-k "(test_op_loose and (height_sharded or block_sharded)) or (test_op and not loose and (height_sharded or block_sharded) and (bias_relu or addcmul))"`: 323 passed, 60 xfailed (the permanent fp32 × 16-bit-DEST EXCLUSION), 0 failed. Re-run after the R3 gate: loose sharded + block_sharded bias cells, 173 passed, 30 xfailed.
  - Unit regression net: `test_g1_linear`, `_mcast`, `_dram_sharded`, `_epilogue`, `_extended`, `_residency`, `_stream_mcast`, `_height_sharded`, `_block_sharded`, `_sharded_b_mcast`: 152/152.
- Perf (device ns, AICLK 1350 MHz = the reference clock, so `achievable_ns` is unscaled; one fresh run each; `perf/test_g1_linear_perf_sharded.py`, every PDL sharded LOOSE case, multicast on (`mc1`) / off (`mc0`)):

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
  - `test_g1_linear_sharded_b_mcast.py` (10 cases, multicast on/off bit-identical, with spies on the descriptor's decisions):
    - HS on PDL's 86-core 2-rectangle set with bias_relu;
    - HS addcmul and swiglu;
    - R3 res5 with multi-K-block rounds;
    - a ragged last K shard with empty grid columns, at one and at all K-blocks per round;
    - L1-forced multi-block walks (HS N split, R3 M split, R3 N split);
    - a 4-rectangle scattered HS set that falls back;
    - the R3 traffic gate on both sides.
  - Perf bench `perf/test_g1_linear_perf_sharded.py`: every PDL sharded LOOSE case × {mc1, mc0}, with ids `hs_<case>` / `bs_<case>` and a `GM_KNOBS` override hook for sweeps. It is the guard representative of the new path.

## Refinement 11 — Interleaved split for narrow N and mid M (FLUX.2 proj_out, text-encoder projections, single-block projections, mid-M prefill)
- Date: 2026-11-17
- What was done:
  - **Measured breakdown first** (`/perf-measure`; bench `tests/.../perf/test_g1_linear_perf_r11.py`, 15 model cases at their own config). The plans showed the split ranking, not the kernels, as the main gap: proj_out on a 64×1 R1 split re-reading all of B per core (50 MB); text-encoder qkv on R1b capped by its single A injector (5.2 MB at ~23 GB/s ≈ 230 µs); the FLUX single blocks on 81–90 cores with padded 12-wide blocks (7×20 regions computed as 7×24).
  - **Split cost model** (`SPLIT_COST_MODEL`, `split_cost` / `split_cost_terms`, `tile_k_cycles`, `padded_work`; knobs `FPU_CYCLES_PER_TILE_K`, `UNPACK_CYCLES_PER_TILE`, `DRAM_BYTES_PER_CYCLE`, `CORE_READ_BYTES_PER_CYCLE`, `CORE_WRITE_BYTES_PER_CYCLE`). Every candidate is blocked and ranked by max(padded K-walk, DRAM stream, busiest core's reads, busiest core's writes); W-ordered with an early stop. Math fidelity joins `Geometry` (`plan(..., math_fidelity=)`). Candidates also use `q_n_min`; the S3 block search minimizes the same cost (padding vs re-reads). The legacy ranking is `SPLIT_COST_MODEL = False`.
  - **R1a K-walk granularity** (`MIN_K_BLOCKS = 8`): a plain R1a helper walk (no head ramp) of fewer K-blocks is re-split, staying above the R1a gate. Not applied under the raw walk's head ramp (384×1536×1024 bias +5% with both) nor to R1b (it broke R1b's 32 KB gate on M = 1 shapes).
  - **R1a injector stall-shadow** (`R1A_INJECTOR_AHEAD = 2`, `R1A_PREFETCH_DEPTH = 3`, `R1A_PREFETCH_MIN_RATIO = 2`; reader `GM_R1A_AHEAD` / `GM_R1A_DEPTH`): the injector reserves two slots and issues K-block kb+1's reads under trid `(seq % 2) + 1` before retiring and multicasting kb. Gated to walks whose busiest-core read term is ≥ 2× the K-walk.
  - **Epilogue-none raw K-walk** (`NONE_RAW_WALK`, `NONE_RAW_WALK_MIN_RATIO = 1.25`; compute `GM_NONE_RAW_WALK`): `kw::matmul_accumulate_interm` into `cb_partials` + an identity `CopyTile → PackTile` chain, replacing `matmul_block<Out>`'s last-K-block reload; gated to compute-bound splits.
  - Reused: R1 / R1a descriptor, CBs, `kw::matmul_accumulate_interm`, the eltwise chain, the multicast channels, the trid read helpers. Added: host cost model + 4 knob families, a reader prefetch branch, a compute identity-epilogue branch. No new CB, kernel file or descriptor branch.
- Device ns (before → after; stock): proj_out 160.5 → 57.2 (61.0); te qkv 232.7 → 111.4 (139.2); te o_proj 96.1 → 85.2 (79.4); te down 541.6 → 524.7 (508.6); te gate 509.5 → 500.2 (501.0); single QKV 1381.7 → 1116.9 (1244.6); single out 1977.6 → 1426.1 (1688.5); single FF1 2588.0 → 2155.2 (2398.2); Qwen qkvg 4096 409.4 → 372.5 (371.9); in_proj 1024 147.1 → 137.2 (139.0); M = 512: in 113.4 → 100.2 (108.8), out 54.0 → 52.1 (52.1), gate_up 200.8 → 194.3 (214.4), down 120.9 → 101.2 (111.7), qkvg 109.6 → 94.8 (101.3).
- Measured nulls / regressions kept as gated knobs: the prefetch at depth 3 everywhere (te o_proj +4.6%, te gate +4.5%, Qwen M = 512 +4..8%, te down flat — its read issue blocks the multicasting RISC); the epilogue-none raw walk on DM-bound splits (+2–4%).
- Remaining gap (floor): te o_proj / down, DM-only 82.3 / 509.5 µs (compute-only 60.3 / 405.2, sync 14.7 / 37.9): the R1a line injector chain. Next lever: the B-line injection on the writer RISC.
- Guard set (140 cells, `agent_logs/r11_guard_cmp.txt`, base = this phase's start via `G1_LINEAR_KNOBS=SPLIT_COST_MODEL=False,MIN_K_BLOCKS=1`, which reproduces the old plans): geomean 0.93×, worst +2.9% (identical-plan R1b / M = 1 cells, noise); 4096³ −16% / −11%, 9472×5120×3456 −8% / −6%, FLUX addcmul 2048×6144×3072 −8% / −15%, 2048×5120×4160 bf4b −10%, 384×1536×1024 −13..−22%; PERF FOCUS 1–4 within ±1%.
- Accuracy achieved: PCC ≥ 0.99974, relative RMS ≤ 0.0089 on the 15 model shapes against the quantized-weight reference (`G1_LINEAR_CHECK=1`).
- Golden test progress: interleaved slice (`test_golden.py -k interleaved`) 429 passed / 75 xfailed / 0 failed; `test_translated.py` + `test_regression.py` 212 passed, 20 skipped, 80 xfailed, 14 failed (the pre-existing `test_matmul_1d_multiple_output_blocks_per_core` program-cache-count asserts, unchanged since Perf 1). Unit: interleaved 650/650, sharded 52/52.
- Issues encountered: the first cost model under-priced few-core R1 splits (per-core read rate) and the 32-core PERF FOCUS 3 split (per-core write rate) — both added as terms; `MIN_K_BLOCKS` initially pushed R1b K-blocks under the R1b gate (restricted to R1a). Plan-pinning unit tests (R1a orientation / padded tail, single-walk split, PERF FOCUS 3 split) now pin those plans under the legacy ranking, which still builds them.
- Tests added: `perf/test_g1_linear_perf_r11.py` (15 model cases; `G1_LINEAR_FORCE` / `_PLAN` / `_CHECK`), `perf/conftest.py` (`G1_LINEAR_KNOBS` / `G1_LINEAR_TRACE` for the whole perf dir); `test_g1_linear_mcast.py`: `test_r1a_min_k_blocks`, `test_split_cost_model_r1a` (proj_out, te qkv), `test_none_raw_walk` (both walks).

## Refinement 12 — Hang: bf16 batched-weight matmul (PDL upsample H pass in bf16)
- Date: 2026-11-17
- What was done: root-caused and fixed the dispatch-timeout hang of `g1_linear(A (1,32,512,128) bf16, B (1,32,128,1024) bf16 batched)`. Triage: every writer in `tail_split::wait_at_least`, every reader in `cb_reserve_back`. The Perf 2 tail write split held the core's whole LAST block's output batches until the reader served its NoC0 share, but the reader serves only after its K-walk. In bf16 the split chooser plans R1a with `block_batches = 32` (one 32-batch block per core), so the writer held batch 0 while the reader still had batches 1..31 to read: the output CB (DEPTH_OUT row groups) filled, compute stalled, the input CBs never drained, deadlock. bfp8 plans `block_batches = 1` (the tail starts after the walk) and so ran. The hang is a property of `block_batches > 1` with any CB depth / K-blocking / dtype, not of this shape. Fix (writer + reader, no host change): the split now covers only the tail block's LAST batch, whose output is produced only after the reader's final K-block push, so the reader can always serve it. Earlier batches of a multi-batch tail are written by the writer alone. The residual-loop mid-walk serve is unchanged (it now only serves batches of that last block-batch).
  Reused: the tail-split handshake, its semaphores and the `serve_one` / `serve_before` walk. Added: the `bi + 1 == block_batches` scope (writer) and the `t_bi` constant (reader).
- Accuracy achieved: helpers.TOLERANCES pass (run_g1_linear) on the H pass bf16 / bfp8 × B DRAM / L1, the R1a multi-K multi-batch (1,8,512,512)² and the plain-R1 multi-batch (1,128,64,128)@(1,128,128,64) shapes under none / bias / addcmul.
- Golden test progress: the two target cases (`test_op_loose[...dtype=BFLOAT16...]`, `test_op_feature[..._weight_l1...]`) pass, plain and `--dev`. Golden slice `-k "batched and interleaved"`: 78 passed, 15 xfailed, 0 failed. Unit regression (test_g1_linear / residency / mcast / stream_mcast / epilogue / extended): 105/105.
- Perf: bfp8 H pass (`test_op_loose` bfp8), A/B on one box, 4 fresh runs each: base 66.8 / 65.7 / 67.0 / 66.3, fix 67.9 / 67.2 / 67.2 / 68.2 us (medians 66.6 -> 67.6, +1.5%: inside the noise band; same handshake at block_batches = 1). bf16 H pass: hang -> 136.0 us. That is about 2x bfp8; its R1a 32-batch plan has not been profiled (left for perf rounds).
- Issues encountered: none beyond the root cause. For multi-batch tails the NoC0 share now covers 1/block_batches of the last block, which matters only for the tail of multi-batch blocks.
- Tests added: `tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_tail_split.py`: the H pass (bf16 / bfp8 × B DRAM / L1; asserts the bf16 plan is multi-batch), and multi-batch tails on R1a (2 K-blocks) and plain R1 × none / bias / addcmul (asserting block_batches > 1 and the walk mode). 10 cases.

## Refinement 13 — Split output: `chunks` (FLUX.2 QKV ×3, time_mod ×17)
- Date: 2026-11-18
- What was done: `g1_linear(..., chunks=c)` returns a list of `c` tensors, chunk i = columns [i·w, (i+1)·w) of epilogue(A @ B), w = N_out / c, each with `memory_config` and `dtype`. The same single program writes every chunk directly: no full-width intermediate, no extra op. Host: the entry point checks the contract (`chunks` an int ≥ 1, N_out % c == 0, w % 32 == 0, else `ValueError`), raises `UnsupportedAxisValue` for `chunks > 1` on a sharded placement, allocates the c tensors and passes them all last to `generic_op`. The R1 descriptor plans on the logical output (`_geometry` sums the chunk widths; `l1_cb_budget` counts every chunk). Chunk 0 stands in for the per-tensor properties (dtype, page size, accessor args). Every chunk's address goes to the writer and to the reader (tail share) RT args, and `GM_OUT_CHUNKS` is defined on both. Kernels: the new `kernels/out_chunks.hpp` (`Table`, `locate`, `write_row`) maps output tile column gc to chunk gc / w, local column gc % w. It locates the chunk once per block and writes a straddling block row as one run per chunk, through one `TensorAccessor` per run. The writer's store loop and the reader's tail-share loop both call `write_row`. The split choice, blocking, CBs and compute kernel are unchanged. R3 / R4 writers compile `GM_OUT_CHUNKS = 1`, which is the old page arithmetic.
  Reused: the R1 / R1a / R1b / R1d descriptor and both dataflow kernels' store paths, the tail-split handshake, the output accessor args. Added: `out_chunks.hpp`, the chunk address table (RT), `_out_list` / `_check_chunks`, and the `GM_OUT_CHUNKS` define. No new CB, kernel or descriptor branch.
- Accuracy achieved: per chunk, double QKV img / txt and single QKV PCC 0.999994, relative RMS 0.0044–0.0046; time_mod ×17 PCC ≥ 0.999991, RMS ≤ 0.0062; 384×1536×3072 ×3 / bias ×2 PCC 0.999999, RMS 0.0017.
- Golden test progress: the six `test_op_feature[..._chunksN-...]` cases pass (6/6). Unit regression (every file except the 540-cell precision matrix and the new one): 172/172.
- Perf (device ns, the same call without `chunks` = its LOOSE_CASES entry, one profile run each): double QKV img 963.9 → 962.8 us; single QKV 1122.1 → 1121.1 us; time_mod 1602.7 → 1605.5 us (+0.2%). Double QKV txt varied by run: unsplit 319.8 / 325.4 / 328.4 us, `chunks` 335.5 / 321.4 / 328.8 us. Medians 325.4 vs 328.8 us (+1.0%) sit in the same 320–336 us noise band. Every FLUX.2 `chunks` case is within 2% of its unsplit call: the split is free.
- Issues encountered: `run_safe_pytest.sh --profile` cannot take a multi-word `-k` (Tracy's shell splits it). Pass explicit node ids instead.
- Tests added: `tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_chunks.py` (23 cases): every epilogue × chunks {2, 3, 16}; chunk width 1 tile (every block row straddles chunks); M = 1; folded leading dims; batched weight (R1d); a large multi-block walk; time_mod's fp32-A / bf16-bias / bf16-out mix ×17; L1 A + output; the `ValueError` contract and the chunks = 1 / > 1 return types.

## Refinement 14 — A as a list of K segments (FLUX.2 single-block out = [attention | MLP])
- Date: 2026-11-18
- What was done: `g1_linear([A_0, .., A_{s-1}], B, ...)` computes epilogue(concat(A_i, dim=-1) @ B) in the same single program, without building the concatenation. Host: `_check_segments` enforces the contract (same leading dims / M, dtype, layout and memory config; K_i % 32 == 0; Σ K_i == B[-2]; else `ValueError`); a one-element list is the single-tensor call; a sharded segment list raises `UnsupportedAxisValue`. `validate()` / `_check_contract` see the logical concat shape (`_logical_a_shape`), segment 0 stands in for the per-tensor axes. The R1 descriptor plans on the logical A (`_a_list`: `_geometry` sums the segment widths, `l1_cb_budget` counts every segment), appends the segment table `[kt_0 .. kt_{s-1}, addr_1 .. addr_{s-1}]` to the reader RT args (after `own_kb`) and to the R1b writer's A-stream args, and defines `GM_A_SEGMENTS` on both. Kernels: the new `kernels/a_segments.hpp` (`Table`, `locate`, `read_row`) maps K tile kt to its segment and local tile; `read_act` (R1 / R1a / R1d, residency and head-ramp walks) and the R1b injector's A read locate the segment once per K-block and read a straddling row as one run per segment. Without the define both keep their old loops verbatim. Split, blocking, CBs, compute unchanged.
  Reused: the R1 / R1a / R1b / R1d descriptor, `read_act`, the R1b injector read, A's accessor args (segment 0's). Added: `a_segments.hpp`, the segment table (RT), `GM_A_SEGMENTS`, `_a_list` / `_a_segment_table` / `_check_segments` / `_logical_a_shape`. No new CB, kernel or descriptor branch.
- Accuracy achieved: all three golden `concatK` cases within helpers.TOLERANCES (bf16, HiFi2 / HiFi4, fp32 DEST); unit cases on every epilogue, R1 / R1a / R1b / R1d, fp32 A, L1 A, with chunks.
- Golden test progress: the three `test_op_feature[..._concatK...]` cases pass (3/3). Unit regression (test_g1_linear, chunks, stream_mcast, mcast, epilogue, height_sharded, tail_split): 132/132.
- Perf (device ns, one profile run each, vs the same shape's single-tensor LOOSE call): single out M = 2304, [3072 | 9216] x 6144: 1425.9 vs 1426.4 us; final block M = 2048: 1202.3 vs 1201.7 us. Both within 0.05%: the concat is free. Perf guard: `perf/test_g1_linear_perf_flux.py::test_perf_flux_segments` (segmented + single twin).
- Issues encountered: None.
- Tests added: `tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_segments.py` (19 cases): every epilogue; one-tile edge segments, one segment per K tile (8), a one-element list; M = 1; folded leading dims; batched weight (R1d); a large multi-block walk; R1a (asserted) and R1b (asserted, none + swiglu); fp32 A; L1 A + output; segments with chunks; the `ValueError` contract.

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
- Accuracy achieved: PCC 0.99998–1.000000, relative RMS 0.0044–0.0083 on every R15 shape (G1_LINEAR_CHECK) [128×{5120×8704 swiglu, 5120×4160, 4352×5120, 1536×5120, 5120×3584} bfp4 LoFi; 256×{6144×9216, 6144×3072 addcmul, 6144×18432 swiglu, 9216×6144, 15360×3072} HiFi2; 1×6144×6144 bf16 / fp32 A; 1×6144×52224 bias; 1×256×6144; 2048×128×3072; 2048×3072×128].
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
  - `tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_bank_local.py` (14 cases): selection + correctness on bfp4 / bf16, 130 columns (not a bank multiple), ragged M / N, every row-epilogue, fp32 A, L1 A, the "near" / "spread" placements, injectors 1 / 2, fill off, swiglu under its knob.
  - `perf/test_g1_linear_perf_r15.py`: the 16 R15 cases at their golden configs, the perf-guard extension for the new path.
  - `test_r1b_act_resident` now pins the flat split, since the bank split takes that shape.

## Refinement 16 — Mid-M compute efficiency (text encoder at 512 tokens, Qwen3.8 prefill M = 512 / 1024)
- Date: 2026-11-18
- What was done:
  - **Breakdown first** (`/perf-measure`; bench `tests/.../perf/test_g1_linear_perf_r16.py`, the 15 listed cases at their golden configs; new `GM_ABLATE_DM` stub = reads + line deliveries replaced by reserve / push, beside `SKIP_COMPUTE`). Before (full / data-movement-only / compute-only): q512 in_proj 101.6 / 97.3 / 60.5 µs, te o_proj 86.6 / 82.0 / 61.5, te down 525.5 / 510.3 / 405.2, q1024 down 134.4 / 129.1 / 110.7: the R1a operand lines bound the mid-M walks. Zones: a B-line injector spent 50 µs of the 97 issuing its line's 1920 bfp4 tile reads (~35 RISC cycles each), and every core's reader received A(kb) before it could ack B(kb).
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
- Accuracy achieved: PCC ≥ 0.99988, relative RMS ≤ 0.0086 on all 15 R16 shapes (`G1_LINEAR_CHECK`). The split lines with the ramp off are bit-identical to the fixed-injector walk; the pacing knobs are bit-identical to each other.
- Golden test progress:
  - interleaved loose + feature (`test_op_loose and interleaved or test_op_feature`): 65/65 passed.
  - Interleaved cartesian slice: 375 passed, 75 xfailed (unchanged).
  - Unit (every file but the 540-cell precision matrix): 242/242.
- Issues encountered:
  - A profiler zone-hash collision (16-bit hash of file:line:name) after kernel line numbers shifted made `--profile` runs throw at teardown (`profiler.cpp:321`). `agent_logs/r16_zone_hash_check.py` checks the op's zones against every known location.
  - The writer's K schedule must be the identity for writers whose K args are placeholders (R4 / absent A role).
- Tests added:
  - `test_g1_linear_split_lines.py` (14 cases): the split plan asserted + helpers.TOLERANCES on every epilogue, ragged M / K, folded lead dims, bfp4 LoFi and bfp8 HiFi2; bit-identity vs the fixed injectors; pacing-knob invariance; segments + chunks.
  - `perf/test_g1_linear_perf_r16.py`: the 15 cases.
  - `perf/test_g1_linear_perf_r11.py`: `G1_LINEAR_BLOCK` (force an output blocking).

## Refinement 17 — Decode weight streaming (dram_sharded) at the DRAM roofline
- Date: 2026-11-18
- What was done:
  - **Breakdown first** (`/perf-measure`; bench `tests/.../perf/test_g1_linear_perf_r17.py`: the 10 Qwen3.8 decode cases at their golden config, `G1_LINEAR_CSWEEP` forces cores_per_bank per run; `agent_logs/r17_sweep.sh`, `r17_core_ends.py` per-core reader end times on the grid). The `ABLATE_DEFINES` stubs now reach R4 too (`GM_ABLATE_B` in the B ring, `GM_ABLATE_A_SEND` 32-byte rounds, new `GM_ABLATE_A_ROUND` = no round at all).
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
- Accuracy achieved: PCC 0.999989–0.999996, relative RMS 0.0046–0.0088 on all 10 decode cases (`G1_LINEAR_CHECK`).
- Golden test progress: `test_golden.py -k dram_sharded`: 310 passed, 150 xfailed (the permanent EXCLUSIONs); `test_op_loose and dram_sharded` 10/10; `test_translated.py` DRAM-sharded 57/57.
- Issues encountered: the per-bank stream rate depends on where its slice readers sit and how many there are (±8 % compute-stubbed); the rule takes the smallest hiding split rather than modeling it. The root cause of the remaining spread (e.g. bank 4's primary in row 9 finishing last even with "segment") was not established.
- Tests added:
  - `test_g1_linear_dram_sharded.py`: `test_cores_per_bank_split` gains a ragged split (C = 2 over 3-column banks); `test_plan_blocking` pins PERF FOCUS 2 at LoFi (C = 4, 5-column slices, every slice reader in its bank's row) and qkvg (14 columns → 4, 4, 4, 2).
  - `perf/test_g1_linear_perf_r17.py`: the 10 decode cases.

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
- Accuracy achieved: every multicast, split-role, one-shot and helper path is bit-identical to the per-core-read single-reader walk (`torch.equal`, `test_g1_linear_sharded_b_mcast.py`). Golden PDL loose cases pass at their helpers.TOLERANCES gates (bf8b LoFi).
- Golden test progress: `test_golden.py -k "(test_op_loose and (height_sharded or block_sharded)) or (test_op and not loose and (height_sharded or block_sharded) and (bias_relu or addcmul or bias)) or (batched and interleaved)"`: 551 passed, 105 xfailed (the permanent EXCLUSIONs), 0 failed. Unit: every file but the precision matrix, 252/252.
- Issues encountered:
  - `static_assert` inside `if constexpr` in `kernel_main` (non-template) is still evaluated; hoisted as a conditional assert.
  - The test spy recorded only the last `_sharded_b_channel` call. R2 now builds one channel per group, so the spy records "any group multicasts" plus a channel count.
  - The B-read helper first assumed a core list on R3 single-K-shard grids (ZeroDivisionError). It is R2-only.
- Tests added (`test_g1_linear_sharded_b_mcast.py`):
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
1. **Raw h×w K-walk** (`kernels/g1_linear_kwalk.hpp`, `kernels/g1_linear_compute.cpp`).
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
| `compute_kernel_lib::matmul_block` (LLK `_llk_math_matmul_` under every flavour) | capability | (1) No multi-tile MVMUL sequence that advances DEST by address modifier instead of writing the DEST offset (SETC16) before every output tile, for any rt_dim × ct_dim: ~2.5 cycles per HiFi2 tile-K on a 4×1 subblock. (2) No "accumulate in an L1 partials block, emit to the output row group by row group during the last K-block" target. `LastBlockTarget::Out` reloads the partials into DEST per subblock, with a data-format reconfig + `copy_init` + `matmul_block_init` per subblock (20× per block on the focus). `Interm` leaves the whole block for an after-walk copy. | 404100 (whole op); 337900 (isolated K-walk, 35.63 cyc/tile-K) | 379100; 313400 (33.06 cyc/tile-K) | `kernels/g1_linear_compute.cpp:320`, `:367` → `kernels/g1_linear_kwalk.hpp:189` |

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
   - Changes: `g1_linear_program_descriptor.py` (`BANK_LOCAL_SWIGLU_XCHG`, `xchg_plan`, `xchg_partners`, `_attach_xchg`, `CB_XCHG = 25`, two semaphores) and the reader / writer / compute kernels under `GM_SWX`.
   - Split: under swiglu the bank split uses one-column units, 8 classes, "row" placement plus row fill. Each up core's writer sends the gate partner its K-accumulated up block straight from `cb_partials` (partials format, fp32 under fp32 DEST) over NoC1 into `CB_XCHG`, with a READY / DATA semaphore handshake.
   - Shared rows (`BANK_LOCAL_SWIGLU_XCHG_SPLIT`, even block_m): the gate core keeps rows [0, M/2) and sends its other gate rows to the up core, which keeps [M/2, M). Both cores run the existing SwiGluMul `eltwise_chain` epilogue on half the rows.
   - Where it applies: every swiglu cell whose own split choice is R1b. That flat 1-D N split is the code it replaces; it remains only as the fallback for the inexpressible cases above.
   - **Carve-out** (`BANK_LOCAL_SWIGLU_XCHG_SCOPE = "r1b"`): cells whose split is R1a keep R1a. Earned by a measured regression: q512 gate_up 156.2 → 206.1 µs when forced, and the cost model mis-ranks it (115.9 vs 118.3 estimated).
   - Instrumentation (PERMANENT): `wr_swx_ready`, `wr_swx_wait_partials`, `wr_swx_wait_ready`, `wr_swx_send`, `wr_swx_wait_data`. The zone-hash check finds no collisions, and on the focus the zones cover the whole kernel span.
   - The old pair-unit bank swiglu (`BANK_LOCAL_SWIGLU`, default False, never production) is still an off knob.
2. **A-stream rounds** (`kernels/g1_linear_rx_split.hpp`, writer's rotating-injector branch).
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
- **Artifacts:** `perf_experiments/t2p2_{swiglu_bank_exchange,swiglu_pair_placement,act_stream_rounds,swiglu_stream_epilogue}/`, each with its graduation patch, plus the shim tests under `tests/.../g1_linear/perf_experiments/t2p2_*`.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `dataflow_kernel_lib::ReceiverPipe::receive(round)` (mcast pipe, `mcast_pipe.inl`) | capability | `receive()` fuses "ack round r's sender" (consumer_ready.up) with "wait for / clear round r's data-ready flag" in one call. A rotating injector therefore cannot ack round r+1 and THEN spend its idle time issuing its next turn's reads: the work sits either before its own send or before its ack (which gates the next sender). Needed: `receive_ack(round)` / `ready(round)` (non-blocking poll) / `receive_wait(round)` as separate calls. Also: a data-ready flag carrying the round number, so acking one round ahead would be safe by construction (it is not today, so that faster option was left out). | 47400 (A stream alone, focus, bank split); 248400 (f256_ctx whole op) | 41600; 230700 | `kernels/g1_linear_writer.cpp:300` → `kernels/g1_linear_rx_split.hpp` |

The exchange itself uses no raw LLK: standard dataflow API (`noc_async_write`, semaphores) and the existing `eltwise_chain` SwiGluMul epilogue.

## Refinement 19 — Interleaved tall, narrow matmuls on all cores (PDL 1×1 convs read in place)
- Date: 2026-11-18
- **Type:** perf. No SUPPORTED change.
- **Bench:** `tests/.../perf/test_g1_linear_perf_r19.py` (the ten `placement=interleaved` PDL LOOSE_CASES at PDL's config: bfp8 × bfp8 → bfp8, bfp8 bias, LoFi, fp32 DEST, L1 output). Knobs: `G1_LINEAR_KNOBS`, `_ONLY`, `_PLAN`, `_CHECK`, `_FORCE="grid_m,grid_n[,placement]"`. Scripts: `agent_logs/r19_run.sh`, `r19_timeline.py` (per-core zone timeline), `r19_guard.sh` (all perf files, base vs new).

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
- **Unit:** every `test_g1_linear*.py` except the precision matrix: 268 passed. The new file: 13 passed.
- **Tests added:**
  - `tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_tall_split.py`:
    - Plan pins: M-only split, B resident and multicast, cap on.
    - Numerics for every epilogue family: A in DRAM / L1, ragged M, addcmul gate row.
    - The parked / alternate knobs.
    - A split whose last rectangle is one core.
  - `perf/test_g1_linear_perf_r19.py` (perf guard representative of the new path).

### Issues encountered
- Concurrent multicasts from every core of a rectangle serialize (distributed B: 57 µs); parked.
- The cap measured differently on DRAM A and L1 A, and by core count; hence the M-only, ≥ 64-core gate.
- An A/B script restored the descriptor and reader from HEAD over uncommitted edits once. They were re-applied from the session's patches and re-verified: the same R19 numbers and the tall-split tests 13 / 13. Every later A/B ran only on committed trees.

### Helper bypasses
None. The B delivery uses `dataflow_kernel_lib` `McastArgs` faces (one-shot fixed sender; parked: rotating + Counter). A uses `TensorAccessor` plus `set_read_trid` / `async_read_barrier_with_trid`. Compute is unchanged.

## Refinement 1 — Transposes (a, b) on every interleaved regime + dram_sharded with a batched weight
- Date: 2026-11-27
- What was done:
  - **SUPPORTED / EXCLUSIONS.** `transpose` now lists `none`, `a` and `b`. The `{dram_sharded, batched}` EXCLUSION is removed. dram_sharded × a / b stays INVALID in feature_spec.
  - **Page maps, one source** (`kernels/operand_pages.hpp`, new). Host defines `GM_TRANSPOSE_A` / `GM_A_IMG_M_TILES` / `GM_TRANSPOSE_B` (`transpose_defines()`). They are absent when untransposed, so those plans compile the Phase 0 code: every pitch folds to the old constant.
    - A is read at `a_row_page(R) + k·a_k_pitch`.
    - B is read at `b·stride + c·b_n_pitch + k·b_k_pitch`.
    - Every reader / injector uses them: the R1 / R1d reader (`read_act`, `read_weight`), the R1a line injectors and split-line B rounds (`b_line_read`), the R1e B multicast (via `read_weight`), and the R1b / R1b-bank writer injectors. The writer has four A-read sites, including the paced rotating-injector cursor.
  - **Compute.**
    - transpose_b: the in1 unpack transpose. `matmul_block<transpose = transpose_b>`, plus a new `transpose_in1` template flag on the raw K-walk (`kw::matmul_accumulate_interm`). The flag reaches its two `matmul_block_init`s, the throttled re-init and the dynamic-throttle fallback. The replayed MVMUL sequence is the same for both, so the walk itself is unchanged.
    - transpose_a: a new block op `transpose_act_kblock`, the helper's `PreKBlockFn` with `InitMode::ShortAfterPreKBlock`. It is raw `transpose_init` / `transpose_block` + `pack_tile`, justified at the kernel head: no helper transposes a tile. It runs per K-block from `cb_act_tiles` into `cb_act_transposed` (CB 8: Float16_b, or Float32 for fp32 A), in DEST_AUTO_LIMIT chunks with packer L1-acc off. in0 is bound to CB 8.
    - The raw K-walk has no pre-K-block hook, so `kwalk_expressible` is false under transpose_a (the helper walk takes bias and bias-free cells, and `NONE_RAW_WALK` is implied off). The host turns `compact_a` off (`k_head_ramp(..., transpose_a)`).
  - **Host.**
    - `Geometry` carries the logical dims (`_geometry(..., transpose_a, transpose_b)`), plus `img_m_tiles` and `at_tile_bytes` / `at_dtype`.
    - `bank_eligible()` is False under transpose_b.
    - `_resident_split` takes no A residency under transpose_a.
    - `_footprint` / `_block_k_max` price the `bm·bk·at_tile_bytes` term, which is 0 untransposed (ledger row 8 is now live).
  - **R4 × batched weight.** The batch axis is walked as an outer loop: `nb_b = tensor_batches` batches of `nb_m = img_m / block_m` row blocks (no block straddles two batches).
    - Reader: the B ring's K-block j reads batch `j / (nb_m·num_k_blocks)` at `+ batch·weight_batch_stride`. It runs `ds_total = nb_b·nb_m·num_k_blocks` K-blocks. The A round row block is `bb·nb_m + mb`.
    - Writer: the A rounds and `send_only` cover `nb_b·nb_m` row blocks.
    - Host: the R4 RT regions carry `nb_b` and the batch stride, and compute runs `nb_b·nb_m` blocks.
    - An unbatched R4 plan keeps `nb_b = 1` and stride 0.
  - Reused: every regime's reader / injector, the helper matmul walk and its PreKBlockFn hook, the raw K-walk, and R4's batch-free walk. Added: `operand_pages.hpp`, `transpose_act_kblock`, CB 8, and the R4 batch loop terms.
- Accuracy achieved (probe, `eval.metrics.compute_metrics_torch`):
  - bf16, PCC 0.9999985–0.9999986, rel RMS 0.0017: 1024³ ta and tb (R1a); deep-K 8192 ta + bias (helper Interm walk); tb + bias (raw walk with transpose).
  - bf8b × bf8b, (2, 384, 256) ta: PCC 0.99997, RMS 0.0082.
  - fp32 A, (1, 256, 64) ta: PCC 0.99999993, RMS 0.0005.
  - Every golden / unit tolerance holds.
- Golden test progress:
  - Targeted slice: every activation=none `transpose=a|b` cell and every dram_sharded × batched cell (180). Result: 90 passed, 72 skipped (dram_sharded × transpose INVALID), 18 xfailed (the permanent `{fp32, fp32_dest_acc_en=False}` EXCLUSION), 0 failed.
  - Regression: `test_regression.py` + all 22 `test_op_loose` passed (41 / 41).
  - The transpose × activation cells unlock with Refinement 2.
- Perf (no regression, measured): all 22 LOOSE_CASES under `--profile` against a same-session Phase 0 baseline (stash, then re-measure). Every cell is within noise: worst +2.1% (decode out_proj, 11.5 → 11.7 µs); PERF FOCUS 1 72.0 → 72.4, PERF FOCUS 2 29.5 → 29.5. Transposes are not a perf target. Untransposed kernels compile byte-identical except R4's batch term (one branch per B K-block issue).
- Issues encountered:
  - The planner puts transpose_b prefill128 (B stored (N, K), bfp4, A in L1) on R1a over 44 cores, because a stored (N, K) B has no bank runs. A transposed B costs that shape its bank-local split; transposes are not a perf target, so this was recorded rather than pinned.
  - A tt-probe stalled once behind another agent's device lock (no fault in the op).
- Tests added:
  - `test_g1_linear.py::test_transpose_regimes` (19 cases): R1a, R1b-bank, flat R1b (decode32 / M = 1), R1e, deep-K raw / helper walks, bias on both walks, R1d, m_non_aligned (incl. folded batches), fp32 A / B, 16-bit DEST.
  - `test_g1_linear.py::test_dram_sharded_batched_weight` (4 cases, incl. bias and the golden shape).
  - `test_g1_linear_regimes.py::test_transpose_regime` (7 plan pins: transpose_a keeps R1b-bank; transpose_b falls to flat R1b / R1a; R1e both ways).
  - Probe `tests/ttnn/unit_tests/operations/g1_linear/probes/probe_001.py` (accuracy numbers).
  - `test_g1_linear.py` total: 132 / 132 passed.

## Refinement 2 — Fused activations: relu, silu, gelu (with and without bias)
- Date: 2026-11-27
- What was done:
  - **SUPPORTED.** `activation` now lists `none`, `relu`, `silu` and `gelu`. Both the `activation=` string / `UnaryWithParam` form and `program_config.fused_activation` reach it through the existing `canonical_activation`; `UnaryWithParam(GELU)` without a 0.0 parameter stays `gelu_approx`, which is outside TARGET.
  - **Host.** `ACTIVATIONS = {none: 0, relu: 1, silu: 2, gelu: 3}`. The `NONE_RAW_WALK` gate no longer requires `activation == "none"`, so a no-bias activation takes whichever walk `none` would.
  - **Compute** (`g1_linear_compute.cpp`, one kernel for every regime incl. R4). `PackAct` = `SiluActivation` / `GeluActivation<0>` (exact erf) / `NoneActivation`. `ActivationInitHelper<…>::init()` runs once after `compute_kernel_hw_startup`. Every activation runs on the accumulated block's final pack, never on a partial and never in a second pass:
    - bias: `add_bias_bcast_rows<RowBroadcast, TileRowMajor, NoPostBias, PackAct>`; relu keeps the PACK_RELU arm/disarm around it.
    - no bias, helper walk: `OutWithRelu` + `DisarmReluAfterLast` (a `PostKBlockFn`), or `Out` + `Activation = PackAct`. The helper arms PACK_RELU at the last K-block and never disarms it, so without the disarm the next block's / batch's spills would be clamped. Under transpose_a, `TransposeActKBlock` runs after the arm, so it disarms around its transpose packs and re-arms afterwards (A is never clamped).
    - no bias, raw walk (`kw::matmul_accumulate_interm<…, stream_out, transpose_in1, Activation, out_relu>`): the streamed identity copy of the last K-block is the final pack. `copy_tiles<batch, Activation>` swaps `tile_regs_wait` for `apply_activation_from_pack`, and `out_relu` arms PACK_RELU only around each row group's copy (disarmed before the walk's next partial pack). A `static_assert` keeps the Interm (`stream_out == false`) walk activation-free.
  - `activation == none` compiles the same instantiations as before (every new template argument defaults to the old behaviour), so no LOOSE_CASE kernel changed.
  - Reused: the helper Out walk, the raw streamed walk, the bias helper, the existing relu-with-bias arm, `canonical_activation`. Added: the `PackAct` alias, the boot init, the PostKBlock disarm, and the `Activation` / `out_relu` template slots on the raw walk's copy. No CB, kernel file or descriptor branch was added.
- Accuracy achieved (probe_003, bf16 × bfp8, HiFi2, fp32 DEST, raw walk): relative RMS 0.0047 (relu), 0.0054 (silu), 0.0053 (gelu), against 0.0047 for none, on [1024×3072×3072, 4096×3072×3072, 512×5120×8192, 2048×3072×12288]. Every golden tolerance holds.
- Golden test progress: all 1512 activation ∈ {relu, silu, gelu} cells were run: 1080 passed, 216 skipped (INVALID: dram_sharded × transpose), 216 xfailed (only the permanent `{fp32, fp32_dest_acc_en=False}` EXCLUSION), 0 failed, 0 XPASS.
  - Regression: `test_g1_linear.py` (132), `test_regression.py`, and all of `test_translated.py` (incl. `test_linear_with_compound_activation`, `test_linear_fused_activation_numerical_stability`, `test_linear_by_passing_in_1D_systolic_array_program_config`, 34 activation cases): 315 passed, 17 pre-existing skips (Wormhole shapes, in1 CB over L1), 0 failed.
- Perf (verifier note "build it performantly"). The activation is fused into the raw walk rather than falling back to the helper. Measured with `test_g1_linear_act_perf.py` under `--profile`, 4096×3072×3072, bf16 × bfp8, HiFi2, 110 cores, device kernel ns:

  | act | raw walk (fused copy) | helper Out walk |
  |---|---|---|
  | none | 341.8 µs | 360.7 µs |
  | relu | 341.3 µs | 359.1 µs |
  | silu | 434.6 µs | 429.3 µs |
  | gelu | 543.7 µs | 538.9 µs |

  - relu is free, and the raw walk keeps its 5% win.
  - silu / gelu cost about 93 / 200 µs on either walk; the raw-vs-helper gap there (~1%) is noise. **The bottleneck is the packer-thread SFPU payload**, about 0.8 / 1.8 µs per output tile. Exact-erf GELU on fp32 DEST is a degree-16 rational plus a reciprocal per element; the MUST rule forbids the approximation. It only overlaps the math thread during the last K-block, because DEST has two halves and the packer can lag by at most one subblock.
  - **Next lever (not taken; scheme change, out of this generality refinement's scope):** defer block i's activated copy-out from `cb_partials` into block i+1's K-walk, one row group per K-block pass. The SFPU work (~2.4k cycles per tile for gelu) would then hide behind the matmul (~3.4k cycles per tile at K = 96 tiles). Cost: a second `cb_partials` block in L1 (ledger row) and a tail on the core's last block.
- Issues encountered: the helper `OutWithRelu` never disarms PACK_RELU and arms it before the `PreKBlockFn`. Both are handled in-kernel as described above (no helper change).
- Tests added: `tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_act_perf.py` (raw vs helper walk × none / relu / silu / gelu, profiler probe with an RMS sanity check); probe `probes/probe_003.py` (raw-walk activation accuracy on four compute-bound shapes).

## Refinement 3 — Speed up PERF FOCUS 1 (Qwen3.8 prefill MLP gate_up, 128 tokens, A in L1): block / ring knobs
- Date: 2026-11-27
- What was done:
  - **Breakdown first** (`/perf-measure`: ablations via `ABLATE_DEFINES`, per-core zone maps). Focus 128×5120×8704 (bf16 × bfp4, LoFi, fp32 DEST, A L1), R1b-bank, 110 cores, 5 K-blocks of 32, depth-4 rings: full 73.0 µs; compute stubbed 64.0; B stubbed 42.5; A stubbed 73.2; B alone 64.8; A alone 40.5; everything stubbed 15.8. The B stream binds (floor 54.4 µs).
    - Per-core zones: the A rounds landed uniformly at 45.5 µs, so the median core ended its matmul at 51 µs. The wall is set by fill-row stragglers (logical row 5): their B ended 56–60 µs and their matmul 65–73 µs.
    - A straggler's first B K-block (69 KB) took 36 µs; its later K-blocks took 2.5–6 µs once the fast cores were done. This is starvation, not a bank limit: each bank's members ended between 20 and 58 µs.
    - Inside a home row, a core's B end is monotone in its NoC0 read request's +x hops around the row ring to the bank's DRAM column (bank 1: 51 … 23 µs for 16 … 2 hops). The core nearest the DRAM column (the "optimal reader") is the request-farthest.
  - **Lever taken — A-ring depth on A-heavy, B-bound bank walks** (`ACT_STREAM_HEAVY_A_DEPTH = 3`, `act_heavy`, applied in `choose_blocking`):
    - The bank split runs its unchanged blocking (same K-walk, same output block) on depth-3 rings instead of `ACT_STREAM_DEPTH = 4`.
    - Gated on two conditions:
      - A round per K tile ≥ `ACT_STREAM_HEAVY_A_RATIO` (2) × the core's own B per K tile;
      - B bytes ≥ `ACT_STREAM_HEAVY_A_B_BOUND` (1.5) × A bytes × `BANK_LOCAL_INJECTOR_COST` (the split model's injector price).
    - Mechanism: the shallower A ring throttles the A rounds' early burst and the fast cores' B run-ahead, so the starved fill-row cores get their bank share. At the same 5×32 K-walk, depth 4 → 3 measured 73.0 → 68.1 µs.
  - **Measured and parked** (correct, byte-identical defaults, kept as live knobs):
    - `ACT_STREAM_WEIGHT_DEPTH`, the B ring's own depth: (4,2) 72.8, (4,3) 72.0, (3,4) 71.1 µs.
    - `ACT_STREAM_BLOCK_K_MAX`, an R1b K-block cap: at depth 3, 32 / 27 / 20 gave 68.1 / 66.8 / 69.1 µs.
    - `ACT_STREAM_K_FRONT_LOAD`, a short last K-block with the same rounds: depth 3 70.0 / 70.3 µs, depth 4 74.0 µs.
    - Re-solving `block_k` for the L1 the shallow ring frees (4×40): flat on the focus, but M = 64 gate_up went to 2 K-blocks (69 → 82 µs) and FLUX.2 linear_2 to 3 (175 → 201 µs). So the blocking is held fixed.
    - `BANK_LOCAL_REQ_AWARE`, request-hop-aware "row" placement with letters s / f / r: "srf" 97.0, "s" (shared home row) 76.7, "f" (fill choice) 87.8, "r" (run lengths) 67.7 / 69.6 µs.
  - **Other levers measured, no change:**
    - `ACT_STREAM_INJECTORS` 1 / 2: flat.
    - `ACT_STREAM_AHEAD` 1 / 3: flat.
    - Depth 2: 67.1 µs.
    - `BANK_LOCAL_ROW_FILL = False`: 106 µs on 68 cores.
    - `BLOCK_K_FLOOR` does not bind on the focus: its K-block is 32–40, above any floor.
  - **Reused / Added.**
    - Reused: R1b-bank kernels unchanged, the existing ring-depth plumbing (`Blocking.depth_*` → CB sizes and CT args), the `_choose_blocking` solve, the split-cost prices.
    - Added: host knobs and their predicate only (`act_heavy`, the HEAVY_A branch in `choose_blocking`, the parked K-split / B-depth / placement knobs). No kernel, CB or descriptor-branch change.
- Accuracy achieved: PCC 0.999993, relative RMS 0.0049 on the focus. It is bit-identical in K order, because the blocking is unchanged. The same holds on every M = 128 prefill shape [128×{5120×8704, 5120×4160, 1536×5120, 4352×5120, 5120×3584} bf16 × bfp4 LoFi, A L1 / DRAM]. The bench gate is `LOW_FIDELITY_TOLERANCES[(bf16, True)]`.
- Golden test progress:
  - Targeted slice: 713 passed, 112 xfailed (permanent EXCLUSIONS). The slice covers every loose case, `test_regression.py`, every interleaved bfp4 cell and the interleaved bf8b bias cells.
  - Unit dir: 191 passed.
- Perf (device µs, base → after, one fresh run each; repeated 3–5× where noted; roofline 59.2):
  - **Focus, gate_up A L1:** 72.7 / 72.9 / 72.5 / 73.0 / 71.7 → 67.3 / 69.5 / 67.9 / 66.9 (median 72.7 → 67.6, −7 %). Stock is 105.4.
  - gate_up A in DRAM: 73.1 / 73.6 / 75.6 → 70.8 / 70.4 / 68.6 / 69.7 (−6 %).
  - 256×6144×9216 bf8b: 159.8 / 157.5 / 159.7 → 145.3 / 156.7 / 151.6 / 151.6 (−5 %).
  - Same depth-3 plan, flat: 32×15360×3072 (126–127 → 126–127); 64×5120×8704 (68.3–69 → 68–71).
  - Plans byte-identical (gate refuses), within noise:
    - in_proj 128×5120×4160 (B = 1.0×A): 48–51.
    - down: 41–43.
    - qkvg: 45–47.
    - out_proj / o_proj (depth 2): 19–20.
    - 256 / 512 × 5120×8704: 86 / 175.
    - FLUX.2 linear_2 1×6144×6144 fp32 / bf16: 173–175.
  - Measured, not taken: ungated depth 3 regressed in_proj (+10 %), 256 / 512 gate_up (+6 %) and FLUX.2 linear_2 bf16 (+14 % with the re-solve).
  - Guard:
    - A plan diff (knob on / off) over 102 shapes, M 1…2048 across the Qwen / FLUX K×N set and bfp4 / bf8b, shows only `depth_act` / `depth_weight` changes on bank-split R1b walks. Every other regime (R1, R1a, R1a split, R1b flat, R1d, R1e, R4) has a byte-identical plan by construction: the branch requires `placement == "bank"`, and the descriptor and kernels are unchanged.
- **What binds now** (depth-3 zone maps):
  - Two near-equal limits:
    - The A rounds land at ~52.8 µs; the median core then needs ~6.8 µs of compute for the last K-block, ending about 60 µs.
    - Fill-row stragglers end B at ~57 µs and compute at ~66 µs.
  - Remaining headroom against the 59.2 roofline, ≈ 8 µs:
    - the stragglers' B starvation (the bank share of request-far cores);
    - the compute and output tail after the last B / A delivery.
  - Next levers: Refinement 5's tail overlap / A-round restructure. Fill-core fairness has to come from something other than placement, which measured worse here. Candidates: pacing the fast cores' B requests, or sourcing the request-far cores' B on the other NoC. Neither is a block / ring knob.
- Issues encountered:
  - Run-to-run spread on the focus is ±1.5 µs (arbitration). Every decision used ≥ 3 alternating reps.
  - `run_safe_pytest.sh --profile` with a multi-word `-k` through the warm server sometimes produced no CSV, so the bench passes node IDs.
- Tests added: `tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_r3_bench.py`.
  - The M = 128 prefill family (A L1 / DRAM), FLUX.2 linear_2 fp32 / bf16 and five other bank-split walks, each with a correctness gate. A `G1_KNOBS` env override sets descriptor knobs per run. `G1_LAYOUT` prints the bank layout.
  - `test_heavy_a_ring_plan` pins the depth-3 rings on gate_up, the depth-4 rings on in_proj, and the unchanged blocking.
  - Probes `probes/probe_004.py` (bank layout / coordinates) and `probe_005.py` (plan diff with the knob on / off).

## Refinement 4 — Speed up PERF FOCUS 2 (Qwen3.8 decode MLP down, dram_sharded)
- Date: 2026-11-27
- What was done:
  - **Breakdown first** (`/perf-measure`). The new bench `test_g1_linear_r4_bench.py` covers the 10 decode cases, with
    `G1_KNOBS` overrides. Per-core zone timelines come from `profile_log_device.csv` (`rd_ds_kblock`, `cmp_matmul`,
    `wr_ds_round`, `wr_write`).
    - Down (1×4352×5120, C = 4, `cw = 5`, 8 K-blocks of 17) measured 29.25 µs:
      - compute stubbed 27.4;
      - B stubbed 18.7;
      - A rounds stubbed 29.1;
      - B alone 27.1–27.8;
      - compute alone 17.4;
      - everything stubbed 6.8.
    - **The seed's "compute and A rounds set the floor" is wrong.** The A rounds are off the critical path. The B
      bank stream delivers 1.57 MB per bank in ~25.5 µs (~96 % of the 64 GB/s bank peak) and ends at ~26.2 µs. Then
      `cmp_matmul` ends ~2.5 µs later on every core, and the write takes another 0.3 µs.
    - The 2.5 µs is one whole K-block of compute plus finalize. Compute-only zones show ~1.95 µs per 17 × 5 K-block:
      `cw = 5` forces 1 × 1 subblocks under the 4-tile fp32 DEST, and the helper walk reloads the partials on the
      last K-block.
  - **Lever 1 — raw bias-free walk on R4** (`DS_NONE_RAW_WALK`, `GM_NONE_RAW_WALK` on the R4 compute). This is the
    R1-family raw K-walk with the last K-block's copy streamed. Tail 2.5 → 2.0 µs; down 29.25 → 28.6.
  - **Lever 2 — K tail split** (`DS_K_TAIL = 2`, new `GM_K_TAIL` in `kernels/g1_linear_kschedule.hpp`). This is the
    mirror of the head ramp: the schedule's last delivery is cut into t pieces, wider ones first. R4 now addresses
    every K-block through the schedule:
    - the reader's B ring (`ds_total = … · KS::n`, `k0` / `kv` from `KS`);
    - the A rounds (`g1_ds::ActKBlocks<…, KS>`: round = `k0 / shard_k`, source = `k0 % shard_k`, bytes = `kv` tiles
      when `block_m == 1`), on the writer, on `send_only` and on the reader-side rounds;
    - the compute walks (already `KS`-driven).
    Every piece occupies one nominal slot, and its valid tiles are a prefix.
  - **Lever 2's twin — A ring depth** (`DS_TAIL_DEPTH_ACT = 3`, `ds_ring_depths()`, which replaces `ds_weight_depth()`
    and sizes both R4 rings).
    - At depth 2 the split was flat (28.7): the tail's extra A round lands after the stream, at 26.2 / 27.2 µs. Each
      round is a handshake over all 32 workers, so round d waits for the slowest worker to consume K-block d − 2.
    - Depth 3 lets it land early.
  - **Gate** (`ds_tail_bound`, `DS_TAIL_MIN_CYCLES = 1500`): the last K-block's predicted compute, using the
    existing `tile_k_cycles` model.
    - On short K-blocks, the extra round costs more than it saves: out_proj (420 cycles) went 11.2 → 11.9 µs with
      the split, and the raw walk alone measured +1 % on out_proj and qkvg.
    - All three levers apply only to tail-bound walks: down, in_proj, the LM head and the LM last chunk. Ungated
      walks keep the Refinement 17 plan.
  - **Reused / Added.**
    - Reused: the R4 descriptor, the B ring, the A-round helper, the compute kernel's raw walk and `KS` plumbing, and
      `tile_k_cycles`.
    - Added: `GM_K_TAIL` (schedule), the `KS` parameter on `ActKBlocks`, the knobs `DS_TAIL_MIN_CYCLES` /
      `DS_NONE_RAW_WALK` / `DS_K_TAIL` / `DS_TAIL_DEPTH_ACT`, and `ds_tail_bound` / `ds_k_tail` / `ds_ring_depths`.
    - No new CB, kernel file or descriptor branch.
  - **Measured, not taken** (all knobs live):
    - `DS_CORES_PER_BANK = 7` (`cw = 3`, 1 × 3 subblocks): 28.35 alone, and ties with the levers (28.0). C = 5 gave
      29.5–30.5, C = 10 31–32, C = 3 30.3.
    - Tail 3 / 4 pieces: 28.1–28.5 on down, ±1.3 % on the LM head.
    - `DS_B_AHEAD = 2` / `DS_DEPTH_WEIGHT = 3`: flat to worse.
    - `DS_COMPUTE_SHARE = 0.5` (→ C = 5): 29.35.
    - `DS_PLACEMENT = "near"`: 32.9.
    - Two A shards per round: moot, since the A rounds are off the critical path.
- Accuracy achieved: PCC 0.999993, relative RMS 0.0048–0.0051 on all 10 decode cases at LoFi / fp32 DEST
  ([1, 32] × 4352×5120, 5120×{4608, 3584, 9216, 16384, 12928}, [1, 16] × 1536×5120).
- Perf (device µs, medians of 3–6 fresh runs, old walk → new default; roofline in brackets):

  | Case | Old walk | New default | Change | Roofline |
  |---|---|---|---|---|
  | down 1×4352×5120 (PERF FOCUS 2) and its batch-32 twin | 29.28 | 28.00 | −4.4 % | 27.2 |
  | LM head 1×5120×16384 | 106.1 | 98.4 | −7.3 % | 102.4 |
  | LM last chunk 1×5120×12928 | 83.1 | 80.6 | −2.9 % | 80.8 |
  | in_proj 1×5120×4608 | 30.2 | 29.7 | −1.7 % | 28.8 |
  | out_proj 1×1536×5120, plus batch 16 | 11.31 | 11.28 | flat | 9.6 |
  | qkvg 1×5120×3584 | 24.1 | 24.0 | flat | 22.4 |
  | gate_up 1×5120×9216, plus batch 32 | 55.9 | 56.0 | flat | 57.6 |

  - Interleaved guard (R1b-bank / R1b), unchanged: PERF FOCUS 1 67.3 / 68.3 (Refinement 3: 67.6), prefill
    out_proj 20.2 / 19.9, FLUX linear_2 bf16 175.5 / 176.1.
  - What binds now on down: the B stream (B alone 26.9–27.7 µs, ending at ~26.2), then ~1.1 µs of last-piece compute
    and ~0.4 µs of output write.
- Golden test progress:
  - `test_golden.py -k "dram_sharded or loose"`: 622 passed, 120 xfailed (the permanent EXCLUSIONS), 0 failed.
  - `test_regression.py`: 19 / 19.
  - Unit `test_g1_linear.py` + `test_g1_linear_regimes.py`: 166 / 166.
- Issues encountered: the device profiler intermittently drops op rows on multi-case `--profile` runs. The bench
  summary keys rows by their input shapes, and decisions used medians of ≥ 3 runs.
- Tests added:
  - `test_g1_linear.py::test_dram_sharded_k_tail`: tail 2 / 3 forced through `DS_TAIL_MIN_CYCLES = 0`, on M = 1,
    M = 32 + bias bf8b, C = 1 in place, the padded last bank, a requested output spec, 10 A cores and a batched
    weight + bias.
  - `test_g1_linear_r4_bench.py`: the 10-case decode bench, plus `test_tail_plan`, which pins the gate (down and LM
    head tail-bound; out_proj and gate_up not).

## Refinement 5 — Speed up PERF FOCUS 1 (prefill gate_up, A in L1): tail overlap / A-round restructure
- Date: 2026-11-27
- What was done:
  - **Breakdown first** (per-core zone maps, `agent_logs/r5/{zones,seq,banks}.py`). Focus 128×5120×8704 bf16 × bfp4, LoFi, fp32 DEST, A L1, R1b-bank, 110 cores, 5 K-blocks of 32, depth-3 rings: 67.3 µs.
    - The A rounds landed on every core at 9.4 / 15.6 / 22.7 / **45.1 / 55.7** µs. The median core then needed 5.7 µs for its last K-block (61.4); the output write tail was only ~0.3 µs.
    - Rounds 3 and 4 waited on acks. At depth 3, round r needs every core to have consumed K-block r − 3. The slowest consumers were fill cores of banks 0 / 4 on logical row 8, one row above those banks' home row 9: their NoC0 responses wrap the whole +y seam (11 column hops). Their first 55 KB K-block landed at 35 µs, against ~10 µs for home-row cores.
    - Each bank's stream ended at 50.6–54.5 µs, at the bank floor. The fill-row members got their B last, in a burst, which left them 2 K-blocks of compute after it (stragglers at 64–67 µs).
  - **Tail overlap (`nb_n = 2`): not built.** Its premise (a ≈5 µs output write after the last B K-block) is false: `wr_write` ends ~0.3 µs after `cmp_matmul`. The second A sweep it needs costs 5 more rounds of ~5.8 µs multicast (each 256 KB round sends at ~44 GB/s), which by itself exceeds the B floor.
  - **Lever taken: the A-round participants' placement** (`g1_linear_program_descriptor.py`):
    - `BANK_LOCAL_REQ_AWARE = "p"` (new default letter) replaces Manhattan distance with the NoC0 response path's torus hops from the bank's home, `(x − hx) mod W + (y − hy) mod H` (NoC0 runs +x, then +y). It is used in the shared home row's deal, the fill choice and the run order. A core one row above a home row is now the farthest choice, not the nearest, and a shared row's cores west of a bank's DRAM column go to the other bank.
    - `BANK_LOCAL_FILL_MIN = "auto"`: `bank_layout(fill="min")` adds fill cores only while they lower the busiest core's units; the rest idle. This applies when the busiest core carries more than one unit (`bank_fill_min`). With one unit per core the full pool already gives every unit to a near core: 32×15360×3072 measured 114 µs with the full pool vs 122 with min.
    - `bank_core_columns` and the descriptor use the gated fill. `bank_candidates` keeps the full fill, so `core_n_tiles` (the busiest core) is unchanged by construction.
    - Focus layout: 96 of 110 cores work, busiest core 3 columns as before. The last A round lands at 46.8 µs and the median core ends at 52.5 µs.
  - **Writer (A rounds): the rotating injector retries its next turn's start on every poll of the data flag** (`try_start_turn()` when `cur_left == 0`). Before, a turn whose slots freed during the wait started only after the round landed, as a blocking issue in front of the send: round 4 had 45.2–48.7 µs of `wr_a_issue`. Correct, but measured flat (focus 67.8 vs 67.3 on the old layout; family within noise on the new one), because the send then waits on the acks instead. Kept.
  - **Parked: B request pacing** (`BANK_B_PACE`, reader `GM_B_PACE`, zone `rd_pace`, default False, compiled out).
    - Mechanism: K-block kb's B reads are issued no earlier than kb × period on the wall clock. The period is a fixed int, "home/fill" per core class, or "auto" (one busiest-bank K-block per `BANK_B_PACE_BYTES_PER_CYCLE`, home rows of one bank only). Each distinct period is its own reader kernel (role-group key).
    - On the old layout, home rows at 11000–12000 cycles moved the median core 61.4 → 55 µs, but not the wall: the seam-wrapping fill row still bound, 66.6–68 µs over 5 alternating reps.
    - With the new layout it costs +1.5 µs (60.2 vs 58.6), because the paced cores' bank is never the late one any more.
    - Bit-identical output (`test_bank_pace_correct`).
  - **Reused / Added.**
    - Reused: `bank_layout`'s "row" placement and fill loop, `bank_classes`, the R1b reader's K-walk, and the writer's rotating-injector loop.
    - Added: the "p" ranking (`near_key`), the "min" fill mode (`fill=` parameter), `bank_fill_min` / `bank_fill` / `bank_b_pace`, the `GM_B_PACE` reader define, and the per-poll turn start.
    - No new CB, kernel file or descriptor branch. The DRAM crossings are unchanged (`l1_ledger.md`).
- Accuracy achieved: PCC 0.999993, relative RMS 0.0049 on the focus and the whole M = 128 family [128×{5120×8704, 5120×4160, 1536×5120, 4352×5120, 5120×3584}, A L1 / DRAM]. FLUX.2 linear_2 fp32 / bf16: 0.999994 / 0.0067 / 0.0047. The bank family's other shapes: 0.999903 – 0.999993. Output is bit-identical to before (same blocking and K order; only the column-to-core map moved).
- Perf (device µs; base = the old placement and full fill in the same session, 2 runs; new = defaults, 3 runs):

  | Case | Base | New | Change |
  |---|---|---|---|
  | **gate_up 128×5120×8704, A L1 (PERF FOCUS 1)** | 67.2–68.7 | 57.7–58.0 | −14 % (roofline 59.2, stock 105.4) |
  | gate_up, A in DRAM | 69.8–72.2 | 60.0–61.9 | −13 % |
  | down 128×4352×5120, L1 / DRAM | 40.7 / 43.2 | 36.3 / 37.0 | −11 / −14 % |
  | qkvg 128×5120×3584 | 46.7 | 41.5 | −11 % |
  | in_proj 128×5120×4160 | 49.0–50.4 | 48.5–50.2 | flat |
  | out_proj / o_proj 128×1536×5120 | 20.1 / 19.3 | 19.8 / 19.0 | flat |
  | FLUX.2 linear_2 1×6144×6144 fp32 / bf16 | 170–174 / 176–178 | 156–157 / 156 | −9 / −11 % |
  | 32×15360×3072 | 126.4 | 114.4 | −10 % |
  | 64×5120×8704 | 68.1 | 59.5–60.2 | −12 % |
  | 256×5120×8704 / 512×5120×8704 | 88.5 / 179 | 87.1 / 177–179 | flat |
  | 256×6144×9216 bf8b | 153–156 | 140.5–144 | −8 % |

  - Every other regime (R1, R1a, R1a split, R1b flat, R1d, R1e, R4) is untouched by construction:
    - the layout knobs act on `placement == "bank"` only;
    - `GM_B_PACE` is 0, so it is compiled out;
    - the writer change sits in the rotating-injector loop, which only the bank split runs.
- **What binds now:** the last bank member's B ends at ~52.8 µs, plus its last K-block of compute (5.7 µs, wall ~58.5).
  - Next: an R1b K tail split (`GM_K_TAIL`, as on R4), so the compute after the last B is a ~2.9 µs piece.
  - Not tried: the writer's rotating-injector A reads address K-blocks by `num_k_blocks`, not through `KS`.
- Golden test progress:
  - `test_golden.py -k "test_op_loose or bfloat4_b"`: 502 passed, 96 xfailed (the permanent EXCLUSIONS), 0 failed.
  - `test_regression.py`: 19 / 19.
  - Unit `test_g1_linear.py` + `test_g1_linear_regimes.py`: 166 / 166.
- Issues encountered:
  - Run-to-run spread on the focus is ±1.5–2 µs, so every decision used alternating repeats. The first pacing numbers (64.6 / 65.3 µs) were lucky draws and did not survive 5-rep medians.
  - Multi-case `--profile` runs sometimes crash `tracy-capture` or drop rows; those runs were re-run.
- Tests added:
  - `tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_r5_bank_layout.py`.
    - `test_bank_fill_plan`: min fill on gate_up, the full pool on 32×15360×3072; the same busiest core and units, fewer working cores; no working core one row above its home.
    - `test_bank_pace_correct`: unpaced / home-paced / all-paced give the same bits.
  - The r3 bench's `G1_LAYOUT` print now shows the gated layout.

## Perf 1 — perf tournament round 1 (PERF FOCUS 1: Qwen3.8 prefill gate_up, 128 tokens, A in L1)
- Date: 2026-11-27
- Focus (exact config, all in `SUPPORTED`): A (1,128,5120) bf16 L1 interleaved × B (5120,8704) bfp4_b DRAM → bf16 DRAM, LoFi, fp32_dest_acc_en=True, no bias / activation. Plan: R1b-bank, 110 cores (96 work), block 4×3×32, 5 K-blocks, sb 1×3, depth-3 rings, helper `matmul_block<Out>` walk. Roofline 59.2 µs, stock 105.4 µs.

### Measured breakdown (one fresh run per variant, µs)
- Full 57.66.
- Cumulative ablation (`ABLATE_DEFINES`):
  - compute stubbed 57.9;
  - A send stubbed 61.0 (slower: the A rounds' throttling keeps the bank B share fair);
  - B stubbed 45.3;
  - B alone 58.3;
  - A alone 42.6;
  - compute alone 33.2;
  - everything stubbed 24.2 (the five A-round handshakes alone take ~18 µs, ~3.6 µs per round, including the injector's 256 KB L1 read).
- Probes:
  - A ring depth 4: 61.4. Round 4 lands at 36 µs, but B fairness collapses (B max 55 µs).
  - Raw stream walk forced: 58.7.
- Zones (new permanent `cmp_wait_tail` / `cmp_kb_tail` in the raw walks; existing `rd_*` / `wr_a_*` / `cmp_*` / `wr_*`):
  - B's last K-block lands at median 43.8, max 50.5 (the B stream at ~97 % of DRAM peak).
  - A round 4 lands at 49.0 on every core. It waits for the round-4 injector's own depth-3 slot (free at 43.6), then ~4.8 µs of send.
  - Compute per 4×3×32 K-block is 4.68 µs = 16.45 cycles/tile-K, the LoFi FPU floor. The last K-block is 5.86 µs (finalize), plus a 0.35 µs output tail.
- **Ranked bottleneck:**
  1. The tail after the last delivery: a whole K-block of compute plus the finalize, on top of max(A round 4 at ≈49, late-core B at ≈50–52).
  2. The last A round's latency: the slot gate plus a 256 KB non-posted multicast.
  - Roofline-gated out: the B stream (≈97 % of DRAM peak) and the matmul (≈97 % of FPU peak).

### Portfolio (3 experiments, one perf-part-optimizer each)

| Idea | Verdict | Focus before → after (µs) | Domain |
|---|---|---|---|
| `bank_k_tail_split`: cut the last K delivery into pieces (B ring + compute through `KS`). (b) A rounds whole, the tail pieces read the one A slot; (a) the A round split too | **WIN (marginal)** for (b) | fork 58.86 → 57.37 (2 pieces), 57.25 (3 pieces); (a) 58.17 flat | every R1b A-stream walk; m32 −3.6 %. Measured regression on 2-slot B rings (out_proj +6.8 %, o_proj +5.7 %); transpose_a / residency inexpressible |
| `last_kblock_finalize`: reload the fp32 partials into DEST raw, without leaving matmul mode, and prefetch subblock (0,0) before the last wait (`kw::matmul_reload_out`) | **WIN**, bit-identical to the helper | fork 58.35 → 57.54. Isolated last K-block + finalize over pure math: helper +1202 ns, stream +1141, reload_direct_pf +667 (DM-bound) | every `kwalk_expressible` multi-K-block bias-free walk; R4 flat. UnpackToDestFp32 variant (stream numerics) +0.6 µs, not taken |
| `a_round_latency`: posted multicast payload for the rotating injectors (`gm_tx::PostedSender`) | **WIN (narrow)**: focus flat | fork 57.94 → 57.91. Isolated round 4.83 → 3.84 µs | down_l1 −6 %, qkvg −5 %, m256 gate_up −3.7 %, down_dram −2.9 %. Two-NoC split BLOCKED (hangs: NoC0 is the reader's under dedicated-NoC mode). Least-loaded injector placement REGRESSION (60.3–60.8) |

Side finding (`last_kblock_finalize`): silu / gelu on the final pack are bound by the packer-thread SFPU, +11.9 / +23.2 µs over the floor on this block (whole-op silu 68.9 vs 58.3 µs). This is the bigger lever for activation cells.

### Graduated (all three; they do not conflict, and they compose)
1. **Raw partials reload for the last K-block** (`kw::matmul_reload_out`, `g1_linear_kwalk.hpp`; compute `reload_walk`).
   - It is the one path for every bias-free multi-K-block walk that took the helper `matmul_block<Out>` walk. That helper branch now serves only the walks the raw walk cannot express.
   - Carve-outs:
     - (correctness / precision) the streamed raw walk (`none_raw_walk`) keeps its exact fp32-partials copy. The SrcA reload drops partial mantissa bits there (16-bit DEST rel RMS 0.0070 → 0.0103), a precision trade this op does not make.
     - (inexpressible) `kwalk_expressible` false (transpose_a, residency, multi-column column walk), block_batches > 1, and one-K-block walks keep the helper.
   - It carries the tail split's in0 / post hooks and the new tail zones.
2. **K tail split, A rounds whole** (`GM_K_TAIL` + `GM_A_WHOLE_TAIL`; host `bank_k_tail`, `BANK_K_TAIL = 2`).
   - It covers every R1b A-stream walk (mode 2), bank-local **and flat**. The subagent's `placement == "bank"` allow-list was removed: untested is not excluded, and golden covers the flat R1b transpose_b cells.
   - The writer pushes `tail − 1` phantom slots after each block's last round. The compute reads every piece out of the one A slot (`TailAIn0` / `TailAPost`, raw CB read pointer).
   - Carve-outs:
     - (measured regression) a B ring of < 3 slots: out_proj 19.80 → 21.14, o_proj 18.97 → 20.05.
     - (inexpressible) transpose_a, residency, one K-block.
   - in_proj (128×5120×4160) showed +1.4 / +3.1 % in two family reps. A direct on / off toggle measured 47.5 / 49.7 / 49.8 (off) vs 47.9 / 50.1 (on), which is noise, so in_proj keeps the unified path.
3. **Posted A-round payload** (`kernels/g1_linear_tx_posted.hpp`, writer rotating `wr_a_send`).
   - It is unconditional on every rotating-injector walk; the subagent's `ACT_STREAM_POSTED` knob and its fallback were removed.
   - Carve-out (inexpressible): a multi-rectangle receiver set gets no `GM_TX_*` defines and keeps the helper send (`PostedSender` multicasts one rectangle).
   - The fixed single-injector R1b path, the R4 A rounds and the R1a lines are on other sender configs and still use the helper (not expressed yet; see Helper bypasses).

### Whole op (device µs; alternating HEAD vs graduated runs in one session, profiler CSV)
- **Focus gate_up_l1:**
  - HEAD 57.91 / 57.99 / 58.00 / 58.0 / 58.8;
  - graduated 56.93 / 56.95 / 57.04 / 56.63 / 56.69 / 56.31 / 57.5 / 56.6;
  - median 58.0 → 56.8, **−2.1 %: inside the 2–3 % noise band, so it is not claimed as a win** (the two sets do not overlap).
  - Timeline: A round 4 lands at 46.5 (was 49.0); median core end 52.1 (was 54.7), latest 55.8 (was 57.1). The tail pieces cost 2.39 + 2.79 µs.
- **Bank family** (2 reps each side, HEAD → graduated):

  | Shape | HEAD | Graduated | Change |
  |---|---|---|---|
  | down_l1 128×4352×5120 | 36.2 / 36.1 | 34.4 / 34.4 | **−4.8 %** |
  | qkvg_dram 128×5120×3584 | 41.5 / 41.8 | 39.2 / 39.3 | **−5.8 %** |
  | down_dram | 36.9 / 37.1 | 35.5 / 35.4 | **−4.2 %** |
  | m64 gate_up | 59.4 / 60.0 | 57.6 / 57.8 | **−3.5 %** |
  | out_proj_l1 | 19.9 / 19.9 | 19.2 / 19.2 | **−3.5 %** (reload walk only; tail gated off) |

  - Within noise: o_proj 19.0 → 18.6–18.7; gate_up_dram 60.0 / 60.2 → 58.9 / 59.4; FLUX.2 linear_2 fp32 156.8 / 157.1 → 155.6 / 155.7; FLUX.2 linear_2 bf16 156.0 / 156.2 → 154.5 / 154.4; m32 114.3 / 115.2 → 112.0 / 111.1; m256 gate_up 87.4 / 86.9 → 86.0 / 85.8; m256 bf8 143.6 / 145.1 → 146.2 / 138.6; m512 177.6 / 179.0 → 178.6 / 178.8; in_proj (see above).
- **Guard set** (`test_g1_linear_perf1_guard.py`, one representative > 32 tiles per non-bank interleaved path, 2 reps):
  - R1a mid-M 1024×2048×4096 bf8b: 96.9 / 98.0 → 92.2 / 92.3, **−5.4 %** (reload walk).
  - Flat: R1a 1024², stock 384×1024², R1e 4096×256×128, R1d batched, R1b flat transpose_b, FLUX.2 linear_1 bf16.
  - Outputs bit-identical on every case (same PCC / RMS).
- **R4 dram_sharded** (`test_g1_linear_r4_bench.py::test_decode`, 10 cases × 2 reps): all flat, bit-identical (down 28.2 / 28.0 → 27.8 / 27.8; LM head 98.6 / 102.0 → 101.6 / 99.1, noise).
- **No measured material regression on any supported cell.**

### Correctness
- Golden `eval/golden_tests/g1_linear/`, all 2238 tests in 9 chunks: test_op 8 × (180 passed, 36 skipped, 36 xfailed); test_op_loose + test_regression + test_translated 205 passed, 17 skipped. **0 failed.** The xfails are the permanent EXCLUSIONS.
- Unit: `test_g1_linear.py` + `test_g1_linear_regimes.py` + `test_g1_linear_r5_bank_layout.py`, 171 passed.
- Focus PCC 0.999993, rel RMS 0.00487 → 0.00489 (the tail split's K-piece order; the reload walk alone is bit-identical).

### What binds now (for round 2)
The late-B cores. Their 4th B K-block lands at ≈45.4 µs and they are compute-bound from there: K-block 3 (4.7 µs), then two tail pieces (2.4 + 2.8 µs). B fairness (which cores get their bank share last) and the per-core compute after a late delivery are the levers left. The A path is no longer the wall: round 4 lands at 46.5.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::matmul_block` (`LastBlockTarget::Out`) | capability | No last-K-block reload mode that keeps the matmul state live: Out reprograms both threads' MOPs, the replay buffer and the address modifiers twice per subblock (copy_init + matmul_block_init) to reload partials. There is also no hook to issue the first subblock's reload before the operand wait. | 36461 (isolated 5-K-block walk, DM-bound; whole op 58350) | 35926 (whole op 57540) | `kernels/g1_linear_kwalk.hpp:453` (`kw::matmul_reload_out`) |
| `compute_kernel_lib::matmul_block` (`In0SourceFn` / input policy) | capability | No per-K-block in0 tile base offset (`In0SourceFn` swaps only the CB id; in0_index always starts at the subblock offset; no twin of `NoIn1BaseOffset`), and no in0 policy that keeps one slot fronted across several K deliveries. The tail pieces therefore write the unpacker's CB read pointer and the writer pushes phantom slots. Suggested: an `In0BaseOffsetFn` plus a retain-across-pieces policy. | 58860 (unsplit walk, fork) | 57370 (fork, 2 pieces) | `kernels/g1_linear_compute.cpp:158` (`TailAIn0` / `TailAPost`) |
| `dataflow_kernel_lib` mcast `SenderPipe::send()` | capability | The payload is always non-posted, so every 16 KB packet collects 109 write acks. There is no `send<Posted>()`, and the pipe's semaphores / args are private, so the bindings are pulled from `SenderPipeType`'s template parameters. A dual-NoC payload split is also not expressible (it would need dynamic-NoC mode on both DM kernels). | 4830 per 256 KB round (isolated) | 3840 | `kernels/g1_linear_writer.cpp:453`, `kernels/g1_linear_tx_posted.hpp:49` |

### Artifacts
- `perf_experiments/{bank_k_tail_split,last_kblock_finalize,a_round_latency}/`: the forks, benches, diffs and scripts. Tests there need `--import-mode=prepend`.
- `tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_perf1_guard.py`.
- Breadcrumbs: `agent_logs/perf-coordinator_breadcrumbs.jsonl`.

## Perf 2 — perf tournament round 2 (PERF FOCUS 1: Qwen3.8 prefill gate_up, 128 tokens, A in L1)
- Date: 2026-11-28
- Focus (exact config, all in `SUPPORTED`): A (1,128,5120) bf16 L1 interleaved × B (5120,8704) bfp4_b DRAM → bf16 DRAM, LoFi, fp32_dest_acc_en=True, no bias / activation. Plan unchanged from Perf 1: R1b-bank, 110 cores (96 work), block 4×3×32, 5 K-blocks + K tail split 2 (A whole), depth-3 rings, raw reload walk, posted A rounds. Roofline 59.2 µs, stock 105.4 µs.

### Measured breakdown (fresh runs after Perf 1, µs)
- Full: 57.39 / 56.83.
- Cumulative ablation (`ABLATE_DEFINES`):
  - compute stubbed: 57.14, **the wall does not move**;
  - B stubbed: 45.19;
  - A send stubbed: 57.80;
  - B alone (compute + A send stubbed): 57.20;
  - A alone (compute + B stubbed): 40.89;
  - compute alone (A send + B stubbed): 33.42;
  - everything stubbed: 24.21.
- Zones, full run (`agent_logs/p2/layout_focus.txt` + `agent_logs/r5/banks.py`):
  - B reads start at 0.39. Each bank's 3.13 MB stream ends at 50.2–52.1, about 97 % of 64 GB/s per bank.
  - **Member B ends within a bank: 27.7 → 52.9.** In each home row they are monotone in NoC0 request hops to the bank's DRAM column; the request-farthest (response-nearest) members end last.
  - Late members: last byte ~50.8, compute end ~56.0 (K-block 3 plus two tail pieces arrive as a burst).
  - Early-B members: A round 4 lands at 45.3, then 5.5 µs of compute, ending at 50.8.
- Zones, B-alone run: bank ends 52.3–55.7 (~89 % of peak), members 11.6 → 55.7. The unthrottled stream is less fair and less efficient.
- **Ranked bottleneck:**
  1. Uneven B delivery inside a bank. Starved request-far members carry a 2–3-K-block backlog past the bank end, so the wall sits ~5.5 µs after the stream (ideal ~3). Removing compute does not help, because the late member is starved, not compute-bound.
  2. Bank stream efficiency (97 % throttled, 89 % unthrottled; ceiling ~49.3 µs).
  - Not binding / gated out: the A chain (45.2 with B stubbed) is not binding; the matmul is at the LoFi FPU floor.

### Portfolio (3 experiments, one perf-part-optimizer each)

| Idea | Verdict | Focus before → after (µs) | Domain |
|---|---|---|---|
| `b_inflight_cap`: each core keeps at most R×C K rows of B outstanding (chunks of R K rows under a C-deep trid ring), streamed across K-block boundaries instead of one 55 KB K-block plus a full barrier | **WIN on the domain; focus flat** | median 56.63 → 56.83 (1×4), 56.14 (4×2); member spread per bank 9.8–20.8 → 0.4–4.2 | every R1b bank walk. in_proj 49.2 → 41.1, m32 109.9 → 88.6, m256 bf8 144.7 → 138, m64 57.6 → 55.7, in_proj / m32 with bias (+gelu) −11 to −20 %. Regressions only at other window sizes on the focus: 16+ rows in flight +3.5–7.6 %, 1×2 +8 % (the bank idles). Bit-identical |
| `late_member_light_units`: give the 2-column units to the predicted-late (request-far) members | **NULL** | median 56.39 → 56.54 (`hreq_spread`); 9 variants, best flat | flat on all 13 bank cells. The compute runs the nominal 4×3×32 block whatever the valid columns, and a late member's arrival is bound by request service (32 requests per K-block at any width). Member *selection* (`drop1`) is a measured regression, +7–8 % |
| `bank_b_forwarder`: one reader per bank streams the contiguous bank region and delivers members in K-lockstep (pull forwarder), plus a no-forwarder lockstep variant (semaphore group barrier) | **NULL** (lockstep: REGRESSION) | isolated bench: direct 55.1, pull 4/4/2 54.6 (noise edge, 313 KB staging per forwarder). Whole-op lockstep 8/4/3: 59.3 / 59.6; 8/8/6: 58.7 / 58.6 | lockstep removes the backlog but delays the B ends by ~1.5–2 µs, and the shared home row (banks 0 / 4) paces worse. Push forwarder 113 µs (issue-bound). Inexpressible: transposed B (no contiguous bank region), FLUX (786 KB staging) |

### Graduated: the capped continuous B stream (`b_inflight_cap`, 1 × 4)
- What changed:
  - `kernels/g1_linear_reader.cpp` (`GM_B_CAP_*`, `b_cap`): the R1b reader issues B in 1-K-row chunks, each under its own transaction id, with at most 4 in flight. It pushes K-block kb as soon as its last chunk retires, while kb + 1 is already on the wire. The end of each K-walk drains and pushes.
  - Host: `B_CAP_ROWS = 1`, `B_CAP_CHUNKS = 4`, attached to every mode-2 reader with `GM_B_CAP_DEPTH = blk.depth_weight`.
- **Domain: every R1b (A-stream) walk, bank-local AND flat.** The subagent built it for the bank-local stream only. The `bank_runs` restriction was removed because untested is not excluded, and the flat walk was then measured (below).
- For those walks the per-K-block issue + `noc_async_read_barrier()` + push path is gone; the kernel compiles it only where the cap cannot apply.
- Carve-outs (in-kernel `if (cannot) legacy`, all **inexpressible**; no measured-regression carve-out was needed):
  - B / A residency: one delivery is read once and kept fronted across M-blocks, while the stream re-reads per delivery.
  - The parked `GM_B_PACE` tooling (a per-K-block wall-clock schedule).
  - The `GM_ABLATE_DM` tooling (reads stubbed).
- R1 / R1a / R4 never reach this branch: the reader also reads A under the same barrier, or forwards B on a line right after issue.
- Instrumentation: the new path sits under the existing `rd_barrier` zone (issue + trid retires per K-block, plus the end-of-walk drain), so `banks.py` / `zones.py` still read the last `rd_barrier` end as the member's B end.
- Precision: bit-identical (same bytes, same compute order). Focus PCC 0.999993, rel RMS 0.00489.

### Whole op (device µs; HEAD (`B_CAP_ROWS=0`) vs graduated, alternating, one session)
- **Focus gate_up_l1:** HEAD 57.18 / 56.69, graduated 56.74 / 56.53 / 56.71. **Flat (−0.4 %, inside noise; not claimed).**
- What binds now on the focus:
  - Members' B ends are 47.4–51.3; bank ends are unchanged at 50.0–51.3.
  - A round 4 now lands at 37.0 (was 45.3). The A chain is off the critical path.
  - Most members finish ~3 µs after their last byte (math ~1.6, final pack + write ~1.5).
  - The wall (compute end 56.0) is now a few fill-row members (logical rows 5 / 8, e.g. bank 5 51.1 → 56.0, bank 6 50.7 → 55.5). They still get a late burst over other rows' links.
- **Bank family** (r3 bench, 2 reps each side, HEAD → graduated):

  | Shape | HEAD | Graduated | Change |
  |---|---|---|---|
  | in_proj_l1 128×5120×4160 | 47.81 / 47.83 | 41.46 / 41.13 | **−13.6 %** |
  | 32×15360×3072 | 112.04 / 111.12 | 88.78 / 89.25 | **−20.2 %** |
  | 256×6144×9216 bf8 | 145.11 / 146.04 | 137.50 / 137.22 | **−5.7 %** |
  | 64×5120×8704 | 57.96 / 57.96 | 55.60 / 55.25 | **−4.4 %** |
  | 128×5120×4128 (bank, part-filled class; new guard cell) | 48.13 / 48.08 | 41.61 / 43.22 | **−12.4 %** |

  - Flat (within ±2 %): out_proj_l1 19.15 / 19.16 → 19.12 / 19.11; down_l1 34.42 / 34.40 → 34.03 / 33.96; qkvg_dram 39.41 / 39.34 → 38.55 / 38.71; gate_up_dram 59.01 / 59.16 → 58.63 / 59.14; o_proj_dram 18.64 / 18.65 → 18.57 / 18.51; down_dram 35.34 / 35.64 → 35.42 / 35.23; FLUX.2 linear_2 fp32 155.41 / 155.94 → 154.74 / 154.49; FLUX.2 linear_2 bf16 154.72 / 154.37 → 152.66 / 154.15; m256 gate_up 85.51 / 85.76 → 85.31 / 85.85; m512 178.54 / 177.97 → 179.57 / 178.14.
- **Flat R1b** (new guard cell `r1b_flat_tb_gate_up`, 128×5120 × (8704×5120)ᵀ, 68 cores, placement flat, mode 2): 106.51 / 108.99 → 104.12 / 105.45, −2.6 %, at the noise edge. **No regression, so the unified path stays.**
  - Note for a later round: this transposed gate_up runs at 105 µs, against 57 for the untransposed one.
- **Guard set** (`test_g1_linear_perf1_guard.py`, one representative > 32 tiles per non-bank interleaved path; graduated / HEAD / graduated):
  - R1a 1024²: 27.48 / 27.50 / 27.38
  - stock 384×1024²: 15.78 / 16.04 / 15.90
  - R1e tall: 10.44 / 10.63 / 10.59
  - R1d batched: 23.09 / 22.80 / 22.80
  - `r1b_flat_transpose_b` (plans as R1a, mode 1): 9.82 / 9.78 / 9.70
  - mid-M 1024×2048×4096: 93.04 / 93.28 / 92.35
  - FLUX.2 linear_1 bf16: 8.69 / 8.91 / 8.85
  - All flat.
- **R4 dram_sharded** (`test_g1_linear_r4_bench.py::test_decode`, the path is compiled out): down 28.19, down_b32 27.77, in_proj 30.28, qkvg 23.61, out_proj 11.02 / b16 11.00, gate_up 55.98 / b32 55.41, LM head 98.61, last chunk 80.76. Flat against the Perf 1 record.
- **No measured material regression on any supported cell.**

### Correctness
- Golden `eval/golden_tests/g1_linear/`, all 2238 tests in 9 chunks (`--precompile`): **0 failed.**
  - test_op: 1440 passed, 288 skipped, 288 xfailed (the permanent EXCLUSIONS).
  - test_op_loose + test_regression + test_translated: 205 passed, 17 skipped.
  - Same totals as Perf 1.
- Unit `test_g1_linear.py` + `test_g1_linear_regimes.py` + `test_g1_linear_r5_bank_layout.py`: 171 passed. r3 bench 15 / 15, guard 9 / 9, R4 bench 10 / 10.
- Guard test fix: it compared against the unquantized B, so a bfp4 weight read as a ~0.11 rel-RMS miss. It now uses the device's quantized B, as the r3 bench does, and prints each case's plan and operand mode.

### Options recorded, not graduated
- K tail split 4 (`BANK_K_TAIL = 4`) measured 55.78 µs alone and 55.99 µs with the cap (one run each, against a 56.63 median): −1.5 %, inside noise.
- `b_inflight_cap` 4×2 measured 56.14 µs on the focus (−0.9 %, noise) and only −6.4 % on in_proj, so 1×4 was taken.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (dataflow CB-producer family, `dfb_helpers_dataflow`) | capability | No producer helper keeps a CB block in flight past its push point: a trid-ringed chunk stream whose K-block `kb` is pushed only once its last chunk retires, while `kb + 1`'s chunks already land one slot past the reserved write pointer. The ring slots (`weight_base + (pushed + pending) % depth × block_bytes`), the deferred push, and the "ring full: retire + publish the pending block before reserving" step are hand-rolled. The reads themselves use the kernel_lib trid helpers (`set_read_trid` / `async_read_barrier_with_trid`), not raw LLK. | — (no helper path exists; the plain per-K-block barrier walk it replaces: in_proj 47.8 µs, m32 111.6 µs) | in_proj 41.3 µs, m32 89.0 µs | `kernels/g1_linear_reader.cpp:934` (`if constexpr (b_cap)`) |

### Artifacts
- `perf_experiments/b_inflight_cap/`: fork, `fork_vs_op.diff`, bench, `spread.py`, `core_tl.py`.
- `perf_experiments/late_member_light_units/`: the variant layouts (`assign.py`), sweep scripts, `members.py`.
- `perf_experiments/bank_b_forwarder/`: the isolated B-delivery bench (direct / pull / push / lock) and the lockstep fork.
- `agent_logs/p2/`: the focus layout, `prof.sh` (per-case device ns of a bench file) and `p2_starts.py` (zone start / end summary).
- Breadcrumbs: `agent_logs/perf-coordinator_breadcrumbs.jsonl`.
- Experiment tests need `--import-mode=prepend`.
