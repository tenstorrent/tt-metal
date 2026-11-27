> **Seed.** The entries before "g1_minimal_matmul_split Phase 0" come from genify_matmul (tt-metal #65149 / #65150), copied and renamed as the starting point of this run; they describe the seed. The last entry is this op.
# Changelog: g1_minimal_matmul_split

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
  `test_g1_minimal_matmul_split_precision_baseline.py`. Bit-identical across repeated calls.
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
  - `test_g1_minimal_matmul_split_precision_baseline.py`;
  - `test_g1_minimal_matmul_split_extended.py`: output-dtype override, fragmented L1, L1 weight;
  - `perf/test_g1_minimal_matmul_split_perf_guard.py`: opt-in device-ns guard set (`G1_MINIMAL_MATMUL_SPLIT_PERF=1`).
  - `test_g1_minimal_matmul_split.py` (acceptance, 19 tests) already existed and is unchanged.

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
- Accuracy achieved (`test_g1_minimal_matmul_split_precision_matrix`, HiFi4, randn; full table in
  `tests/.../g1_minimal_matmul_split/precision_matrix_results.md`):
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
  - `test_g1_minimal_matmul_split_precision_matrix.py`: 540 cases, 5 shapes × A {bf16, bf8b, fp32} ×
    B {bf16, bf8b, bf4b} × acc × {HiFi4, HiFi2, LoFi} × {randn, uniform}. The fp32 × acc=False
    cells assert `ExcludedCell`.
  - `perf/test_g1_minimal_matmul_split_perf_guard.py::test_perf_formats`: one representative per new format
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
  - `test_g1_minimal_matmul_split_epilogue.py`, 40 cases:
    - 4 epilogues × 5 shapes (single K-block, 2-D grid, folded batch, M = 1, deep ragged K);
    - × 3 formats (bf8b with 16-bit DEST, fp32 out, bf16×bf4b with a bf8b bias);
    - × L1 A / out;
    - × a pinned multi-block-per-core walk.
  - `perf/test_g1_minimal_matmul_split_perf_guard.py::test_perf_epilogues`: one representative per epilogue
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
  - `test_g1_minimal_matmul_split_mcast.py` (7 cases):
    - R1a on `rect` and `rect_t`, with empty padded-tail blocks on both axes (bias, swiglu,
      addcmul, none);
    - staggered vs first-core injectors are bit-identical;
    - the single-walk K split.
  - `perf/test_g1_minimal_matmul_split_perf_guard.py::test_perf_l1_resident`: L1-resident A/output on the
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
  - Regression net, unit files `test_g1_minimal_matmul_split`, `_epilogue`, `_extended`, `_mcast`: 73/73 pass.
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
  - `test_g1_minimal_matmul_split_dram_sharded.py` (11 cases):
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
  - Regression net: unit files `test_g1_minimal_matmul_split`, `_epilogue`, `_extended`, `_mcast`, `_dram_sharded`: 84/84 pass.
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
  - `test_g1_minimal_matmul_split_block_sharded.py` (12 cases):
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
  - **Lever 2 — A rounds on the writer** (`DS_ACT_ON_WRITER = True`, the `split_reader` idea). Ablation after lever 1: B + compute 30.1 µs, A + compute 14.2 µs, full 35.0 µs — the rounds sat between the reader's B issue and its barrier. The round implementation is now one shared header (`kernels/g1_minimal_matmul_split_ds_act.hpp`: `ActKBlocks`, `worker_round`, `send_only`) used by the reader (knob False) or the writer (knob True, BRISC / NoC1, Mcast `act` channel on `DS_ACT_WRITER_NOC`). The writer produces `cb_act_tiles` per block row, then drains that row's output; non-worker broadcast cores run only the writer. 35.0 → 28.9 µs.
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
  - Unit regression net (`test_g1_minimal_matmul_split`, `_epilogue`, `_extended`, `_mcast`, `_dram_sharded`, `_block_sharded`): 98/98; `_dram_sharded` alone 15/15 after the knob cases were added.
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
  - `test_g1_minimal_matmul_split_dram_sharded.py::test_cores_per_bank_split` (4 knob sets on N = 704 with bias: C = 3 with padding-only slices / C = 1, A rounds on writer / reader, B ring T = 1 / 2 / 3).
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
  - Unit regression net (`test_g1_minimal_matmul_split`, `_epilogue`, `_extended`, `_block_sharded`): 78/78.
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
  - `test_g1_minimal_matmul_split_height_sharded.py`, 15 cases:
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
- Golden test progress: `test_golden.py -k "(loose and interleaved) or (not loose and interleaved and (A1x1x2048x256 or batched))"`: 204 passed, 30 xfailed (the expected EXCLUSIONs). Unit net: `test_g1_minimal_matmul_split`, `_mcast`, `_extended`, `_epilogue` 73/73; `_height_sharded`, `_block_sharded`, `_dram_sharded` 42/42; new `_residency` 14/14.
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
  - `test_g1_minimal_matmul_split_residency.py`, 14 cases:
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
- Golden test progress: `test_golden.py -k "(loose and interleaved) or (not loose and interleaved and (A1x2048_ or A1x1x32x1024))"`: 204 passed, 30 xfailed (the expected EXCLUSIONs), 0 failed. Unit net (whole `tests/.../g1_minimal_matmul_split/`): 687 passed, 0 failed.
- Issues encountered:
  - The R1b plan change touched every 1-D-split interleaved shape. The plan diff and the per-shape A/B found two regressions, fixed by the injector cost and the weight-streaming gate.
  - `run_safe_pytest.sh --profile` cannot pass a multi-word `-k` through tracy, so the perf file takes a `G1_MINIMAL_MATMUL_SPLIT_ONLY` id filter.
  - A perf-only ablation issuing reads on NoC1 from NCRISC hung, as expected: NoC command buffers belong to one RISC. A real split reader needs BRISC to fill half of each B slot under a local handshake.
- Tests added:
  - `test_g1_minimal_matmul_split_stream_mcast.py` (13 cases):
    - R1b selection + correctness on PERF FOCUS 4, M = 1, ragged M / N, a one-row rectangle and every epilogue family
    - fp32 A
    - A in L1
    - a multi-N-block walk (none / swiglu)
    - A residency
    - each knob off
  - `perf/test_g1_minimal_matmul_split_perf_flux.py`: the 4 FLUX cases plus 12 R1b guard cases, with `G1_MINIMAL_MATMUL_SPLIT_KNOBS` / `G1_MINIMAL_MATMUL_SPLIT_ONLY`.
  - `test_g1_minimal_matmul_split_residency.py` act-resident R1a cases: unchanged and passing again (x_embedder keeps R1a under the weight-streaming gate).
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
  - focus bench `tests/.../g1_minimal_matmul_split/perf/test_g1_minimal_matmul_split_perf_focus.py` (`G1_MINIMAL_MATMUL_SPLIT_PERF=1`,
    `G1_MINIMAL_MATMUL_SPLIT_CHECK=1`);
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

### Portfolio and verdicts (artifacts under `perf_experiments/<slug>/` + `tests/.../g1_minimal_matmul_split/perf_experiments/<slug>/`)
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
- **`SwiGluMul`** (`kernels/g1_minimal_matmul_split_swiglu_sfpu.hpp`) is the swiglu epilogue's only SFPU step on every
  regime.
  - The precision grade is the existing `silu_fp32_precision && DST_ACCUM_MODE`: fp32 grade for fp32 output on a
    32-bit DEST, bf16 grade otherwise.
  - The local `Silu` element and `MulBinary` in the swiglu chain are deleted. No carve-out.
- **`kw::matmul_accumulate_interm`** (`kernels/g1_minimal_matmul_split_kwalk.hpp`) is the K-walk of every epilogue block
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
- Guard set: the full `perf/test_g1_minimal_matmul_split_perf_guard.py` (62 cells: every regime × layout × placement
  representative) and `perf/test_g1_minimal_matmul_split_perf_flux.py` (16 cells), new vs the pre-round kernels, one fresh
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
    instead of 1. Its parametrizations differ only in reference-op knobs that g1_minimal_matmul_split ignores, so later
    cases hit the program cache.
  - They are pre-existing: the same 14 fail on the pre-round kernels. They are not numerical, and not caused by
    this round.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::matmul_block` (and the LLK `matmul_block` / `matmul_block_no_mop` / `llk_math_matmul` under it) | capability | (1) Every flavour writes the DEST offset (SETC16 via `set_dst_write_addr`) before each output tile's MVMUL sequence. That is ~1 FPU cycle on a 16-cycle LoFi tile-K, and no API offers a multi-tile matmul that advances DEST with an address modifier on the last MVMUL. (2) With `packer_l1_acc` + TileRowMajor + Interm, the helper drains `cb_partials` per K-block on the UNPACK thread (wait / pop per row group), so the unpacker waits for the packer every K-block. Its `caller_owns_pack_target` mode fixes (2) alone (−3.9 µs). | 466300 (whole op); 353910 (isolated K-walk) | 441500; 330641 | `kernels/g1_minimal_matmul_split_compute.cpp:313` → `kernels/g1_minimal_matmul_split_kwalk.hpp:126` |
| no helper covers this (eltwise_chain SFPU binary elements: no `silu(a)*b`) | capability | No fused silu(a)·b element. The chain's binary SFPU path (`SFPU_BINARY_CALL`) passes DEST indices at runtime, but the fully unrolled body with two rows interleaved needs compile-time row offsets from the gate slot. The best pure fusion with the stock sigmoid math was 74307 ns. The chain itself is kept (init / DEST / CB / reconfig). | 85317 (isolated, `silu_tile` + `MulBinary`) | 61810 | `kernels/g1_minimal_matmul_split_compute.cpp:252` → `kernels/g1_minimal_matmul_split_swiglu_sfpu.hpp:202` |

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
Artifacts: `perf_experiments/<slug>/` and `tests/.../g1_minimal_matmul_split/perf_experiments/<slug>/`.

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
- **`SwiGluMul` (lm2)** replaces the round-1 SFPI body in `kernels/g1_minimal_matmul_split_swiglu_sfpu.hpp` outright.
  - It is the only swiglu SFPU step on every regime and both precision grades. No carve-out.
  - The result now lands in the up slot (D1); the chain packs from `SwiGluMul::out_slot`.
- **Tail write split** (`kernels/tail_split.hpp` plus the reader, writer and host).
  - It is the R1 descriptor's only write path, and it is unconditional: the patch's on/off host knob was removed.
  - The output CB keeps a single consumer: the writer posts each last-block batch to the reader through three local semaphores, and pops only after the reader's share has left L1.
  - Under addcmul, the reader serves output batches inside its residual loop, so the depth-2 residual ring cannot deadlock.
  - Domain: R1, R1a, R1b.
    - **Carve-out (inexpressible):** R4 in-place output has nothing to write.
    - **Not extended:** the R2 / R3 / R4 descriptors with a non-in-place output. Their readers have a different tail state (R4 streams B to the end; R3 exchanges A shards), so the split needs separate reader integration there. This is recorded as the next lever, not claimed.
- **Head ramp** (`kernels/g1_minimal_matmul_split_kschedule.hpp`).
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
- Coverage: the full `perf/test_g1_minimal_matmul_split_perf_guard.py` (62 cells: every regime × layout × placement representative) and `perf/test_g1_minimal_matmul_split_perf_flux.py` (16 cells).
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
| no helper covers this (eltwise_chain SFPU binary elements: no `silu(a)*b`; SFPI has no load-macro scheduling) | capability | (1) No kernel_lib element computes silu(a)·b. (2) Neither SFPI nor any LLK API exposes SFPLOADMACRO, the facility that lets a load also schedule a MAD, round, store or SWAP on an otherwise idle SFPU sub-unit. (3) SFPI does not software-pipeline across SFPU rows, so dependent SFPMADs and per-face drains leave ~4 bubbles per row. The raw stream issues 18 + 1 cycles per row instead of ~28. A helper that let an element declare "load X also issues op Y on sub-unit Z after N" would cover this. The chain itself is still used (init, DEST / CB sync, reconfig, pack). | 61,827 (isolated focus epilogue, round-1 SFPI element, itself already a round-1 bypass) | 46,648 | `kernels/g1_minimal_matmul_split_compute.cpp:262` → `kernels/g1_minimal_matmul_split_swiglu_sfpu.hpp:272` |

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
- Accuracy achieved: bit-identical to the per-core-read stepping stone, since only where B's bytes come from changes. `test_g1_minimal_matmul_split_sharded_b_mcast.py` checks `torch.equal` with the multicast on and off for every case. All PDL sharded golden loose cases pass at their gates (bf8b LoFi: 0.999 / 0.06).
- Golden test progress:
  - `-k "(test_op_loose and (height_sharded or block_sharded)) or (test_op and not loose and (height_sharded or block_sharded) and (bias_relu or addcmul))"`: 323 passed, 60 xfailed (the permanent fp32 × 16-bit-DEST EXCLUSION), 0 failed. Re-run after the R3 gate: loose sharded + block_sharded bias cells, 173 passed, 30 xfailed.
  - Unit regression net: `test_g1_minimal_matmul_split`, `_mcast`, `_dram_sharded`, `_epilogue`, `_extended`, `_residency`, `_stream_mcast`, `_height_sharded`, `_block_sharded`, `_sharded_b_mcast`: 152/152.
- Perf (device ns, AICLK 1350 MHz = the reference clock, so `achievable_ns` is unscaled; one fresh run each; `perf/test_g1_minimal_matmul_split_perf_sharded.py`, every PDL sharded LOOSE case, multicast on (`mc1`) / off (`mc0`)):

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
  - `test_g1_minimal_matmul_split_sharded_b_mcast.py` (10 cases, multicast on/off bit-identical, with spies on the descriptor's decisions):
    - HS on PDL's 86-core 2-rectangle set with bias_relu;
    - HS addcmul and swiglu;
    - R3 res5 with multi-K-block rounds;
    - a ragged last K shard with empty grid columns, at one and at all K-blocks per round;
    - L1-forced multi-block walks (HS N split, R3 M split, R3 N split);
    - a 4-rectangle scattered HS set that falls back;
    - the R3 traffic gate on both sides.
  - Perf bench `perf/test_g1_minimal_matmul_split_perf_sharded.py`: every PDL sharded LOOSE case × {mc1, mc0}, with ids `hs_<case>` / `bs_<case>` and a `GM_KNOBS` override hook for sweeps. It is the guard representative of the new path.

## Refinement 11 — Interleaved split for narrow N and mid M (FLUX.2 proj_out, text-encoder projections, single-block projections, mid-M prefill)
- Date: 2026-11-17
- What was done:
  - **Measured breakdown first** (`/perf-measure`; bench `tests/.../perf/test_g1_minimal_matmul_split_perf_r11.py`, 15 model cases at their own config). The plans showed the split ranking, not the kernels, as the main gap: proj_out on a 64×1 R1 split re-reading all of B per core (50 MB); text-encoder qkv on R1b capped by its single A injector (5.2 MB at ~23 GB/s ≈ 230 µs); the FLUX single blocks on 81–90 cores with padded 12-wide blocks (7×20 regions computed as 7×24).
  - **Split cost model** (`SPLIT_COST_MODEL`, `split_cost` / `split_cost_terms`, `tile_k_cycles`, `padded_work`; knobs `FPU_CYCLES_PER_TILE_K`, `UNPACK_CYCLES_PER_TILE`, `DRAM_BYTES_PER_CYCLE`, `CORE_READ_BYTES_PER_CYCLE`, `CORE_WRITE_BYTES_PER_CYCLE`). Every candidate is blocked and ranked by max(padded K-walk, DRAM stream, busiest core's reads, busiest core's writes); W-ordered with an early stop. Math fidelity joins `Geometry` (`plan(..., math_fidelity=)`). Candidates also use `q_n_min`; the S3 block search minimizes the same cost (padding vs re-reads). The legacy ranking is `SPLIT_COST_MODEL = False`.
  - **R1a K-walk granularity** (`MIN_K_BLOCKS = 8`): a plain R1a helper walk (no head ramp) of fewer K-blocks is re-split, staying above the R1a gate. Not applied under the raw walk's head ramp (384×1536×1024 bias +5% with both) nor to R1b (it broke R1b's 32 KB gate on M = 1 shapes).
  - **R1a injector stall-shadow** (`R1A_INJECTOR_AHEAD = 2`, `R1A_PREFETCH_DEPTH = 3`, `R1A_PREFETCH_MIN_RATIO = 2`; reader `GM_R1A_AHEAD` / `GM_R1A_DEPTH`): the injector reserves two slots and issues K-block kb+1's reads under trid `(seq % 2) + 1` before retiring and multicasting kb. Gated to walks whose busiest-core read term is ≥ 2× the K-walk.
  - **Epilogue-none raw K-walk** (`NONE_RAW_WALK`, `NONE_RAW_WALK_MIN_RATIO = 1.25`; compute `GM_NONE_RAW_WALK`): `kw::matmul_accumulate_interm` into `cb_partials` + an identity `CopyTile → PackTile` chain, replacing `matmul_block<Out>`'s last-K-block reload; gated to compute-bound splits.
  - Reused: R1 / R1a descriptor, CBs, `kw::matmul_accumulate_interm`, the eltwise chain, the multicast channels, the trid read helpers. Added: host cost model + 4 knob families, a reader prefetch branch, a compute identity-epilogue branch. No new CB, kernel file or descriptor branch.
- Device ns (before → after; stock): proj_out 160.5 → 57.2 (61.0); te qkv 232.7 → 111.4 (139.2); te o_proj 96.1 → 85.2 (79.4); te down 541.6 → 524.7 (508.6); te gate 509.5 → 500.2 (501.0); single QKV 1381.7 → 1116.9 (1244.6); single out 1977.6 → 1426.1 (1688.5); single FF1 2588.0 → 2155.2 (2398.2); Qwen qkvg 4096 409.4 → 372.5 (371.9); in_proj 1024 147.1 → 137.2 (139.0); M = 512: in 113.4 → 100.2 (108.8), out 54.0 → 52.1 (52.1), gate_up 200.8 → 194.3 (214.4), down 120.9 → 101.2 (111.7), qkvg 109.6 → 94.8 (101.3).
- Measured nulls / regressions kept as gated knobs: the prefetch at depth 3 everywhere (te o_proj +4.6%, te gate +4.5%, Qwen M = 512 +4..8%, te down flat — its read issue blocks the multicasting RISC); the epilogue-none raw walk on DM-bound splits (+2–4%).
- Remaining gap (floor): te o_proj / down, DM-only 82.3 / 509.5 µs (compute-only 60.3 / 405.2, sync 14.7 / 37.9): the R1a line injector chain. Next lever: the B-line injection on the writer RISC.
- Guard set (140 cells, `agent_logs/r11_guard_cmp.txt`, base = this phase's start via `G1_MINIMAL_MATMUL_SPLIT_KNOBS=SPLIT_COST_MODEL=False,MIN_K_BLOCKS=1`, which reproduces the old plans): geomean 0.93×, worst +2.9% (identical-plan R1b / M = 1 cells, noise); 4096³ −16% / −11%, 9472×5120×3456 −8% / −6%, FLUX addcmul 2048×6144×3072 −8% / −15%, 2048×5120×4160 bf4b −10%, 384×1536×1024 −13..−22%; PERF FOCUS 1–4 within ±1%.
- Accuracy achieved: PCC ≥ 0.99974, relative RMS ≤ 0.0089 on the 15 model shapes against the quantized-weight reference (`G1_MINIMAL_MATMUL_SPLIT_CHECK=1`).
- Golden test progress: interleaved slice (`test_golden.py -k interleaved`) 429 passed / 75 xfailed / 0 failed; `test_translated.py` + `test_regression.py` 212 passed, 20 skipped, 80 xfailed, 14 failed (the pre-existing `test_matmul_1d_multiple_output_blocks_per_core` program-cache-count asserts, unchanged since Perf 1). Unit: interleaved 650/650, sharded 52/52.
- Issues encountered: the first cost model under-priced few-core R1 splits (per-core read rate) and the 32-core PERF FOCUS 3 split (per-core write rate) — both added as terms; `MIN_K_BLOCKS` initially pushed R1b K-blocks under the R1b gate (restricted to R1a). Plan-pinning unit tests (R1a orientation / padded tail, single-walk split, PERF FOCUS 3 split) now pin those plans under the legacy ranking, which still builds them.
- Tests added: `perf/test_g1_minimal_matmul_split_perf_r11.py` (15 model cases; `G1_MINIMAL_MATMUL_SPLIT_FORCE` / `_PLAN` / `_CHECK`), `perf/conftest.py` (`G1_MINIMAL_MATMUL_SPLIT_KNOBS` / `G1_MINIMAL_MATMUL_SPLIT_TRACE` for the whole perf dir); `test_g1_minimal_matmul_split_mcast.py`: `test_r1a_min_k_blocks`, `test_split_cost_model_r1a` (proj_out, te qkv), `test_none_raw_walk` (both walks).

## Refinement 12 — Hang: bf16 batched-weight matmul (PDL upsample H pass in bf16)
- Date: 2026-11-17
- What was done: root-caused and fixed the dispatch-timeout hang of `g1_minimal_matmul_split(A (1,32,512,128) bf16, B (1,32,128,1024) bf16 batched)`. Triage: every writer in `tail_split::wait_at_least`, every reader in `cb_reserve_back`. The Perf 2 tail write split held the core's whole LAST block's output batches until the reader served its NoC0 share, but the reader serves only after its K-walk. In bf16 the split chooser plans R1a with `block_batches = 32` (one 32-batch block per core), so the writer held batch 0 while the reader still had batches 1..31 to read: the output CB (DEPTH_OUT row groups) filled, compute stalled, the input CBs never drained, deadlock. bfp8 plans `block_batches = 1` (the tail starts after the walk) and so ran. The hang is a property of `block_batches > 1` with any CB depth / K-blocking / dtype, not of this shape. Fix (writer + reader, no host change): the split now covers only the tail block's LAST batch, whose output is produced only after the reader's final K-block push, so the reader can always serve it. Earlier batches of a multi-batch tail are written by the writer alone. The residual-loop mid-walk serve is unchanged (it now only serves batches of that last block-batch).
  Reused: the tail-split handshake, its semaphores and the `serve_one` / `serve_before` walk. Added: the `bi + 1 == block_batches` scope (writer) and the `t_bi` constant (reader).
- Accuracy achieved: helpers.TOLERANCES pass (run_g1_minimal_matmul_split) on the H pass bf16 / bfp8 × B DRAM / L1, the R1a multi-K multi-batch (1,8,512,512)² and the plain-R1 multi-batch (1,128,64,128)@(1,128,128,64) shapes under none / bias / addcmul.
- Golden test progress: the two target cases (`test_op_loose[...dtype=BFLOAT16...]`, `test_op_feature[..._weight_l1...]`) pass, plain and `--dev`. Golden slice `-k "batched and interleaved"`: 78 passed, 15 xfailed, 0 failed. Unit regression (test_g1_minimal_matmul_split / residency / mcast / stream_mcast / epilogue / extended): 105/105.
- Perf: bfp8 H pass (`test_op_loose` bfp8), A/B on one box, 4 fresh runs each: base 66.8 / 65.7 / 67.0 / 66.3, fix 67.9 / 67.2 / 67.2 / 68.2 us (medians 66.6 -> 67.6, +1.5%: inside the noise band; same handshake at block_batches = 1). bf16 H pass: hang -> 136.0 us. That is about 2x bfp8; its R1a 32-batch plan has not been profiled (left for perf rounds).
- Issues encountered: none beyond the root cause. For multi-batch tails the NoC0 share now covers 1/block_batches of the last block, which matters only for the tail of multi-batch blocks.
- Tests added: `tests/ttnn/unit_tests/operations/g1_minimal_matmul_split/test_g1_minimal_matmul_split_tail_split.py`: the H pass (bf16 / bfp8 × B DRAM / L1; asserts the bf16 plan is multi-batch), and multi-batch tails on R1a (2 K-blocks) and plain R1 × none / bias / addcmul (asserting block_batches > 1 and the walk mode). 10 cases.

## Refinement 13 — Split output: `chunks` (FLUX.2 QKV ×3, time_mod ×17)
- Date: 2026-11-18
- What was done: `g1_minimal_matmul_split(..., chunks=c)` returns a list of `c` tensors, chunk i = columns [i·w, (i+1)·w) of epilogue(A @ B), w = N_out / c, each with `memory_config` and `dtype`. The same single program writes every chunk directly: no full-width intermediate, no extra op. Host: the entry point checks the contract (`chunks` an int ≥ 1, N_out % c == 0, w % 32 == 0, else `ValueError`), raises `UnsupportedAxisValue` for `chunks > 1` on a sharded placement, allocates the c tensors and passes them all last to `generic_op`. The R1 descriptor plans on the logical output (`_geometry` sums the chunk widths; `l1_cb_budget` counts every chunk). Chunk 0 stands in for the per-tensor properties (dtype, page size, accessor args). Every chunk's address goes to the writer and to the reader (tail share) RT args, and `GM_OUT_CHUNKS` is defined on both. Kernels: the new `kernels/out_chunks.hpp` (`Table`, `locate`, `write_row`) maps output tile column gc to chunk gc / w, local column gc % w. It locates the chunk once per block and writes a straddling block row as one run per chunk, through one `TensorAccessor` per run. The writer's store loop and the reader's tail-share loop both call `write_row`. The split choice, blocking, CBs and compute kernel are unchanged. R3 / R4 writers compile `GM_OUT_CHUNKS = 1`, which is the old page arithmetic.
  Reused: the R1 / R1a / R1b / R1d descriptor and both dataflow kernels' store paths, the tail-split handshake, the output accessor args. Added: `out_chunks.hpp`, the chunk address table (RT), `_out_list` / `_check_chunks`, and the `GM_OUT_CHUNKS` define. No new CB, kernel or descriptor branch.
- Accuracy achieved: per chunk, double QKV img / txt and single QKV PCC 0.999994, relative RMS 0.0044–0.0046; time_mod ×17 PCC ≥ 0.999991, RMS ≤ 0.0062; 384×1536×3072 ×3 / bias ×2 PCC 0.999999, RMS 0.0017.
- Golden test progress: the six `test_op_feature[..._chunksN-...]` cases pass (6/6). Unit regression (every file except the 540-cell precision matrix and the new one): 172/172.
- Perf (device ns, the same call without `chunks` = its LOOSE_CASES entry, one profile run each): double QKV img 963.9 → 962.8 us; single QKV 1122.1 → 1121.1 us; time_mod 1602.7 → 1605.5 us (+0.2%). Double QKV txt varied by run: unsplit 319.8 / 325.4 / 328.4 us, `chunks` 335.5 / 321.4 / 328.8 us. Medians 325.4 vs 328.8 us (+1.0%) sit in the same 320–336 us noise band. Every FLUX.2 `chunks` case is within 2% of its unsplit call: the split is free.
- Issues encountered: `run_safe_pytest.sh --profile` cannot take a multi-word `-k` (Tracy's shell splits it). Pass explicit node ids instead.
- Tests added: `tests/ttnn/unit_tests/operations/g1_minimal_matmul_split/test_g1_minimal_matmul_split_chunks.py` (23 cases): every epilogue × chunks {2, 3, 16}; chunk width 1 tile (every block row straddles chunks); M = 1; folded leading dims; batched weight (R1d); a large multi-block walk; time_mod's fp32-A / bf16-bias / bf16-out mix ×17; L1 A + output; the `ValueError` contract and the chunks = 1 / > 1 return types.

## Refinement 14 — A as a list of K segments (FLUX.2 single-block out = [attention | MLP])
- Date: 2026-11-18
- What was done: `g1_minimal_matmul_split([A_0, .., A_{s-1}], B, ...)` computes epilogue(concat(A_i, dim=-1) @ B) in the same single program, without building the concatenation. Host: `_check_segments` enforces the contract (same leading dims / M, dtype, layout and memory config; K_i % 32 == 0; Σ K_i == B[-2]; else `ValueError`); a one-element list is the single-tensor call; a sharded segment list raises `UnsupportedAxisValue`. `validate()` / `_check_contract` see the logical concat shape (`_logical_a_shape`), segment 0 stands in for the per-tensor axes. The R1 descriptor plans on the logical A (`_a_list`: `_geometry` sums the segment widths, `l1_cb_budget` counts every segment), appends the segment table `[kt_0 .. kt_{s-1}, addr_1 .. addr_{s-1}]` to the reader RT args (after `own_kb`) and to the R1b writer's A-stream args, and defines `GM_A_SEGMENTS` on both. Kernels: the new `kernels/a_segments.hpp` (`Table`, `locate`, `read_row`) maps K tile kt to its segment and local tile; `read_act` (R1 / R1a / R1d, residency and head-ramp walks) and the R1b injector's A read locate the segment once per K-block and read a straddling row as one run per segment. Without the define both keep their old loops verbatim. Split, blocking, CBs, compute unchanged.
  Reused: the R1 / R1a / R1b / R1d descriptor, `read_act`, the R1b injector read, A's accessor args (segment 0's). Added: `a_segments.hpp`, the segment table (RT), `GM_A_SEGMENTS`, `_a_list` / `_a_segment_table` / `_check_segments` / `_logical_a_shape`. No new CB, kernel or descriptor branch.
- Accuracy achieved: all three golden `concatK` cases within helpers.TOLERANCES (bf16, HiFi2 / HiFi4, fp32 DEST); unit cases on every epilogue, R1 / R1a / R1b / R1d, fp32 A, L1 A, with chunks.
- Golden test progress: the three `test_op_feature[..._concatK...]` cases pass (3/3). Unit regression (test_g1_minimal_matmul_split, chunks, stream_mcast, mcast, epilogue, height_sharded, tail_split): 132/132.
- Perf (device ns, one profile run each, vs the same shape's single-tensor LOOSE call): single out M = 2304, [3072 | 9216] x 6144: 1425.9 vs 1426.4 us; final block M = 2048: 1202.3 vs 1201.7 us. Both within 0.05%: the concat is free. Perf guard: `perf/test_g1_minimal_matmul_split_perf_flux.py::test_perf_flux_segments` (segmented + single twin).
- Issues encountered: None.
- Tests added: `tests/ttnn/unit_tests/operations/g1_minimal_matmul_split/test_g1_minimal_matmul_split_segments.py` (19 cases): every epilogue; one-tile edge segments, one segment per K tile (8), a one-element list; M = 1; folded leading dims; batched weight (R1d); a large multi-block walk; R1a (asserted) and R1b (asserted, none + swiglu); fp32 A; L1 A + output; segments with chunks; the `ValueError` contract.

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
- Accuracy achieved: PCC 0.99998–1.000000, relative RMS 0.0044–0.0083 on every R15 shape (G1_MINIMAL_MATMUL_SPLIT_CHECK) [128×{5120×8704 swiglu, 5120×4160, 4352×5120, 1536×5120, 5120×3584} bfp4 LoFi; 256×{6144×9216, 6144×3072 addcmul, 6144×18432 swiglu, 9216×6144, 15360×3072} HiFi2; 1×6144×6144 bf16 / fp32 A; 1×6144×52224 bias; 1×256×6144; 2048×128×3072; 2048×3072×128].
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
  - `tests/ttnn/unit_tests/operations/g1_minimal_matmul_split/test_g1_minimal_matmul_split_bank_local.py` (14 cases): selection + correctness on bfp4 / bf16, 130 columns (not a bank multiple), ragged M / N, every row-epilogue, fp32 A, L1 A, the "near" / "spread" placements, injectors 1 / 2, fill off, swiglu under its knob.
  - `perf/test_g1_minimal_matmul_split_perf_r15.py`: the 16 R15 cases at their golden configs, the perf-guard extension for the new path.
  - `test_r1b_act_resident` now pins the flat split, since the bank split takes that shape.

## Refinement 16 — Mid-M compute efficiency (text encoder at 512 tokens, Qwen3.8 prefill M = 512 / 1024)
- Date: 2026-11-18
- What was done:
  - **Breakdown first** (`/perf-measure`; bench `tests/.../perf/test_g1_minimal_matmul_split_perf_r16.py`, the 15 listed cases at their golden configs; new `GM_ABLATE_DM` stub = reads + line deliveries replaced by reserve / push, beside `SKIP_COMPUTE`). Before (full / data-movement-only / compute-only): q512 in_proj 101.6 / 97.3 / 60.5 µs, te o_proj 86.6 / 82.0 / 61.5, te down 525.5 / 510.3 / 405.2, q1024 down 134.4 / 129.1 / 110.7: the R1a operand lines bound the mid-M walks. Zones: a B-line injector spent 50 µs of the 97 issuing its line's 1920 bfp4 tile reads (~35 RISC cycles each), and every core's reader received A(kb) before it could ack B(kb).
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
- Accuracy achieved: PCC ≥ 0.99988, relative RMS ≤ 0.0086 on all 15 R16 shapes (`G1_MINIMAL_MATMUL_SPLIT_CHECK`). The split lines with the ramp off are bit-identical to the fixed-injector walk; the pacing knobs are bit-identical to each other.
- Golden test progress:
  - interleaved loose + feature (`test_op_loose and interleaved or test_op_feature`): 65/65 passed.
  - Interleaved cartesian slice: 375 passed, 75 xfailed (unchanged).
  - Unit (every file but the 540-cell precision matrix): 242/242.
- Issues encountered:
  - A profiler zone-hash collision (16-bit hash of file:line:name) after kernel line numbers shifted made `--profile` runs throw at teardown (`profiler.cpp:321`). `agent_logs/r16_zone_hash_check.py` checks the op's zones against every known location.
  - The writer's K schedule must be the identity for writers whose K args are placeholders (R4 / absent A role).
- Tests added:
  - `test_g1_minimal_matmul_split_split_lines.py` (14 cases): the split plan asserted + helpers.TOLERANCES on every epilogue, ragged M / K, folded lead dims, bfp4 LoFi and bfp8 HiFi2; bit-identity vs the fixed injectors; pacing-knob invariance; segments + chunks.
  - `perf/test_g1_minimal_matmul_split_perf_r16.py`: the 15 cases.
  - `perf/test_g1_minimal_matmul_split_perf_r11.py`: `G1_MINIMAL_MATMUL_SPLIT_BLOCK` (force an output blocking).

## Refinement 17 — Decode weight streaming (dram_sharded) at the DRAM roofline
- Date: 2026-11-18
- What was done:
  - **Breakdown first** (`/perf-measure`; bench `tests/.../perf/test_g1_minimal_matmul_split_perf_r17.py`: the 10 Qwen3.8 decode cases at their golden config, `G1_MINIMAL_MATMUL_SPLIT_CSWEEP` forces cores_per_bank per run; `agent_logs/r17_sweep.sh`, `r17_core_ends.py` per-core reader end times on the grid). The `ABLATE_DEFINES` stubs now reach R4 too (`GM_ABLATE_B` in the B ring, `GM_ABLATE_A_SEND` 32-byte rounds, new `GM_ABLATE_A_ROUND` = no round at all).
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
- Accuracy achieved: PCC 0.999989–0.999996, relative RMS 0.0046–0.0088 on all 10 decode cases (`G1_MINIMAL_MATMUL_SPLIT_CHECK`).
- Golden test progress: `test_golden.py -k dram_sharded`: 310 passed, 150 xfailed (the permanent EXCLUSIONs); `test_op_loose and dram_sharded` 10/10; `test_translated.py` DRAM-sharded 57/57.
- Issues encountered: the per-bank stream rate depends on where its slice readers sit and how many there are (±8 % compute-stubbed); the rule takes the smallest hiding split rather than modeling it. The root cause of the remaining spread (e.g. bank 4's primary in row 9 finishing last even with "segment") was not established.
- Tests added:
  - `test_g1_minimal_matmul_split_dram_sharded.py`: `test_cores_per_bank_split` gains a ragged split (C = 2 over 3-column banks); `test_plan_blocking` pins PERF FOCUS 2 at LoFi (C = 4, 5-column slices, every slice reader in its bank's row) and qkvg (14 columns → 4, 4, 4, 2).
  - `perf/test_g1_minimal_matmul_split_perf_r17.py`: the 10 decode cases.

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
- Accuracy achieved: every multicast, split-role, one-shot and helper path is bit-identical to the per-core-read single-reader walk (`torch.equal`, `test_g1_minimal_matmul_split_sharded_b_mcast.py`). Golden PDL loose cases pass at their helpers.TOLERANCES gates (bf8b LoFi).
- Golden test progress: `test_golden.py -k "(test_op_loose and (height_sharded or block_sharded)) or (test_op and not loose and (height_sharded or block_sharded) and (bias_relu or addcmul or bias)) or (batched and interleaved)"`: 551 passed, 105 xfailed (the permanent EXCLUSIONs), 0 failed. Unit: every file but the precision matrix, 252/252.
- Issues encountered:
  - `static_assert` inside `if constexpr` in `kernel_main` (non-template) is still evaluated; hoisted as a conditional assert.
  - The test spy recorded only the last `_sharded_b_channel` call. R2 now builds one channel per group, so the spy records "any group multicasts" plus a channel count.
  - The B-read helper first assumed a core list on R3 single-K-shard grids (ZeroDivisionError). It is R2-only.
- Tests added (`test_g1_minimal_matmul_split_sharded_b_mcast.py`):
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
1. **Raw h×w K-walk** (`kernels/g1_minimal_matmul_split_kwalk.hpp`, `kernels/g1_minimal_matmul_split_compute.cpp`).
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
| `compute_kernel_lib::matmul_block` (LLK `_llk_math_matmul_` under every flavour) | capability | (1) No multi-tile MVMUL sequence that advances DEST by address modifier instead of writing the DEST offset (SETC16) before every output tile, for any rt_dim × ct_dim: ~2.5 cycles per HiFi2 tile-K on a 4×1 subblock. (2) No "accumulate in an L1 partials block, emit to the output row group by row group during the last K-block" target. `LastBlockTarget::Out` reloads the partials into DEST per subblock, with a data-format reconfig + `copy_init` + `matmul_block_init` per subblock (20× per block on the focus). `Interm` leaves the whole block for an after-walk copy. | 404100 (whole op); 337900 (isolated K-walk, 35.63 cyc/tile-K) | 379100; 313400 (33.06 cyc/tile-K) | `kernels/g1_minimal_matmul_split_compute.cpp:320`, `:367` → `kernels/g1_minimal_matmul_split_kwalk.hpp:189` |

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
   - Changes: `g1_minimal_matmul_split_program_descriptor.py` (`BANK_LOCAL_SWIGLU_XCHG`, `xchg_plan`, `xchg_partners`, `_attach_xchg`, `CB_XCHG = 25`, two semaphores) and the reader / writer / compute kernels under `GM_SWX`.
   - Split: under swiglu the bank split uses one-column units, 8 classes, "row" placement plus row fill. Each up core's writer sends the gate partner its K-accumulated up block straight from `cb_partials` (partials format, fp32 under fp32 DEST) over NoC1 into `CB_XCHG`, with a READY / DATA semaphore handshake.
   - Shared rows (`BANK_LOCAL_SWIGLU_XCHG_SPLIT`, even block_m): the gate core keeps rows [0, M/2) and sends its other gate rows to the up core, which keeps [M/2, M). Both cores run the existing SwiGluMul `eltwise_chain` epilogue on half the rows.
   - Where it applies: every swiglu cell whose own split choice is R1b. That flat 1-D N split is the code it replaces; it remains only as the fallback for the inexpressible cases above.
   - **Carve-out** (`BANK_LOCAL_SWIGLU_XCHG_SCOPE = "r1b"`): cells whose split is R1a keep R1a. Earned by a measured regression: q512 gate_up 156.2 → 206.1 µs when forced, and the cost model mis-ranks it (115.9 vs 118.3 estimated).
   - Instrumentation (PERMANENT): `wr_swx_ready`, `wr_swx_wait_partials`, `wr_swx_wait_ready`, `wr_swx_send`, `wr_swx_wait_data`. The zone-hash check finds no collisions, and on the focus the zones cover the whole kernel span.
   - The old pair-unit bank swiglu (`BANK_LOCAL_SWIGLU`, default False, never production) is still an off knob.
2. **A-stream rounds** (`kernels/g1_minimal_matmul_split_rx_split.hpp`, writer's rotating-injector branch).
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
- **Artifacts:** `perf_experiments/t2p2_{swiglu_bank_exchange,swiglu_pair_placement,act_stream_rounds,swiglu_stream_epilogue}/`, each with its graduation patch, plus the shim tests under `tests/.../g1_minimal_matmul_split/perf_experiments/t2p2_*`.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `dataflow_kernel_lib::ReceiverPipe::receive(round)` (mcast pipe, `mcast_pipe.inl`) | capability | `receive()` fuses "ack round r's sender" (consumer_ready.up) with "wait for / clear round r's data-ready flag" in one call. A rotating injector therefore cannot ack round r+1 and THEN spend its idle time issuing its next turn's reads: the work sits either before its own send or before its ack (which gates the next sender). Needed: `receive_ack(round)` / `ready(round)` (non-blocking poll) / `receive_wait(round)` as separate calls. Also: a data-ready flag carrying the round number, so acking one round ahead would be safe by construction (it is not today, so that faster option was left out). | 47400 (A stream alone, focus, bank split); 248400 (f256_ctx whole op) | 41600; 230700 | `kernels/g1_minimal_matmul_split_writer.cpp:300` → `kernels/g1_minimal_matmul_split_rx_split.hpp` |

The exchange itself uses no raw LLK: standard dataflow API (`noc_async_write`, semaphores) and the existing `eltwise_chain` SwiGluMul epilogue.

## Refinement 19 — Interleaved tall, narrow matmuls on all cores (PDL 1×1 convs read in place)
- Date: 2026-11-18
- **Type:** perf. No SUPPORTED change.
- **Bench:** `tests/.../perf/test_g1_minimal_matmul_split_perf_r19.py` (the ten `placement=interleaved` PDL LOOSE_CASES at PDL's config: bfp8 × bfp8 → bfp8, bfp8 bias, LoFi, fp32 DEST, L1 output). Knobs: `G1_MINIMAL_MATMUL_SPLIT_KNOBS`, `_ONLY`, `_PLAN`, `_CHECK`, `_FORCE="grid_m,grid_n[,placement]"`. Scripts: `agent_logs/r19_run.sh`, `r19_timeline.py` (per-core zone timeline), `r19_guard.sh` (all perf files, base vs new).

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
- **Unit:** every `test_g1_minimal_matmul_split*.py` except the precision matrix: 268 passed. The new file: 13 passed.
- **Tests added:**
  - `tests/ttnn/unit_tests/operations/g1_minimal_matmul_split/test_g1_minimal_matmul_split_tall_split.py`:
    - Plan pins: M-only split, B resident and multicast, cap on.
    - Numerics for every epilogue family: A in DRAM / L1, ragged M, addcmul gate row.
    - The parked / alternate knobs.
    - A split whose last rectangle is one core.
  - `perf/test_g1_minimal_matmul_split_perf_r19.py` (perf guard representative of the new path).

### Issues encountered
- Concurrent multicasts from every core of a rectangle serialize (distributed B: 57 µs); parked.
- The cap measured differently on DRAM A and L1 A, and by core count; hence the M-only, ≥ 64-core gate.
- An A/B script restored the descriptor and reader from HEAD over uncommitted edits once. They were re-applied from the session's patches and re-verified: the same R19 numbers and the tall-split tests 13 / 13. Every later A/B ran only on committed trees.

### Helper bypasses
None. The B delivery uses `dataflow_kernel_lib` `McastArgs` faces (one-shot fixed sender; parked: rotating + Counter). A uses `TensorAccessor` plus `set_read_trid` / `async_read_barrier_with_trid`. Compute is unchanged.

---

## g1_minimal_matmul_split Phase 0 — the seed adapted to the minimal_matmul_split API
- **Date**: 2026-11-27
- **What was done** (op_design.md, rewritten by the planner for this API):
  - Op file: the stock signature (`chunks=3`, `dim`, `bias_tensor`, `fused_activation`, `config` — never read,
    `memory_config` defaulting to A's, `dtype`, `compute_kernel_config`, `fuse_swiglu`), always a list; contract
    checks 1–5 (`ValueError`, stock phrases, stock order) before `validate()`; registry axes dtype / weight_dtype /
    layout / fp32_dest_acc_en / bias / activation + taggers alignment / chunks / chunk_tiles;
    `default_compute_kernel_config()` = HiFi2, fp32 DEST, no approx.
  - Removed every path this API cannot reach: R2 / R3 / R4 (sharded A, dram-sharded B, in-place outputs), batched B
    (`grid_b`, `block_batches`, `weight_batch_stride`), A as K segments, relu / addcmul epilogues — host knobs,
    descriptor builders, kernel branches, `a_segments.hpp`, `g1_minimal_matmul_split_ds_act.hpp`. CT / RT arg layouts
    compacted; CB indices of the surviving CBs unchanged.
  - **R1b-bank for chunked outputs**: `out_chunks::write_row` now takes the block's first global output column and
    walks a column stride across chunk boundaries, so `bank_eligible` no longer requires `chunks == 1`.
    `bank_tail_policy` keys on the per-chunk row width (a core's columns stay in one bank when every chunk row is a
    whole number of bank rounds).
  - **Swiglu exchange ownership** (design: Inter-Tensix contracts): the writer no longer waits / pops `cb_partials`.
    Compute pushes a one-page `cb_xchg_token` after the K-walk; the writer exports the partner rows from the fronted
    block, flushes, and pushes `cb_xchg` as the credit; compute waits `cb_xchg` before popping `cb_partials` — on idle
    and one-sided cores too.
  - `plan()` / new `regime()` exposed; `test_g1_minimal_matmul_split_regimes.py` pins the regime per shape class and
    runs the knob-forced fallbacks (plain R1, flat R1b incl. pair-unit swiglu, R1e) end to end.
- **Tests**: acceptance 70 / 70; regimes 11 / 11; golden suite 270 passed, 710 xfailed (outside SUPPORTED),
  72 skipped (INVALID), 0 failed.
- **Device kernel time, LOOSE_CASES** (p300c, 110 cores, one fresh-cache profiled run each):

  | Case | Regime | This run | Stock (achievable) | Seed | Roofline |
  |------|--------|----------|--------------------|------|----------|
  | single-block QKV (1, 2304, 6144) × 9216, 3 chunks | R1a | 1107.9 µs | 1244.6 µs | 1104 µs | 1226 µs |
  | double-block QKV prompt (1, 256, 6144) × 9216, 3 chunks | R1b-bank | **284.6 µs** | 452.9 µs | 331 µs | ~263 µs |
  | double-block QKV img (1, 2048, 6144) × 9216, 3 chunks | R1a | 951.4 µs | 1216.2 µs | — | — |
  | time_mod (1, 1, 6144) fp32 × 52224, bias, 17 chunks | R1b-bank | **1432.1 µs** | 2310.7 µs | 1626 µs | ~1409 µs |
  | VAE QKV (1, 1, 16384, 512) × 768, bias, 3 chunks | R1a (72 cores) | 189.5 µs | 181.5 µs | — | ~93 µs |

  The two weight-streaming cases moved because the bank-run B stream now serves chunked outputs (the seed fell back to
  the flat R1b split whenever `chunks > 1`).
- **Finding (lamp L7, VAE QKV)**: the one case slower than stock. `split_cost` ranks every candidate on its DRAM term
  (~147k cycles ≈ 109 µs for the chosen 9 × 8 R1a vs 190 µs measured), so the model does not separate the tall-narrow
  candidates; with R1a forced off it picks a 43-core split (≈ 300 µs), and the 103-core M-only R1 split is priced out
  by per-core B re-reads (R1e needs B resident, 786 KB). What has to change: a write-rate-aware term for this
  write-bound shape (25 MB out vs 17 MB A) and an R1e variant that streams B in K-blocks instead of holding it
  resident. Not attempted in this phase.

## g1_minimal_matmul_split Phase 0 — Verification
- **Date**: 2026-11-27
- **What was done**: Verifier pass on the Phase 0 implementation (code review, golden suite + `eval.verify_supported`,
  precision baseline, refinement queue in `op_requirements.md`, report in `verification_report.md`).
- **SUPPORTED at Phase 0**: dtype=[bfloat16, bfloat8_b, float32], weight_dtype=[bfloat16, bfloat8_b], layout=[TILE],
  fp32_dest_acc_en=[True, False], bias=[False, True], activation=[none, swiglu], alignment=[tile_aligned,
  m_non_aligned], chunks=[single, split], chunk_tiles=[even, odd]; EXCLUSIONS fp32 operand × 16-bit DEST
  (permanent), bias × swiglu (Phase 0 only).
- **Accuracy achieved**: worst case of each setting, measured on 4 shapes × 5 configs with
  `test_g1_minimal_matmul_split_precision_baseline.py`:

  | Setting | PCC | max_abs_err | rel-RMS | ULP p99 |
  |---|---|---|---|---|
  | HiFi4, fp32 DEST, bf16 | 0.9999985 | ≤ 0.016 | 0.0017 | 4 |
  | HiFi2 (model config) | 0.999994 | — | 0.0046 | — |
  | 16-bit DEST, bfp8 B, K = 4096 | 0.99992 | — | 0.016 | — |
  | fp32 A → bf16, HiFi2 | — | — | 0.0071 | — |
  | swiglu | — | — | 0.0019 | — |

  The got/true ratio spread is broad in every config, so no scale bug. 16-bit DEST carries a +0.4 … +1.1 %
  rounding bias; stock `ttnn.matmul` shows +0.3 %.
- **Golden suite at Phase 0** (`verifier_report.json`): 256 supported_pass, 710 xfail_expected, 72 invalid_skipped,
  0 supported_fail, 0 xpass_drift, 0 xfail_wrong_mode. All 5 LOOSE_CASES and 9 FEATURE_CASES pass.
- **Issues encountered (fixed by the verifier)**:
  - **DRY: host knob values restated in the kernels.** The kernels carried their own defaults:
    - `TAIL_NC_PCT` 50 in `tail_split.hpp`, already drifted from the host's 36;
    - `GM_LINE_WINDOW` / `GM_LINE_STARTUP` in the reader and writer.
    - Now the host is the only source: it passes the line-stream knobs to every DM kernel, and the kernels `#error`
      without them. No behaviour change: LOOSE_CASES within noise.
  - **l1_ledger.md** brought back in line with the code: the R1e `cb_weight_tiles` size and the `cb_output_tiles`
    write batch.
- **Tests added**: `test_g1_minimal_matmul_split_precision_baseline.py`. The acceptance file
  (`test_g1_minimal_matmul_split.py`) and the regimes file are unchanged; 84 + 19 tests pass.

## Refinement 1 — Fused epilogue completion: exact GELU, and bias with SwiGLU
- Date: 2026-11-27
- What was done:
  - SUPPORTED["activation"] += "gelu"; dropped the Phase 0 EXCLUSION `{bias: True, activation: swiglu}`. The entry
    point passes `gelu` (exact GELU, `(GELU, False)` / `UnaryWithParam(GELU, 0)`) to the descriptor as a compute CT
    arg (index 19); the swiglu-with-bias walk is kernel epilogue code 4 (`EPILOGUE_SWIGLU_BIAS`, `epilogue_code()`).
  - GELU, all compile-time branches, initialized once at boot (`ActivationInitHelper`), applied on the packer thread
    at the final pack of the accumulated sum: `matmul_block`'s `Activation` slot (epilogue none, `Out` target — the
    one-K-block direct pack, multi-K-block reload, operand residency), `add_bias_bcast_rows`' `Activation` slot (bias,
    after the add), and the `NONE_RAW_WALK` raw K-walk's streamed identity copy (`kw::copy_tiles<batch, Act>` calls
    `apply_activation_from_pack` in place of `tile_regs_wait`). R1e uses the same compute walks.
  - Bias + swiglu: the reader's `read_row` now follows `read_weight`'s CB column map (swiglu gate / up permutation into
    the row's two halves; bank stride), so row tile c biases CB column c on every path (incl. the R1e B-multicast
    tail). Off the exchange, the bias add rides the swiglu chain itself: each `CopyTile` becomes
    `BinaryFpu<Add, partials (Strided), bias row (Row bcast, Offset base 0 / half_n)>` — one pass, no in-place step.
    Under the swiglu partner exchange the reader gets epilogue "bias" (one-column units + its own columns' row) and
    compute biases its own block in place before the "block packed" token (streamed `BinaryFpu -> PackTile` on
    `cb_partials`, per-tile credit on the exact-one-block ring), so the partner receives already-biased columns.
  - Deviation from op_design 5d (recorded there): `add_bias_bcast_rows(out_buf == partials_buf)` is not used — its
    TileRowMajor path reserves the row group on the output before popping it from the partials, which is a reserve on
    a full CB on the exact-one-block ring (deadlock). Reused: the existing swiglu chain, `add_bias_bcast_rows`,
    `matmul_block`, the raw K-walk, the reader's bias row read. Added: one operand-load factory (`swiglu_operand`), the
    exchange's in-place bias chain, the `Act` template slot on `kw::copy_tiles` / `kw::matmul_accumulate_interm`.
  - No L1 change (`_footprint`, the ledger sizes unchanged); ledger data-movement budget updated for the bias read
    under the exchange / pair units.
- Accuracy achieved (bf16 x bf16, HiFi2, fp32 DEST, vs fp32 torch with exact erf GELU): R1a 512x1024x1536 gelu
  PCC=0.999992 relRMS=0.0050; bias+gelu PCC=0.999992 relRMS=0.0045; R1b-bank exchange 256x1536x3072 bias+swiglu
  PCC=0.999989 relRMS=0.0072; R1a bias+swiglu PCC=0.999989 relRMS=0.0072; R1e 4096x256x384 bias+gelu PCC=0.999992
  relRMS=0.0044.
- Golden test progress: targeted slice (`gelu` cells + `swiglu x bias=True` cells): 200 passed, 0 failed, 250
  xfail_expected (all Refinement 2 axes — weight_dtype=float32 / k_non_aligned — or the permanent fp32 x 16-bit-DEST
  EXCLUSIONs), 36 invalid-skipped; translated `test_linear_split_swiglu[bias-1/2/3]` and
  `test_linear_split_variable_chunks_with_bias` pass. Prior baseline 256 supported_pass (+200 from this refinement).
- Perf: the epilogue-none program is compile-time identical (gelu=0, epilogue code unchanged): PERF FOCUS 1
  1107.5 -> 1107.8 us, PERF FOCUS 2 287.3 -> 288.9 us (one fresh run each, within noise).
- Issues encountered: None (every new path passed first run; no hang).
- Tests added: `test_g1_minimal_matmul_split_regimes.py::test_epilogue_regime` — 14 cases: gelu / bias+gelu / bias+swiglu
  on R1a, R1b-bank (incl. the swiglu partner exchange, asserted), M=1 17-chunk bias+gelu, pair-unit bank runs
  (exchange off), flat (gate, up) permutation, R1e (gelu, bias+gelu, bias+swiglu), deep-K gelu on the raw K-walk
  (forced) and on the helper walk. Unit dir: 117 passed, 1 skipped.

## Refinement 2 — fp32 weights and K not tile-aligned
- Date: 2026-11-27
- What was done:
  - `SUPPORTED["weight_dtype"]` += `ttnn.float32`, `SUPPORTED["alignment"]` += `"k_non_aligned"` (op file only). No
    kernel or program-descriptor change was needed — the pass condition of /numeric-formats-metal held: every CB page
    format already derives from its tensor (`cb_weight_tiles` / `CB_WEIGHT_STAGE` = B's dtype, the bias row = the bias
    tensor's dtype, `cb_partials` = the DEST width), `matmul_block` / the raw K-walk own the unpacker reconfig, and the
    L1 solve / `split_cost` already price `b_tile_bytes` (4 KB for fp32). The bank-local stream's
    aligned-page == tile check holds for fp32 tiles. `tensor_k_tiles = ceil(K / 32)` was already the geometry and the
    padded K tile's A columns / B rows are zero (ttnn.from_torch), so it is multiplied as is on every K-walk.
  - Observed: on 512x1024x1536 bias, fp32 B moves the cost model from R1a to R1b-bank (B bytes double) — a cost-model
    choice, not a fallback; fp32 A x fp32 B on the same shape stays R1a.
  - `UnpackToDestFp32` on the partials reload was not needed: every fp32-output cell passes `(float32, True)`.
  - Ledger: `cb_weight_tiles` format row now lists fp32. No L1 change (no CB added / resized beyond the B-dtype
    page size the solve already accounts for); every INPUTS shape with fp32 B fits (LOOSE / FEATURE cases are all
    bf16 B).
- Accuracy achieved (HiFi4, fp32 DEST, vs fp32 torch on the device-held operand values): fp32 A x fp32 B
  384x1536x3072 PCC=0.999999 relRMS=0.0015 (fp32 out; srcA/srcB TF32 truncation), 15x15x288 PCC=1.000000
  relRMS=0.0012, M=1 1024x1088 17 chunks PCC=1.000000 relRMS=0.0014; bf16 A x fp32 B 384x1536x3072 PCC=1.000000
  relRMS=0.0020, K=1500 R1b-bank PCC=0.999991 relRMS=0.0020; K=100 bf16 PCC=1.000000 relRMS=0.0017 (bf16 outputs
  are bf16-rounding bound).
- Golden test progress: targeted slice (every `weight_dtype=float32` / `alignment=k_non_aligned` cell, all
  activations): 250 passed, 0 failed, 170 xfail_expected — all of them the two permanent fp32 x 16-bit-DEST
  EXCLUSIONs — 48 invalid-skipped; translated `test_linear_split_dtypes[fp32]` and
  `test_linear_split_variable_chunks[15-15-96-1..6]` pass. SUPPORTED == TARGET; the only remaining xfails are the
  permanent EXCLUSIONs. Prior baseline 456 supported_pass (+250 from this refinement).
- Perf: no program change for any previously supported cell (op-file-only diff), so no device-ns can move.
- Issues encountered: None.
- Tests added: `test_g1_minimal_matmul_split_regimes.py::test_format_regime` — 16 cases: K not tile-aligned on the
  one-K-block walk, R1a (bias+gelu), R1b-bank (plain and the bias+swiglu partner exchange), M=1 17 chunks, R1e, the
  deep-K helper walk and raw K-walk (multi K-block); fp32 B on R1a / R1b-bank (incl. exchange) / R1e bias+swiglu /
  deep-K raw walk, fp32 A x fp32 B on R1a gelu and M=1 bias, and fp32 B x K=1500 bank bias+gelu. `_plan` / `_run`
  take A / B dtypes (bias in B's dtype). Unit dir: 133 passed, 1 skipped.

## Refinement 3 — Speed up the perf-flagged profile (single-block QKV): balance and block shape
- Date: 2026-11-27
- What was done (two knob-level levers on the epilogue-none raw K-walk, the walk PERF FOCUS 1 runs on):
  - **Measured first.** Phase-0 behaviour 1105.9 µs = R1a over 11 × 10 rect_t, 7 × 29 regions in two 7 × 15 N-blocks
    (1 × 3, bk 10): 210 computed tiles per core. Ablation: compute + output only 1054.0 µs (≈ 36 cycles per tile-K at
    HiFi2, FPU-bound), data movement only 863.2, both stubbed 233.5 — the walk binds, DM adds ~52 µs.
    Forced block shapes (perf/test_perf_qkv_blocks.py): 7 × 29 one block (fp32 accumulator 831 KB → bk 3, 1 × 1)
    1186.6 µs; 7 × 32 regions at 1 × 4 (2 × 7 × 16, bk 9) 1173.0; one 7 × 32 block bk 2 1194.7. 1 × 3 and 1 × 4 run
    at the same rate per tile, so the subblock area does not pay; the padded column does. Deeper rings (depth 3, bk 7,
    injector prefetch) 1114.9 and split lines 1107.8: the DM exposure is not ring depth.
  - **Column clip** (`CLIP_PADDED_COLUMNS = True`, compute define `GM_CLIP_COLS`): compute now gets the region's
    `cols_valid` (compute RT arg 2; the swiglu-exchange role moves to 3) and the raw walk computes only each block's
    valid columns — `kw::matmul_accumulate_interm(..., n_cols)` runs the whole 1 × sb_w subblocks then a 1 × tail
    subblock (`kw::math_tail`, runtime width; the unpack MOP takes ct_dim at run time and every 1 × w walk is the same
    reuse-A replay), skipping subblocks wholly past the valid columns (zero-column blocks too); a multi-row subblock
    walk computes its straddling subblock whole. The CB protocol is unchanged; the unwritten padded columns are the
    ones the writer already drops. 7 × 29 in 15-wide blocks now computes 203 tiles per core.
  - **K head ramp on the epilogue-none raw walk** (`NONE_RAW_WALK_RAMP = True`): the raw walk lays A out with the
    delivery's row stride whatever the epilogue, so `k_head_ramp(..., none_raw=True)` now ramps it too (it was
    limited to epilogue walks because epilogue none used to run on the helper). Host predicate `none_raw_walk()` is the
    single source for the raw-walk gate (define + ramp + clip); not with the R1a injector prefetch (legacy deliveries).
  - Reused: the raw K-walk, the reader / writer's `cols_valid` clip, the Perf-2 head ramp schedule. Added: the tail
    subblock + n_cols argument, two host knobs, `none_raw_walk()`. No L1 / DRAM-traffic change (ledger note added).
- Device time (p300c, one fresh-cache profiled run each, same session): PERF FOCUS 1 1105.9 → **1055.9 µs (−4.5 %)**;
  clip only 1074.8, ramp only 1086.3. New ablation: compute-only 1015.2 µs (= 203/210 of before), DM-only 857.4.
  Guard set (before → after, µs): QKV img 2048 (R1a) 949.4 → 938.2, prompt 256 (R1b-bank) 289.3 → 286.0, QKV 2304 +
  GELU 1459.8 → 1423.8, 4096 × 1536 × 5120 (R1a, nkb 6) 367.0 → 368.3, 512 × 5120 × 3072 (R1b-bank) 145.4 → 145.8,
  QKV 2304 swiglu 1103.3 → 1103.3. Bias / swiglu / R1e walks are compile-time unchanged.
- Finding (remaining headroom): the walk is FPU-bound at ~35 cycles per tile-K on 203 tiles; the rest of the gap to the
  858 µs peak is the uniform split's 203 vs 188.5 tiles (Refinement 5) and ~41 µs of exposed line-multicast DM.
  `split_cost`'s `padded_work` still prices nominal blocks (kept so no other shape's split changes); a clip-aware
  `padded_work` would let the ranking see the clipped walk. Also observed: exact GELU on the epilogue-none raw walk's
  streamed copy costs ~370 µs on this shape (1423.8 vs 1055.9) — the packer-thread GELU on 203 tiles per core is
  the binding stage there.
- Accuracy achieved: PCC=0.999994, relative RMS=0.0044 on the flagged shape (bf16 × bf16, HiFi2, fp32 DEST) —
  unchanged (the clip and the ramp are bit-for-bit the same K order per valid tile); 4096 × 1536 × 5120 relRMS 0.0046;
  GELU 0.0056; clip regime tests at HiFi4 under `helpers.TOLERANCES`.
- Golden test progress: targeted slice — all 5 LOOSE_CASES + bf16 epilogue-none cartesian + test_regression:
  59 / 59 passed; bf16 GELU cells 36 / 36 passed. Unit: acceptance + regimes 111 + 12 new, precision baseline 19
  (1 skipped).
- Issues encountered: None (no hang; every variant correct first run).
- Tests added: `test_g1_minimal_matmul_split_regimes.py::test_column_clip` (12 cases: tails of width 1 / 2 / 3, a
  zero-column block, three N-blocks, a 2 × 2 subblock straddler, plain R1; each with / without the ramp, plain and
  GELU); `perf/test_perf_qkv_blocks.py` (perf tooling, opt-in `G1_MINIMAL_MATMUL_SPLIT_PERF=1`: knob / forced-shape
  / ablation variants on the flagged shape and the guard set).

## Refinement 4 — Speed up the second perf-flagged profile (prompt-stream QKV): weight streaming at the DRAM roofline
- Date: 2026-11-27
- What was done:
  - **Measured first** (`perf/test_perf_prompt_stream.py`, one fresh-cache profiled run per variant, p300c 110 cores).
    Prompt QKV (1, 256, 6144) × 9216, 3 chunks, R1b-bank, 8 × 3 tiles per core: default 286–292 µs over 5 runs; B
    stream alone (compute + A stubbed) 266.3; no compute 271.6; no B 140.5; all stubbed 37.7. `time_mod`: default
    1436 ≈ B alone 1436 (purely B-bound).
  - **Lamp L3 levers, as named**: `ACT_STREAM_DEPTH` 3 / 5 / 6 / 8+ → 293.7 / 285.7 / 279.9 / 276–279 µs (the solve
    shrinks `block_k`, depth caps at 7). **B ahead (`trid_double_issue`)**: new knob `ACT_STREAM_B_AHEAD` (reader
    defines `GM_B_AHEAD` / `GM_B_DEPTH`): the R1b reader reserves the next K-blocks' ring slots, issues their bank
    runs under per-K-block trids and retires only the oldest before its push. It LOST: 2 / 3 / 4 K-blocks in flight →
    301.9 / 339.3 / 342.3 µs (B alone 266 → 284; `time_mod` 1437 → 1479 / 1599). More bytes in flight per core is
    contention, not latency.
  - **Per-core / per-bank-class zone breakdown** (device log, `rd_reserve` / `rd_barrier`, NCRISC end per core): the
    wall was set by bank class 0 (mean 254 µs vs 248–251 for the other seven; its row-5 fill cores at 263–267 even in
    the B-only ablation), while most cores idled in `rd_reserve`. Banks 0 and 4 share an endpoint row (home row 9);
    NoC0 delivers responses EAST along the endpoint row first, and the shared row was split by |x − home x|, giving
    bank 4 the cores at x 4–6 (and fill cores west of its home) whose responses wrap round the row through bank 0's
    first links. B-ahead made exactly those cores worse (bank-0 row-8 cores 249 → 284).
  - **Fix: `BANK_LOCAL_ROW_METRIC = "east"`** (host-only, `bank_layout` "row"): the shared-home-row split, the fill
    order and the near-first run order use the NoC0 eastward distance `(x − hx) mod gx + |y − hy|`. Bank 4 keeps x ≥ 7
    on the shared row; bank 0 takes x 0–6. Old metric kept as `"manhattan"`.
  - Reused: `bank_layout`'s "row" placement, its fill loop and `_even_runs`; the reader's R1b K-walk and its
    `weight_base` ring addressing (as the R1a prefetch). Added: the distance metric knob, the parked
    `ACT_STREAM_B_AHEAD` branch in the reader (`act_stream_b_ahead()`), no CB / kernel file / descriptor branch.
- Device time (one fresh-cache run each unless noted; manhattan → east, µs): **prompt QKV 291.7 → 256.2** (median of
  5 before ≈ 290, of 3 after 256; roofline 262.8; Phase 0 283.5), **`time_mod` 1432.1 → 1299.7** (roofline 1409),
  B-only floor 268.0 → 240.7 (236.3 in a repeat), all eight bank classes now finish within 232–236 µs. Guard set:
  mid 512×5120×3072 145.4 → 143.9, prompt bias+GELU 337.3 → 307.5, prompt swiglu partner exchange (×18432) 545.2 →
  497.6, M = 128 bias 4096×6144 138.7 → 118.3. R1a / R1e / plain R1 shapes are untouched (no bank split, compile-time
  identical). On top of the new placement: B-ahead 2 → 254.1 (prompt) / 1325.1 (`time_mod`), depth 5 / 6 / 8 →
  253.6 / 249.9 / 252.5 — all inside this board's run-to-run noise (default 247.8–259.8 in repeats), so depth stays
  4 and B-ahead stays parked at 1 (byte-identical stream).
- Finding (remaining headroom): the B stream is now balanced at the bank rate (~480 GB/s B-only); the ~20 µs between
  the B-only floor and the op is compute / A-round coupling on a few late cores (e.g. one bank-4 core at 259 µs with
  everything else ≤ 253). `split_cost` still prices the bank split at `BANK_LOCAL_DRAM_BYTES_PER_CYCLE = 330`
  (~445 GB/s); the measured rate is higher now, but re-pricing would move other shapes' regime choices, so it is left
  for the tournament rounds. `split_reader` (B on both DM RISCs) was not built: the per-class ablation shows the
  stream bank-bound and balanced, not issue-bound.
- Accuracy achieved: PCC=0.999994, relative RMS=0.0046 on the prompt QKV (bf16, HiFi2, fp32 DEST); `time_mod`
  PCC=0.999991 relRMS=0.0049; bias+GELU 0.0041; swiglu exchange 0.0082; mid 512 0.0046; M = 128 bias 0.0033 —
  unchanged by the placement (each output column's K order is the same; only its core moves).
- Golden test progress: targeted slice — all LOOSE_CASES + FEATURE_CASES + test_regression (magnitude / all-positive /
  bit-identical): 24 / 24; cartesian cells of the bank-split shapes (time_mod form 1×1024×1088, deep K 32×4096×512,
  wide N 512×256×8192): 234 passed, 90 xfailed (the permanent fp32 × 16-bit-DEST EXCLUSIONs), 0 failed.
- Issues encountered: None (no hang; B-ahead correct at every depth, just slower).
- Tests added: `test_g1_minimal_matmul_split_regimes.py::test_bank_row_split_east` (6 host-only cases: every unit owned
  once and the shared home row split east, plain and swiglu-exchange units); `perf/test_perf_prompt_stream.py` (perf
  tooling, opt-in `G1_MINIMAL_MATMUL_SPLIT_PERF=1`: knob / ablation variants on the prompt QKV, `time_mod` and the
  bank-split guard set). Unit: acceptance + regimes 123 + 6 passed.

## Refinement 5 — Single-block QKV toward the FPU peak: a non-uniform region split
- Date: 2026-11-27
- What was done:
  - **Measured first.** Phase-in 1058.4 µs: R1a 11 × 10 rect_t, 7 × 29 per core (two 7 × 15 blocks).
    - A probe of the target region (11 × 9 grid of 6 × 32, 66 of 72 rows): 1022.6 µs; compute only 960.0 (= 192/203);
      DM only 855.0. So the tile count moves the compute floor as predicted.
    - Every rectangle split needs ≥ 7 × 29 = 203 tiles per core. 12 × 9 bands of 6 × 32 = 192 fit only as a fold.
  - **Fold** (`FOLD_SPLIT`, placements `fold_t` / `fold`, `fold_core()`): a logical grid one band longer than the physical
    width (`FOLD_MAX_EXTRA_BANDS = 1`). The main rectangle is rect_t (fold: rect); the extra band sits in the spare physical row
    below it, with cross band j at x = j.
    - Every core owns an equal region, so the walk, kernels, CBs and grid-uniform lockstep are unchanged. The diff is host-only.
    - One line of the other axis becomes irregular: its main row plus its extra cell (two rectangles).
    - Lines: `fold_line_objects()` / `_line_objects()` build one `ttnn.Mcast` per group of lines the helper's receiver order
      can express (e.g. the main rectangle's columns), and one per irregular line. Injectors are explicit
      (`McastExplicitFixedSenderConfig`). A channel's objects share its semaphore ids (core-disjoint). There is one reader
      kernel per (roles, act object, weight object). Split lines are off for folds (rotating senders need rectangles).
  - **Irregular-line mode** (`FOLD_EXTRA_CELL`):
    - "receive" (main-row injector multicasts, then sends the K-block again to the extra cell): 1043.0 µs, DM only 952.0.
      The second full B copy serializes on the injector's NoC port.
    - "inject" (default; the line injects from its extra cell, whose own rectangle is a loopback): 1037 µs, DM only 884.7.
    - "self_read" (the extra cells read their own B, one more DRAM pass): 1100.1 µs, DM only 1060.1. Parked.
  - **Gate:** a fold replaces the best rectangle only when it is ≥ `FOLD_MIN_GAIN` (3 %) cheaper in `split_cost` and both are
    compute-bound (K-walk ≥ `FOLD_MIN_WALK_RATIO` = 1.5 × every other term). Folds of the rectangle's orientation rank
    first (12 × 9 fold_t 1037 vs 9 × 12 fold 1044 µs; same cost). `choose_split_among()` is the cost ranking, factored out
    of `choose_split()`. The legacy (non-cost-model) path never takes a fold.
  - Reused: the R1a reader / writer / compute unchanged (region via RT args, roles via CT args), the Mcast helper's
    irregular receiver sets and self-only groups, `injector_offsets`.
    Added: two placements, the line-object builder, `_attach_fold_channels`, five host knobs.
  - Tried and lost (the remaining exposure is the last block's drain, not line throughput):
    - split lines on the 6 × 32 region, staged at bk 6: 1018.9 vs 1020.3 µs (flat);
    - `TAIL_NC_PCT` 0 / 20 / 50: 1053.9 / 1048.9 / 1043.0, vs 1037.1 at 36;
    - 4 × 6 × 8 blocks: 1347.5 µs;
    - 3 × 6 × 12 blocks: 1117.8 µs.
- Device time (p300c, µs, fold vs rectangle, one fresh-cache profiled run each unless noted):
  - Flagged single-block QKV HiFi2 none: **1037.1 / 1037.5 / 1038.9 vs 1058.4 / 1059.3 / 1059.9 (−2.0 %)**.
  - The same shape with bias 1039.7 vs 1110.8 (−6.4 %), swiglu 1011.8 vs 1104.3 (−8.4 %), GELU 1342.0 vs 1418.8 (−5.4 %),
    HiFi4 1883.6 vs 1938.0 (−2.8 %).
  - 512 × 5120 × 3072 bfp8 B swiglu HiFi4: 148.4 vs 178.4 (−17 %).
  - 384 × 1536 × 3072 bfp8 B swiglu HiFi4: 51.8 vs 61.5 (−16 %).
  - VAE QKV swiglu HiFi4: 212.0 vs 214.5.
  - Unchanged plans (byte-identical programs): img 2048, prompt 256, time_mod, every HiFi2 mid / VAE LOOSE case.
  - Refused by the walk-ratio gate (measured before it existed): 512 × 5120 × 3072 fp32 A HiFi4 215 vs 173, swiglu 191 vs
    186, VAE QKV HiFi4 195 vs 187, 384 × 1536 × 3072 fp32 A × bfp8 B 65 vs 62.
  - Host plan diff over 496 (shape × dtype × epilogue × fidelity) configs: 26 change, all of them the QKV 2304 family plus
    a few walk-bound bfp8 B / HiFi4 swiglu mid-size calls.
- Finding (remaining headroom):
  - Compute only on the fold is 965.7 µs; the op is 1037 µs.
  - The ~72 µs gap is the drain of every core's last 6 × 16 block (≈ 21 MB written at once). Its NoC0 share takes ~80 µs on
    the top-left cores vs ~32 µs elsewhere, so core end times range from 986 to 1037 µs (per-core zones `rd_tail_write` /
    `wr_tail_wait`). The rectangle split shows the same gradient (1015–1059 µs).
  - Next: a per-core tail NoC share for R1a (the bank split's `TAIL_POLICY`, by hop count) and an output order that starts
    the last block's writes earlier. The 858 µs FPU peak would also need the 35 → 32 cycles per tile-K of the HiFi2 walk.
- Accuracy achieved: PCC=0.999994, relative RMS=0.0044 on the flagged shape (bf16, HiFi2, fp32 DEST), unchanged (each
  output tile's K order is the same; only its core moves). GELU 0.0056, swiglu 0.0082, bias 0.0034; HiFi4 fold guard
  0.0017–0.0019; fold regime tests under `helpers.TOLERANCES`.
- Golden test progress: targeted slice (every 384 × 1536 × 3072 and 512 × 8192 cell, all LOOSE_CASES, FEATURE_CASES,
  test_regression): 180 passed, 60 xfailed (the permanent fp32 × 16-bit-DEST EXCLUSIONs), 0 failed. No SUPPORTED change.
- Issues encountered: None (every fold variant was correct on its first run; no hang).
- Tests added:
  - `test_g1_minimal_matmul_split_regimes.py`:
    - `test_fold_lines_cover_the_grid` (host: every core on one line per channel, injectors in-line, objects expressible,
      role flags);
    - `test_fold_split` (fold_t / fold × inject / receive / self_read × none / bias / swiglu, end to end, 18 cases);
    - `test_fold_chosen_for_single_block_qkv` (plan pin).
  - `perf/test_perf_qkv_blocks.py` (opt-in perf tooling): fold / probe / block variants and `test_fold_guard` (fold on vs
    off on every changed plan class).
  - Unit dir: 171 passed.

## Perf 1 — perf tournament round 1 (PERF FOCUS: single-block QKV (1, 2304, 6144) × 9216, 3 chunks)
- **Date**: 2026-11-27
- **Focus config** (LOOSE_CASES[0], exact): bf16 × bf16, TILE, DRAM interleaved, HiFi2, fp32_dest_acc_en=True,
  math_approx_mode=True, no bias / activation. All in SUPPORTED. Plan before: R1a fold_t 12 × 9 (108 cores), region 6 × 32,
  two 6 × 16 N-blocks, block_k 11, sb 1 × 4, K deliveries 4 6 7 9 | 15 × 11 | 1, cb_output_tiles 2 row groups (64 KB).

### Measured breakdown (before; one fresh-cache profiled run each, µs)
Cumulative peel. `GM_ABLATE_OUT` (new perf-tooling define, `out_chunks.hpp`) stubs the output tile writes; `GM_ABLATE_DM`
stubs the operand reads and line multicasts; `SKIP_COMPUTE` stubs the math.

| variant | µs |
|---|---|
| full | 1037.6 |
| compute + output writes | 963.9 |
| compute + input DM | 930.5 |
| compute only | 900.1 (≈ 33 cycles per tile-K; 32 is the HiFi2 floor = 874 µs) |
| input + output DM, no compute | 886.7 |
| input DM only | 784.7 |
| sync only | 140.6 |

Zone timeline (`profile_log_device.csv`):
- Every core starts writing its last block's output at about 981 µs and finishes between 987 and 1038 µs. That is 21.2 MB at about
  370 GB/s; the DRAM-write ceiling, 90 % of 512 GB/s, would be about 46 µs.
- Block 1's `cmp_matmul` runs 468–533 µs against about 450 µs compute only: the streamed copy blocks on `cb_reserve_back(cb_output_tiles)`
  while the writer drains block 1. The cause in both places: a block's 96 output tiles become final only in its last
  K-delivery, which was 1 tile wide (about 3 µs of math).

**Ranked headroom:**
1. **Output drain, paid twice: 107 µs** (full − (compute + input DM)).
2. **Input-DM stalls: 30 µs alone, 74 µs with interplay.**
3. **Compute: about 3 % above its floor.** That is inside the noise band, at roofline, and got no idea.

Gate: the drain rate is about 81 % of the DRAM-write ceiling, so the headroom is in overlap (about 50 µs per block end),
not in rate (about 11 µs).

### Portfolio (3 experiments; `perf_experiments/<slug>/`)
| idea | verdict | focus µs (base → best) | domain |
|---|---|---|---|
| `tail_drain_overlap` — never end a block on the ragged remainder delivery | **WIN** | 1037.3 → 1012.9 | everywhere the head ramp runs; no exception |
| `drain_noc_balance` — drain rate / balance (reader-assisted drain, bank-staggered row walk, per-bank NoC choice) | **WIN** (`rec` composite) | 1038.8 → 1010.0 | rec: regressions on reader- or DRAM-bound walks without its bind bit; rotation regresses rows narrower than the bank count |
| `block_out_buffer` — whole-block `cb_output_tiles`, L1 paid for by `block_k` | **WIN** | 1037.0 → 982.5 | everywhere, with fallback to free L1; no measured exception |

Option menus (all variants bit-identical output: PCC 0.999994, relRMS 0.00438 on the focus shape).

**`tail_drain_overlap`**
- (a1) remainder folded into the ramp (4 6 7 10 | 15 × 11): 1013.4 / 1012.4. **Graduated.**
- (a2) remainder delivered first: 1023–1025. Null; the next delivery lands late behind it.
- (b) (a1) plus a row-group-major window over the last two deliveries: 1022–1031. Null; it waits for the last delivery to land.
- Guard set (one run each): img 2048 938.6 → 918.5, bias −0.6 %, swiglu −0.4 %, GELU −0.9 %; 4096 × 1536 × 5120 and mid
  512 flat.

**`drain_noc_balance`** (base median 1038.8)
- Bank-stagger rotation `rot1`: 1028.6. VAE (3-tile rows) +4 to +8 µs.
- Per-bank NoC by hops: 1037.7 (null). By column: 1054.0 (regression).
- Reader takes 36 % of every block (`all_pct`): 1020.8. With rotation: 1009.5, but VAE 206.9 (regression).
- `idle_pct` (offer only while the reader is idle): 1031.3.
- `rec` (idle offers + a bind bit when walk-bound + rotation on rows ≥ banks): 1010.0. img −1.5 %; VAE, prompt and mid flat.
- (a) per-core NoC share: null. Reader and writer already finish together under the 36 % cut.

**`block_out_buffer`**
- "price" rule (whole block, block_k 11 → 9): 982.5 / 983.7. **Graduated.**
- block_k 8, whole block: 986.0.
- block_k 10 with 5 or 4 of 6 row groups: 1010.4 / 1011.2.
- Controls, block_k 10 / 9 / 8 with 2 row groups: 1023.7 / 1020.8 / 1026.8. So the whole-block buffer alone is worth −38 µs.
- A ring depth 1: 1723.6.
- Aliasing: none provably safe. `cb_partials` is re-reserved whole by the next block, and the rings already hold its deliveries.
- Guard set: img 2048 −5.4 %, 4096 × 1536 × 5120 −15.2 % (free L1), swiglu −2.4 %, GELU −0.6 %, prompt and mid flat.

### Graduated (each the op's single path; the code it replaced is gone)
1. **Whole-block output CB** (`_out_block()` in the descriptor, `Blocking.depth_out`; the CB is sized from it).
   - `choose_blocking()` applies `_out_block()` to every solve, the xchg solve included. There is no knob and no dual path.
     `DEPTH_OUT` (2) is now only the floor.
   - Carve-outs, by meaning:
     - A one-block core or a one-K-block walk has no block boundary to decouple, so its `block_k` is never cut.
     - The R1b stream (operand mode 2) only takes free L1. It is DRAM-bound, and its ring depth / `block_k` set its stream rate
       (Refinement 4 measured depth 3 / 5 / 8 = 293.7 / 285.7 / 276–279 µs).
   - Where nothing fits, the current sizing stays (inexpressible).
2. **Tail placement in the K schedule** (`kernels/g1_minimal_matmul_split_kschedule.hpp`, `gm_ks::Sched`).
   - With the ramp, the ragged remainder is merged into the last head deliveries when it is smaller than the first head;
     otherwise it is inserted, sorted, into the ramp. The last delivery is always a whole `block_k`.
   - It is still the single source for the reader, the writer, the line stream and compute.
   - `GM_K_RAMP = 0` is still the legacy identity, host-checked over 497 (bk, nkb, last) combinations.
   - No carve-out.
   - The focus shape now runs 3 5 6 8 8 | 18 × 9.
3. **Bank-staggered row walk** (`out_chunks::write_row`, option (b) of `drain_noc_balance`; host define `GM_OUT_ROT_MIN`
   = the output buffer's interleaved bank count).
   - A contiguous row covering every bank starts at a per-core column offset `(x + 3y) % banks`. Ownership stays on the
     position, so each RISC's tail share is still a contiguous run.
   - The in-order walk is the `rot = 0` case of the same code.
   - Carve-out (earned by measurement): rows narrower than the bank count are not rotated. VAE 3-tile rows measured +4 µs;
     their start bank is already set by their column offset.
   - Measured on top of 1 and 2: 4096 × 1536 × 5120 311.0 → 294.7 (−5.2 %), swiglu −1.0 %, focus −0.6 %, the rest flat.

**Not graduated:** `rec`'s reader-assisted drain of every block (the offer protocol, the idle word, the bind bit).
- Its target was block 1's drain gating compute. Graduation 1 removes that gating, so it is superseded.
- It also carries measured regressions on reader- and DRAM-bound walks.
- Its bind bit is deadlock-unsafe on the R1a prefetch, R1b B-ahead and split-line reserves unless those reserves poll.
- It was not measured stacked on the graduated op. It is a candidate for round 2 if the final drain stays hot.

### Whole op (one fresh-cache profiled run each, same session; µs; `perf/test_perf_t1_guard.py`)
| case (path) | before | 1 + 2 | 1 + 2 + 3 (graduated) |
|---|---|---|---|
| **focus single-block QKV (R1a fold, raw walk)** | **1037.4** | 976.6 | **970.3** (−6.5 %) |
| prompt QKV 256 (R1b-bank) | 251.7 | 257.7 | 252.4 (flat; same plan) |
| img QKV 2048 (R1a rect) | 939.5 | 882.3 | 883.4 (−6.0 %) |
| time_mod (R1b-bank, fp32 A, bias, 17 chunks) | 1306.2 | 1309.7 | 1298.8 (flat) |
| VAE QKV bias (R1a, bias epilogue) | 191.0 | 190.4 | 191.5 (flat) |
| QKV 2304 bias (raw bias walk) | 1039.0 | 989.3 | 985.4 (−5.2 %) |
| QKV 2304 GELU | 1341.9 | 1332.0 | 1330.9 (−0.8 %, flat) |
| QKV 2304 swiglu | 1012.3 | 983.8 | 974.0 (−3.8 %) |
| 4096 × 1536 × 5120 (R1a helper walk) | 366.4 | 311.0 | 294.7 (−19.6 %) |
| mid 512 × 5120 × 3072 (R1b-bank) | 144.2 | 144.3 | 144.1 (flat) |

No regression beyond noise on any guard case.

Peel after graduation (focus): full 969.8, compute + output 932.0, compute + input 923.0, compute only 900.0, DM only 852.9,
input only 788.3. Exposed DM is down from 137 to 70 µs (output 47, input 38).
- Next (round 2): the final block's drain. It is now overlapped with a 9-tile last delivery, but its tail still sets the end.
- Next (round 2): the input-line stalls. DM-only is now 853 µs against 900 µs of compute.

### Accuracy, tests
- **Accuracy:** unchanged. Every output tile's K order and accumulation are the same; the schedule moves only delivery boundaries.
  Focus PCC 0.999994, relRMS 0.00438; bias 0.00335; GELU 0.00560; swiglu 0.00823.
- **Golden suite:** 730 passed, 72 skipped (INVALID), 250 xfailed (outside SUPPORTED), 0 failed.
- **Unit dir** (acceptance, regimes, precision baseline): 171 passed. The guard set also ran under `--dev` with no hang.
- **Tooling added:**
  - `perf/test_perf_t1_guard.py`, the guard set at each LOOSE_CASE's exact config.
  - `GM_ABLATE_OUT` and `G1_MMS_VARIANTS` variant selection in `perf/test_perf_qkv_blocks.py` (the peel variants).

### Helper bypasses — none
No raw-LLK path was added or changed this round:
- Graduation 1 is host-only.
- Graduation 2 is a constexpr schedule header.
- Graduation 3 is dataflow address order only.

The existing raw K-walk and SwiGLU bypasses are unchanged; their justifications stay at their sites.

## Perf 2 — perf tournament round 2 (PERF FOCUS: single-block QKV (1, 2304, 6144) × 9216, 3 chunks)
- **Date**: 2026-11-27
- **Focus config** (LOOSE_CASES[0], exact): bf16 × bf16, TILE, DRAM interleaved, HiFi2, fp32_dest_acc_en=True,
  math_approx_mode=True, no bias / activation. All in SUPPORTED. Plan (unchanged by this round): R1a fold_t 12 × 9
  (108 cores), region 6 × 32, two 6 × 16 N-blocks, block_k 9, sb 1 × 4, rings depth 2, whole-block output CB.

### Measured breakdown (before; one fresh-cache profiled run, µs)
Cumulative peel (`perf/test_perf_qkv_blocks.py`):

| variant | µs |
|---|---|
| full | 970.2 |
| compute + output writes | 934.2 |
| compute + input DM | 922.9 |
| compute only | 899.9 (≈ 33 cycles per tile-K; the HiFi2 floor of 32 is 874) |
| DM only | 850.6 |
| input DM only | 788.8 |
| sync only | 160.6 |

New PERMANENT zone `cmp_wait_in` (raw K-walk, around each delivery's two `cb_wait_front`s; read on TRISC0). It splits
starvation from math. Per-delivery median compute waits:
- block 1 (cold head ramp 3 5 6 8 8): 7.5 / 3.6 / 2.2 / 2.8 µs;
- block 2 (warm, the same ramp): 0.04 / **8.0 / 4.8 / 6.8 / 2.1** µs;
- every steady 9-tile delivery: 0.04 µs. Total 40.0 µs per core, in lockstep.

Tail:
- Compute ends on every core at 935.3–935.7 µs.
- Kernel ends form a smooth gradient over the grid, from 938 µs (top-left) to 971 µs (bottom-right). Median tail 15 µs, worst 35.
- On the worst core, the writer's first last-block row group takes 43 µs.
- The NCRISC is at the 125-zone marker cap (its per-delivery zones), so `rd_tail_write` is dropped on this shape. The tail was
  read from the kernel-span ends.

**Ranked headroom** (gated against the ceilings):
1. **Final output drain, 35 µs worst core.** 21.2 MB at about 390 GB/s against a 460 GB/s DRAM-write ceiling. Part rate/fairness
   (starved corner cores), part structural: the whole last block finalizes in its last delivery.
2. **Warm block-2 head, 21.7 µs.** The ramp's 3-tile first delivery leaves the next one a ~7 µs window, during block 1's drain.
3. **Cold block-1 head, 16 µs.** 7.5 µs of it is first-delivery latency.
4. **Compute, ~26 µs above the HiFi2 floor.** 3 %, at the roofline band.

### Portfolio (3 experiments, cap 3; `perf_experiments/<slug>/`)
| idea | verdict | focus µs (base → best, the experiment's own session) | domain |
|---|---|---|---|
| `warm_block_schedule` — no ramp on warm blocks: wide 8/9-tile deliveries prefetched across the block boundary | **WIN** | 970.1 → 958.3 (median of 4) | everywhere the ramp runs; no exception |
| `final_drain` — dynamic NoC split of the last block's drain + eager streamed copy | **WIN** | 971.0 → 960.9 (median of 3) | contiguous-row outputs; R1b bank-local stride inexpressible as written |
| `kwalk_issue_rate` — cut the raw K-walk's per-tile-K overhead | **WIN (small)** | 971.6 → 966.5 (median of 3); compute only 900.3 → 894.1 | every raw-walk shape, bit-identical |

**`warm_block_schedule`** (precision: PCC 0.9999942 / relRMS 0.0043799 for every option). Not bit-identical: 9 of 21.2 M
outputs differ by at most 3.9e-3, because moving delivery boundaries changes the DEST vs packer-L1 accumulation split.
- **front** (narrow deliveries first: warm 8 × 6 | 9 × 16): 958.3. **Graduated.**
- spread: 963.4.
- back: 963.7.
- front plus one extra delivery: 957.7 (= front).
- allwarm (no ramp anywhere): 959.6, focus flat. VAE −9 µs more, but the 1024 swiglu split-line case +1.1 %. Recorded as an option.
- Warm-head waits 21.7 → ~8 µs.
- Domain sweep:

  | case | change |
  |---|---|
  | img 2048 | −1.3 % |
  | VAE QKV bias | −13 % |
  | 8192 × 4096 × 2048 bias | −2.3 % |
  | 4096³ | −1.7 % |
  | bias / swiglu / GELU 2304 | −1.3 / −0.4 / −0.5 % |
  | split-line 1024 swiglu | flat |
  | no-ramp shapes | byte-identical |

**`final_drain`** (every option bit-identical):
- static baseline: 971.0;
- eager copy alone: 967.3;
- dyn, reader-first: ~966;
- dyn + eager, reader-first: 964.1;
- **dyn + eager, writer-first + pipelined reader: 960.9. Graduated.**
- queue 4: 969.5 (worse);
- per-subblock copy: flat;
- no bank rotation under dyn: no difference.
- The first dyn version measured VAE +3.1 %. Writer-first plus the pipelined reader fixed it (VAE −1.5 %).

Per-core ends: 937..971 → 945..962 µs. The final burst now runs at ~440 GB/s.
- Earlier finalization (row-group-major or K-staggered over the last two deliveries, or a narrower last N-block) gains ≤ 2.4–3 µs.
  The last delivery lands only 2.4 µs before compute needs it, and a deeper ring does not fit L1. Null.

**`kwalk_issue_rate`** (isolated 1 × 4, HiFi2, fp32 DEST, bf16, inner 9; cycles per tile-K):

| option | cycles per tile-K | result |
|---|---|---|
| base | 32.69 | — |
| unpacker idle | 32.69 | the overhead is math-side |
| **fold** (row-end SETRWC folded into the row's last MVMUL, `CLR_AB`) | **32.47** | bit-identical on 10 regimes. **Graduated.** |
| one 32-entry replay per tile | 32.465 | null |
| stock row MOP `matmul_block_k<row_mop>` | 32.466 | regresses 2 × 2 (32.94) and cannot run the 1 × w clip tail |
| drop the pass_begin offset write | no gain | null |
| drain-free commit (unsafe ablation) | 32.22 upper bound | not built (hazard-prone) |

The hypothesis "MVMUL issue rate" was refuted: replay vs MOP issue costs nothing.

### Graduated (each the op's single path; the code it replaced is gone)
1. **K-walk fold** (`kw::math_call`, g1_minimal_matmul_split_kwalk.hpp). The per-row SETRWC is deleted. Every raw walk, no
   carve-out.
2. **Per-block K schedule** (`gm_ks::Walk` in the kschedule header).
   - A core's first block walks the cold ramp (`Sched`). Every later block walks `wn = ceil(tk / bk)` deliveries, the last a whole
     bk, the rest balanced, narrow first.
   - Reader, B line, A line (writer), raw K-walk and helper walk all index it, and the line streams locate rounds through
     `Walk::locate`. The single-schedule indexing it replaces is gone.
   - The variant knobs (`GM_K_WARM`, `GM_K_ALLWARM`, `GM_K_WARM_EXTRA`) were not graduated.
   - No carve-out: where the warm deliveries would be narrower than the ramp's first one, or with no ramp, `Walk` is `Sched` by
     construction.
3. **Dynamic tail split + eager streamed copy.**
   - `kernels/tail_dyn.hpp`, `out_chunks::write_tile`, and the host `_attach_tail_split(dyn=...)` (+2 × `TAIL_DYN_QUEUE`
     semaphores, knobs `TAIL_DYN_UNIT` = 4 / `TAIL_DYN_QUEUE` = 2). The writer is a non-blocking dispatcher, writer-first; the
     reader takes overflow units, pipelined.
   - The streamed copy (`stream_out`) now moves each row group right behind its own last pass on EVERY block. The
     one-behind copy and the serialized post-walk last-row-group copy are deleted.
   - The experiment measured eager on the last block only. The non-last blocks were not measured separately. Compute-only moved
     893.8 → 897.2 µs with all three stacked, which is inside noise, so it is one path.
   - **Carve-out (inexpressible, earned):** bank placement (R1b, `GM_OUT_STRIDE != 1`, non-contiguous output columns with
     their own per-bank NoC policy) keeps the static `tail_split` cut. Expressed as `#if defined(TAIL_SEM_Q0)` (the host
     attaches the queue only when `placement != "bank"`). prompt 256 / mid 512 / time_mod run it and are flat.
   - The experiment had swapped the reader's per-delivery `MaybeDeviceZoneScope`s for a compile-out macro, to stay under the
     NCRISC marker cap. **Not graduated**: the zones are permanent.

Instrumentation added (PERMANENT):
- `cmp_wait_in`: the K-walk's per-delivery operand wait.
- `wr_tail_dyn`: the writer's whole dynamic last-block drain.
- `cmp_out_tail` now times the last row group's eager copy.

### Whole op (same session, clean JIT cache, one fresh-cache profiled run each; µs; `perf/test_perf_t1_guard.py`)
| case (path) | before | after | change |
|---|---|---|---|
| **focus single-block QKV (R1a fold, raw walk)** | **971.0** | **944.9** (repeats 946.4 / 946.3) | **−2.6 %** |
| prompt QKV 256 (R1b-bank) | 255.8 | 253.3 (253.7 / 253.8) | flat |
| img QKV 2048 (R1a rect) | 887.2 | 861.8 | −2.9 % |
| time_mod (R1b-bank, fp32 A, bias, 17 chunks) | 1304.0 | 1327.2 / 1310.4 / 1304.3 | flat (noise) |
| VAE QKV bias (R1a, bias epilogue) | 191.4 | 164.5 | −14.1 % |
| QKV 2304 bias | 986.4 | 965.8 | −2.1 % |
| QKV 2304 GELU | 1331.4 | 1323.1 | −0.6 % |
| QKV 2304 swiglu | 974.4 | 963.3 | −1.1 % |
| 4096 × 1536 × 5120 (R1a helper walk) | 295.7 | 288.4 | −2.5 % |
| mid 512 × 5120 × 3072 (R1b-bank) | 144.3 | 144.2 | flat |

- No regression on any guard case. The 2.6 % focus gain sits at the edge of the stated 2–3 % noise band, but the zones
  account for it: the compute waits fell 40.0 → 28.5 µs per core, compute-only fell 899.9 → ~894–897, and the tail is
  balanced.
- Stacked on the focus (one run each):

  | stack | µs |
  |---|---|
  | fold + warm | 952.2 |
  | + dyn tail + eager | 947.2 |

  After all three:
  - compute ends at 921.6 µs on every core;
  - kernel ends span 924–947 µs with no corner gradient;
  - the remaining exposure is the cold head (~16 µs), warm head (~12 µs) and the DRAM-bound final burst (~25 µs).
- Next (round 3, if any): the final burst is now at the DRAM-write rate. Only earlier finalization would move it, which needs
  ring depth (L1). Also the cold first-delivery latency. allwarm is a candidate for short-K walks (VAE −9 µs).
- Methodology note: after `git checkout HEAD` of the kernels the JIT cache served a MIX of stale binaries (a reader with
  one schedule, compute with the other), and the before-run hung on qkv_2304_gelu. Clearing
  `built/tt-metal-cache*/kernels/g1_minimal_matmul_split_*` fixed it. Every number above is from cleared-cache builds.

### Accuracy, tests
- Accuracy: focus PCC 0.999994, relRMS 0.00438 (unchanged); bias 0.00335; GELU 0.00560; swiglu 0.00823; VAE 0.00333;
  time_mod 0.00491. The fold and the dynamic tail are bit-identical; the warm schedule moves delivery boundaries
  (same PCC / relRMS to 7 digits).
- Golden suite: 730 passed, 72 skipped (INVALID), 250 xfailed (outside SUPPORTED), 0 failed. No SUPPORTED change.
- Unit dir (acceptance, regimes, precision baseline): 168 passed, 1 skipped. The guard set also passed under `--dev` (watcher,
  NoC sanitizer): 10 / 10, no hang.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| compute_kernel_lib::matmul_block (and LLK `matmul_block_k<row_mop=true>`) | capability | No multi-tile matmul without a per-tile DEST-offset write (SETC16). The stock row MOP, which does fold the row end into its last MVMUL, writes the DEST offset per row per k-step with more than one reuse row. It also fixes ct at init, so the runtime-width 1 × w column-clip tail needs a MOP re-init. This round's addition is the row-end SETRWC folded into the last MVMUL (`CLR_AB`). | not measured whole-op this round; isolated 35.63 cyc/tile-K (helper, t2_raw_kwalk_hxw), 32.94 at 2 × 2 (row MOP) | 966.5 µs focus whole op (from 971.6 before the fold); isolated 32.47 cyc/tile-K | g1_minimal_matmul_split_kwalk.hpp:145 |
| no helper covers this (dataflow write-completion queries; `noc_async_writes_flushed` family) | capability | No non-blocking "have this RISC's writes left L1" query, and no non-blocking "can a write be issued now" check. `noc_async_writes_flushed()` blocks, which stalls a dispatcher on a starved NoC. Needed: a non-blocking flushed-count query and a cmd-buffer-ready query in the dataflow API. The bypass reads `NIU_MST_NONPOSTED_WR_REQ_SENT`, `noc_nonposted_writes_num_issued` and `noc_cmd_buf_ready`. | 971.0 µs focus (static `tail_split`, the API path) | 960.9 µs focus (dyn + eager, experiment session) | tail_dyn.hpp:59, :125 |

Both bypass sites carry their measured justification in the kernel-head comment.
