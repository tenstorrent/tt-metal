# Operation Requirements: g1_linear

## Definition
- **Formula**: `out = act(A' @ B' + bias)`.
  - `A' = transpose_a ? A^T(last two dims) : A`, shape (..., M, K).
  - `B' = transpose_b ? B^T : B`, shared (K, N) or batched (..., K, N).
  - `bias` is a row (N,) / (1, …, 1, N) broadcast over every output row.
  - `act ∈ {identity, relu, silu, gelu (exact erf)}`.
- **PyTorch Reference**:
  ```python
  def g1_linear_ref(a, b, bias=None, transpose_a=False, transpose_b=False, activation=None):
      a = a.transpose(-1, -2) if transpose_a else a
      b = b.transpose(-1, -2) if transpose_b else b
      y = a.float() @ b.float()
      if bias is not None:
          y = y + bias.float()            # torch.broadcast_shapes(y.shape, bias.shape)
      act = {None: lambda t: t, "relu": torch.relu, "silu": torch.nn.functional.silu,
             "gelu": torch.nn.functional.gelu}[activation]   # exact erf GELU
      return act(y)
  ```
- **Import Path**: `from ttnn.operations.g1_linear import g1_linear`
- **Function Signature** (stock `ttnn.linear`'s):
  ```python
  g1_linear(input_tensor_a, input_tensor_b, *, bias=None, transpose_a=False, transpose_b=False,
            memory_config=None, dtype=None, program_config=None, activation=None,
            compute_kernel_config: ttnn.ComputeConfigDescriptor = None, core_grid=None) -> ttnn.Tensor
  ```
  - `program_config` and `core_grid` are accepted and never feed the plan.
  - `program_config.fused_activation`, when set, is the activation.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16, bfloat8_b, float32]
- **SUPPORTED weight_dtype**: [bfloat16, bfloat8_b, bfloat4_b]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: alignment ∈ {tile_aligned, m_non_aligned}; weight_batch ∈ {single, batched}; transpose = none only
- **SUPPORTED op-specific axes**: fp32_dest_acc_en ∈ {True, False}; placement ∈ {interleaved, dram_sharded}; bias ∈ {none, row}; activation = none only
- **EXCLUSIONS**:
  - `{dtype: float32, fp32_dest_acc_en: False}`: permanent, a prompt MUST rule.
  - `{placement: dram_sharded, weight_batch: batched}`: removed by Refinement 1.
- **Regimes built**: R1, R1a (+ split lines), R1b, R1b-bank, R1d, R1e (interleaved); R4 (dram_sharded).
- **Cores**: the whole grid on every model call (110 cores on 11×10; R4 uses 90–110 bank workers).
- **Compute config**: `compute_kernel_config` honored (fidelity, approx, DEST width). Default HiFi4 + fp32 DEST.
- **Golden baseline**: 403 supported_pass, 0 supported_fail / xpass_drift / xfail_wrong_mode, 1511 xfail_expected,
  288 invalid_skipped (`verifier_report.json`). All 22 LOOSE_CASES pass and beat stock.
- **PERF FOCUS status**:
  - Focus 1 (prefill gate_up, A in L1): 72.2 µs against a 59.2 µs roofline (1.22×).
  - Focus 2 (decode MLP down): 29.0 µs against a 27.2 µs roofline (1.07×).

> **Anchor note.** Perf 1's target contract is already fully in Phase 0's SUPPORTED: `feature_spec.LOOSE_CASES[0]`,
> i.e. (1, 128, 5120) × (5120, 8704), bf16 × bfp4, output bf16, LoFi, `fp32_dest_acc_en = True`, interleaved
> with A in L1 interleaved, no bias, no activation. So Refinements 1 and 2 are free to take the remaining
> generality gap in difficulty order (hardest first).

### [x] Refinement 1 — Transposes (a, b) on every interleaved regime + dram_sharded with a batched weight

**Goal**: add `"a"` and `"b"` to `SUPPORTED["transpose"]`. Remove the `{placement: dram_sharded, weight_batch: batched}`
EXCLUSION so those cells pass. All of it is operand addressing in the readers / injectors plus one compute
pre-pass, as designed in `op_design.md` ("Transposes", "Mechanism caps", CB `cb_act_transposed`).

- **transpose_b (knob-turn).**
  - Every B reader and injector reads logical tile (k, n) from stored page `b·weight_batch_stride + n·tensor_k_tiles + k`:
    the R1 / R1d reader, the R1a column-line injectors, the R1e B multicast injector, and the R1b reader.
  - The unpacker transposes in1: `matmul_block<transpose=true>`, plus the same flag in both raw K-walks
    (`kw::matmul_accumulate_interm` and `none_raw_walk`) and their `matmul_block_init`.
  - `bank_eligible()` returns False under transpose_b (bank runs exist only on untransposed B).
- **transpose_a (phase addition).**
  - Every A reader and injector reads `page_A` transposed: the R1 reader, the R1a row-line injectors (incl. split
    lines), and the R1b / R1b-bank writer injectors.
  - New compute block op `transpose_act_kblock`: per K-block `transpose_block` from `cb_act_tiles` into
    `cb_act_transposed` (index 8). Its page format is Float16_b for bf16 / bf8b A and Float32 for fp32 A; never
    bfp (re-quantization).
  - It runs as the helper's `PreKBlockFn` with `InitMode::ShortAfterPreKBlock`, with in0 bound to
    `cb_act_transposed`.
  - The raw K-walks need the same binding. If they cannot, gate them off under transpose_a, the way
    `kwalk_expressible` already gates residency.
  - The L1 solve prices the `transpose_a · bm·bk·t` term (`_footprint`, ledger row 8).
  - `act_resident` is disabled under transpose_a.
- **dram_sharded × batched weight (knob-turn, batch is independent).**
  - R4 workers address B per batch: the bank shard holds every batch's K rows for its column slice.
  - The A rounds iterate per batch: the A shard holds every batch's rows for its K slice.
  - The output shard holds `M_pad_total` = all batches' padded rows (already the output contract).
  - If the R4 walk cannot express it in this pass, partial-tick (`[~]`) with the EXCLUSION kept and file
    `Refinement 1b`.

**Verifier notes**:
- **Why first.** It is the hardest remaining generality item: it touches every regime's dataflow page maps and
  adds a compute phase. Refinement 2 (activations) is compute-only and lands cleanly on top of it.
- **No skill covers it.** `/memory-layouts` is RM↔TILE, not operand transposes.
- **Constraints.** Transposes appear only in stock tests, never in a model call, so their perf is not a target.
  Even so, the non-transposed paths must not slow down:
  - every new branch is a CT arg;
  - the LOOSE_CASES are re-measured against the Phase 0 table in `verification_report.md`.
- **Prompt MUST rule.** Read the stored operand in transposed order in-kernel. No host transpose, no separate
  device pass.
- **Ledger.** `l1_ledger.md` row 8 must become a live row.

**Done when**:
- every golden `transpose=a` / `transpose=b` cell passes on the interleaved placement (the dram_sharded ×
  transpose cells stay INVALID);
- every `dram_sharded × batched` cell passes;
- `test_g1_linear.py`'s transpose support-or-refuse cases now take the "supported" branch and pass;
- `test_regression.py` stays bit-identical;
- no LOOSE_CASE regresses beyond noise (~3%).

### [x] Refinement 2 — Fused activations: relu, silu, gelu (with and without bias)

**Goal**: add `"relu"`, `"silu"`, `"gelu"` to `SUPPORTED["activation"]`, for both the `activation=` string /
`UnaryWithParam` form and `program_config.fused_activation`. Implement the `op_design.md` Epilogue table:

| Bias | relu | silu / gelu |
|---|---|---|
| none | `LastBlockTarget::OutWithRelu` | `Out` + `SiluActivation` / `GeluActivation<0>` on the final pack |
| row | `pack_relu_config` around the bias helper (the existing ACT_RELU arm) | `add_bias_bcast_rows<…, NoPostBias, SiluActivation / GeluActivation<0>>` after the raw Interm walk |

Also:
- `ActivationInitHelper<…>::init()` runs once after `compute_kernel_hw_startup`.
- `ACTIVATIONS` and the compute `static_assert` are extended.
- The same compute kernel serves R4, so dram_sharded cells unlock together with interleaved ones.

**Verifier notes**:
- **Ordering.** After Refinement 1, so the transpose × activation cells (≈180 of the xfail bucket) unlock here
  rather than needing a second pass.
- **Prompt MUST rules.**
  - The activation runs on the accumulated result, after the bias, before the pack: never on a spilled K-block
    partial, never a second pass.
  - `gelu` is the exact erf form. The chain `Gelu<>` / default `gelu_tile_init()` is the fast approximation and
    fails the HiFi4 tolerance near 0.
- **Build it performantly.** `NONE_RAW_WALK` is gated to `activation == none`, so a no-bias activation drops to
  the helper `Out` walk on the multi-K-block splits where the raw walk was measured faster (seed Refinement 11 /
  t2). The raw walk's streamed identity copy of the last K-block is a natural place for the packer-side
  activation. Either fuse it there, or measure the fallback on a multi-K-block bias-free shape and record the delta.
- **PACK_RELU reset.** It must be reset (`ReluConfig::none()`) before the next block's partial spills.
- **No skill covers fused epilogues.** The design's Epilogue table + `sfpu_activation_helpers.hpp` +
  `bias_add_helpers.hpp` are the references.

**Done when**:
- every golden `activation ∈ {relu, silu, gelu}` cell passes. That includes the bias, transpose and dram_sharded
  crosses: every TARGET cell except the INVALID ones and `{fp32, fp32_dest_acc_en=False}`;
- the translated `test_linear_with_compound_activation`, `test_linear_fused_activation_numerical_stability` and
  `test_linear_by_passing_in_1D_systolic_array_program_config` xfails pass or refuse only through permanent
  EXCLUSIONS;
- no LOOSE_CASE regresses beyond noise.

### [x] Refinement 3 — Speed up PERF FOCUS 1 (Qwen3.8 prefill MLP gate_up, 128 tokens, A in L1): block / ring knobs

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` is flagged `attention: PERF FOCUS` as the mandatory perf target.
- **Contract:** `_qwen_prefill(128, 5120, 8704, act_buffer="l1")`: (1, 128, 5120) × (5120, 8704), bf16 × bfp4 →
  bf16, LoFi, `fp32_dest_acc_en = True`, A L1-interleaved, B DRAM-interleaved, no bias, no activation; the
  model's `mcast_1d` program config is passed and ignored.
- **Status:** 72.2 µs on R1b-bank, 110 cores. `roofline_ns` = 59.2 µs; stock 105.4 µs. Move it toward the
  roofline.
- **Levers.** Start with the cheap block-surface knobs the planner already exposes (T2,
  `ttnn/ttnn/operations/examples/master.md`: `double_buffer`, `trid_double_issue`, `compute_block_size`,
  `bank_stagger`, `noc_placement`). The `op_design.md` Perf lamps name the regime-specific ones:
  - **A rounds vs ring depth:** co-tune `block_k` (×2: fewer A rounds, ≈`BANK_LOCAL_ROUND_CYCLES` each) against
    `ACT_STREAM_DEPTH` (3 vs 4) and `ACT_STREAM_INJECTORS`.
  - **Fill-row placement:** seam-aware fill-row assignment, since fill cores that stream banks across the +y
    seam finish 10–15 µs after the median core (seed Perf 2 t2); try the `BANK_LOCAL_ROW_FILL` variants.
  - **`BLOCK_K_FLOOR`:** 4 / 16 at LoFi.
- No SUPPORTED change.

**Done when**:
- measured device-ns on the flagged shape improves beyond noise (> 3%), with the golden soft precision gate
  (`LOW_FIDELITY_TOLERANCES[(bf16, True)]`) holding;
- the golden suite is green;
- no regression across the config-spanning guard set. That set is one representative per distinct path ×
  placement: R1 (narrow 1-D split), R1a, R1a-split, R1b flat, R1b-bank, R1d, R1e, R4 (C = 1 and C > 1), with
  bias / no bias and A in DRAM / L1. The rest of the M = 128 prefill family must be in the guard set too: it
  shares the regime and should move with it.

**Outcome**: 72.7 → 67.6 µs median (−7 %, 3–5 fresh runs each, spread ±1.5 µs; stock 105.4, roofline 59.2). PCC
0.999993 / rel-RMS 0.0049, bit-identical K order. The lever is depth-3 rings on A-heavy, B-bound bank walks (`ACT_STREAM_HEAVY_A_DEPTH`, `act_heavy`),
with unchanged blocking. The shallow A ring throttles the round burst and the fast cores' B run-ahead that starved
the fill-row cores. A in DRAM also moves, 74 → 69.7 µs, and so does 256×6144×9216 bf8b, 159 → 152 µs. A-bound shapes
(in_proj, down, qkvg, M = 256 / 512 gate_up) and FLUX.2 linear_2 keep their plans, because the gate refuses them;
ungated, they regressed 6–14 %. The other knobs were measured and parked or left unchanged (changelog): `block_k` caps / re-solve,
front-loaded K, B-ring depth, injectors, `ACT_STREAM_AHEAD`, and the request-hop-aware fill / shared-row placement
(76.7–97 µs). What binds now are two near-equal limits. The A rounds land at ~52.8 µs, after which the median core needs ~6.8 µs for its last
K-block. The fill-row stragglers end their B stream at ~57 µs and their compute at ~66 µs. Next: Refinement 5's tail overlap / A-round restructure,
and fill-core fairness by request pacing or a second-NoC B source. Neither is a block / ring knob, so neither was tried here.

### [x] Refinement 4 — Speed up PERF FOCUS 2 (Qwen3.8 decode MLP down, dram_sharded)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[1]` is flagged `attention: PERF FOCUS (2nd)`.
- **Contract:** `_qwen_decode(1, 4352, 5120, cores=8, in0_block_w=17, readers=2)`: (1, 1, 1, 4352) × (4352, 5120),
  bf16 × bfp4 → bf16, LoFi, `fp32_dest_acc_en = True`. A is L1 width-sharded over K on 8 cores; B is DRAM
  width-sharded, one column shard per bank. The output is L1 width-sharded on the op's own spec.
- **Status:** 29.0 µs on R4, 100 bank workers. `roofline_ns` = 27.2 µs; stock 36.9 µs.
- **Headroom is small (≈7%).** The seed found "compute and the A rounds, not the B stream, set its floor".
- **Levers** (the design's "Decode compute / A-round floor" lamp, T2 in `master.md`):
  - `cores_per_bank` C+1, for smaller per-core compute (`ds_cores_per_bank`, `DS_COMPUTE_SHARE` 0.5);
  - two A shards per round, for half the handshakes;
  - `DS_B_AHEAD` / `DS_DEPTH_WEIGHT` co-tuned. The ring depths are now a single source on `Blocking`.
- Check the batch-32 twin `(1, 1, 32, 4352)` (29.8 µs, 1.10×) moves with it.
- No SUPPORTED change.

**Verifier notes**: the generality queue is exhausted after Refinement 2, so the 2:1 cadence continues with perf
only. This slot takes the second flagged shape because it needs a different lever family (R4 bank streams /
A rounds) than Refinement 3.

**Done when**:
- measured device-ns on the flagged shape improves beyond noise (> 3%) with its soft precision gate holding,
  *or* an ablation shows the remaining gap is the R4 floor (B stream + one A round), recorded with numbers;
- the golden suite is green;
- no regression across the guard set: every dram_sharded LOOSE_CASE (8 / 10 / 10×4 A grids, LM-head 64-column
  granule, C = 1 in place and C > 1 accessor-write output) plus one representative per interleaved path.

**Outcome**: 29.25 → 27.9 µs median (−4.6 %, 6 runs each, down M = 1 and M = 32; roofline 27.2, stock 36.9), PCC 0.999993 /
rel-RMS 0.0048. The seed's diagnosis did not hold: the A rounds are off the critical path (stubbed −0.2 µs), and the B
bank stream already runs at ~96 % of the bank peak, ending at ~26.2 µs. The wall was that stream plus the last 17-tile
K-block's compute (1×1 subblocks at `cw = 5`, ~1.95 µs) plus finalize and write, about 2.5 µs on every core. The
lever is a compute-tail trio on "tail-bound" R4 walks (`ds_tail_bound`: last K-block ≥ 1500 predicted cycles): the
raw bias-free K-walk (`DS_NONE_RAW_WALK`), a K tail split that delivers the last K-block as two pieces
(`DS_K_TAIL = 2`, `GM_K_TAIL` in `g1_linear_kschedule.hpp`), and A ring depth 3 under the split (`DS_TAIL_DEPTH_ACT`).
At depth 2 the split's extra round waits for the slowest worker and lands after the stream. The family also moves:
LM head 106.1 → 98.4, LM last chunk 83.1 → 80.6, in_proj 30.2 → 29.7. out_proj, qkvg and gate_up fall below the
gate and keep their plans (ungated, the split cost out_proj +5 %). What binds now is the bank stream (B alone
26.9–27.7 µs) plus ~1.5 µs of last-piece compute and output write. Measured, not taken: C = 7 (ties), more pieces
(3 and 4 tie or lose), `DS_B_AHEAD = 2` (flat), two A shards per round (moot: A is off the critical path). Next: shave
the last piece further without an extra round, for example by finer B pushes inside the last K-block, consumed
k-outer. It was not tried because it needs a compute walk that consumes B in sub-K-block steps.

### [x] Refinement 5 — Speed up PERF FOCUS 1 (prefill gate_up, A in L1): tail overlap / A-round restructure

**Type**: perf

**Goal**: the same flagged shape and contract as Refinement 3 (`LOOSE_CASES[0]`), measured from wherever
Refinement 3 left it, toward the 59.2 µs roofline. This phase takes the ⭐⭐⭐ T3 restructures that Refinement 3's
knobs do not reach (`master.md`: `shared_input_reuse`, `mcast_topology`, `split_reader`):
- **Tail overlap** (`op_design.md` lamp): `nb_n = 2` per core on the bank split, so N-block 0's 2.2 MB output
  store overlaps N-block 1's B stream instead of serializing after the last B K-block. Cost: a second A broadcast
  sweep, whose ≈30 µs ingress floor is still under the ≈54 µs B floor.
- **A-round synchronization floor:** fewer participating cores per round, e.g. 2–3 rows per bank, so each round
  has fewer acks.

The whole M = 128 family shares this regime at 1.4–1.76× roofline (GDN in_proj 49.9 / 28.3 µs, qkvg
45.6 / 27.2, out_proj 20.1 / 12.4). Report them alongside the flagged shape. No SUPPORTED change.

**Verifier notes**: one T3 restructure per phase (lever-difficulty sizing). If Refinement 3 already took the tail
overlap, this phase takes the A-round restructure, or files a measured null.

**Done when**:
- measured device-ns on the flagged shape improves beyond noise (> 3%) over Refinement 3's result, with its soft
  precision gate holding and `test_regression.py` bit-identical;
- the golden suite is green;
- no regression across Refinement 3's guard set.

**Outcome**: 67.6 → 58.0 µs (−14 %; 5 fresh runs 57.7–58.9; base 67.0–68.8 in the same session), under the 59.2 µs
roofline. Stock is 105.4. PCC 0.999993 / rel-RMS 0.0049, bit-identical (blocking and K order unchanged;
`test_regression.py` 19 / 19). The measured binding was the A-round synchronization. At depth 3, round r waits for
every core to consume K-block r − 3, and the slowest consumer was a B-starved fill core. Its fill row sat one row
above banks 0 / 4's home row, so its NoC0 responses wrapped the +y seam (11 column hops), and its first K-block landed
after 35 µs. Round 3 landed at 45 µs and round 4 at 56 µs on every core.
- **The restructure taken is the A-round participants' placement**:
  - `BANK_LOCAL_REQ_AWARE = "p"` ranks the shared-row deal, the fill choice and the run order by NoC0 response hops.
  - `BANK_LOCAL_FILL_MIN` fills only the cores that lower the busiest core's units: 96 working cores, still 3 columns.
  - Round 4 now lands at 46.8 µs and the median core ends at 52.5 µs.
- **The bank family moves with it** (base → new, µs):
  - gate_up with A in DRAM: 70–72 → 61.
  - down: 40.7 → 36.3; down with A in DRAM: 43 → 37.
  - qkvg: 46.7 → 41.5.
  - M = 64 gate_up: 68 → 60.
  - 256×6144×9216 bf8b: 153–156 → 142.
  - 32×15360×3072: 126.4 → 114.4.
  - FLUX.2 linear_2: 170–177 → 156.
  - Flat: in_proj, out_proj / o_proj, M = 256 / 512.
- **Measured, not taken**:
  - Tail overlap (`nb_n = 2`): its premise is false. The output write tail is ~0.3 µs, and a second A sweep costs
    ≈29 µs of multicast.
  - Home-row B request pacing (`BANK_B_PACE`, parked off): median core 61 → 55 µs on the old layout but no wall
    move; +1.5 µs on the new one.
  - The injector's per-poll turn start: kept, flat.
- **What binds now:** the last bank member's B ends at ~52.8 µs, then one 5.7 µs K-block of compute (wall ~58.5).
- **Next:** an R1b K tail split (`GM_K_TAIL`, as on R4), so that this compute after the last B shrinks to ~2.9 µs.
  Not tried, because the rotating-injector A reads in the writer still address K-blocks by `num_k_blocks`, not
  through `KS`.
