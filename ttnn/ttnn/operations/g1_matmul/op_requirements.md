# Operation Requirements: g1_matmul

## Definition
- **Formula**: `out = act(op_a(A) @ op_b(B))`, where `op_x` swaps the last two dims when `transpose_x` is set, `act` ∈ {identity, relu, silu, gelu (exact erf)}, and `out` is packed in `dtype` (A's dtype by default). Batch rules: single (B's leading dims all 1), batched (equal leading dims), batched_shared_a (A's leading dims all 1, equal ranks ≥ 3).
- **PyTorch Reference**:
  ```python
  def g1_matmul_ref(A, B, *, transpose_a=False, transpose_b=False, activation=None):
      a = A.float().transpose(-1, -2) if transpose_a else A.float()
      b = B.float().transpose(-1, -2) if transpose_b else B.float()
      y = torch.matmul(a, b)
      return {None: y, "relu": torch.relu(y), "silu": torch.nn.functional.silu(y),
              "gelu": torch.nn.functional.gelu(y)}[activation]
  ```
- **Import Path**: `from ttnn.operations.g1_matmul import g1_matmul`
- **Function Signature**: `g1_matmul(input_tensor_a: ttnn.Tensor, input_tensor_b: ttnn.Tensor, *, transpose_a: bool = False, transpose_b: bool = False, memory_config: ttnn.MemoryConfig = None, dtype: ttnn.DataType = None, program_config=None, activation: str = None, compute_kernel_config: ttnn.ComputeConfigDescriptor = None, core_grid: ttnn.CoreGrid = None) -> ttnn.Tensor`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue shape (verifier).** Both PERF FOCUS loose cases already run inside Phase 0 SUPPORTED with their full config contract (bf8b × bf8b, `fp32_dest_acc_en=False`, LoFi, approx on, interleaved with B / A / out in L1 as flagged, weight_batch batched / single, tile-aligned, no activation, output follows A), so the anchor rule needs no unlock. Refinements 1 and 2 are therefore ordered by difficulty: the structurally invasive sharding work comes first, and the lighter axes (addressing, activations, fp32 B) extend that structure afterwards. Cadence: gen, gen, **perf**, gen, gen, **perf**, **perf**.
>
> **Block-model classification.** R1 is a **scheme-change built from an existing topology**: R4's rotating A rounds re-pointed at an N-split of workers, i.e. the K-split A broadcast. R2 is a set of **knob-turns** of the sink selection (routed vs in place) plus spec pickers. R4 is a **phase addition** (`transpose_a_kblock`) plus page-map knob-turns. R5 is a **phase addition** at the final pack plus a format knob-turn. Perf R3 / R6 / R7 are knob-turns and transfer-shape changes on R1d / R1-family. R7 may become a scheme-change (R1f-local).

### [x] Phase 0 — Core Implementation (the g1_matmul API on the genify_matmul seed)

- **SUPPORTED dtype**: [bfloat16, bfloat8_b, float32]; **weight_dtype**: [bfloat16, bfloat8_b, bfloat4_b]
- **SUPPORTED layout**: [TILE]; **fp32_dest_acc_en**: [True, False]
- **SUPPORTED placement**: [interleaved, height_sharded, block_sharded, dram_sharded]; **output_placement**: [follows_a]
- **SUPPORTED shape-derived axes**: alignment ∈ {tile_aligned, m_non_aligned}; weight_batch ∈ {single, batched}
- **SUPPORTED op-specific axes**: transpose_a = transpose_b = False; activation = "none"; output_dtype ∈ {none, bf16, bf8b, fp32}
- **EXCLUSIONS**: `{dtype fp32, fp32_dest_acc_en False}` (precision rule); `dram_sharded × {batched, batched_shared_a}`; transposes × {sharded A, dram_sharded}; `batched_shared_a` × sharded A (all permanent, task rules).
- **Cores**: full grid. The R1 family (R1 / R1a / R1b / R1d / R1e) is chosen by the `split_cost` model; the sharded regimes are R2 / R2a, R3 / R3a and R4.
- **Compute config**: caller's `ComputeConfigDescriptor` passed through. Default HiFi4 + `fp32_dest_acc_en=True` + `math_approx_mode=False` (`default_compute_kernel_config()`).
- **Golden baseline**: 644 supported_pass / 4 supported_fail (harness artifacts and one un-wrapped error type, triaged in `verification_report.md`; the error type is fixed) / 172 supported_marked_xfail (dram_sharded explicit output specs → Refinement 2) / 1581 xfail_expected / 0 xpass_drift / 0 xfail_wrong_mode.

### [x] Refinement 1 — width_sharded placement (regime R4w: A's K-shard rounds broadcast to an N-split of workers)

**Goal**: add `"width_sharded"` to `SUPPORTED["placement"]` (A L1 WIDTH_SHARDED over K, B interleaved DRAM or L1, output L1 WIDTH_SHARDED; with no shard spec the op picks it). Build it as op_design.md's **R4w**:
- The rotating senders are A's shard cores, reusing R4's A-round machinery (`g1_matmul_ds_act.hpp`, `McastRotatingSenderConfig`).
- The workers are the output's shard cores. Each worker reads its own B columns through B's interleaved `TensorAccessor`, issued for round r **before** it waits for round r (stall-shadow).
- `block_m` is the coarsest that fits, with the mechanism cap `s > 1 ⇒ block_m == 1`. A batched B walks rounds batch-major (`ShardRows`).
- The width-sharded output spec picker (`w = ceil(out_n_tiles / C)`, `ceil(out_n_tiles / w)` cores row-wise) lands here. Refinement 2 reuses it for interleaved-A → width-sharded outputs.
- Remove the permanent `transpose_* × width_sharded` / `batched_shared_a × width_sharded` EXCLUSIONS only if they come for free. The task rules allow them to stay.

Moves the 364 `placement=width_sharded` xfail_expected cells (golden cartesian, `test_width_sharded`, translated 1-D multicast tests) to passing, except cells that also need another axis.

**Verifier notes**:
- **First, because it is the hardest structural change.** It adds a new regime on the K-split (dependent) axis. Every later axis (k_non_aligned masking, activations, fp32 B) must also run on it, so building it first lets them extend it once.
- It is a scheme-change in kind but reuses a built topology. R4k (split K + reduce-scatter) is rejected in the design: do not build it.
- Hold it to the performance-conformance bar. Workers fill the output shard grid, B reads are batched per K-block (one barrier per K-block, not per tile), and the A rounds stay on the writer RISC as in R4 (`DS_ACT_ON_WRITER`).
- Local shard data is consumed in place. A's shard is the round source (never re-read through a `TensorAccessor` from its own core), and the output packs in place (`cb_descriptor_from_sharded_tensor`) when the worker owns its whole shard.
- No dedicated skill for cross-core sharding: the topology is stated above.

**Done when**: every golden / acceptance / translated cell whose only refusal was `placement=width_sharded` passes. `test_width_sharded` passes all 3 shapes. Acceptance, regression and every prior golden cell stay green.

### [x] Refinement 2 — Output placements that do not follow A, and every requested shard spec (routed sinks)

**Goal**: add `"interleaved"` and `"sharded"` to `SUPPORTED["output_placement"]`, and honor **every** sharded `memory_config` exactly, with or without a shard spec:
- **Sharded A → interleaved output** (DRAM or L1; `memory_config=None` = DRAM interleaved). R2 / R3 / R4 / R4w take the routed sink: `cb_output_tiles` plus the writer through the output's interleaved `TensorAccessor`, replacing `cb_output_shard`. `_validate_regime_layout` stops refusing it.
- **Interleaved A → sharded output** (HS / WS / BS, explicit spec or op-picked per op_design.md's "Output spec picker" table). The R1 family writes through the sharded output's `TensorAccessor`. R1g (split pinned to the shard grid, in place) stays deferred: no time target.
- **Explicit output specs that differ from the regime's own spec.** Today these are refused by the regime layout gates and show up as **172 `supported_marked_xfail` cells**: every one is `dram_sharded builds its own output shard spec …`, from the translated DRAM-sharded tests (`test_served_shapes_blackhole`, `test_multirow_*`, `test_cores_per_bank`, `test_dram_sharded_multishard_block`, …). Under the prompt rule ("it MUST have exactly the memory_config requested") these must be written exactly. Do it by forcing the routed sink when the requested spec differs; R4 already streams through the output's sharded accessor when `cores_per_bank > 1`. Do the same for HS / BS specs that differ from A's grid / shard height where the routed sink can serve them.
- **COL_MAJOR block-sharded A** (`transpose_mcast` in stock; 2 translated `test_matmul_2d_multiple_output_blocks_per_core` cells now refused by `_block_shard_grid`). R3 with the grid transposed: K over grid rows, M over grid columns.

Moves the 40 `output_placement=interleaved` + 21 `output_placement=sharded` xfail_expected cells, the 6 FEATURE_CASES, `test_output_placement` (8 cases) and the 172 + 2 `supported_marked_xfail` cells to passing.

**Verifier notes**:
- After Refinement 1. The WS spec picker for interleaved-A → width-sharded output is R4w's picker, and R4w needs its own routed sink for the "interleaved" output from a WS A.
- Mostly host-side sink selection plus writer addressing. The routed writer already exists in R1 (interleaved), R3 (`in_place=False`) and R4 (C > 1), so this is a knob-turn per regime, not a new topology.
- Keep the in-place sink wherever the core owns the whole requested shard. Never route what can be packed in place.
- The R4 `out_in_place` property currently also drives the reader's `ds_row_reads` flag. Split "B slice is not whole bank rows" from "output is routed" before forcing routed sinks, or the reader's B addressing changes with the output spec.
- `memory_layout` placement has no dedicated skill.

**Done when**: all `output_placement` cells, FEATURE_CASES and `test_output_placement` pass. `verify_supported` reports **0 `supported_marked_xfail`** (the 172 dram_sharded explicit-spec cells and the 2 COL_MAJOR block-shard cells pass). Every prior cell stays green.

### [x] Refinement 3 — Speed up PERF FOCUS 1: the PDL bilinear-upsample H pass

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags `_upsample_h(32, 122950, weight_buffer="l1")` as the mandatory perf target. The call is MhT (1, 32, 512, 128) @ Y_width (1, 32, 128, 1024), with these settings:
- bf8b × bf8b, LoFi, `fp32_dest_acc_en=False`, `math_approx_mode=True`.
- B L1-interleaved; A and the output DRAM-interleaved.
- weight_batch batched, regime R1d.

Measured at Phase 0 (golden run, `device_kernel_ns`): **65.3 µs on 64 cores**, against roofline `extras.roofline_ns` = **43.5 µs** and stock `achievable_ns` = 123.0 µs. It is bound by the 17.8 MB interleaved output write. The seed measured a write-only floor of 62.6 µs with 1088 B tile writes (~285 GB/s).

Change the output **transfer shape** using the relevant `ttnn/ttnn/operations/examples/master.md` patterns. The design's deferred **R1f `interleaved_bank_runs`** is the first experiment:
- The reader lands B columns class-major.
- Compute packs SubblockMajor with `sb_w = out_n_tiles / nb`.
- Each output write is one contiguous same-bank run instead of one 1088 B page (`tile_reorder`, `read_coalescing`).
- Then `bank_stagger` (start each core's subblock walk at class `core % nb`) and the run-length lamp.
- Also check grid occupancy: the H pass runs on 64 of the grid's cores.

Settle the R1f premise with the one experiment the design names (write-only on the H pass, runs vs per-tile) before building it out. No SUPPORTED change.

**Done when**:
- Measured device-ns on the flagged H pass improves toward its 43.5 µs roofline, and its soft precision gate (LOW_FIDELITY_TOLERANCES bf8b / 16-bit DEST: PCC ≥ 0.999, rel-RMS ≤ 0.06; Phase 0: 0.999875 / 0.0172) still holds.
- The golden suite is green.
- No regression across the config-spanning guard set: one representative per distinct kernel path × layout × placement, covering at least R1, R1a, R1b, R1d, R1e, R2 / R2a, R3 / R3a, R4, and DRAM vs L1 outputs. The other PDL variants (`_upsample_h(19)`, the bf16 H passes, the L1-output H pass) are in the guard set.

**Outcome**:
- **Result.** H pass **67.2 → ~49.5 µs** (device kernel ns; median of 6 fresh runs, range 47.4–51.9). That is 1.14× its 43.5 µs roofline. Precision is unchanged (PCC 0.999875 / rel-RMS 0.0172). L1-output H pass 49.1 → 40.1 µs (2 runs each). 19-channel H pass flat (−1.5%, noise band).
- **R1f refuted.** The design's premise was settled first, write-only: contiguous same-bank runs are slower than per-tile writes (4 / 8 / 32 pages: 73 / 76 / 81 µs; bank-staggered 64 / 67 / 69 µs; per-tile 60–62 µs). R1f was not built.
- **What binds.** The NoC1 paths into the banks. Splitting every block's writes across both NoCs (`OUT_SPLIT_ALL_BLOCKS`, 30% on NoC0) lowers the write-only floor to 45.7 µs. The full op sits ~4 µs above that floor: the read prologue (A plus the first B block before the first write), NoC0 shared between the reader's B / A reads and its write share, and the per-batch post / done lockstep.
- **Next.** Refinement 7's R1f-local or a B multicast inside each batch's 2-core group (cuts NoC0 read traffic), and a 2-deep post mailbox (the writer need not wait on the reader per batch). Not done here: each is a topology change beyond this refinement's transfer-shape scope, and the op is already within 1.15× of its roofline.

### [x] Refinement 4 — Operand addressing: transposes, shared A, non-aligned K and N

**Goal**:
- Add `True` to `SUPPORTED["transpose_a"]` and `SUPPORTED["transpose_b"]` (interleaved placement; the sharded EXCLUSIONS stay).
- Add `"batched_shared_a"` to `SUPPORTED["weight_batch"]` (interleaved only).
- Add `"k_non_aligned"` and `"n_non_aligned"` to `SUPPORTED["alignment"]` on **every** placement.

Per op_design.md:
- **One `a_page` / `b_page` source** of the transposed and batch-stride page maps (`act_batch_stride = 0` for shared A, output lead from B) for every reader / injector path.
- **`transpose_b`**: `matmul_block<transpose=true>`; B run coalescing off (no R1b-bank).
- **`transpose_a`**: the `transpose_a_kblock` phase into `cb_act_transposed` (CB 8: Float16_b for bfp A, A's format otherwise) inside `matmul_block`'s `PreKBlockFn` with `InitMode::ShortAfterPreKBlock`. Residency and the raw K-walk are off under `transpose_a`.
- **`mask_k_tail`**: zero the padded K lanes of every landed K-row-`tensor_k_tiles−1` tile of B, and of every streamed A tile, before push / forward. It is format-aware (bf16 / fp32 elements; bfp8 / bfp4 mantissas) and orientation-aware (rows / columns flip under the transposes). It applies to the R1 family, R2, R3, R4 and R4w landings.
- **n_non_aligned**: audit every `N // 32` for `ceil`.

Moves the 94 + 93 transpose, 52 shared-A, 236 k_non_aligned and 182 n_non_aligned xfail_expected cells (overlapping) to passing, plus `test_transposes`, `test_batched_shared_a`, `test_non_aligned_poisoned_padding` and `test_regression.py::test_k_padding_ignored`.

**Implementation skill**: /memory-layouts

**Verifier notes**:
- After Refinements 1–3, so `mask_k_tail` lands once on the full regime set (R4w included) and the transpose page maps extend the R1f writer / reader that Refinement 3 may introduce.
- `/memory-layouts` is attached for its non-aligned rule (last-tile pad / mask in the reader). There is no layout value to add: TILE is TARGET's only layout.
- L1 ledger fold-in: `cb_act_transposed` (CB 8) is planned but not allocated today. It must appear in `_footprint` (the ledger's `TA` term) and in `l1_ledger.md` with its real size when it lands.
- Shared-A residency (hold A across a core's batches) is a perf lamp, not part of this refinement. The task rule only requires A to be read once per batch of B, never materialized per batch.
- Hold the new paths to the performance bar. `transpose_b` keeps per-K-block batched reads (one barrier per K-block), and `transpose_a`'s transpose runs once per K-block, not per tile.

**Done when**:
- Every cell whose only refusals were these axis values passes on every placement the EXCLUSIONS allow.
- The poisoned-padding (−42) tests pass for bf16 and bf8b, including the transposed-K case.
- `test_regression.py` is fully green (its 4 current xfails pass).
- Every prior cell stays green.

### [x] Refinement 5 — Activations at the final pack, and a float32 B

**Goal**:
- Add `"relu"`, `"silu"` and `"gelu"` to `SUPPORTED["activation"]` on every placement and walk.
  - relu uses `LastBlockTarget::OutWithRelu` on the helper walk, or `pack_relu_config` around the raw K-walk's final copy.
  - silu / gelu use `matmul_block<…, Activation = SiluActivation / GeluActivation<0>>` (exact erf GELU) or `apply_activation_from_pack` on the raw walk's final copy.
  - All of them apply only to the full K-sum, never to a partial, with `dtype` setting the packed format.
- Add `ttnn.float32` to `SUPPORTED["weight_dtype"]`: the `cb_weight_tiles` page format and 4 KB tile size come from B, the solve prices it, `mask_k_tail` gets its fp32 variant, and every regime is covered (R4 bank shards, R2a / R3a multicasts).

Moves the 365 activation and 491 `weight_dtype=float32` xfail_expected cells (overlapping) to passing, plus `test_activation`, `test_activation_bf8b_output`, `test_weight_float32` and the stock-API FEATURE_CASE `out_width_sharded` (silu).

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- Last of the generality work because these are the lightest axes: a phase at the final pack plus a format knob-turn. They must extend every walk built before them: helper and raw K-walk, in-place and routed sinks, R4w.
- `/numeric-formats-metal` covers the fp32-B half (dtype added to SUPPORTED, CB format derivation, `UnpackToDestFp32` where it applies). The activation half has no skill and is specified in op_design.md's "Relu placement" / "Activation on a partial" risks.
- Keep `math_approx_mode` passed through unchanged. GELU stays accurate regardless (`GeluActivation<0>`).

**Done when**: every cell whose only refusals were `activation` ∈ {relu, silu, gelu} or `weight_dtype=float32` passes. The golden cartesian reports 0 xfail_expected outside the permanent EXCLUSIONS. Every prior cell stays green.

### [x] Refinement 6 — Speed up PERF FOCUS 2: the PDL bilinear-upsample W pass

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags `_upsample_w(32, 15380, act_buffer="l1", out_buffer="l1")` as the second perf target. The call is img (1, 32, 128, 256) @ Mw (1, 1, 256, 1024), with these settings:
- bf8b × bf8b, LoFi, `fp32_dest_acc_en=False`, approx on.
- A and the output L1-interleaved; B DRAM.

Measured at Phase 0: **10.6 µs on 110 cores**, against a compute-bound roofline of **5.04 µs** and stock 15.4 µs (2.1× roofline).

Start with the design's ablation (compute / A / B / write stubbed via `ABLATE_DEFINES`) to find the binding term. Then pick the levers from `ttnn/ttnn/operations/examples/master.md`:
- `mcast_topology`: R1a 2-D row / column lines vs R1e tall split with B one-shot multicast.
- `compute_block_size` / `matmul_output_subblock`: coarser blocks; the subblock area at 16-bit DEST (8 tiles).
- `double_buffer` / `trid_double_issue`: depth-3 operand rings.
- `write_batch > 1` row groups on the L1 output.

No SUPPORTED change.

**Done when**:
- Measured device-ns on the flagged W pass improves toward its 5.04 µs roofline, and its soft precision gate (bf8b / 16-bit DEST LoFi: PCC ≥ 0.999, rel-RMS ≤ 0.06; Phase 0: 0.999868 / 0.0170) still holds.
- The golden suite is green.
- No regression across the config-spanning guard set (as Refinement 3, plus the bf16 HiFi2 W pass).

**Outcome**:
- **Result.** Flagged bf8 W pass: **11.2 → ~11.3 µs**, median of 5 fresh runs each. That is flat, inside the noise band, and still 2.2× its 5.04 µs roofline. The guard's bf16 HiFi2 W pass (A and the output in DRAM): **39.0 → 32.8 µs**, −16%, median of 3 each. Precision is unchanged: the new path is bit-identical to the fixed injector, by test. Flagged pass PCC 0.999578, rel-RMS 0.0170.
- **Measured bottleneck.** The ablation put the operand delivery first: 9.7 µs alone, 6.1 µs with the reads stubbed. The fixed A-line injector read and then multicast each M-block on one RISC.
  - Built `R1A_A_WRITER_READS`: the injector's writer RISC reads ahead and the reader only multicasts. The A line now ends 9.0 → 6.6 µs after start.
  - The wall then moved to the NoC1-only L1 output writes: write-only floor 6.9 µs, with a row gradient on the lower-middle grid rows.
  - Built the serving write split on that walk (receivers serve posts while they wait for A rounds). Over both NoCs the write floor is 5.1 µs and the row gradient disappears.
  - Combined, the A reads, A multicasts and all-to-all output writes saturate the shared NoC, so the flagged wall did not move.
- **Measured dead ends**:
  - Same-RISC A prefetch: 12.1 µs.
  - Rotating A injectors: 13.9 µs. Parked as `R1A_RESIDENT_ROTATE`.
  - Every core pushing its own L1 bank's A tiles: 148 µs as multicasts, 14.1 µs unicast to the injectors.
  - Other splits: 12.0 / 14.5 µs.
  - Finer M-blocks: flat.
  - Incremental L1 page addressing: flat. Parked as `L1_PAGE_WALK`.
  - Write split on the fixed injector walk: 13.2 µs. Parked as `OUT_SPLIT_R1A_RESIDENT`.
- **Next.** Cut the A traffic that shares the NoC with the output writes. One way is an A delivery whose reads stay off the worker-L1 write paths, e.g. an A row read once from its own row's banks. The other is an output placement that shortens the all-to-all writes. Both are scheme changes beyond this refinement's lever set, and they are what the trailing perf rounds start from.

### [x] Refinement 7 — PERF FOCUS 1, round 2: close the H pass to its roofline

**Type**: perf

**Goal**: the same flagged target as Refinement 3 (the PDL H pass, roofline 43.5 µs), starting from Refinement 3's result.

If Refinement 3 left the H pass above ~1.15× its roofline, take the design's T3 lever, **R1f-local**: each core owns ONE DRAM bank class, so all of its writes go to one bank, placed on that bank's NoC row, with A multicast inside each batch's class group. It trades an A multicast for write locality (`shared_input_reuse`, `noc_placement`, `bank_stagger` in `master.md`).

The L1-output H pass variant (`_upsample_h(32, out_buffer="l1", weight_buffer="l1")`, 36.9 µs vs a 10.1 µs roofline, 3.66×) is in this refinement's guard set and is the most likely secondary beneficiary.

If Refinement 3 already reached ≤ 1.15× the roofline, record the measurement and mark this `[x]` with no code change. No SUPPORTED change.

**Done when**:
- Measured device-ns on the flagged H pass improves over Refinement 3's result (or the ≤ 1.15× roofline condition is recorded), its soft precision gate holds, and the golden suite is green.
- No regression across the config-spanning guard set (as Refinement 3).

**Outcome**:
- **No kernel change.** Refinement 3 recorded ~1.14× the roofline, which is the heading's no-code-change exit.
- **Re-measured on today's tree** (device kernel ns, fresh runs): H pass 49.3 / 50.7 / 52.5 / 55.4 / 53.9 µs, median 52.5 (1.13–1.27× of 43.5). This is the same code path as Refinement 3, whose own range was 47.4–51.9. The spread is run-to-run state, not a code change. Precision unchanged (bench case green).
- **R1f-local premise settled first, write-only, and refuted.** Each RISC's output was redirected to one DRAM bank (`GM_PROBE_OWN_BANK`, `agent_logs/r7_premise.sh`):
  - NoC1 only: per tile 61.6 µs; one bank per core, no placement 62.7; one bank per core on a balanced nearest-bank placement 55.1.
  - Both NoCs: today's per-tile split 46.2 / 46.8 / 47.5; each RISC on its own nearest bank 47.0 / 47.6 at 30 %, 49.8 / 47.4 at 20 / 40 %.
  - Locality helps a one-NoC stream, but the two-NoC split already sits at the same floor. R1f-local would add an A multicast on top, so it was not built.
- **What binds.** The DRAM sink rate for the op's 20 MB (17.8 MB written, 2.2 MB of A read). Measured:
  - write-only floor 46–47.5 µs;
  - B reads stubbed ~50.4 µs (3 runs), so the duplicated L1 B reads cost ~2 µs (~4 %);
  - reads + math without writes 29.6 µs;
  - more cores are slower: 96-core splits 57.2 / 59.6 µs.
  - That is ~385–400 GB/s, ~77 % of the 512 GB/s peak, against the roofline's assumed 90 %.
- **Next (not done).** A B multicast inside each batch's 2-core group would recover at most the ~2 µs B term, inside this shape's ±5 % run-to-run band. It is a scheme change: a batched, streamed B channel whose reader must still serve the write-split posts. Not done for a gain below the noise band.
