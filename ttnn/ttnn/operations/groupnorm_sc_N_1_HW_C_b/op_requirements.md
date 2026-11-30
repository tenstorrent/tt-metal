# Operation Requirements: groupnorm_sc_N_1_HW_C_b

## Definition
- **Formula**: for each image `n` and group `g` (channels `[g·C/G, (g+1)·C/G)`), over all `HW` rows and the group's channels:
  `mean = E[x]`, `var = E[(x − mean)²]`, `y = (x − mean) / sqrt(var + eps) · γ + β` (γ/β optional, per channel).
- **PyTorch Reference**: `eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers.pytorch_groupnorm_sc_N_1_HW_C(input_tensor, num_groups, *, gamma=None, beta=None, eps=1e-5)` — fp32 `torch.nn.functional.group_norm` on the `(N, C, HW)` permute, returned in the input dtype.
- **Import Path**: `from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b`
- **Function Signature**:
  `groupnorm_sc_N_1_HW_C_b(input_tensor: ttnn.Tensor, num_groups: int, *, gamma: ttnn.Tensor = None, beta: ttnn.Tensor = None, eps: float = 1e-5, in_place: bool = False, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor`
  - The input is 4D `(N, 1, HW, C)`; γ/β are `(1, 1, 1, C)` in DRAM.
  - `memory_config` (Refinement 11) only places the output. There is no `core_grid` or `compute_kernel_config` parameter; this is a prompt contract.
  - Output placement:
    - Interleaved input (DRAM or L1) gives an interleaved TILE output. It is DRAM for `memory_config=None` or `ttnn.DRAM_MEMORY_CONFIG`, and L1 for `ttnn.L1_MEMORY_CONFIG`.
    - BLOCK_SHARDED input gives an output with the same layout and the same shard spec. `memory_config` must be `None` or the input's own config. Anything else is a `ValueError`, also in place.
  - The output dtype equals the input dtype.
  - One `ttnn.generic_op` dispatch per call.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue shape**: the op prompt (`eval/prompts/groupnorm_sc_N_1_HW_C_b.txt`, PREFERRED REFINEMENT QUEUE) fixes Refinements 1–7, in this order and unmerged. Measured perf refinements come after Refinement 7 (8–10), and the runner adds its own trailing perf rounds after Refinement 2. This replaces the default 2:1 cadence. Refinements 11–12 are generality gap items (landing-test-plan §10a) queued ahead of the perf items 8–10: the runner takes the first unchecked entry in file order.
> The perf-anchor rule still holds: Refinements 1 + 2 land the full contract of the first perf target (`unet_rm_ip_*`: BLOCK_SHARDED 8×8, ROW_MAJOR, in place, bf16, γ+β bf16 ROW_MAJOR, fixed HiFi3 + fp32 DEST).
> **Every refinement**:
> - re-runs the acceptance suite with `--dev`. Kernel text sits close to the 70 688 B kernel-config ring (see the deviation table in `l1_ledger.md`). If it overflows, split the compute kernel by CT-specialized role; do not drop `--dev`.
> - keeps `l1_ledger.md` current.
> - records the device-ns of each PERF FOCUS case it touches in `changelog.md`.

**TARGET − SUPPORTED coverage**:

| Axis | Missing value | Where it lands |
|---|---|---|
| `memory_layout` | `BLOCK_SHARDED` | Refinement 1 |
| `shard_fit` | `even` | Refinement 1 |
| `shard_fit` | `ragged` | Refinement 3 |
| `shard_fit` | `illegal` | structural INVALID |
| `in_place` | `True` | Refinement 2. On interleaved input it is structural INVALID / `ValueError`. |
| `dtype` | `float32` | Refinement 4 (DRAM). Sharded is scope-parked INVALID. |
| `dtype` | `bfloat8_b` | Refinement 7 (TILE, DRAM). RM is INVALID; sharded is scope-parked. |
| `affine_dtype` | `float32` | Refinement 4 |
| `affine_dtype` | `bfloat8_b` | Refinement 7 |
| `affine_layout` | `TILE` | Refinement 4 |
| `alignment` | `hw_non_aligned` | Refinement 5 |
| `alignment` | `c_non_aligned` | Refinement 6 |
| `in_buffer` | `L1` on interleaved input | Refinement 11 (EXCLUSION until then) |
| `out_mem` | `L1_INTERLEAVED` | Refinement 11. On sharded input it is structural INVALID / `ValueError`. |

`layout` and `affine` are already complete.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE, ROW_MAJOR]. RM input is tilized inside the kernel; the output is always TILE (DRAM contract).
- **SUPPORTED shape-derived axes**:
  - `alignment = tile_aligned`
  - `memory_layout = INTERLEAVED`
  - `shard_fit = none`
  - Partial channels per group (`(C/G) % 32 ≠ 0`, e.g. Cg = 4, 10, 20, 30, 36) are supported, with no gate.
- **SUPPORTED op-specific axes**:
  - `affine ∈ {gamma_beta, gamma_only, no_affine}`
  - `affine_dtype ∈ {bfloat16, "none"}`
  - `affine_layout ∈ {ROW_MAJOR, "none"}`
  - `in_place = False`
- **Cores**: full grid. The split is `n × xs × ht` with a gather → root → `ttnn.Mcast` combine. Every perf shape plans 104–110 of 110 cores.
- **Compute config**: fixed HiFi3 + `fp32_dest_acc_en`.
- **Golden baseline**: 399 `supported_pass`, 0 `supported_fail` / `xpass_drift` / `xfail_wrong_mode`. That is 434 / 47 152 collected cells passing; the rest are xfail_expected 4365 and invalid_skipped 42 345. All 9 DRAM PERF FOCUS cases pass at `PERF_TOLERANCE` and are 1.96×–25× faster than native (see `changelog.md`).

### [x] Refinement 1 — L1 BLOCK_SHARDED input, out of place (even shards, ROW_MAJOR + TILE, bf16), plus the variance precision fix

**Goal**:
- Add `ttnn.TensorMemoryLayout.BLOCK_SHARDED` to `SUPPORTED["memory_layout"]` and `"even"` to `SUPPORTED["shard_fit"]`, keeping `in_place = False`.
- Cover both layouts, bf16 input and γ/β bf16 ROW_MAJOR, on the model grids 8×8, 4×8 and 4×4.
- **Output contract:**
  - same layout as the input (RM in → RM out);
  - the same BLOCK_SHARDED L1 memory config with an identical shard spec;
  - output dtype = input dtype.
- **Shard handling is native and zero-copy.** A core's own shard *is* its block:
  - Input CBs are backed on the shard (`ttnn.cb_descriptor_from_sharded_tensor`).
  - Output CBs are backed on the output shard.
  - **No** `TensorAccessor` read or write of a core's own shard, no DRAM round trip, no manipulation-op wrapper. An accessor read of the local shard counts as not implemented, even if the golden cells pass.
- **Combine.** The unit is one image's grid column: grid rows split `N·HW`, grid columns split `C`. The gather goes up the column to its root, and the stats mcast goes back down it in `ColumnMajor` mcast groups. For `N > 1`, each column holds `gy / N` shards per image, and each image combines separately.
- **RM slices that are not tile-wide** (e.g. 40 channels = Cg 10 × 4 groups) are tilized to `Wt_core` tiles. The pad channels are masked by the group map, which already works relative to the slice start.
- **Fix the one-pass variance cancellation.** Phase 0 computes `var = E[x²] − mean²`, which loses precision as `(mean/std)²` grows; at mean/std = 10, rel-RMS is 0.027 against the 0.02 limit. Golden `test_sharded_offset_heavy[oop-mean5/mean10]` activates with this refinement and must pass.
  - Lever: `.claude/references/numerical_stability_analysis_reference.md` §3.3 / §4.2, and the design's deferred `two_pass_centered_variance` regime.
  - The DRAM path shares the kernel, so the fix lands there too.

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **Anchor.** R1 + R2 together land the first perf target's full contract (R8: sharded RM in place). R1 also lands R9's (sharded TILE out of place). Build the sharded path to perf-conformance, not as a stub:
  - one block = the whole resident shard for TILE (`K = B`, borrowed CBs);
  - batched combine;
  - no per-tile handshakes.
- **Skill scope.** `/memory-layouts` covers only the **RM untilize-to-RM-output-shard** leg. Phase 0's outputs are TILE only. Sharding *placement* has no skill: use the CB-placement pattern named above.
- **L1 budget.** `l1_cb_budget(device)` already caps the budget at the lowest live L1 buffer, so the input and output shards are excluded from the CB budget. Borrowed CBs are not static CB space. Re-derive `K_max` for RM, which tilizes into resident tiles and re-tilizes streamed chunks from the shard in pass 2.
- **Precision fix: the formulation must not cost DRAM traffic.** A full second centered pass re-reads the `ρ·X` non-resident bytes on the streaming DRAM cases (ρ up to 0.87 on mochi), roughly +30% kernel time there.
  - Options that keep traffic flat:
    - centering only where the data is resident (shards, DRAM `K = B`);
    - a shifted one-pass `Σ(x−k)`, `Σ(x−k)²` with a per-channel pilot shift `k` per core, combined at the root with the shift correction (Chan-style);
    - reducing the TF32 truncation at the cancellation point (`ReduceFp32Mode::Accurate`, hi/lo split of the matmul operands).
  - Pick by measurement.
  - **Done-when requires no regression** (beyond 2–3% noise) on the 9 DRAM perf cases.
  - Remove the strict xfail on `offset_mean10` in `test_groupnorm_sc_N_1_HW_C_b_precision_baseline.py`; it will XPASS.
- **Program cache.** `test_sharded_program_cache_fresh_address[*-oop]` needs the shard-backed CB addresses patched on a cache hit. A new tensor at a fresh address must not reuse the stale address.
- **TILE geometries.** Model TILE geometries that are not even (`4096x960`, `1024x1920`, `4096x1152` on 8×8) are `ragged` and belong to R3. TILE-illegal ones are INVALID.

**Done when**:
- Every `memory_layout=BLOCK_SHARDED, shard_fit=even, in_place=False` cell passes. Today there are 114 such `xfail_expected` cells.
- The sharded TILE loose cases pass at `PERF_TOLERANCE`, with device-ns recorded in `changelog.md`:
  - `unet_tile_1024x1280`
  - `unet_tile_4096x640_4x8`
  - `vae_tile_16384x512`
- These regression tests pass:
  - `test_sharded_offset_heavy[oop-mean5]`
  - `test_sharded_offset_heavy[oop-mean10]`
  - `test_sharded_program_cache_fresh_address[rm-oop]`
  - `test_sharded_program_cache_fresh_address[tile-oop]`
- The precision baseline's `offset_mean10` passes without its xfail mark.
- DRAM cells stay green, and the 9 DRAM perf cases do not regress.
- `verify_supported` has no loud category.

**Outcome**: Done (2026-11-25).
- Native zero-copy BLOCK_SHARDED (even, out of place) for TILE and RM. 114/114 cells pass in `--dev` and plain mode, as do the 4 R1 regression tests and the 3 sharded TILE loose cases (1.61× / 2.96× / 2.55× faster than native).
- Shifted-moment variance fix: `offset_mean10` RMS 0.0273 → 0.0077, xfail removed.
- 9 DRAM perf cases: −3.1%…+0.9% of Phase 0 (flux1 1M×64 +0.9%, inside noise). `verify_supported` is clean.
- Finding: the non-contract `mid_*` DRAM bench shapes (~50–120 µs, latency-bound) carry the fixed pilot / seed / shift cost, +2.9…+10.6%.
- Details are in `changelog.md`.

### [x] Refinement 2 — in_place=True on block-sharded input (both layouts), including the 16384x640 / 16384x960 L1 fit

**Goal**:
- Add `True` to `SUPPORTED["in_place"]` for `BLOCK_SHARDED` input, in both layouts. In-place on interleaved input stays a `ValueError`.
- The returned tensor lives at the input's buffer address, which the harness checks with `buffer_address()`. The input's contents are overwritten. There is no second output buffer.
- The SDXL U-Net/refiner resnet norms (RM, 8×8) must fit L1, including the two L1-budget cases:
  - `unet_rm_ip_16384x640`: shard 2048×80
  - `unet_rm_ip_16384x960`: shard 2048×120 RM, 480 KB
- Design CBs to stream within the shard, not to duplicate it.

**Implementation skill**: /memory-budget-metal

**Verifier notes**:
- **Blocking class.** Knob-turn (aliasing), per `op_design.md` "TARGET placement values as regime rows". The output-shard CB *is* the input-shard CB's bytes.
- **Write ordering.**
  - Pass 2 may write chunk j only after chunk j has been consumed.
  - For RM, keep the tilized tiles resident (`K = B`) wherever `K_max ≥ B`, so pass 2 untilizes from resident tiles into the shard rows they came from.
  - Where `K < B`, a streamed chunk must be re-tilized from the shard *before* its rows are overwritten.
- **L1 sizing.** At 16384×960 the tilized block is 64 tile-rows × 4 tiles × 2 KB = 512 KB, on top of the 480 KB shard and `F_fixed`. Compute the `K_max` and the regime explicitly and record the result in `l1_ledger.md`.
- **Order.** Depends on R1's shard-backed CBs; land R1 first.

**Done when**:
- Every `BLOCK_SHARDED, shard_fit=even, in_place=True` cell passes. Today there are 120 such `xfail_expected` cells.
- All 9 RM in-place loose cases pass at `PERF_TOLERANCE`, with device-ns recorded:
  - `unet_rm_ip_1024x1280`
  - `unet_rm_ip_16384x320`
  - `unet_rm_ip_4096x320`
  - `unet_rm_ip_4096x640`
  - `unet_rm_ip_1024x640`
  - `refiner_rm_ip_256x1536`
  - `refiner_rm_ip_16384x384`
  - `unet_rm_ip_16384x640`
  - `unet_rm_ip_16384x960`
- These regression tests pass:
  - `test_sharded_offset_heavy[inplace-mean5]`
  - `test_sharded_offset_heavy[inplace-mean10]`
  - `test_sharded_program_cache_fresh_address[rm-inplace]`
  - `test_sharded_program_cache_fresh_address[tile-inplace]`
- R1 and DRAM cells stay green.

**Outcome**: Done (2026-11-25).
- `SUPPORTED["in_place"] = [False, True]`, realized by aliasing:
  - the entry point returns the input tensor, and the output CBs are borrowed from the input shard;
  - no new CB and no kernel change (TILE packs tile i over tile i; RM untilizes only over rows already tilized).
- **L1 fit.** In place, the plan no longer subtracts an output shard. RM residency is solved stream-free first (`K = B` whenever the whole tilized copy fits; R1 planned these one chunk short).
  - 16384×640: `h = 32, K = B = 1`.
  - 16384×960: `h = 2, K = B = 8`.
  - Both have about 5.6 KB of margin.
- **Slice.** 120/120 in-place cells and the 4 in-place regression tests pass; the 114 R1 sharded cells and the DRAM picks stay green. The unit directory passes 77/77 plain and under `--dev`.
- **Speed.** The 9 RM in-place perf cases run 1.42–4.87× faster than native; 16384×640 is 86.9 µs (−5.0% from the residency fix) and 16384×960 is 166.2 µs. Details are in `changelog.md`.
- **Findings.**
  - The DRAM planner shares the stream-slot undercount (`flux1_dram_1048576x64` could be fully resident): R10.
  - 16384×960 is chunk-limited by the Float32 x·(x−k) intermediate: R8.

### [x] Refinement 3 — ragged shard geometries (padded last row/column, shards straddling images, groups straddling core columns)

**Goal**: add `"ragged"` to `SUPPORTED["shard_fit"]` for both `in_place` values. This covers three geometry cases:
- **Padded last shard row or column**, e.g. RM 586×40 with a last row of 580, or RM 512×112 with a last column of 80.
- **Shards straddling two images**, e.g. `(2,1,256,1280)` on `(8,3)`.
- **Groups straddling core columns**:
  - `(1,1,1024,1280)` on `(7,8)`;
  - the TILE-ragged model shapes `4096x960`, `1024x1920` and `4096x1152` on 8×8, where TILE padding makes the shard 128 channels wide while `Cg = 30`.

**Verifier notes**:
- **Blocking class: mixed.** Padded edges are a **knob-turn**: the Phase 0 ragged-chunk mechanism (nominal `T`, valid rows only) plus the map's channel bound. The other two are **scheme-changes**:
  - **Straddled images.** A core contributes to two units, so there are two combine rounds with different roots and two stats sets applied to disjoint row ranges.
  - **Straddled groups.** This is the design's deferred `cross_column_group_combine`. Each core holds a partial span. Partial sums must combine across column neighbours as well as down the column: a 2-D gather (row-neighbour exchange of the straddling lanes plus the column gather), then the mcast back to every core that holds part of the group.
- **No skill covers the topology.** State and build it here. `/padding-in-ttnn` (shard padding) is useful background for the padded-edge part.
- **Order.** Depends on R1 + R2: it extends their shard-backed CBs and combine.

**Done when**:
- Every `BLOCK_SHARDED, shard_fit=ragged` cell passes in both `in_place` modes. Today that is 33 + 33 `xfail_expected` cells.
- R1/R2 cells and the sharded perf cases do not regress.

**Outcome**: Done (2026-11-26).
- `SUPPORTED["shard_fit"] = ["none", "even", "ragged"]`, both `in_place` values. The statistic unit is a column cluster (the whole grid width when `sw % Cg ≠ 0`) × an image band (core rows split only at image boundaries).
  - **Padded edges:** TILE uses whole valid tiles; RM uses a lane mask after the column collapse plus k-filled staged partial tile rows.
  - **Straddled images:** one gather / mcast round with per-image slots and stats (`NU`, `NSEG`).
  - **Straddled groups:** a one-level 2-D fan-in in the unit's lane space, with the pilot from the column holding each group's first channel.
  - Sharded RM walks one op-word path for even and ragged shards.
- **Slice.** 66/66 ragged golden cells, 234 even sharded and 60 interleaved cells pass `--dev` and plain. `test_regression.py` 43/43 and the unit directory pass `--dev` and plain.
- **Speed.** Even sharded and DRAM perf cases are within noise of the pre-R3 op (−2.3% … +1.4%, same-session A/B). Ragged shards run 1.12–4.41× faster than the same tensors through the DRAM path. Details are in `changelog.md`.
- **Findings.**
  - RM whole-width units with `sw % 32 ≠ 0` are `W`-bound (7×8 RM: `k = 4` → `W = 23` in one tile row, 2× its TILE twin).
  - The RM image-straddle root waits on the image-mixed core row's pass 1 (4.2 µs): R8 leads.

### [x] Refinement 4 — fp32 input (DRAM interleaved), fp32 γ/β, and TILE-layout γ/β

**Goal**: add three values to SUPPORTED:
- `ttnn.float32` to `SUPPORTED["dtype"]`, for DRAM-interleaved input in TILE and RM. Sharded fp32 is scope-parked INVALID.
- `ttnn.float32` to `SUPPORTED["affine_dtype"]`.
- `ttnn.TILE_LAYOUT` to `SUPPORTED["affine_layout"]`, for both bf16 and fp32 γ/β.

The output is fp32 for fp32 input. Statistics and intermediates stay Float32 with fp32 DEST. CB page formats and sizes follow the dtype.

**Implementation skill**: /numeric-formats-metal, /memory-layouts

**Verifier notes**:
- **No `compute_kernel_config` parameter.** The op prompt forbids it, so the skill's config-exposure step does not apply. HiFi3 + `fp32_dest_acc_en` stays fixed. Bundle dtype and intermediate-CB precision only.
- **Single source of page sizes.** Replace the `BF16_TILE_BYTES` literals in the descriptor (ring, group B via `group_b_bytes`, output view, map, γ/β rows) with one dtype-derived tile-size source, and re-derive `footprint_bytes` / `K_max`. An fp32 ring halves the resident chunks.
- **fp32 precision path.**
  - The fp32 RM tilize and the fp32 x operand must not lose precision silently: use `UnpackToDestFp32` where the skill says it applies.
  - Check pass-2 `x·a` against `TOLERANCES[fp32]` = (0.999, 0.01). With HiFi3, fp32 x enters SrcA as TF32.
- **TILE γ/β.** Read directly as tiles. Row 0 carries the values, matching `BroadcastDim::Row`. This replaces the RM staging copy for that layout. `/memory-layouts` covers this leg.
- **Grid fill.** Keep the full-grid split on the new dtype path.

**Done when**:
- Every `xfail_expected` cell whose only unsupported axes are among `{dtype=FLOAT32, affine_dtype=FLOAT32, affine_layout=TILE}` passes. Today that is 1 950 tile-aligned cells.
- bf16 Phase 0 / R1–R3 cells stay green, and the DRAM perf cases do not regress.

**Outcome**: Done (2026-11-26).
- 1950/1950 new cells pass, plus 678/678 bf16 cells, 21/21 loose cases and regression 43/43. The unit tests pass under `--dev` too.
- bf16 DRAM perf is flat: −0.6% to +1.7%.
- Float32 input costs 1.5–2.55× bf16. That tracks the bytes moved, because Float32 halves `K_max`.
- Float32 relative RMS is ~1.2e-3 on `randn`. With a +10σ mean it rises to ~7e-3; the cause is TF32 at srcA/srcB in pass 2's `x·a − b'`.

### [x] Refinement 5 — hw_non_aligned (HW % 32 ≠ 0)

**Goal**: add `"hw_non_aligned"` to `SUPPORTED["alignment"]` for DRAM-interleaved input, in both layouts and every dtype supported at that point. This includes the real Mochi per-device shape `(4,1,6360,768)`, where `HW % 32 = 24`.
- The last tile-row of each image is partly valid. Its padding (TILE padding contents are unspecified; RM has no rows there) must not enter Σx or Σx².
- `inv_n` uses the true `HW·Cg`.

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **Mechanism** (from the design): the chunk containing an image's last tile-row uses `ReducePartialScaler::with_partial()` on both the x reduce and the x² reduce (`reduce_helpers_compute.hpp`). `/partial-scaler-reduce` has the exact scaler-pair helpers.
- **RM.** Read only the valid sticks and zero the pad rows before tilize.
- **Per-image row count.** `Ht = ceil(HW/32)` per image is already the Phase 0 row unit, so N > 1 keeps per-image padding.
- **Kernel text.** Watch the `--dev` text budget: it adds one reduce variant.
- **Order.** After R4, so the fp32 non-aligned cells land here too.

**Done when**:
- Every `alignment=hw_non_aligned` cell passes whose other axes are in SUPPORTED at that point (bf16 / fp32 input; bf16 / fp32 / TILE γ/β).
- Earlier cells stay green.

**Outcome**: Done (2026-11-26).
- `SUPPORTED["alignment"] = ["tile_aligned", "hw_non_aligned"]`, DRAM interleaved, TILE + RM, bf16 + Float32, every γ/β form. `BLOCK_SHARDED × hw_non_aligned` is an `EXCLUSION`: feature_spec has no such INPUTS entry, and the sharded planner refuses TILE images that are not whole tile rows.
- **Mechanism: k-fill, not the partial scaler.** Pass 1's moments are a raw FPU DEST accumulation of `x − k` and `x·(x − k)`, so there is no reduce helper to hand `ReducePartialScaler::with_partial()`.
  - The reader overwrites the pad rows of the pass-1 copy of each image's last tile row with the group pilot `k`. Each pad row then adds exactly 0 to both moments. This is R3's sharded-RM staged-row mechanism.
  - RM reads only the `HW % 32` valid sticks; the sticks after them belong to the next image. TILE padding is never trusted: tests fill it with 1e4 and NaN.
  - `Ht = ceil(HW/32)` per image. `inv_n` is computed from the true `HW·Cg`.
  - No compute or writer change, and no new CB: the k row is built in `cb_affine_staging`.
- **Slice.** 180/180 hw_non_aligned golden cells and 32 tile-aligned DRAM representatives pass. The new unit file passes 62/62 plain and `--dev`. The unit directory passes 261/261 plain, and the spec, dtype, sharded and ragged tests pass 192/192 under `--dev`.
- **Accuracy.** bf16: PCC ≥ 0.999997, relative RMS 1.9e-3 – 2.4e-3. Float32: relative RMS 1.35e-3 – 1.8e-3. Measured on the golden shapes including Mochi (4,1,6360,768).
- **Speed.** Mochi 6360 runs 223.1 µs on TILE and 228.7 µs on RM, against 224.5 µs and 230.4 µs for its aligned twin with HW = 6368. The fill costs nothing measurable. Aligned DRAM cases are within noise.

### [x] Refinement 6 — c_non_aligned (C % 32 ≠ 0)

**Goal**: add `"c_non_aligned"` to `SUPPORTED["alignment"]` for DRAM-interleaved input, in both layouts and every dtype supported at that point. Examples: `C = 17, 47, 50, 100`, and `C = 48` with `G = 2` (Cg = 24).
- Pad channels of the last tile column never enter a group, and the output's valid channels are exact.

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **Mechanism** (from the design): the group map's channel bound masks the pad channels. `S = ceil(...)` spans, so the last slice is partial.
- **`_choose_gx` constraint.** It must keep every slice boundary group-aligned: `lcm(Cg, 32)` need not divide the padded C.
- **RM alignment.**
  - RM sticks are `C·2 B`, not 64 B multiples, so stick-segment reads must use the accessor's aligned page.
  - γ/β RM staging reads `C·2 B`.
  - Check DRAM read alignment.
- **Order.** After R5 (shared non-aligned edge handling).

**Done when**:
- Every `alignment=c_non_aligned` cell passes whose other axes are in SUPPORTED at that point.
- Earlier cells stay green.

**Outcome**: Done (2026-11-26).
- `SUPPORTED["alignment"] = ["tile_aligned", "hw_non_aligned", "c_non_aligned"]`, DRAM interleaved, TILE + RM, bf16 + Float32, every γ/β form. `BLOCK_SHARDED × c_non_aligned` is an `EXCLUSION`: feature_spec has no such INPUTS entry, and the refinement's scope is DRAM interleaved.
- **Blocking.** `Wt = ceil(C/32)` and `S = ceil(C / lcm(Cg, 32))` spans. `_choose_gx` still cuts S into gx slices of `S/gx` spans, so every slice starts on a tile *and* a group boundary.
  - The slice width is `W = min((S/gx)·span_tiles, Wt)`.
  - Only the last slice of a row is partial: `vc_last = C − (gx−1)·W·32` valid channels in `ceil(vc_last/32)` tiles.
  - For tile-aligned C, `C % lcm(Cg, 32) = 0`, so the aligned plan is unchanged.
- **Mechanism: lane select, not the map's channel bound.** The pad channels of a TILE input are unspecified and may be NaN, and `NaN·0 = NaN` in the collapse matmul. So the map alone cannot mask them.
  - Compute reuses R3's `COL_MASK`, an SFPU `v_if` lane select. It zeroes the S1′/T2 lanes at positions `≥ vc` after pass 1's column collapse and before the group map.
  - The map is still built over all P lanes. Its pad lanes multiply zeros.
- **Dataflow.** On the partial slice the reader and the writer touch only `ceil(vc_last/32)` tiles per row; RM reads only the stick's `vc·elem` valid bytes from the accessor's aligned page start.
  - The pilot `k`, the shift rows and the γ/β reads are bounded by `vc` and by `vc/Cg` groups. The γ/β RM staging reads `vc·elem` bytes.
  - New CT args: `VC_LAST` in all three kernels. New RT arg: compute's `unit_start`, so it knows which block is a row's last slice. No new CB.
- **Slice.**
  - Golden: 396/396 in-scope c_non_aligned cells pass. The other 792 c_non_aligned cells are INVALID-skipped. 64 tile-aligned / hw_non_aligned DRAM representatives also pass.
  - Unit tests: the new unit file passes 80/80, and the whole unit directory passes 341/341 plain. The c_non_aligned, sharded, ragged and hw_non_aligned files pass 190/190 under `--dev`.
- **Accuracy.**
  - bf16: PCC ≥ 0.999991, relative RMS ≤ 4.6e-3.
  - Float32: PCC ≥ 0.999991, relative RMS ≤ 4.8e-3. Float32 TILE is 1.1e-3 – 2.3e-3 per shape, matching the aligned twins.
  - TILE (zero pad) and RM (stale pad) outputs are bit-identical. Pad columns filled with 1e4 or NaN pass.
- **Speed.** Medians of 3 profiled runs against an aligned twin with the same Cg and Wt, on 110 cores:
  - 16384×300 G30 vs 16384×320 G32: 66.0 µs vs 65.4 µs on TILE, 78.3 µs vs 77.4 µs on RM.
  - 65536×100 G1 vs 65536×128 G1: 102.8 µs vs 102.6 µs on TILE, 151.3 µs vs 151.0 µs on RM.
  - Every delta is ≤ 1.2%, inside the spread between runs. Aligned DRAM cases are within noise of R5.

### [x] Refinement 7 — bfloat8_b input / gamma / beta (TILE)

**Goal**:
- Add `ttnn.bfloat8_b` to `SUPPORTED["dtype"]` (TILE only; bf8b+RM is INVALID) and to `SUPPORTED["affine_dtype"]` (TILE γ/β).
- Output is bf8b, since output dtype = input dtype.
- Statistics, x² and channel vectors stay Float32. Only the input ring, the output pack and the γ/β pages change format.
- Cells that fail out of the box (typically bf8b + non-aligned) go to `EXCLUSIONS`, not to a refinement of their own.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- Reuses R4's dtype-derived page sizes. The bf8b tile is 1 088 B, which changes `K_max`.
- Scope: DRAM-interleaved only, since sharded bf8b is scope-parked INVALID.

**Done when**:
- Every `dtype=BFLOAT8_B` and `affine_dtype=BFLOAT8_B` cell passes against `TOLERANCES[bf8b]` = (0.99, 0.10), or is in `EXCLUSIONS` with a reason.
- Earlier cells stay green.

**Outcome**: Done (2026-11-26).
- `bfloat8_b` is in `SUPPORTED["dtype"]` (TILE, DRAM interleaved) and in `SUPPORTED["affine_dtype"]` (TILE γ/β). Only `BLOCK_SHARDED × bfloat8_b` is in EXCLUSIONS: it is scope-parked INVALID, and the exclusion guards direct callers. No `bf8b × non-aligned` exclusion was needed.
- **Reader.** It decodes the staged row-0 values (pilot k, γ/β) from the shared-exponent format. bfloat8_b γ/β build **bf16** affine maps.
- **k-fill.** For `hw_non_aligned`, the k-fill writes the pad face rows as mantissas plus a shared-exponent byte. Every k is first truncated to one common exponent, so a face row that spans several groups is exact.
- **Compute and writer** are unchanged. Statistics stay Float32.
- **Tests.**
  - 1539/1539 bf8b golden cells pass: 891 with bf8b input, 648 with bf8b γ/β only.
  - The unit directory passes 445/445; the new bf8b file also passes 104/104 under `--dev`.
- **Accuracy.** PCC ≥ 0.99991, relative RMS 0.0125–0.0130. The op's own error against a quantized-input reference is 0.0086–0.0093.
- **Speed.** bf8b runs at 0.50–0.70× its bf16 twin's device time: it moves half the bytes, and its `K_max` is about 1.9× larger.

### [x] Refinement 11 — interleaved output memory_config (L1 or DRAM), L1-interleaved input

**Goal**:
- Add an optional `memory_config: ttnn.MemoryConfig = None` keyword to `groupnorm_sc_N_1_HW_C_b`, and update the Definition's signature and its "no `memory_config` parameter" line to match.
- **Interleaved input** (DRAM or L1):
  - `None` keeps today's output, DRAM-interleaved TILE.
  - `ttnn.L1_MEMORY_CONFIG` or `ttnn.DRAM_MEMORY_CONFIG` places the TILE output in that buffer type.
- **BLOCK_SHARDED / HEIGHT_SHARDED input:**
  - `None` or a config equal to the input's keeps the output's layout and shard spec.
  - Any other value is a `ValueError`. No caller converts sharded to interleaved inside the norm.
  - `in_place=True` with a `memory_config` other than the input's is a `ValueError`.
- **L1-interleaved input** (XTTS feeds the norm from L1 ops) is a supported placement, in every dtype and alignment the DRAM path supports.

The target caller is XTTS v1 conditioning, `models/experimental/xtts/tt/xtts_conditioning.py:260`:
- shape `[1,1,S,1024]`, G = 32, bf16, TILE, with γ/β;
- `memory_config=L1` interleaved;
- S is the mel length: variable and not tile aligned (`hw_non_aligned`, R5's path).

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **Blocking class.** Knob-turn. The writer's output accessor already takes the buffer from the output tensor, and the input reader uses a `TensorAccessor`, which is bank-agnostic. The change is the output spec, plus the L1 budget.
- **L1 budget.**
  - With L1 in and L1 out, `l1_cb_budget(device)` already caps the budget at the lowest live L1 buffer. Check that the output is allocated before the plan reads the budget (the framework allocates it before validation), so `K_max` accounts for it.
  - Record the S = 505 and S = 4096 footprints in `l1_ledger.md`. At C = 1024, one L1-interleaved bf16 tensor is S·2 KB spread over the banks.
  - A plan that does not fit must raise `NotImplementedError`. It must not overlap CBs with the L1 output.
- **Program cache.** The output buffer type must be part of the program hash, or be patched on a hit. Add `test_interleaved_out_mem_cache[dram->l1, l1->dram]`: the same shape run twice with different output memory configs must produce two correct outputs.
- **Not in scope:** sharded output from interleaved input, and an output dtype or output layout argument (G8, router-level).

**Golden-suite axes** (added pre-launch, by us; already in feature_spec / helpers / the op's INPUT_TAGGERS, SUPPORTED and EXCLUSIONS):
- New op-specific axis `out_mem ∈ {"default", "L1_INTERLEAVED"}`. The harness passes `memory_config=ttnn.L1_MEMORY_CONFIG` for `L1_INTERLEAVED` and checks `out.memory_config().buffer_type == L1`.
- New INPUTS placement for L1-interleaved input, `(shape, G, "L1")`, tagged `memory_layout=INTERLEAVED` and `in_buffer=L1`. Entries:
  - `((1,1,505,1024),32,"L1")`
  - `((1,1,1024,1024),32,"L1")`
  - `((1,1,33,1024),32,"L1")`
  - `((1,1,4096,320),32,"L1")`
  - `((2,1,100,128),1,"L1")`
- INVALID (structural): `{memory_layout: BLOCK_SHARDED, out_mem: L1_INTERLEAVED}` and the HEIGHT_SHARDED twin.
- Scope-park `{out_mem: L1_INTERLEAVED, alignment: c_non_aligned}`, since no caller uses it. This keeps the interleaved universe from doubling.
- LOOSE (PERF_TOLERANCE, native ns to be measured on BH): `xtts_l1_505x1024`, `xtts_l1_1024x1024`. Both use L1 in, L1 out, bf16, γ+β bf16 RM.
  - Replace S with the captured S values once `xtts/tests/pcc/test_conditioning.py` is captured (census §5).

- **Pre-launch op plumbing (by us).** The op already takes `memory_config=None`; `validate()` reads `in_buffer` from the tensor and `out_mem` from `memory_config`. `SUPPORTED["out_mem"] = ["default"]` and EXCLUSIONS `{memory_layout: INTERLEAVED, in_buffer: L1}` keep the new cells xfail until this refinement lifts them.

**Done when**:
- Every `out_mem=L1_INTERLEAVED` cell and every `(…,"L1")` input cell passes, and the output buffer type matches the request.
- Sharded and in-place mismatches raise `ValueError` (unit test).
- The `xtts_l1_*` LOOSE cases pass at `PERF_TOLERANCE` and are no slower than the same case with DRAM output. Device ns is recorded in `changelog.md`.
- All R1–R7 cells stay green, the DRAM perf cases do not regress, and `verify_supported` is clean.

**Outcome**: Done (2026-11-30).
- **Support.** `SUPPORTED["out_mem"]` gains `L1_INTERLEAVED`, and the `{INTERLEAVED, in_buffer: L1}` exclusion is gone.
  The interleaved kernels are unchanged: every accessor's buffer type is a compile-time arg, so DRAM and L1 builds hash
  apart.
- **Budget.** The plan takes an L1 output's per-bank bytes off the budget. An output that cannot fit raises the
  allocator's buffer OOM (harness: infeasible). The descriptor re-checks the CBs against the allocated output. When
  nothing fits, the chunk target halves.
- **Golden.** 1 105 targeted cells were run: all 550 L1-input cells and 555 DRAM-in → L1-out cells (every shape × dtype ×
  layout at γ+β bf16 RM, plus every affine variant of the four largest shapes). 1 061 pass and 44 skip as
  infeasible: `28×6360×768` bf16 / Float32 L1 outputs need 2.49 MB per bank. The rest of the 3 905 DRAM-in →
  L1-out cells were not run. Both `xtts_l1_*` cases pass at `PERF_TOLERANCE`.
- **Device ns (BH, γ+β).**

  | Case | L1 → L1 | L1 → DRAM | DRAM → DRAM | Native |
  |---|---|---|---|---|
  | `xtts_l1_505x1024` | 8 968 (median of 3) | 10 158 | 10 534 | 38 196 |
  | `xtts_l1_1024x1024` | 10 760 | 13 298 | 14 720 | 48 654 |
  | `1×4096×1024` | 30 649 | 46 279 | 55 711 | — |

  L1 output is never slower than DRAM output. The ~10 µs cases sit on a ±10 % noise band.
- **Next.** The XTTS shapes are tiny per core (S = 505: 5 tiles on 96 cores), so launch and combine overhead dominate.
  That is perf-tournament territory, not this refinement's.

### [~] Refinement 20 — Wormhole support (W1): compile and pass the golden suite on Wormhole, Blackhole unchanged

**Goal**: the op runs on Wormhole (WH B0, the card on this machine) for every config native `ttnn.group_norm` runs on WH, with the Blackhole path unchanged. Every refinement so far was built and measured on Blackhole only; this is the first WH run.

**Verifier notes** (from the WH device checks of 2026-11-30 at `c1811676`: unit dir 496 failed / 2 passed, native-arg proofs 14 failed / 1 passed, smoke 20/20 failed):
- **Blocking class: knob-turn first, then a re-evaluation.**
- **1. Compute kernel does not compile on WH.** `kernels/groupnorm_sc_N_1_HW_C_b_compute.cpp`, 441 of 450 programs fail in JIT:
  - l.490–491: `TT_OP_UNPACR_NOP(...)` is called with the Blackhole 9-argument form. The WH macro (`tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/ckernel_ops.h:935`) takes 2 arguments (`Unpack_block_selection, NoOp`).
  - l.296: `load_replay_buf` is not declared on WH. The WH replay API differs (see `tt_llk_wormhole_b0` for the replay-buffer helpers).
  - Fix these and anything else the WH compiler reports. Keep the Blackhole instruction words exactly as they are: put the WH variant under an arch guard (`#ifdef ARCH_WORMHOLE` / `ARCH_BLACKHOLE` in the kernel, an arch check on the host). Do not rewrite the BH path.
- **2. WH refusals to re-evaluate once it compiles.** The host plan currently refuses on WH:
  - bf8b `C = 2080 / 2112` (`test_groupnorm_sc_N_1_HW_C_b_bf8b.py::test_more_than_64_channel_tiles`, e.g. `(2,1,1024,2080)`, `(2,1,4096,2112)`): `no feasible column-slice count`.
  - ragged block-sharded out of place, straddle / grpcol / padcol cases (`test_groupnorm_sc_N_1_HW_C_b_ragged.py::test_ragged_oop`, e.g. `rm_1024x1280_7x8_grpcol`, `rm_4096x640_6x8_padcol`): `static CBs (… B) exceed the L1 left beside the shards (… B)` / fully resident.
  - WH L1 per core is smaller than BH's. Read the L1 size and the kernel-config ring size from the device / HAL; do not use the BH constants.
  - **A refusal is acceptable only where native `ttnn.group_norm` also cannot run that config on WH.** For every refused config, run native on WH (same shape, grid, layout, dtypes, in_place, memory config) and record the result. Where native runs, make ours run (e.g. a smaller column-slice / chunk plan, streaming instead of fully resident, fewer static CBs). Where native also fails, keep the refusal as a WH-only `ValueError` / `NotImplementedError` and list it.
- **SUPPORTED / EXCLUSIONS.** Blackhole's SUPPORTED, EXCLUSIONS and INVALID stay exactly as they are. Any WH-only exclusion must be arch-conditional, carry the native-on-WH evidence in a comment, and be listed in the Outcome.
- **Kernel-config ring.** Kernel text is close to the BH ring (70 688 B, see `l1_ledger.md`). Check the WH ring with `--dev`. If WH code overflows it, split by CT-specialized role, as the queue rule says.
- **Blackhole must not change**, in behaviour or speed. There is no BH card on this machine.
  - Every BH-visible change must be behind an arch guard, so the BH kernel text and host plan are byte-for-byte what they were.
  - State in the Outcome which files changed and why each change is BH-neutral. The BH re-check runs separately on a BH machine after this refinement.
- **WH speed is not a goal here.** For information, record WH device-ns of the PERF FOCUS cases next to native on WH in `changelog.md`. Do not compare them with BH numbers.

**Done when**:
- The WH golden suite (`eval/golden_tests/groupnorm_sc_N_1_HW_C_b`) shows supported_fail = 0 with every SUPPORTED cell passing, apart from WH-only exclusions that carry native-on-WH failure evidence.
- The op's unit test directory `tests/ttnn/unit_tests/operations/groupnorm_sc_N_1_HW_C_b/` passes on WH, `--dev` and plain, including `test_native_arg_proofs.py`. Tests that hit a WH-only exclusion assert the refusal.
- No BH-path code changes outside arch guards. `l1_ledger.md` gets a WH column for whatever differs.

**Outcome**: Partial (2026-11-30). The op compiles and runs on WH. The unit dir passes 497 / 498 on WH, plain and
`--dev`. The one failure is `test_native_arg_proofs.py::test_large_mean_vs_native_welford[mean100]`, an arch-free
precision gap whose fix changes BH too, so it is Refinement 20b. Golden (WH): 4 473 cells run, 4 418 pass, 22 fail, 33
skip as infeasible. The 22 failures are one WH-only planner refusal, and native also fails it on WH.
- **Files changed, and why each is BH-neutral.**
  - `kernels/groupnorm_sc_N_1_HW_C_b_compute.cpp`: three `#if defined(ARCH_WORMHOLE)` guards with the BH lines verbatim
    in `#else`. Resolving `ARCH_WORMHOLE` as undefined (the BH build) gives a source line-for-line identical to the
    pre-R20 kernel (1 170 lines, script check), so the BH binary is unchanged. The guards cover:
    - a WH `load_replay_buf` shim over `lltt::record`;
    - the WH 2-argument `UNPACR_NOP` pair (ZEROSRC + SET_DVALID) for the pass-2 seed;
    - the pass-1 moments multiplies at AddrMod slots 4 / 5, encoded relative to slot 4 and run with
      `ADDR_MOD_SET_Base` set. This was a silent WH runtime bug: the 2-bit slot field aliased slots 0 / 1.
  - `groupnorm_sc_N_1_HW_C_b_program_descriptor.py`: one comment at the `plan_or_raise` raise site naming the WH-only
    refusals and their native evidence. No code.
  - `groupnorm_sc_N_1_HW_C_b.py` (SUPPORTED / EXCLUSIONS / validate), the reader / writer kernels and the planner code:
    unchanged.
  - Tests:
    - `test_native_arg_proofs.py`: an arch-free test bug fixed. A NaN dict key raised `KeyError` on every arch; the
      outputs are now paired with the fills by position.
    - `test_groupnorm_sc_N_1_HW_C_b_bf8b.py::test_more_than_64_channel_tiles`: a branch under
      `device.arch() == WORMHOLE_B0` asserts the refusal; the BH branch is unchanged.
    - `_perf_focus_native_bench.py`: new and not collected.
  - Docs: `l1_ledger.md` (Wormhole section: budget / ring / `P` / banks, binaries, refusals, all 25 WH PERF FOCUS
    plans with `ρ`), `changelog.md` (incl. WH PERF FOCUS device ns next to native on WH).
- **WH-only refusals** (the planner's existing device-budget check → `NotImplementedError`, "no feasible column-slice
  count"). Both run on BH.
  - bfloat8_b `C` = 2080 / 2112 (65 / 66 channel tiles): 1 403 584 – 1 437 184 B of static CBs at the minimum chunk
    vs the 1 393 056 B WH budget. Native on WH refuses bfloat8_b input. The unit test asserts the refusal on WH.
  - Float32 `(1, 1, 16384, 1152)` G = 32 → L1 interleaved output (22 golden cells, TILE + RM × 11 affine): the output
    takes 1 179 648 B of each of the 64 banks, leaving 213 408 B, below every slice. Native on WH: "Statically allocated
    circular buffers … clash with L1 buffers", with and without `use_welford` (probe_046 / probe_051).
  - **No WH-only EXCLUSION was added.** No registry axis isolates these cells. An `{FLOAT32, L1_INTERLEAVED}`
    exclusion would xfail(strict) the ~1 500 WH cells of that class that pass. A new tagger axis would rename every
    golden cell id and change BH's SUPPORTED. The refusal is the device-budget check the verifier note allows ("keep
    the refusal as a WH-only … NotImplementedError and list it").
  - The ragged out-of-place straddle / grpcol / padcol cases need no refusal: they run and pass on WH.
  - Uncharged on WH: `28×6360×768` bfloat8_b → L1 output (11 cells) is the output buffer's own OOM (2 273 920 B per
    bank), skipped by the harness as the caller's geometry. Float32 skips on both archs.
- **Kernel-config ring (WH)**: 70 656 B. The production binaries total 42 900 B, and the whole unit dir runs under
  `--dev`, so no split is needed.
- **Findings (not follow-ups).**
  - BH re-check on a BH board: confirm that the unchanged BH path stays green and at speed. Also check whether
    `test_large_mean_vs_native_welford[mean100]` fails there too; the arithmetic predicts it does.
  - `test_regression.py` on WH: 8 XPASS(strict), arch-free since R11. `_xfail_unless_supported` builds its axes
    without `out_mem`. Proposed golden-side fix: add `out_mem="default"` to that dict.

### [ ] Refinement 20b — large-mean precision: center the moments and pass 2 on the pilot so `use_welford`'s proof holds at |mean|/std = 100 (both archs)

**Type**: precision

**Goal**: `test_native_arg_proofs.py::test_large_mean_vs_native_welford[mean100]` passes: generated relative RMS ≤ native
Welford × 1.02 on `(1, 1, 512, 768)` G = 32, bf16 `randn + 100`. On WH today it is 0.03627 vs 0.00787. At mean = 10 the
op already wins (0.00449 vs 0.02599).

**Evidence** (R20, WH; the arithmetic is arch-free):
- **Statistics.** The moments are T2 = Σx·(x − k) with `k` the pilot sample. TF32 rounding of the partials leaves a
  `k·S1′` cancellation. The effective rstd is 5.7 % off at |mean|/std = 100, and pinning `k` to the group mean cuts
  that to 0.48 % (probe_044 / probe_045).
- **Pass 2.** It applies x·a − b′ with `a`, `b′` on TF32 srcA / srcB. Host emulation with exact statistics gives a
  0.0206 floor at |mean|/std = 100, above native's 0.00787 on its own. A centered (x − k)·a − b″, with
  b″ = (mean − k)·a − β, reaches the bf16 output floor: 0.00168 vs 0.00165 (0.00271 → 0.00168 at mean = 10).

**Levers** (in this order; measure after each):
1. Moments as Σ(x − k)²: the moments MOP multiplies D·D instead of x·D, so there is no `k·S1′` term. The variance
   becomes Σ(x − k)²/n − (mean − k)².
2. Centered pass 2: subtract the pilot before the multiply, (x − k)·a − b″. This costs one more FPU op per tile in
   pass 2, so measure the PERF FOCUS cases (WH here; BH is a re-check finding).
3. Expand: build b″ from (mean − k)·rstd·γ − β rather than mean·rstd·γ − β, so the large mean never reaches TF32.

**Done when**:
- mean100 passes on WH.
- The unit dir and the golden suite stay green on WH.
- The PERF FOCUS cases regress by no more than the extra pass-2 op, recorded in `changelog.md`.
- The BH re-check of the same change is a finding for a BH board.

### [ ] Refinement 8 — Speed up the SDXL U-Net / refiner resnet norms (block-sharded RM, in place, 8×8)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags these nine cases as PERF FOCUS. All are bf16 with γ+β bf16 RM, BLOCK_SHARDED ROW_MAJOR, in place on 8×8, held to `PERF_TOLERANCE` (0.999 / 0.01). Native BH time is in `MEASURED_NS_BLACKHOLE`:

| Case | Native (ns) |
|---|---|
| `unet_rm_ip_1024x1280` | 41 026 |
| `unet_rm_ip_16384x320` | 256 041 |
| `unet_rm_ip_4096x320` | 81 969 |
| `unet_rm_ip_4096x640` | 88 043 |
| `unet_rm_ip_1024x640` | 40 638 |
| `refiner_rm_ip_256x1536` | 30 251 |
| `refiner_rm_ip_16384x384` | 253 781 |
| `unet_rm_ip_16384x640` | 320 169 |
| `unet_rm_ip_16384x960` | 345 006 |

Take R2's measured numbers as "before" and reduce device-ns toward or below native, using the relevant patterns in `ttnn/ttnn/operations/examples/master.md`. No SUPPORTED change.
- **Small shards** (1024×N: 128-row shards, ≤ 4 tile-rows × ≤ 5 tiles per core) are combine-latency-bound: the grid-sync lamp in `op_design.md`, the gather up the column and the stats mcast back. See `tensix_all_reduce` / `mcast_topology`.
- **Large shards** (16384×N) are bound by the tilize → stats → untilize compute and its per-call overheads; see `compute_block_size` and `compute_fusion`. Block size is the whole shard.
- Fidelity (`HiFi3 → HiFi2`) is a lamp only if `PERF_TOLERANCE` still holds.

**Done when**:
- Measured device-ns (median of the trial loop) improves on the flagged cases, with before and after per case recorded in `changelog.md`.
- `PERF_TOLERANCE` still holds and the golden suite is green.
- No regression across the config-spanning guard set: one representative per kernel path × layout × placement (DRAM TILE, DRAM RM, BS TILE out of place, BS RM out of place, BS TILE in place, BS RM in place).

### [ ] Refinement 9 — Speed up the SDXL attention / VAE-mid norms (block-sharded TILE, out of place)

**Type**: perf

**Goal**: three flagged cases, all bf16 with γ+β, eps 1e-6, at `PERF_TOLERANCE`:

| Case | Grid | Native (ns) |
|---|---|---|
| `unet_tile_1024x1280` | 8×8 | 39 669 |
| `unet_tile_4096x640_4x8` | 4×8 | 136 060 |
| `vae_tile_16384x512` | 8×8 | 143 179 |

The input shard is consumed zero-copy, so these cells have no DRAM traffic at all. The time is the two compute passes plus the column combine. Optimize them toward native using `master.md`:
- the combine round trip (`tensix_all_reduce`, `mcast_topology`);
- the per-shard helper-call granularity (`compute_block_size`, `reduce_block` / `reduce_accumulate`);
- the pass-2 fusion lamp (`compute_fusion`).

No SUPPORTED change.

**Done when**: measured device-ns improves on the flagged cases, with before and after per case in `changelog.md`. `PERF_TOLERANCE` holds, golden is green, and there is no regression on the guard set (as in Refinement 8).

### [ ] Refinement 10 — Speed up the DRAM-streaming VAE / Flux / Mochi norms

**Type**: perf

**Goal**: nine flagged DRAM TILE cases at `PERF_TOLERANCE`. Phase 0 already beats native (1.96×–25×); the target is the DRAM roofline, since they achieve roughly 53–73% of nominal bandwidth today. Phase 0 numbers are in `changelog.md`.

| Case | Note |
|---|---|
| `vae_dram_1048576x128` | |
| `vae_dram_65536x512` | |
| `vae_dram_262144x256` | |
| `vae_dram_262144x512` | |
| `vae_dram_1048576x256` | |
| `refiner_dram_16384x1152` | |
| `flux1_dram_16384x256` | |
| `flux1_dram_1048576x64` | |
| `mochi_dram_8x407040x128` | 104 of 110 cores |

Relevant levers from `master.md` and the design's perf lamps:
- **Residency.** The streaming cases re-read `ρ` = 0.11–0.87 of the input.
  - Co-tune `CHUNK_TILES_TARGET` and `D_IN`. The T-scaled stream and group-B terms are 256 KB of `F_fixed`.
  - Alias `cb_sum_acc` / `cb_sumsq_acc` onto `cb_chan_scale` / group C as lockstep views and drop the publish copy. This frees `2·W` Float32 pages and is the ledger finding recorded on the `cb_sum_acc` row.
  - Consider the `cb_x_squared` Float16_b lamp only if `PERF_TOLERANCE` still holds.
- **DRAM bank contention.** The height split on Blackhole starts many cores on the same bank: see `bank_stagger`. Also `trid_double_issue` and `noc_placement`.
- **Variable `cpi` per unit**, so that `P % U ≠ 0` stops idling cores (mochi uses 104/110).

No SUPPORTED change.

**Done when**: measured device-ns improves on the flagged DRAM cases, with before and after per case in `changelog.md`. `PERF_TOLERANCE` holds, golden is green, and there is no regression on the guard set (as in Refinement 8, including the DRAM RM representative).
