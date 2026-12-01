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
| `memory_layout` | `HEIGHT_SHARDED` | Refinement 12 |
| `shard_orientation` | `COL_MAJOR` (BLOCK_SHARDED) | Refinement 12 |
| `shard_fit` | `sparse` | structural INVALID (HEIGHT_SHARDED, more cores than shards) |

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

### [x] Refinement 11b — interleaved output memory_config (L1 or DRAM), L1-interleaved input (debug: fix gate violations)

**Goal**: fix the hard violation from Refinement 11 so the completion gate's three bullets hold.

**Verifier notes** (mechanical, from the harness completion gate):

```
Bullet 2 FAIL: acceptance/refinement tests failing:
  - tests/ttnn/unit_tests/operations/groupnorm_sc_N_1_HW_C_b/test_zz_bf8b_map_tmp.py::test_map[shape=(2, 1, 4096, 2080)-G=1] - AttributeError: 'GroupNormPlan' object has no attribute 'items'
```

**Done when**: the gate passes — zero hangs in SUPPORTED, acceptance + refinement tests pass, golden majority with no regression.

**Outcome**: Done (2026-11-30). No op change was needed.
- **Cause.** The failing test was not an op test. Three untracked scratch probes (`test_zz_bf8b_{map,map2,pre}_tmp.py`) were left in the unit test directory on 2026-11-27. Each is headed "Temporary triage probe (not for commit)". The bullet-2 gate globs `test_*.py`, so it collected them. `test_map` calls `.items()` on the `GroupNormPlan` that `validate()` returns.
- **Fix.** The probes were moved to `probes/probe_zz_bf8b_*_tmp.py`, out of collection, and left untracked as their headers ask.
- **Unit directory.** 483 / 483 pass in one `run_safe_pytest.sh` invocation (87 s).
- **Full golden suite.** All 9 278 non-INVALID `test_op` / `test_op_loose` cells were run in chunks: 9 234 pass, 44 skip as infeasible (L1 buffer OOM), 0 fail, 0 hang. This matches the harness's `verify_supported`: 9 234 `supported_pass`, 0 drift.
- **`test_regression.py`.** 35 pass. The other 8 sharded tests report XPASS(strict): "axis 'out_mem' missing from values dict". They were already XPASS in this launch's `golden_phase0` baseline, before R11.
  - The cause is the golden file. `_xfail_unless_supported` builds its axes dict without the free `out_mem` axis that the pre-launch plumbing added to SUPPORTED.
  - Proposed golden fix: add `out_mem="default"` to that dict.
  - The op cannot supply the axis. An `out_mem` tagger would collapse the cartesian onto one value and drop every L1-output cell.

### [x] Refinement 12 — L1 HEIGHT_SHARDED input (TILE + ROW_MAJOR, in place + out of place, even + ragged shards) and COL_MAJOR block-shard orientation

**Goal**:
- Add `ttnn.TensorMemoryLayout.HEIGHT_SHARDED` to `SUPPORTED["memory_layout"]`, with `shard_fit ∈ {even, ragged}` and `in_place ∈ {False, True}`, for bf16 input with γ/β bf16 RM.
- Each core's shard is `[sh, C]`: all channels, with a slice of the `N·HW` rows. The shard grid is one ROW_MAJOR rectangle, which can span several rows (5×4, 8×8). Shard `i` sits on the `i`-th core in row-major order.
- **Output contract:** the same as for BLOCK_SHARDED.
  - same layout as the input, same HEIGHT_SHARDED L1 memory config, identical shard spec;
  - in place returns the input tensor at the input's buffer address (R2's aliasing).

Target callers (census §1 #3, §3) and their shapes, all `[N,1,NHW,C]`:

| Caller | Shape | G | Shard | Layout | Grid |
|---|---|---|---|---|---|
| unet_3d `GroupNorm3D` (WH 8×8 helper grid), RM in place, padded-group masks dropped | (1,1,131072,32) | 4 and 8 | 2048×32 | RM in place | 8×8 |
| unet_3d | (1,1,16384,64) | 4 and 8 | 256×64 | RM in place | 8×8 |
| unet_3d | (1,1,2048,128) | 16 | 32×128 | RM in place | 8×8 |
| unet_3d model, C=16→32 with G 8→16 padded groups | from capture | | | | |
| OFT stem (the native negative_mask user) | (1,1,122880,32) | 8 | 6144×32 | RM in place | 5×4 |
| OFT layer1 | (1,1,30720,64) | 16 | 1536×64 | TILE out of place | 5×4 |
| OFT layer2 | (1,1,7680,128) | 16 | 384×128 | TILE out of place | 5×4 |
| OFT layer3 | (1,1,1920,256) | 16 | 96×256 | TILE out of place | 5×4 |
| OFT bn8 | (1,1,7680,256) | 16 | 384×256 | RM in place | 5×4 |
| OFT bn16 | (1,1,1920,256) | 16 | 96×256 | RM in place | 5×4 |

- The unet_3d (1,1,256,256) G8 case has NHW/C = 1 < 4, so it is block-sharded (8×1), which R1 already covers.

- **BLOCK_SHARDED, COL_MAJOR orientation** (user decision 2026-11-30: in R12, not a caller change). The OFT test runs two block-sharded norms with `ShardOrientation.COL_MAJOR` on a 5×4 grid, which the planner refuses today ("the shard grid must be one ROW_MAJOR rectangle"):

| Caller | Shape | G | Shard | Layout | Grid (x×y) |
|---|---|---|---|---|---|
| OFT layer4 | (1,1,480,512) | 16 | 96×128 | TILE out of place | 5×4, COL_MAJOR |
| OFT bn32 | (1,1,480,256) | 16 | 96×64 | RM in place | 5×4, COL_MAJOR |

  - COL_MAJOR swaps the roles of the grid axes: the grid's x (5 cores) splits the N·HW rows and its y (4 cores) splits C. Shard `(i, j)` (row slice i, channel slice j) sits on core `(x=i, y=j)`.
  - The output keeps the input's shard spec, orientation included (same contract as ROW_MAJOR).

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **COL_MAJOR is a relabelling, not a new path.** Map the shard grid to the planner's (gx = channel slices, gy = row slices) model with the axes transposed, and address cores through that map (gather to the root, stats mcast along the channel-slice line, now a physical column of cores). In place and ragged shards follow R2/R3 unchanged. `shard_fit` uses the transposed geometry. State the mapping in `op_design.md`.
- **Blocking class: knob-turn on R1–R3's sharded path, plus one topology change.**
  - A HEIGHT_SHARDED tensor is the BLOCK_SHARDED model with `gx = 1`: one "column" whose `gy = num_shards` cores split the rows.
  - Shards are zero-copy (CBs backed on the shard, as in R1), in place aliases (R2), and a padded last shard uses R3's ragged-chunk and staged-row mechanisms.
  - **Topology.** The unit's cores are not one physical column. They are a row-major run over a 2-D rectangle. The gather to the root and the stats mcast must address that set. When a unit fills the rectangle (N = 1), one rectangle mcast covers it. When images straddle cores (N > 1, R3's per-image slots), use one mcast per row segment or the unicast fallback. A column-only `ColumnMajor` mcast is wrong here. State the scheme in `op_design.md`.
- **Group lanes.** `lanes = G`: the whole C is on each core, so groups never straddle cores. Keep the `G ≤ MAX_GROUP_LANES = 32` gate and refuse beyond it with `NotImplementedError`. The census G values are 4, 8 and 16.
- **RM.** `k = lcm(C, 32) / C` (k = 1 at C = 32). Stick reads are `C·2 B`; C = 32 sticks are 64 B, which is NoC-aligned.
- **L1 fit.** Compute and record in `l1_ledger.md`:
  - the OFT stem: 6144 rows × 32 ch, RM in place. Its 384 KB shard, plus a fully tilized copy of 192 tiles (384 KB), plus `F_fixed`, is the case native needed `negative_mask` for (G2). It must plan stream-free or streamed. A refusal is not acceptable.
  - unet_3d 2048×32 (128 KB shard).
- **Grids with more cores than shards** (`sparse`): on BH the native helper puts 64 shards on a 10×7 grid. This is unet_3d on BH, which has no caller today (unet_3d is WH-only). Make it a structural refusal with a clear message. Do not silently misplace it.
- **Not in scope:** fp32, bf8b and TILE γ/β on HEIGHT_SHARDED (scope-parked as for BLOCK_SHARDED); hw/c non-aligned on HEIGHT_SHARDED (EXCLUSION as for BLOCK_SHARDED: the callers pad C to 32 and NHW to `ncores·32`); `compute_kernel_config` HiFi2 (G8: ignored).
- **Order.** Depends on R1–R3 (done). Independent of R11.

**Golden-suite axes** (added pre-launch, by us; already in feature_spec / helpers / the op's INPUT_TAGGERS, SUPPORTED and EXCLUSIONS):
- `TARGET["memory_layout"]` gets `HEIGHT_SHARDED`, and `TARGET["shard_fit"]` gets `"sparse"`, which is INVALID (structural).
- New INPUTS form `(shape, G, (grid_x, grid_y), "HS")`:
  - shard `[ceil(N·HW / (gx·gy)) rounded to the granule, C]`, ROW_MAJOR;
  - `helpers.shard_memory_config` builds it through `eval.sharding.shard_config(..., HEIGHT_SHARDED)`;
  - `tag_memory_layout` and `tag_shard_fit` read the 4th element.
- INVALID (scope-parked) on `HEIGHT_SHARDED`, mirroring BLOCK_SHARDED: dtype fp32 and bf8b; affine_dtype fp32 and bf8b; affine_layout TILE. EXCLUSIONS: `hw_non_aligned` and `c_non_aligned`.
- INPUTS:
  - all 10 caller rows above, with their grids;
  - a straddle case, `((2,1,1024,128),16,(4,2),"HS")`;
  - a ragged case, `((1,1,1000,64),8,(4,2),"HS")`: RM last shard 125 rows, TILE 128/104;
  - a single-core case, `((1,1,256,64),4,(1,1),"HS")`;
  - one each of G = 1 and G = 32: `((1,1,4096,256),1,(8,4),"HS")` and `((1,1,4096,1024),32,(8,4),"HS")`.
- LOOSE PERF FOCUS (PERF_TOLERANCE; native BH ns measured with the caller's args, input_mask included):
  - `unet3d_hs_rm_ip_131072x32_g8`
  - `unet3d_hs_rm_ip_16384x64_g8`
  - `unet3d_hs_rm_ip_2048x128_g16`
  - `oft_hs_rm_ip_122880x32_g8`
  - `oft_hs_tile_30720x64_g16`
  - `oft_hs_tile_1920x256_g16`
  - `oft_hs_rm_ip_7680x256_g16`
- COL_MAJOR block-shard golden cases:
  - new free-ish INPUTS form `(shape, G, (grid_x, grid_y), "COL")` for a BLOCK_SHARDED COL_MAJOR entry (grid_x splits rows, grid_y splits C); `helpers.shard_memory_config` builds it with `ShardOrientation.COL_MAJOR`; new tagger `shard_orientation ∈ {ROW_MAJOR, COL_MAJOR}` (TARGET; SUPPORTED today = ROW_MAJOR only, `none` on interleaved entries, ROW_MAJOR on HEIGHT_SHARDED ones);
  - INPUTS: `((1,1,480,512),16,(5,4),"COL")` and `((1,1,480,256),16,(5,4),"COL")`, plus a ragged twin `((1,1,1000,256),16,(5,4),"COL")` and an SDXL shape `((1,1,1024,1280),32,(8,8),"COL")` to cover 8×8;
  - LOOSE PERF FOCUS: `oft_bs_col_tile_480x512_g16` (TILE out of place) and `oft_bs_col_rm_ip_480x256_g16` (RM in place), native BH ns measured with the OFT test's args;
  - same scope-parks as ROW_MAJOR BLOCK_SHARDED (fp32, bf8b, TILE γ/β; hw/c non-aligned excluded).
- Regression tests:
  - `test_bs_col_major_output_spec` (output keeps COL_MAJOR shard spec, in place returns the input buffer)
  - `test_hs_program_cache_fresh_address[rm-inplace, tile-oop]`
  - `test_hs_offset_heavy[inplace-mean10]` (shifted-moment variance on HEIGHT_SHARDED)
  - `test_hs_sparse_grid_refused`

- **Pre-launch op plumbing (by us).** INPUT_TAGGERS read the 4th INPUTS element (`"HS"` / `"COL"`); new tag `shard_orientation` with `SUPPORTED["shard_orientation"] = ["none", "ROW_MAJOR"]`; `validate()` derives the shard kind from the tensor (HEIGHT_SHARDED memory layout, COL_MAJOR orientation). EXCLUSIONS hold HEIGHT_SHARDED × {hw_non_aligned, c_non_aligned}. `HEIGHT_SHARDED` is not in `SUPPORTED["memory_layout"]` and `COL_MAJOR` is not in `SUPPORTED["shard_orientation"]`: this refinement adds them.
- **Native times** (BH p100a, caller args, `MEASURED_NS_BLACKHOLE`): unet_3d is measured on its WH 8×8 helper grid; on BH's own 10×7 helper grid native refuses it (TT_FATAL), so the sparse-grid refusal matches native.

**Done when**:
- Every `memory_layout=HEIGHT_SHARDED, shard_fit ∈ {even, ragged}` cell passes in both `in_place` modes and both layouts.
- The 7 HS LOOSE cases pass at `PERF_TOLERANCE` and are no slower than native. Device ns is recorded in `changelog.md`.
- Every `shard_orientation=COL_MAJOR` BLOCK_SHARDED cell passes (both layouts, both `in_place`), and the 2 OFT COL_MAJOR LOOSE cases pass at `PERF_TOLERANCE`, no slower than native.
- The three regression tests pass, and the OFT stem plans without a refusal.
- R1–R7 and R11 cells stay green. Sharded and DRAM perf cases are within noise.
- `--dev` passes, `verify_supported` is clean, and `l1_ledger.md` is current.

**Outcome**: Done (2026-11-30).
- `SUPPORTED["memory_layout"]` += `HEIGHT_SHARDED` and `SUPPORTED["shard_orientation"]` += `COL_MAJOR`. EXCLUSIONS for HEIGHT_SHARDED mirror BLOCK_SHARDED's scope-parks: fp32, bf8b, TILE γ/β, hw / c non-aligned.
- **Realization.** `_plan_sharded` plans every sharded input on one logical grid (`gx` channel slices × `gy` row slices) and places shards with `core_of`.
  - HS is `gx = 1` with shards in the orientation's core order; COL_MAJOR transposes the grid's axes.
  - Each unit is a run of consecutive cores in the physical order `mcast_row_major` names. An `N = 1` HS unit is one rectangle multicast; a row-wrapping band is lowered by the Mcast helper to one multicast per row segment.
  - The one kernel change: the reader's pilot sources are `(x, y)` pairs.
  - Sparse HS grids are refused (`NotImplementedError`).
- **Slice.** 204/204 new HS / COL cells pass plain and `--dev`, as do the 9/9 R12 LOOSE cases at `PERF_TOLERANCE`. The 24 `hw_non_aligned` HS / COL cells, which include the only `ragged`-tagged ones, xfail as EXCLUSIONS. 288/288 prior BS golden cells and the sharded / ragged / Phase 0 / out_mem unit files stay green, and the new unit file passes 27/27 under `--dev`.
- **Speed.** The R12 cases run 3.84×–65.7× faster than native: OFT stem 50.0 µs vs 928 µs; unet_3d 131072×32 20.7 µs vs 427 µs; COL 480×512 TILE 7.2 µs vs 27.6 µs. BS guards are within noise (+0.2…+0.9%).
- **L1.** The OFT stem plans stream-free (`K = B = 1`) with 614 KB to spare in place.
- The queue's regression tests are not in the read-only golden `test_regression.py`, so they live in `test_groupnorm_sc_N_1_HW_C_b_height_sharded.py`. `verify_supported` runs in the harness. Its inputs were checked here: no XPASS, no wrong-mode xfail. The 8 pre-existing `test_regression.py` XPASS(strict) are R11's documented golden bug.

### [~] Refinement 13 — numerically stable variance at large mean (every path)

**Type**: accuracy

**Goal**: the op's variance stays accurate when the per-group mean is large compared with the std, and when the mean is large in absolute terms, on every path. This is the gate for dropping native's `use_welford=True` callers.

**Finding** (bh-33, BH p100a, sweep `devchecks/large_mean/large_mean.md`). Rel-RMS against an fp64 GroupNorm of the bf16-quantized input, input N(mean, 1):

| shape | mean 0 | 10 | 30 | 100 | 1000 |
|---|---|---|---|---|---|
| ours, sharded RM in place 4096x640 G32 8x8 | .0020 | .0039 | .0091 | .032 | 34.4 (broken) |
| native welford, same | .0033 | .0038 | .0040 | .0041 | .0038 |
| ours, DRAM TILE 512x768 G32 | .0019 | .0042 | .0119 | .041 | .405 |
| native welford, same | .0035 | .026 | .021 | .0079 | .0068 |

- Ours grows about 3.4x per mean step from mean 10 on; native welford stays flat.
- R1 already replaced `E[x²] − mean²` with a shifted one-pass `Σ(x−k)`, `Σ(x−k)²` (per-channel pilot shift `k`, Chan-style combine). That fix held at mean/std = 10 (`offset_mean10`), but not beyond. **Find out why before changing anything.** Candidates: `k` too coarse (pilot sample, or `k` held in bf16 so the residual mean `mean − k` stays large); `x − k` formed with bf16 operands; the shift correction applied in a cancelling form at the combine; fp32 accumulation over a long reduction; a path that skips the shift. Record the cause in the changelog.
- **Real callers** (capture `stats-bh33.md`, native ttnn.group_norm on real inputs): the worst per-group |mean|/std over every real call is 5.7. That is the SDXL VAE *encoder* mid-block, 1x1x16384x512 G32, TILE block-sharded 8x8 (shard 2048x64): |mean| up to 3e4 with std 3e3–4.5e3. So the fix must also hold for large absolute magnitudes at a moderate ratio, not only for large ratios at std 1. SDXL VAE decoder worst 2.5, U-Net 1.8, XTTS 1.1; the `use_welford=True` callers are the SDXL VAE DRAM norms (decoder ≤ 1.6, encoder ≤ 2.5).

**Requirement**:
- Compute the variance in a numerically stable form on every path: sharded RM and TILE (in place and out of place, even and ragged), L1-interleaved input, DRAM stream / partial / full residency, fp32, bf8b, hw/c non-aligned.
  - Shifted data: subtract a per-group shift close to the group mean (for example the first tile's mean, held in fp32) before squaring, and combine with the exact shift correction.
  - Or a centred second pass where the data is resident (sharded, DRAM full residency).
  - Keep the variance math in one shared place (helper / one compute routine). Refinement 12 (height-sharded input) runs in parallel on another lineage and gets merged with this one; its path must pick the fix up by using the same code.
- Do not loosen any tolerance and do not change the golden reference.

**Golden-suite cases** (added pre-launch, by us; LOOSE, tolerance PERF_TOLERANCE = (0.999 PCC, 0.01 rel-RMS), fp64 reference, input N(mean, std) in bf16, id suffix `-mean<m>_std<s>`):
- placements: sharded RM in place `((1,1,4096,640),32,(8,8))` eps 1e-5; sharded TILE out of place `((1,1,16384,512),32,(8,8))` eps 1e-6 (the VAE encoder mid-block); DRAM TILE `((1,1,512,768),32)` eps 1e-6.
- stats: (mean 100, std 1), (mean 1000, std 1), (mean 3e4, std 4e3). 9 cases, all in SUPPORTED placements.
- Pre-launch result on this tree (bh-33, before R13): 6 fail, 3 pass. rel-RMS / PCC:
  - mean 100: sharded RM ip .0332 / .99946, sharded TILE .0335 / .99945, DRAM .0408 / .99918 (fail the 0.01 bar).
  - mean 1000: sharded RM ip 51.4 / 0.166, sharded TILE 0.296 / 0.960, DRAM 99.9 / 0.120 (broken).
  - mean 3e4, std 4e3: pass on all three (ratio 7.5 is inside what R1's shift handles). Keep them passing.

**Unit test already in the op test dir**: `test_native_arg_proofs.py::test_large_mean_vs_native_welford` asserts the op's rel-RMS ≤ 1.02x native `use_welford=True` on large-mean input. It fails today and must pass.

**Done when**:
- rel-RMS ≤ 1.02x native welford for mean ∈ {0, 1, 10, 30, 100, 1000}, std 1, on both sweep shapes (sharded RM in place 4096x640 8x8, DRAM TILE 512x768), plus one shape per other path (sharded TILE, ragged, L1-interleaved, DRAM streaming, fp32, bf8b). Put the table in the changelog and add the sweep as a unit test (a few means per path is enough in the test; the full table in the changelog).
- The 9 large-mean golden cases pass.
- Golden suite unchanged otherwise: 0 supported fail, no new skip.
- Perf: no golden perf case slower by more than 3% against pre-R13 (same-session A/B on this box, device time).

**Outcome**: Partial (2026-11-30). Every bf16 and bfloat8_b path meets the bar; fp32 does not (Refinement 13b).
- **Cause** (changelog Refinement 13).
  - (A) R1's second moment `T2 = Σx(x−k)` carries a `|k|·|mean−k|` term. The collapse matmul and the root combine read it as tf32 (2⁻¹¹). The finalize's `T2/n − mean′(mean′+k)` then cancels down to that truncation: the variance error is ~2⁻¹¹·|mean|/std, so mean 1000 / std 1 went negative.
  - (B) The folded normalize `x·a − b′` cancels two terms of size |mean|·rstd·|γ|, and `a` / `b′` reach the FPU as tf32. The output error is ~2⁻¹¹·|mean|/std: .033 at mean 100.
- **Fix** (shared code: `moments_rows` → `moments_finish_sfpu`, `finalize_raw` → `gn_finalize_vector`, and the four pass-2 normalize routines; every path, and R12's, runs them).
  - Pass 1 turns `T2` into `Q2 = T2 + (−k)·S1′ = Σ(x−k)²` per lane, in fp32 DEST, before the collapse. `−k` is copied exactly from the pilot by `MOVB2D`. The finalize forms `var = Q2/n − mean′²`.
  - Stats page 1 carries `mean·rstd` (rows 0..15) and `mean′·rstd` (rows 16..31). The expand turns them into `b′` and `b″ = mean′·rstd·γ − β`.
  - Pass 2 is centred, `(x − k)·a − b″`, when any group lane has |mean|·rstd > 4 (`centred_gate`). The pilot (CB 22) is held through pass 2.
- **Accuracy.** rel-RMS ≤ 1.02× native `use_welford=True` at mean 0..1000 (std 1) on sharded RM in place, DRAM TILE, sharded TILE, ragged TILE / RM, L1-interleaved, DRAM streaming, hw_non_aligned and bfloat8_b. Most cells are 0.002–0.6× native; the worst is bf8b mean 0 at 0.96×.
  - c_non_aligned (native rejects C % 32 ≠ 0) stays flat at .0016–.0025.
  - **fp32 fails from mean 1** (1.10× at mean 1, 3.2× at 10, 12× at 100, 944× at 1000): see Refinement 13b.
- **Golden.**
  - The 9 large-mean LOOSE cases pass (3 / 9 before).
  - 25 / 25 perf LOOSE cases pass.
  - A 920-id random sample of `test_op` gave 470 supported runs, all passing; the rest are INVALID skips.
  - `test_regression.py` is unchanged: 35 pass + the 8 pre-existing XPASS(strict).
  - `test_native_arg_proofs.py::test_large_mean_vs_native_welford` passes.
- **Perf** (same-process A/B against the 1f04bfa4 compute kernel, 25 golden perf cases): worst +2.34% (`unet_rm_ip_1024x1280`, 0.25 µs of fixed per-op work); DRAM −1.5…+0.5%.
  - The centred path only runs above the gate and is not in the perf set. It costs +59% on `vae_tile_16384x512` at mean 3e4 / std 4e3, +6.8% sharded RM, +2.5% DRAM.



### [x] Refinement 13b — numerically stable variance at large mean (every path) (debug: fix gate violations)

**Goal**: fix the hard violation from Refinement 13 so the completion gate's three bullets hold.

**Verifier notes** (mechanical, from the harness completion gate):

```
Bullet 3 FAIL: REGRESSION — prior-passing golden cells no longer pass (responsible cells 9242/9287). A prior-passing cell that failed, hung, or never ran (suite hung before reaching it) is a regression.
```

**Done when**: the gate passes — zero hangs in SUPPORTED, acceptance + refinement tests pass, golden majority with no regression.

**Outcome**: Done (2026-11-30). All three bullets hold (changelog "Refinement 13 — debug attempt").
- **Cause.** The regressed cell is 1x1x32x128 G4 fp32 (gamma bfloat8_b TILE, TILE, L1 out): rel-RMS .01008 against the .01 bar. With a pilot far from its group mean, `var = Q2/n − mean′²` cancels and amplifies the tf32 truncation (2⁻¹¹) of the moments in the collapse and sender-sum matmuls.
- **Fix: exact moment combine** (`plan.exact_moments`, a Float32 input's default; compute CT 17, tuning pin `exact_moments`).
  - Every moment lane crosses both matmuls as hi (tf32-exact) + lo.
  - The senders' hi / lo rows go to the root as 2 gathered rows per sender (`plan.gather_rows`), one 128 B NoC write per face.
  - The plan falls back to 1 folded row where the pair leaves no feasible plan.
  - bf16 / bfloat8_b keep R13's combine bit for bit.
- **Accuracy.** The cell now measures .00878 (its 3 siblings .0072–.0086).
  - fp32 tail-pilot tests (pilot at +3σ), hi/lo vs R13's combine: .0039 vs .0056, .0012 vs .0037, .0017 vs .0042.
- **Golden suite (full, chunked):** 9278 pass, 0 fail, 0 hang. The only failures are the 8 pre-existing `test_regression` XPASS(strict) harness failures (missing `out_mem` axis).
- **Perf** (same-session A/B vs pre-R13, 25 golden perf cases): worst +1.24% (`vae_dram_262144x256`, DRAM noise ±1%).
  - The xtts L1 cases scatter ±15% run to run; their 15-rep medians are +0.01% and −3.3%.

### [ ] Refinement 13b — exact-fp32 x at large mean (UnpackToDestFp32 x + DEST/SFPU centring)

**Type**: accuracy

**Goal**: fp32 input meets Refinement 13's bar: rel-RMS ≤ 1.02× native `use_welford=True` (fp32 DRAM, .00138 flat) for mean ∈ {0, 1, 10, 30, 100, 1000}, std 1, on DRAM TILE 512x768 (and one fp32 RM shape).

**Blocker** (measured in R13, changelog Refinement 13). fp32 x reaches the FPU tf32-truncated on srcA, in both passes:
- **Moments.** The `x·D` product (D = x − k in fp32 DEST, moved to srcB) rounds with a 2⁻¹² bias, so `Q2` carries ~2⁻¹²·|mean|·|mean−k| per element.
  - `k` is the bf16 truncation of an fp32 sample (the reader stores the pilot as bf16), so |mean − k| is up to ulp_bf16(|mean|) = 4 at mean 1000.
  - There `mean′²` cancels ~16× var, and some groups' variance came out 0.09×.
- **Normalize.** x itself loses everything below the tf32 ulp: a floor of ulp_tf32(|mean|)/(√12·std), .018 at mean 100 and .146 at mean 1000, in both the folded and the centred forms.
- Levers that did not close it:
  - HiFi4 (no change: operand format, not fidelity).
  - `Q += D·D` instead of `x·D`. This fixed mean 1000 (1.30 → .100) but regressed mean 0 (bf16 .0019 → .0029, fp32 .0009 → .0016), because the DEST → src moves round D to the operand format. Reverted.

**Requirement** (fp32 input only; the bf16 / bf8b paths must stay bit-identical):
- Read x with `UnpackToDestFp32`, through an alias CB index over the input ring (the CB 7 / 9 alias-group pattern). fp32 RM must tilize to DEST as well.
- Centre in DEST: an FPU ELWADD accumulate of the pilot row (srcA zero, srcB `−k` broadcast) onto the exact fp32 x.
- Take the moments on the SFPU in fp32: `S += d`, `Q += d²`.
- Pass 2 is always centred for fp32.
- Hold `k` at tf32 precision, not bf16, so |d| ~ std. This needs a Float32 pilot for fp32 input; today the pilot is Float16_b.
- Keep the variance math in the shared routines (R12 picks it up).
- The centred pass costs +59% on sharded TILE at real-caller ratios (`vae_tile_16384x512`, mean 3e4 / std 4e3). Making fp32 pass 2 always centred makes that cost the fp32 default, so fuse the centred normalize into one FPU program (as `moments_math_program` fuses pass 1) if it lands on a measured fp32 perf case.

**Done when**:
- fp32 rel-RMS ≤ 1.02× native welford at mean ∈ {0, 1, 10, 30, 100, 1000} on DRAM TILE 512x768. The strict xfails in `test_groupnorm_sc_N_1_HW_C_b_large_mean.py` flip to passes (remove the marks).
- bf16 / bf8b outputs are unchanged (bit-identical on the R13 sweep shapes).
- The golden suite is unchanged otherwise.
- No golden perf case is more than 3% slower (they are all bf16).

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

### [-] Refinement 20b (superseded by Refinement 13) — large-mean precision: center the moments and pass 2 on the pilot so `use_welford`'s proof holds at |mean|/std = 100 (both archs)

**Superseded (2026-12-01 merge of R13 + R20).** R13 already does levers 1-3 on every arch: shift-corrected Q2 in fp32 before the collapse, a split stats page, a gated centred pass 2 seeded from b'' and exact hi/lo moments for fp32. The R20b WH-only `GN_CENTERED_MOMENTS` code (wh-w1 commits 14c7d13f27d..f56b62458da) was dropped in the merge; only R20's W1 arch guards were kept. mean100 on WH is now an R13 check owed on a WH board.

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
