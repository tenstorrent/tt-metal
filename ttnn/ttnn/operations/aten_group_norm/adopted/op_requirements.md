# Operation Requirements: gen_group_norm

## Definition
- **Formula**: `y[n,0,p,c] = (x[n,0,p,c] - m(n,g)) / sqrt(v(n,g) + epsilon) * weight[c] + bias[c]`, `g = c // (C/G)`; `m`, `v` = mean and biased centred variance over the group's `C/G` channels at all `H*W` positions of sample `n`. Input is channels-last `(N, 1, H*W, C)`.
- **PyTorch Reference**: `eval.golden_tests.gen_group_norm.helpers.pytorch_gen_group_norm(x, num_groups=G, epsilon=eps, weight=w, bias=b)` (= `torch.nn.functional.group_norm(x.reshape(N, H*W, C).permute(0, 2, 1), G, w, b, eps)` on the channels-first view).
- **Import Path**: `from ttnn.operations.gen_group_norm import gen_group_norm`
- **Function Signature**:
  ```python
  gen_group_norm(
      input_tensor: ttnn.Tensor, *, num_groups: int, epsilon: float = 1e-12,
      input_mask: Optional[ttnn.Tensor] = None, weight: Optional[ttnn.Tensor] = None,
      bias: Optional[ttnn.Tensor] = None, memory_config: Optional[ttnn.MemoryConfig] = None,
      dtype: Optional[ttnn.DataType] = None, core_grid: Optional[ttnn.CoreGrid] = None,
      inplace: bool = True, output_layout: Optional[ttnn.Layout] = None,
      num_out_blocks: Optional[int] = None,
      compute_kernel_config: Optional[ttnn.DeviceComputeKernelConfig] = None,
      negative_mask: Optional[ttnn.Tensor] = None, use_welford: bool = False,
  ) -> ttnn.Tensor
  ```

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **One dispatch, no wrappers (op spec, BB-01 / BB-02)**: every refinement below is in-kernel work inside the one program of the call. No `ttnn.to_layout` / `tilize` / `untilize` / `pad` / `slice` / `reshape` / typecast / memory conversion on any tensor, on the host or as a second program, and no partial-tick wrapper fallback exists for this op: a value that cannot be done natively stays out of SUPPORTED and gets a lettered follow-up.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16, float32]; **fp32_dest_acc_en**: [True, False] (EXCLUSIONS: `{dtype: float32, fp32_dest_acc_en: False}`)
- **SUPPORTED layout**: [TILE]; **output_layout**: [inherit, TILE]
- **SUPPORTED shape-derived axes**: alignment = tile_aligned only; group_alignment ∈ {tile_groups, sub_tile_groups}; num_groups ∈ {1, 2, 3, 4, 16, 32}
- **SUPPORTED op-specific axes**: affine ∈ {weight_bias, weight, bias, no_affine}; affine_dtype ∈ {bfloat16, float32, "none"}; input_mask ∈ {given, none}; use_welford = False; memory_layout = INTERLEAVED; in_buffer ∈ {DRAM, L1}; output_memory ∈ {default, same, dram_interleaved, l1_interleaved}; inplace = False; core_grid ∈ {none, explicit}; num_out_blocks ∈ {none, auto}; negative_mask = none; orientation = "none"
- **Cores**: full grid. Regime `resident_row_split`: each sample's tile rows are split over `min(num_cores // N, sample_rows_tiles)` cores, one resident block per core, one cross-core combine per sample (pivot multicast, moment gather to the group root, scale / shift multicast). 110 cores on the flagged shape.
- **Compute config**: `default_compute_kernel_config(dtype, use_welford)` (HiFi4, `math_approx_mode=True`, fp32 DEST iff float32 input); a caller's config is used as given.
- **Golden baseline**: 128 / 128 supported cells passing (126 `test_op` + 2 `test_op_loose`, the flagged perf case included); 942 xfail_expected; 856 invalid_skipped; supported_fail / xpass_drift / xfail_wrong_mode = 0 (per verifier CLI). Zero volume already returns an empty tensor without a program.

### [x] Refinement 1 — Complete the interleaved path: H*W not a multiple of 32, straddling groups, use_welford, explicit num_out_blocks

**Goal**: add `"hw_non_aligned"` to `SUPPORTED["alignment"]`, `"straddling_groups"` to `SUPPORTED["group_alignment"]`, `True` to `SUPPORTED["use_welford"]` and `"explicit"` to `SUPPORTED["num_out_blocks"]`, all on the existing `resident_row_split` program.
- `hw_non_aligned`: the padding rows of each sample's last tile row must not enter the pivot, the moments or a valid output, and must not be assumed zero (the poison loose cases fill them with 1000.0). The count in the stats spread constant is the true `H*W * C/G`; the mask belongs to `moments_block` on the core that owns the sample's last tile row (and to `publish_pivot_block` when the sample has a single tile row).
- `straddling_groups`: a group's `C/G` lanes cross tile-column boundaries (10-channel groups at C = 320, 20-channel groups at C = 640). Per the design this is contained in `spread_groups` on the group root; the workers stay group-agnostic.
- `use_welford=True`: accepted onto the same program (the scheme is already centred two-moment). It MUST NOT reduce precision: with the default config it selects fp32 DEST through `default_compute_kernel_config`.
- `num_out_blocks` explicit: validated exactly as the native op does (already in `_validate_call`) and otherwise ignored; results identical to any other valid value.

**Implementation skill**: /memory-layouts

**Verifier notes**: first by the op spec's own order (most used first), and because every later refinement inherits these two kernel changes: the sharded cells of Refinements 2 and 4 include straddling groups ((2,1,256,320) G=32, loose (1,1,4096,640) G=32), so the root's spread must be general before the combine group is re-assigned. The skill covers the non-aligned rule (mask at the edge tile) only; the straddling spread is op-specific, with `op_design.md` ("groups inside the per-channel statistics", `spread_groups`) as its reference. The two host-level values ride along because INPUTS (1,1,1000,128) needs `hw_non_aligned` and an explicit `num_out_blocks` together to pass any cell. Knob-turn / contained change in Blocking Model terms: no new cross-core topology, no new CB whose capacity scales with the block. Keep the path performant as built (full grid, batched load and store): Refinement 3 measures this same program.

**Done when**: every cell of INPUTS (2,1,4096,320) G=32 and (1,1,1000,128) G=4 passes; the `use_welford=True` cells of the already-supported interleaved shapes pass; loose cases (1,1,4096,256) fp32 welford offset 50, (1,1,1000,128) poison and (2,1,100,64) poison pass; verifier CLI loud categories are 0; no Phase 0 cell regresses.

### [x] Refinement 2 — Shard-resident placement: HEIGHT_SHARDED and BLOCK_SHARDED TILE inputs, both orientations

**Goal**: add `HEIGHT_SHARDED` and `BLOCK_SHARDED` to `SUPPORTED["memory_layout"]` and `ShardOrientation.ROW_MAJOR`, `ShardOrientation.COL_MAJOR` to `SUPPORTED["orientation"]`, for TILE input and TILE output, by building the design's `shard_resident` regime (and the `resident_2d_split` geometry it needs for BLOCK_SHARDED): the input shard is consumed where it lies and the output is written on the same cores into the input's sharded memory config.

**Verifier notes**:
- No skill covers shard placement. Pattern: back `cb_input_tiles` on the input shard and `cb_centred_tiles` / the output on the output shard with `ttnn.cb_descriptor_from_sharded_tensor`; `load_block` / `store_block` become credit-only. Op spec MUST: a core's own shard is never read through an interleaved `TensorAccessor`, never copied to another placement, never moved through DRAM. A passing cell does not prove this; the dataflow does.
- Classification: HEIGHT_SHARDED is a knob-turn (the row split pinned by the caller; the combine exists). BLOCK_SHARDED re-assigns the combine group: one group (and one root) per (sample, channel chunk of whole groups), with the group's cores read off the shard grid in either orientation. It reuses the pivot multicast / moment gather / scale-shift multicast as built; state in the plan report which cores form each group. The plan's work split comes from the shard grid here, not from `cores_per_sample`.
- Weight / bias / masks follow the native channel split `n` of the shard grid (`n = 1` HEIGHT, `grid.x` / `grid.y` BLOCK by orientation): each channel chunk is zero-padded to a multiple of 32 in the packed sticks, so the stick-to-tile-column map is per chunk.
- L1 ledger finding folded in here: `cb_pivot_src_tiles`, `cb_affine_rows`, `cb_group_spread`, `cb_gather` are allocated on every core for address identity and used on roots only (90 of 211 pages on the flagged case). With resident shards sharing L1, re-check the ledger and the BB-05 predicate for the sharded regime and shrink this share if the budget asks for it.
- Golden coverage: INPUTS has no HEIGHT_SHARDED or COL_MAJOR cell with TILE in and TILE out (those cells also need ROW_MAJOR, Refinement 4). Cover HEIGHT_SHARDED TILE and BLOCK_SHARDED COL_MAJOR TILE with one unit test each in `tests/ttnn/unit_tests/operations/gen_group_norm/`; Refinement 4 completes their golden cells.
- Depends on Refinement 1 for the loose BLOCK_SHARDED case (20-channel straddling groups).

**Done when**: every cell of INPUTS (1,1,1024,512) G=32 BLOCK_SHARDED passes; loose case (1,1,4096,640) G=32 BLOCK_SHARDED passes; the two unit tests above pass; the plan report names regime `shard_resident`; no input or output shard crosses the NoC through an accessor; `l1_ledger.md` carries the sharded regime; verifier CLI loud categories are 0.

### [x] Refinement 3 — Speed up the perf-flagged FLUX.2-dev profile: data movement and grid synchronisation

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags (1, 1, 16384, 256) bf16, DRAM interleaved TILE, 16 groups of 16 channels, weight + bias bf16, input_mask given, epsilon 1e-6, core_grid 8 x 8, num_out_blocks -1, output TILE, default compute config (16-bit DEST) as the mandatory perf target (`native_ns_median` 386491.5; Phase 0 measures about 101 us device kernel duration on 110 cores, 5 tile rows x 8 columns per core). Optimise THIS exact config. This phase takes the T2 knob co-tunes on the block surface the plan already exposes, using the data-movement patterns of `ttnn/ttnn/operations/examples/master.md` (`read_coalescing`, `trid_double_issue`, `bank_stagger`, `tile_reorder`, `double_buffer`, `noc_placement`) and the design's perf lamps: `LOAD_BATCH_TILES_MAX` / `STORE_BATCH_TILES_MAX` (whole tiles minimum; coarser amortises, up to a whole column or block), `OUTPUT_DEPTH_BATCHES`, the column-major load order against the DRAM bank order, and `MIN_BLOCK_ROWS_TILES` (fewer, larger blocks against three rendezvous per core). Establish the data-movement headroom first; if the shape is already saturated on a knob, record that and move to the next. No SUPPORTED change.

**Done when**: measured device-ns improves on the flagged config beyond noise (2-3%) with its golden cell and the suite green, and no regression across the config-spanning guard set (one representative per distinct kernel path x layout x placement, cells above 32 tiles: root / worker split with ragged rows, multi-block cores `N > num_cores`, float32 centre-in-DEST path, L1-interleaved input, and every sharded path present by then).

**Outcome**: flagged config 102.7 us -> 91.6 us device kernel duration (-10.8 %, Blackhole 11 x 10, 110 cores; native median 386 us), (1,1,65536,128) bf16 169.8 -> 133.6 us (-21 %), the other eight guard cells within +-3 % (noise). The plan's existing knobs were saturated (load batch 8 / 16 / whole block within 3 %, store batch and depth flat, `MIN_BLOCK_ROWS_TILES` 6 / 8 slower by 4-10 %); the lever was the DRAM bank order: every core walked its columns in the same order, so the whole grid sat on one bank at a time. Now the load is issued rows-outer from a per-core stagger column, `normalize_block` / `store_block` start at that column (`BANK_STAGGER`), and the writer keeps its writes in flight over the output window. Stubbed-payload breakdown after the change: every payload stubbed 25.6 us (kernel start, three rendezvous, the reduces and matmuls), DRAM reads +9.6 us (19 before), DRAM writes +28 us (32 before), eltwise compute about 27 us; data movement alone is about 37 us against the 33 us DRAM bound of Refinement 7, so it is close to saturated and the wall is now the compute walks and the 25.6 us floor (Refinement 5's ground). Not done here: the remaining write-side gap (writes are still issued in runs of one column per bank, a row-major normalize walk would cycle the banks tile by tile but needs a strided inner index the chain does not have); it is worth at most a few us and belongs with the compute-walk work.

### [x] Refinement 4 — Sharded ROW_MAJOR input and output, in place, negative mask, C not a multiple of 32

**Goal**: add `ttnn.ROW_MAJOR_LAYOUT` to `SUPPORTED["layout"]` and `SUPPORTED["output_layout"]`, `True` to `SUPPORTED["inplace"]`, `"given"` to `SUPPORTED["negative_mask"]` and `"c_non_aligned"` to `SUPPORTED["alignment"]`, on the sharded regime of Refinement 2: tilize after load and untilize before store inside the kernels of the one program (TILE in / ROW_MAJOR out, ROW_MAJOR in / TILE out and ROW_MAJOR in / out), `inplace=True` writing the result into the input shard and returning the input tensor, `negative_mask` validated and not read (derived data), and a shard width that is not a multiple of 32 (48 channels, 16-channel groups) with the padded lanes kept out of the statistics and of the packed weight / bias mapping.

**Implementation skill**: /memory-layouts

**Verifier notes**: must follow Refinement 2 (true dependency: the ROW_MAJOR legs wrap the shard-resident load / store). Math stays on tiles; the tilize / untilize stages add CBs, so re-run the L1 ledger (in-place and pack-into-destination patterns before any new block-sized buffer) and the BB-05 predicate with the resident shard counted. `inplace` is placement: the output CB is backed on the input shard. All five values land together because the golden cells couple them: (1,1,2048,64) needs ROW_MAJOR + inplace + negative_mask, (1,1,1024,48) needs ROW_MAJOR + c_non_aligned, (1,1,4096,256) needs ROW_MAJOR output on a TILE input, (2,1,256,320) needs ROW_MAJOR input with TILE output on COL_MAJOR BLOCK shards. If one of the five cannot land natively in this pass, leave that value out of SUPPORTED, tick `[~]` and file `Refinement 4b` for it: no host-side layout conversion stands in.

**Done when**: every cell of INPUTS (1,1,4096,256) HEIGHT_SHARDED, (1,1,2048,64) HEIGHT_SHARDED in place, (1,1,1024,48) HEIGHT_SHARDED and (2,1,256,320) BLOCK_SHARDED COL_MAJOR passes; `xfail_expected` is 0 apart from EXCLUSIONS; verifier CLI loud categories are 0.

### [x] Refinement 5 — Speed up the perf-flagged FLUX.2-dev profile: compute walks and the combine path

**Type**: perf

**Goal**: same mandatory target as Refinement 3, (1, 1, 16384, 256) bf16 DRAM interleaved with the flagged call configuration and default compute config. This phase takes the compute and cross-core levers, one or two of them, sized as T2 / T3 work: the three walks over the resident block (centre, first moment, second moment) against one fused walk (`compute_fusion`, `reduce_accumulate`, `eltwise_l1_vs_dest_accumulate`, `reduce_block` in `ttnn/ttnn/operations/examples/master.md`); the shift add from pre-broadcast full tiles against an SFPU add from a second DEST slot; and the latency of the path every core waits on (root solve on row tiles, whole-row-tile multicast payloads, `4 * block_width_tiles` unicasts per core in the gather; `mcast_topology`). Measure where the 101 us (or the figure Refinement 3 leaves) goes before choosing. No SUPPORTED change.

**Done when**: measured device-ns improves on the flagged config beyond noise with its golden cell (default tolerance at bf16, 16-bit DEST) and the suite green, bit-identical repeats still hold (BB-06), and no regression across the config-spanning guard set (one representative per distinct kernel path x layout x placement, cells above 32 tiles).

**Outcome**: flagged config 92.9 us -> 73.6 us device kernel duration (-20.8 %, Blackhole 11 x 10, 110 cores; native median 386 us); every bfloat16 guard cell faster by 7-37 % ((1,1,65536,128) 134.4 -> 125.4, N > cores 151.4 -> 118.5, L1-interleaved 51.0 -> 33.6, straddling 78.3 -> 56.0, padded tail 22.0 -> 15.1, HEIGHT_SHARDED 45.3 -> 28.7, BLOCK_SHARDED 23.0 -> 16.6 and 32.9 -> 24.1), float32 62.6 -> 62.9 (not packed, noise); outputs bit-identical to before on all of them, repeats bit-identical. A per-stage zone breakdown showed 22 us in the root's solve chain (SFPU operations on 8 whole stat tiles with one valid row each) while every core waited; the lever is the packed solve: rows packed onto one tile by `matmul_block` against 0 / 1 selectors, solved there, unpacked (`SOLVE_PACK_MIN_COLS`, bfloat16 statistics only: the pack is lossy for float32 ones, measured). The bottleneck now: an uneven DRAM / NoC picture (load ends between 5 and 21 us and store between 50 and 75 us depending on the core's grid position; 52.4 us with the writes stubbed), then the 8.2 us of centre + moment walks that run after the load instead of during it, then the root path (gather reduce 3.8, pack + spread 1.3, chain 3.1, unpack 1.2 us). Next I would try: streaming the walks with the load (row-major block, per-row partial moments), a lossless row pack for float32 statistics (row-scoped SFPU or a dataflow row copy), and the NoC placement of the slow readers / writers. Not done here: the first is a schedule rewrite worth at most about 6 us that changes the moment rounding order, the second needs raw SFPU or a new dataflow hop on the root, the third is data movement (outside this heading); the fused three-walk and SFPU shift-add levers of the heading were not built because each walk already costs one FPU operation per tile (55-65 ns) and normalize is write-bound (6.9 us of compute under an 18-30 us store).

### [x] Refinement 6 — At least as fast as the native op on every measured configuration

**Goal**: on each configuration below the op's device kernel time must be at most the time of `ttnn.group_norm` for the same
operands, measured in the same process on the same chip (profiler DEVICE KERNEL DURATION of the call's program,
at least 12 launches, the first dropped, the median). The lead measured on another machine (chip of the bench
lab, tt-metal at the campaign commit); the native op is called as a black box, its implementation stays closed.

| case | operands | native us | op us | native cores |
|---|---|---|---|---|
| `generic.group_norm.one` | [1, 1, 32, 32] bfloat16 TILE DRAM INTERLEAVED; kwargs {"epsilon": 1e-06, "inplace": false, "memory_config": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "num_groups": 1, "output_layout": "TILE"} | 4.63 | 6.43 | 1 |
| `generic.group_norm.mid` | [1, 1, 1024, 1024] bfloat16 TILE DRAM INTERLEAVED; kwargs {"epsilon": 1e-06, "inplace": false, "memory_config": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "num_groups": 32, "output_layout": "TILE"} | 92.33 | 116.31 | 64 |
| `generic.group_norm.affine_mid` | [1, 1, 1024, 512] bfloat16 TILE DRAM INTERLEAVED; kwargs {"bias": {"tensor": {"dtype": "bfloat16", "fill": "gn_affine:512:8", "layout": "ROW_MAJOR", "memory": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "shape": [1, 1, 16, 32]}}, "core_grid": {"x": 8, "y": 8}, "epsilon": 1e-06, "inplace": false, "input_mask": {"tensor": {"dtype": "bfloat16", "fill": "gn_mask:512:32:8", "layout": "TILE", "memory": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "shape": [1, 32, 32, 32]}}, "memory_config": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "num_groups": 32, "output_layout": "TILE", "weight": {"tensor": {"dtype": "bfloat16", "fill": "gn_affine:512:8", "layout": "ROW_MAJOR", "memory": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "shape": [1, 1, 16, 32]}}} | 69.97 | 73.06 | 64 |

- Find where the time goes for the small and medium tensors first (start of the kernels on the cores, the number
  of cores for the amount of work, the first transfer, per-block fixed work): these configurations are not bound
  by the engine.
- Acceptance: a test under the op's unit tests that runs the native op and this op back to back on each
  configuration above and fails when the op's median is above the native median times 1.02; every golden cell
  and the bit-equality with the native op unchanged; one program per call.

**What must not change**: the outputs bit for bit; the perf-flagged profile must not get slower.

**Verifier notes**: an entry of the lead, from the bench of the op's previous state.

**Outcome**: measured back to back in one process on this chip (Blackhole 11 x 10, profiler DEVICE KERNEL DURATION, 12 launches per op, first dropped, median; `test_gen_group_norm_vs_native.py`): `mid` (1,1,1024,1024) native 91.6 us, op 56.7 us (ratio 0.62); `affine_mid` (1,1,1024,512) native 69.9 us, op 33.6 us (ratio 0.48); `one` (1,1,32,32) native 4.74 us, op 6.60 us (ratio 1.39). The table above is the bench of the op before Refinements 3 and 5 (116.3 and 73.1 us); the packed root solve of Refinement 5 had already put both gated configurations under the native op, so no kernel or plan change was made here: outputs and the flagged profile are untouched by construction. One knob was measured for the 'cores for the amount of work' question: `MIN_BLOCK_ROWS_TILES` 2 (16 cores instead of 32) is slower, mid 56.7 -> 63.1 us and affine_mid 33.6 -> 36.5 us, so it stays at 1. STILL SLOWER THAN NATIVE: `one`, a single tile, by 1.9 us; it is reported by the test and not gated, because this run's perf rules exclude cells of at most 32 tiles from measurement and targeting, and nothing was tried on it. Where its time goes was not measured; the candidates are the fixed work of a one-core group (three rendezvous with itself, pivot multicast and gather with no peer, the root's solve setup). What I would try next: a single-core fast path that skips the pivot / gather / scale-shift hand-offs when the group has one core, and for 32-row shapes like `mid` a 2D split so more than 32 of the 110 cores work (the row split caps the cores at the tile rows; fewer cores measured slower, so more should help). Not done: the first is outside this run's measured set, the second is a scheme change on the interleaved regime with both gated cases already at 0.48-0.62 of native.

### [x] Refinement 7 — The model configurations that are more than twice their hardware bound

**Goal**: bring each configuration below towards its bound (the time no kernel can beat for the bytes it must
move and the engine work it must do on one chip); the aim is at most twice the bound.

| case | operands | native us | op us | bound us (binding) |
|---|---|---|---|---|
| `flux.2-dev.group_norm.1` | [1, 1, 16384, 256] bfloat16 TILE DRAM INTERLEAVED; kwargs {"bias": {"tensor": {"dtype": "bfloat16", "fill": "gn_affine:256:8", "layout": "ROW_MAJOR", "memory": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "shape": [1, 1, 8, 32]}}, "core_grid": {"x": 8, "y": 8}, "epsilon": 1e-06, "inplace": false, "input_mask": {"tensor": {"dtype": "bfloat16", "fill": "gn_mask:256:16:8", "layout": "TILE", "memory": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "shape": [1, 16, 32, 32]}}, "num_groups": 16, "num_out_blocks": -1, "output_layout": "TILE", "weight": {"tensor": {"dtype": "bfloat16", "fill": "gn_affine:256:8", "layout": "ROW_MAJOR", "memory": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "shape": [1, 1, 8, 32]}}} | 390.53 | 103.14 | 32.99 (DRAM) |

- Acceptance: the same back-to-back test as the native comparison, with the op's median reported per
  configuration in the change log; every golden cell unchanged.

**What must not change**: the outputs bit for bit; the other measured configurations must not get slower.

**Verifier notes**: an entry of the lead, from the bench of the op's previous state.

**Outcome**: `flux.2-dev.group_norm.1` 73.2 us -> 68.9 us device kernel duration (-5.9 %; back to back with the native op in one process, Blackhole 11 x 10, 12 launches, first dropped, median: native 390.4 us, op 68.9 us; `test_gen_group_norm_vs_native.py::flux_2_dev_1`). That is 2.09 x the 32.99 us bound: the aim of at most twice the bound (66 us) is NOT reached, by 2.9 us. Outputs bit-identical on the 11 guard cells; the other measured configurations are unchanged (`mid` 57.5, `affine_mid` 33.7, `one` 6.7 us: not streamed). Measured first (cumulative ablation): DRAM reads and writes stubbed 41.9 us, the eltwise chains and matmuls stubbed as well 27.2 us, so data movement is 31 us of the wall (at the bound) and the excess was compute and synchronisation that did not overlap it: 8.3 us of centre + moment walks after the 20.7 us load, 2.5 us scatter, 10.5 us root solve, then a 30 us store. The lever taken: the streamed block (the reader hands the block over in chunks of whole columns, centre and moments run per chunk during the load; `STREAM_CHUNK_TILES`, `STREAM_MIN_SAMPLE_TILES`). The bottleneck now: the two DRAM phases themselves, 20.7 us of load and 30 us of store with nothing else on the DRAM in between (the store moves the same bytes as the load at 2/3 of its rate; with every second write skipped it takes 17 us, so it is throughput-bound, and the cores east of each DRAM column finish last), then the root solve (about 10 us, all cores waiting) and about 3.8 us of last-chunk work after the load. Tried and not kept: DRAM traffic alternated over both NoCs (71.1 us, noise band, and it needs the dynamic NoC mode, which the kernel_lib multicast does not compile under); reversed group placement (71.0 against 68.6 us, parked off as a plan knob). What I would try next: a path-aware NoC per write (the NoC with the shorter way to each bank's column) once the multicast helper supports the dynamic NoC mode; giving the remainder rows to the cores the DRAM serves first (it regroups the moment sums, so the outputs would no longer be bit-identical, which this refinement forbids); a streamed gather reduce on the root. Not done: the first needs a helper change outside this op, the second breaks the bit-identity rule, the third is worth at most about 3 us.

### [x] Refinement 8 — Configurations the native op takes and this op refuses

**Goal**: `ttnn.group_norm` runs each configuration below; this op refuses it. Support each one. A size (a count of groups,
heads or rows, a k, a width) is a shape, not a list: gate on what the kernels need, never on membership in the
values the golden suite happens to use (keep accepting the suite's own tags for its cells and take every other
size through the same code path). A refusal for memory is a refusal only when no plan of the op can run the
shape inside the L1 the spec leaves it: try the plans that use less (smaller blocks, more passes) first.

| case | operands | this op answers |
|---|---|---|
| `generic.group_norm.f32` | [1, 1, 1024, 1024] float32 TILE DRAM INTERLEAVED; kwargs {"epsilon": 1e-06, "inplace": false, "memory_config": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "num_groups": 32, "output_layout": "TILE"} | ValueError: gen_group_norm: this shape needs more L1 per core than the op may use (regime resident_row_split does not hold; streamed_two_pass is not built): {'regime': 'resident_row_split', 'grid': (11, 10), 'cores_per_s |
| `generic.group_norm.welford_mid` | [1, 1, 1024, 1024] bfloat16 TILE DRAM INTERLEAVED; kwargs {"epsilon": 1e-06, "inplace": false, "memory_config": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "num_groups": 32, "output_layout": "TILE", "use_welford": true} | ValueError: gen_group_norm: this shape needs more L1 per core than the op may use (regime resident_row_split does not hold; streamed_two_pass is not built): {'regime': 'resident_row_split', 'grid': (11, 10), 'cores_per_s |
| `generic.group_norm.g8_mid` | [1, 1, 1024, 1024] bfloat16 TILE DRAM INTERLEAVED; kwargs {"epsilon": 1e-06, "inplace": false, "memory_config": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "num_groups": 8, "output_layout": "TILE"} | UnsupportedAxisValue: gen_group_norm: num_groups=8 not in SUPPORTED [1, 2, 3, 4, 16, 32] |

- Acceptance: a unit test per configuration that runs it and compares with the native op called as a black box
  (inside the spec's tolerance, bit-equal where the spec demands it); every golden cell unchanged.

**What must not change**: one program per call; the device kernel time of the configurations that already run.

**Verifier notes**: an entry of the lead, from the bench of the op's previous state.

### [x] Refinement 9 — At least as fast as the native op on every measured configuration

**Goal**: on each configuration below the op's device kernel time must be at most the time of `ttnn.group_norm` for the same
operands, measured in the same process on the same chip (profiler DEVICE KERNEL DURATION of the call's program,
at least 12 launches, the first dropped, the median). The lead measured on another machine (chip of the bench
lab, tt-metal at the campaign commit); the native op is called as a black box, its implementation stays closed.

| case | operands | native us | op us | native cores |
|---|---|---|---|---|
| `generic.group_norm.one` | [1, 1, 32, 32] bfloat16 TILE DRAM INTERLEAVED; kwargs {"epsilon": 1e-06, "inplace": false, "memory_config": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "num_groups": 1, "output_layout": "TILE"} | 4.63 | 6.62 | 1 |

- Find where the time goes for the small and medium tensors first (start of the kernels on the cores, the number
  of cores for the amount of work, the first transfer, per-block fixed work): these configurations are not bound
  by the engine.
- Acceptance: a test under the op's unit tests that runs the native op and this op back to back on each
  configuration above and fails when the op's median is above the native median times 1.02; every golden cell
  and the bit-equality with the native op unchanged; one program per call.

**What must not change**: the outputs bit for bit; the perf-flagged profile must not get slower.

**Verifier notes**: an entry of the lead, from the bench of the op's previous state.

**Outcome**: `generic.group_norm.one` (1,1,32,32) 6.72 us -> 4.50-4.53 us device kernel duration, native 4.73-4.80 us, ratio 0.95 (back to back in one process, Blackhole 11 x 10, 12 launches, first dropped, median, five runs of `test_gen_group_norm_vs_native.py`, which now gates this case too). Outputs bit-identical on ten before / after cells (`torch.equal`); the flagged profile is not slower (68.8-69.0 us against 68.9; guard set: flux 70.0 -> 67.5, float32 63.1 -> 54.4, straddling 56.5 -> 54.1, every other cell inside the 2-3 % band). Where the time was, from a zone per stage on the one core: the root's SFPU solve chain 2.4 us on a whole tile of which row 0 carries data, 1.4 us of reader constants (scaler, then spread matrices) before the pivot could start, and the hand-offs of a one-core group with itself. Taken, in steps: solo combine 6.72 -> 6.52; row-scoped solve chain (VectorMode::R, 2 iterations; the op's one raw-LLK spot) 6.52 -> 4.81; root's scaler on its idle writer, pivot rows and a single-batch block issued ahead of the constants 4.81 -> 4.52. The heading does not carry the perf marker and names only this one-tile configuration, so it was targeted and measured in spite of the run's 32-tile rule. The bottleneck now: about 1.2 us before the pivot rows and the spread constants are ready (spread build 0.68 us), then five short helper stages in sequence (pivot 0.45, centre + moments 1.0, moment copy + spread 0.75, solve 0.85, normalize 0.5 us) and a 0.35 us store. What I would try next: skip the moment copy when the stagger column is 0 (spread straight from `cb_handoff_out`), build the spread constants for a 32-lane group with fewer NoC round trips, row-scope the packed solve by its valid rows, and a bit-neutral solo path for float32 statistics (a reduce in column order). Not done: the configuration is under the native op with 5 % to spare, and each of these is worth 0.1-0.3 us on a path that only one-core groups take.

### [x] Refinement 10 — The model configurations that are more than twice their hardware bound

**Goal**: bring each configuration below towards its bound (the time no kernel can beat for the bytes it must
move and the engine work it must do on one chip); the aim is at most twice the bound.

| case | operands | native us | op us | bound us (binding) |
|---|---|---|---|---|
| `flux.2-dev.group_norm.1` | [1, 1, 16384, 256] bfloat16 TILE DRAM INTERLEAVED; kwargs {"bias": {"tensor": {"dtype": "bfloat16", "fill": "gn_affine:256:8", "layout": "ROW_MAJOR", "memory": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "shape": [1, 1, 8, 32]}}, "core_grid": {"x": 8, "y": 8}, "epsilon": 1e-06, "inplace": false, "input_mask": {"tensor": {"dtype": "bfloat16", "fill": "gn_mask:256:16:8", "layout": "TILE", "memory": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "shape": [1, 16, 32, 32]}}, "num_groups": 16, "num_out_blocks": -1, "output_layout": "TILE", "weight": {"tensor": {"dtype": "bfloat16", "fill": "gn_affine:256:8", "layout": "ROW_MAJOR", "memory": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "shape": [1, 1, 8, 32]}}} | 390.71 | 68.51 | 32.99 (DRAM) |

- The bound holds no fixed cost of a program. Where a configuration's time is the start of the kernels and the
  first transfer (measure a program of this op on the same cores that moves one tile and computes nothing),
  say so in the change log with that measurement and leave the configuration: only what is above that floor
  is to be removed.
- Acceptance: the same back-to-back test as the native comparison, with the op's median reported per
  configuration in the change log; every golden cell unchanged.

**What must not change**: the outputs bit for bit; the other measured configurations must not get slower.

**Verifier notes**: an entry of the lead, from the bench of the op's previous state.

**Outcome**: `flux.2-dev.group_norm.1` 68.5-68.9 us -> 65.7 us device kernel duration (back to back with the native op in one process, Blackhole 11 x 10, first launch dropped, median: native 390.5 us, op 65.7 us at 12 launches and 65.1 / 65.7 / 65.7 at 24; `test_gen_group_norm_vs_native.py::flux_2_dev_1`). That is 1.99 x the 32.99 us bound: the aim of at most twice the bound (65.98 us) is met, by 0.3 us, which is inside the run-to-run spread of the median (about 0.5 us), so read it as "at the aim", not "under it". Outputs bit-identical on the 11 guard cells and on five throttled-against-free-running geometries; the other measured configurations are not slower (`one` 4.50, `mid` 57.1, `affine_mid` 33.1 -> 32.0 us; guard cells with a packed solve about 2 us faster each). Measured with a zone per stage (after the first lever below): the DRAM is idle between the end of the load (21.3 us) and the start of the store (37 us), and that gap held a 4.5 us backlog on the cores the DRAM serves last, 1-2 us of scatter, and a 9 us serial chain on the root (about 11.5 us before the first lever). Levers taken: the packed solve chain scoped to the rows that carry a channel column (3.1 -> 0.6 us on the root; 68.9 -> 66.9); moments handed over and scattered per chunk, flat alone (66.3-67.0) and kept because it pairs with the next one; a load throttle (the reader at most `LOAD_AHEAD_CHUNKS = 2` chunks ahead of the compute kernel, credit CB), 66.9 -> 65.7 with the per-chunk scatter. The fixed cost of a program is not what binds (the op's whole one-tile configuration is 4.50 us; a compute-less one-tile program was not built). The bottleneck now: the store, 31 us for the bytes the load moves in 21 us, unmoved by a deeper write window or coalesced column writes here and by both NoCs in Refinement 7, so taken as the DRAM's write rate; then the root's chain of about 9 us with all cores waiting (gather reduce 3.9, unpack 2.0, pack + spread 1.4, multicast 1.0, solve 0.6). What I would try next: an unpack that costs less than 16 matmuls (the receivers' idle writers copying rows out of two multicast packed tiles), a gather reduce that starts on the tile rows whose cores have all arrived (it needs the reduce to resume from a packed partial sum without changing a bit), and a store that issues by the DRAM's measured service order. Not done: the first two are each worth 1-2 us for a new hand-over scheme, the third needs a model of the write path that this run did not build.

### [x] Refinement 11 — At least as fast as the native op on every measured configuration

**Goal**: on each configuration below the op's device kernel time must be at most the time of `ttnn.group_norm` for the same
operands, measured in the same process on the same chip (profiler DEVICE KERNEL DURATION of the call's program,
at least 12 launches, the first dropped, the median). The lead measured on another machine (chip of the bench
lab, tt-metal at the campaign commit); the native op is called as a black box, its implementation stays closed.

| case | operands | native us | op us | native cores |
|---|---|---|---|---|
| `generic.group_norm.g8_mid` | [1, 1, 1024, 1024] bfloat16 TILE DRAM INTERLEAVED; kwargs {"epsilon": 1e-06, "inplace": false, "memory_config": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "num_groups": 8, "output_layout": "TILE"} | 49.13 | 64.72 | 64 |

- Find where the time goes for the small and medium tensors first (start of the kernels on the cores, the number
  of cores for the amount of work, the first transfer, per-block fixed work): these configurations are not bound
  by the engine.
- Acceptance: a test under the op's unit tests that runs the native op and this op back to back on each
  configuration above and fails when the op's median is above the native median times 1.02; every golden cell
  and the bit-equality with the native op unchanged; one program per call.

**What must not change**: the outputs bit for bit; the perf-flagged profile must not get slower.

**Verifier notes**: an entry of the lead, from the bench of the op's previous state.

**Outcome**: `generic.group_norm.g8_mid` 64.6 us -> 39.9 us device kernel duration, native 49.1-49.4 us, ratio 0.81 (back to back in one process, Blackhole 11 x 10, 12 launches, first dropped, median; `test_gen_group_norm_vs_native.py::g8_mid`, which gates it). Outputs bit-identical to the one-chunk plan on nine geometries (`torch.equal`, `test_gen_group_norm_fill_grid.py`); the flagged profile is not slower (65.7 us, its plan is unchanged). Where the time was: only 32 of the 110 cores worked (the row split gives a core whole tile rows, and the sample has 32), each on a block of 32 tiles. The lever is a plan policy, no kernel change: `COL_CHUNKS_FILL_GRID` cuts the channel tile columns of a plan that fits L1 into the most chunks of whole groups that leave every core's tile rows as they are (here 2 chunks, 64 cores, blocks 1 x 16), reusing Refinement 8's `col_chunks`. Other configurations that gained by it: `mid` 57.1 -> 35.6 us, `affine_mid` 32.0 -> 21.9 us, the padded-tail guard cell 13.1 -> 10.8 us; `one` 4.50 and the rest of the guard set unchanged within noise. The bottleneck now: still occupancy, 64 of 110 cores, because bit-identity pins one tile row per core and 32 columns divide only into 2 chunks of 32 cores; measured without that rule, 4 chunks (108 cores, blocks 2 x 8) 28.5 us and 8 chunks (104 cores, 3 x 4) 21.5 us, with outputs that differ in the last bits (max 0.06 / 0.0005 on unit-variance data) since a core then sums two or three tile rows before the gather. What I would try next: those row-regrouping chunk counts, and unequal chunks so 3 x 32 cores can be used. Not done: the first breaks this entry's bit-for-bit rule, the second needs per-chunk widths through the plan (every chunk has the same `block_width_tiles` today) and the configuration is already 19 % under the native op. No stage breakdown of the 39.9 us was taken.

### [x] Refinement 12 — Closer to the hardware bound on the models' configurations

**Goal**: these are the configurations the models call most; the op is within twice their bound but far from
it. Find what holds each one back (which resource is busy from the first to the last cycle, which cores wait and
for what, what a broadcast or a small operand costs) and remove the largest removable part. The bound's basis is
given so that the measured time can be split against it.

| case | operands | native us | op us | bound us (binding) | basis of the bound |
|---|---|---|---|---|---|
| `flux.2-dev.group_norm.1` | [1, 1, 16384, 256] bfloat16 TILE DRAM INTERLEAVED; kwargs {"bias": {"tensor": {"dtype": "bfloat16", "fill": "gn_affine:256:8", "layout": "ROW_MAJOR", "memory": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "shape": [1, 1, 8, 32]}}, "core_grid": {"x": 8, "y": 8}, "epsilon": 1e-06, "inplace": false, "input_mask": {"tensor": {"dtype": "bfloat16", "fill": "gn_mask:256:16:8", "layout": "TILE", "memory": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "shape": [1, 16, 32, 32]}}, "num_groups": 16, "num_out_blocks": -1, "output_layout": "TILE", "weight": {"tensor": {"dtype": "bfloat16", "fill": "gn_affine:256:8", "layout": "ROW_MAJOR", "memory": {"buffer": "DRAM", "layout": "INTERLEAVED"}, "shape": [1, 1, 8, 32]}}} | 390.54 | 65.39 | 32.99 (DRAM) | DRAM 8.422 MB in + 8.389 MB out (DRAM bank); engine 4096 x 135.1 (reduce:ReduceScalar:Sum) + 4096 x 27.2 (bcast:Scalar:Elwadd:Float16_b:LoFi) + 4096 x 28.4 (bin |

- One change per commit, each measured on these configurations (device kernel time, at least 12 launches, the
  first dropped, the median) and kept only when it lowers the median by more than 3 percent on the same chip.
- Stop when a change of structure would be needed that another op of this family would not share, and say in the
  change log what the remaining gap consists of.
- Acceptance: the per-case medians before and after in the change log; every golden cell and every
  back-to-back comparison with the native op unchanged.

**What must not change**: the outputs bit for bit; no measured configuration slower than before.

**Verifier notes**: an entry of the lead, from the bench of the op's previous state.

**Outcome**: `flux.2-dev.group_norm.1` 65.7-66.3 us -> 40.5 us device kernel duration (back to back with the native op in one process, Blackhole 11 x 10, first launch dropped, median: 40.50 / 40.47 at 24 launches, 40.55 at 12; native 390.5 us; `test_gen_group_norm_vs_native.py::flux_2_dev_1`): 1.23 x the 32.99 us bound, from 1.99 x. Outputs bit-identical (11 guard cells against their dumps from before; the new split against the row split with `torch.equal` on 11 geometries); the other measured configurations are not slower (`one` 4.51, `mid` 35.5, `affine_mid` 22.0, `g8_mid` 39.9 us, plans unchanged). What held it back, from a NoC trace: every core held all 8 tile columns and so wrote to all 8 DRAM banks, which makes the store a merging chain on the write NoC (about 210 B/cycle against the DRAM's 377, every bank at half its rate from the first write to the last, cores ending between 41 and 65 us); the load ran at 245 B/cycle. The lever, two commits: the banked split (`BANKED_SPLIT`: one tile column = one bank per core, the cores of a bank in one grid column on the bank's side, the row ranges of the row split kept as per-core slots so that every sum has the same operands in the same order; 65.7 -> 43.9 us), then its knobs (output window = the block, 2 reads in flight; 43.9 -> 40.5 us). It also applies to every one-sample interleaved input 8 tile columns wide with at least 10 tile rows, and was faster on each one measured (512 tiles 25.9 -> 11.1 us, 80 tiles 8.7 -> 6.4 us). The bottleneck now (traced): the DRAM itself for about 37 of the 40.5 us, the load until about 25-27 k cycles and the store over 25.6 k against 22.2 k bank-bound each, with about 5 us between them in which the DRAM is idle (the last two chunks of the cores served last, the last scatter, the eight roots' solve and multicast). What I would try next: a lighter block on the root and a smaller last chunk for the gap; fewer tiles on the upstream cores of each grid column for the second half of the store; a column stride so that widths that are a multiple of the bank count take the split too ((1,1,65536,128) and other widths are unchanged). Not done: nothing tried on the first two moved the median by 3 % (look-ahead, chunk and batch sizes were swept), and the third is outside this entry's table.

### [~] Refinement 13 — Native parity: an interleaved input whose C is not a multiple of 32, queue_id

> **The owner's word on the acceptance tests** (27 Nov): `tests/ttnn/unit_tests/operations/gen_group_norm/test_gen_group_norm.py`, and any other test of this op that is
> marked immutable, pin refusals from the op's first spec. The owner of the campaign allowed this: an assertion
> that expects a refusal or an "unsupported" error for a call which this entry (or an earlier native-parity
> entry of this queue) requires to run may be changed by you into an assertion that the call runs and agrees with
> the native op. A refusal that the native op shares stays as it is, and nothing else in those files changes.
> List every changed assertion in the change log. An earlier attempt that stopped on such an assertion is
> unblocked by this: do what it left undone.

**Goal**: The owner wants the native op's whole parameter space (26 Nov: "skip only those parametrizations native ttnn calls do not support either").
`ttnn.group_norm` runs each of the following, and this op refuses it today:
- An interleaved TILE input with C not a multiple of 32: the native op ran [1, 1, 64, 48] with num_groups=4
  (inplace=False, no mask, no affine): pcc 0.99962, relative rms 0.028 against torch (0.004 at C = 64). The spec
  and native.md list this among the native refusals, which is false for this call. Find by black-box calls which
  C the native op takes; return a result at least as close to torch as the native one. Today: ValueError.
- The keyword queue_id: None and 0 run as today; another id is refused as the native op refuses it. Today: TypeError.
- Acceptance: unit tests against `ttnn.group_norm` on the same operands ([1, 1, 64, 48] G 4 and two more C the native op takes, bfloat16 and float32): pcc and relative rms against torch at least as good as the native output's; bench cases `generic.group_norm.c48`: at most as slow as the native op x 1.02 (back to back in one process, profiler DEVICE KERNEL DURATION, 12 launches, first dropped, median).

**What must not change**: every golden cell that passes today and the bits of its output; the measured times of the
existing bench cases; one device program per call; no call of the native op in the op.

**Verifier notes**: an entry of the lead (ticket PARITY). The native behaviour was measured by calling the native op
as a black box on bh-qb-12, 26 Nov; the numbers are in C/notes/parity.md. The native implementation must not be read;
black-box calls of the native op in a test are allowed. The golden suite has no cell for these yet: the unit tests
below are the acceptance.

### [x] Refinement 13b — Wide interleaved inputs with C not a multiple of 32: the one-period plan exceeds L1

**Goal**: Refinement 13 runs an interleaved input whose C is not a multiple of 32. When its groups do not divide a
tile (C/G does not divide 32), group and tile-column boundaries never coincide inside the tensor, so the plan
cannot cut the channel columns into chunks: one combine group holds the whole width `Wb = ceil(C / 32)` and every
per-channel buffer is `Wb` wide on every core. `ttnn.group_norm` runs each of the following; this op answers
`ValueError: ... needs more L1 per core than the op may use`:

| operands | L1 of the one plan |
|---|---|
| [1, 1, 2048, 1000] bfloat16 TILE DRAM INTERLEAVED, num_groups 8 (measured refused: more than 32 tile rows at `Wb` >= 30) | 1.15 MB of 1.0 MB (563 tiles of 2048 B) |
| [1, 1, 2048, 900] float32, num_groups 4 (float32 statistics: `Wb` above 14, C > 448, at 64 tile rows) | 2.09 MB |

Where the bytes are (bfloat16 case, pages per core): the per-column stat rings `cb_handoff_out`, `cb_bcast_in`,
`cb_work_a`, `cb_work_b` at `2 * Wb` each (256), `cb_gather` `2 * Kt * Wb` (128), the membership tiles
`cb_group_spread` `Wb` (32), the row selectors `2 * 32` (64), block + pivot + output window (80). A stat row tile
carries one valid row. The same limit holds today for an aligned C whose group period is the whole width
([1, 1, 2048, 992] num_groups 8 is refused the same way), so the lever serves both:
- pack the per-column stat rows 32 to a tile before they leave a core (the packed solve's selectors already do it
  on the root): hand-off, multicast payload, gather and work rings shrink towards `Wb / 32` tiles; or
- cut the tile columns into chunks of worker cores as the aligned plan does, with ONE root that gathers the
  per-column sums of every chunk (the workers are group-agnostic; only the root's `spread_groups` mixes columns).
- Cheap, partial: allocate the root-only CBs (`cb_gather`, `cb_group_spread`, selectors, `cb_affine_rows`) on the
  root ranges only; cap `cores_per_sample` at 32 so that `Kt = 1`.
- Acceptance: the two xfail (strict) cases of `test_gen_group_norm_native_parity.py::test_unaligned_wide` pass and
  move to the fitting list; pcc / relative rms against torch at least as good as the native output's.

**What must not change**: every golden cell that passes today and the bits of its output; the measured times of the
existing bench cases (`c48` included); one device program per call.

**Verifier notes**: filed by the implementer of Refinement 13 (partial). Measured on the plan (`plan_gen_group_norm`,
probe_034, probe_035): bfloat16 fits up to C = 928 at 64 tile rows, C = 1000 up to 32 tile rows; float32 up to C = 448.

**Outcome**: both cases run and moved to the fitting list (`test_unaligned_wide`), on the second lever of the list taken one step further: the period is cut into channel chunks with a root EACH, and the roots trade their partial group sums (spread exchange), because one root for the whole width does not fit the float32 case either (its solve rings alone are 232 of 256 tiles). [1,1,2048,1000] bfloat16 G 8: 2 chunks, 110 cores, 641 KB, rms 0.0030 against torch (native 0.0359). [1,1,2048,900] float32 G 4: 29 chunks, 87 cores, 240 KB, rms 0.0014 (native 0.0322). [1,1,2048,992] G 8 runs too. Plans that fitted before are unchanged (the exchange is chosen only where nothing else fits). Not done: using the exchange to fill the grid on straddling inputs that fit as one chunk (their bits would change; a perf question for a measured round).

### [~] Refinement 14 — The native op's own unit tests, with this op in its place

> **The owner's word on the acceptance tests** (27 Nov): `tests/ttnn/unit_tests/operations/gen_group_norm/test_gen_group_norm.py`, and any other test of this op that is
> marked immutable, pin refusals from the op's first spec. The owner of the campaign allowed this: an assertion
> that expects a refusal or an "unsupported" error for a call which this entry (or an earlier native-parity
> entry of this queue) requires to run may be changed by you into an assertion that the call runs and agrees with
> the native op. A refusal that the native op shares stays as it is, and nothing else in those files changes.
> List every changed assertion in the change log. An earlier attempt that stopped on such an assertion is
> unblocked by this: do what it left undone.

**Goal**: the lead ran the unit tests tt-metal keeps for `ttnn.group_norm` with `ttnn.group_norm` replaced by this op (a pytest plugin that hands every call on unchanged).
370 tests reach the op; all of them pass with the native op, 310 pass with this op, 60 fail. The owner's rule: the op takes
every call the native op takes and returns what it returns; a call is refused only where the native op refuses it too.

The failing tests, grouped (the call that failed is shown where the plugin recorded it):

- 30 test(s), the op refuses a call the native op takes: `the op's own check: ValueError: gen_group_norm: a shard of N channels (N tile columns) does not hold whole groups of N channels`
  - `fused/test_group_norm.py::test_group_norm_with_block_sharded_v2_8x4_grid[specify_grid=True-two_pass-N=1-C=320-H=1-W=8192-num_groups=32-device_params={'l1_small_size': 0}]`; call:  Tensor(shape=[1, 1, 8192, 320] BFLOAT16 ROW_MAJOR DEVICE L1/BLOCK_SHARDED), num_groups=32, input_mask=Tensor(shape=[1, 32, 32, 64] BFLOAT8_B TILE DEVICE DRAM/INTERLEAVED), weight=Tensor(shape=[1, 1, 12, 32] BFLOAT16 ROW_MAJOR ...
  - `fused/test_group_norm.py::test_group_norm_with_block_sharded_v2_8x4_grid[specify_grid=True-two_pass-N=1-C=960-H=1-W=1024-num_groups=32-device_params={'l1_small_size': 0}]`; call:  Tensor(shape=[1, 1, 1024, 960] BFLOAT16 ROW_MAJOR DEVICE L1/BLOCK_SHARDED), num_groups=32, input_mask=Tensor(shape=[1, 32, 32, 64] BFLOAT8_B TILE DEVICE DRAM/INTERLEAVED), weight=Tensor(shape=[1, 1, 32, 32] BFLOAT16 ROW_MAJOR ...
  - `fused/test_group_norm.py::test_group_norm_with_block_sharded_v2_8x4_grid[specify_grid=True-tile_reduction-N=1-C=320-H=1-W=8192-num_groups=32-device_params={'l1_small_size': 0}]`; call:  Tensor(shape=[1, 1, 8192, 320] BFLOAT16 ROW_MAJOR DEVICE L1/BLOCK_SHARDED), num_groups=32, input_mask=Tensor(shape=[1, 32, 32, 64] BFLOAT8_B TILE DEVICE DRAM/INTERLEAVED), weight=Tensor(shape=[1, 1, 12, 32] BFLOAT16 ROW_MAJOR ...
  - `fused/test_group_norm.py::test_group_norm_with_block_sharded_v2_8x4_grid[specify_grid=True-tile_reduction-N=1-C=960-H=1-W=1024-num_groups=32-device_params={'l1_small_size': 0}]`; call:  Tensor(shape=[1, 1, 1024, 960] BFLOAT16 ROW_MAJOR DEVICE L1/BLOCK_SHARDED), num_groups=32, input_mask=Tensor(shape=[1, 32, 32, 64] BFLOAT8_B TILE DEVICE DRAM/INTERLEAVED), weight=Tensor(shape=[1, 1, 32, 32] BFLOAT16 ROW_MAJOR ...
  - ... and 26 more of this group
- 8 test(s), the op refuses a call the native op takes: `the op's own check: ValueError: gen_group_norm: a shard of N rows spans two samples of N rows (a shard must lie inside one sample)`
  - `fused/test_group_norm.py::test_group_norm_sharded_all_config[two_pass-row_major-fp32-gb_bf16-N=2-C=64-H=1-W=32-num_groups=2-grid_y=1-grid_x=1]`; call:  Tensor(shape=[2, 1, 32, 64] FLOAT32 ROW_MAJOR DEVICE L1/HEIGHT_SHARDED), num_groups=2, input_mask=Tensor(shape=[1, 2, 32, 32] BFLOAT8_B TILE DEVICE DRAM/INTERLEAVED), weight=Tensor(shape=[1, 1, 2, 32] BFLOAT16 ROW_MAJOR DEVICE...
  - `fused/test_group_norm.py::test_group_norm_sharded_all_config[two_pass-row_major-bf16-gb_fp32-N=2-C=64-H=1-W=32-num_groups=2-grid_y=1-grid_x=1]`; call:  Tensor(shape=[2, 1, 32, 64] BFLOAT16 ROW_MAJOR DEVICE L1/HEIGHT_SHARDED), num_groups=2, input_mask=Tensor(shape=[1, 2, 32, 32] BFLOAT8_B TILE DEVICE DRAM/INTERLEAVED), weight=Tensor(shape=[1, 1, 2, 32] FLOAT32 ROW_MAJOR DEVICE...
  - `fused/test_group_norm.py::test_group_norm_sharded_all_config[two_pass-tile-fp32-gb_fp32-N=2-C=64-H=1-W=32-num_groups=2-grid_y=1-grid_x=1]`; call:  Tensor(shape=[2, 1, 32, 64] FLOAT32 TILE DEVICE L1/HEIGHT_SHARDED), num_groups=2, input_mask=Tensor(shape=[1, 2, 32, 32] BFLOAT8_B TILE DEVICE DRAM/INTERLEAVED), weight=Tensor(shape=[1, 1, 2, 32] FLOAT32 ROW_MAJOR DEVICE DRAM/...
  - `fused/test_group_norm.py::test_group_norm_sharded_all_config[two_pass-tile-bf16-gb_bf16-N=2-C=64-H=1-W=32-num_groups=2-grid_y=1-grid_x=1]`; call:  Tensor(shape=[2, 1, 32, 64] BFLOAT16 TILE DEVICE L1/HEIGHT_SHARDED), num_groups=2, input_mask=Tensor(shape=[1, 2, 32, 32] BFLOAT8_B TILE DEVICE DRAM/INTERLEAVED), weight=Tensor(shape=[1, 1, 2, 32] BFLOAT16 ROW_MAJOR DEVICE DRA...
  - ... and 4 more of this group
- 8 test(s), the op refuses a call the native op takes: `the op's own check: ValueError: gen_group_norm: this shape needs more LN per core than the op may use (regime shard_resident does not hold at any c...`
  - `fused/test_group_norm.py::test_group_norm_sharded_all_config[two_pass-row_major-fp32-gb_fp32-N=1-C=800-H=16-W=32-num_groups=16-grid_y=1-grid_x=8]`; call:  Tensor(shape=[1, 1, 512, 800] FLOAT32 ROW_MAJOR DEVICE L1/H
  - `fused/test_group_norm.py::test_group_norm_sharded_all_config[two_pass-row_major-bf16-gb_bf16-N=1-C=800-H=16-W=32-num_groups=16-grid_y=1-grid_x=8]`; call:  Tensor(shape=[1, 1, 512, 800] BFLOAT16 ROW_MAJOR DEVICE L1/
  - `fused/test_group_norm.py::test_group_norm_sharded_all_config[two_pass-tile-fp32-gb_bf16-N=1-C=800-H=16-W=32-num_groups=16-grid_y=1-grid_x=8]`; call:  Tensor(shape=[1, 1, 512, 800] FLOAT32 TILE DEVICE L1/HEIGHT
  - `fused/test_group_norm.py::test_group_norm_sharded_all_config[two_pass-tile-bf16-gb_fp32-N=1-C=800-H=16-W=32-num_groups=16-grid_y=1-grid_x=8]`; call:  Tensor(shape=[1, 1, 512, 800] BFLOAT16 TILE DEVICE L1/HEIGH
  - ... and 4 more of this group
- 4 test(s), the op refuses a call the native op takes: `the test expects an error of the native op here; the custom op raises another: the op's own check: ValueError: gen_group_norm: a TILE input must ha...`
  - `fused/test_group_norm.py::test_group_norm_rejects_off_default_tile[tile_shape=(16, 32)-use_welford=True]`; call:  Tensor(shape=[1, 1, 32, 64] BFLOAT16 TILE DEVICE DRAM/INTERLEAVED), num_groups=2, core_grid=CoreGrid:ttnn.CoreGrid(x=1, y=1), inplace=False, use_welford=True
  - `fused/test_group_norm.py::test_group_norm_rejects_off_default_tile[tile_shape=(16, 32)-use_welford=False]`; call:  Tensor(shape=[1, 1, 32, 64] BFLOAT16 TILE DEVICE DRAM/INTERLEAVED), num_groups=2, core_grid=CoreGrid:ttnn.CoreGrid(x=1, y=1), inplace=False, use_welford=False
  - `fused/test_group_norm.py::test_group_norm_rejects_off_default_tile[tile_shape=(32, 16)-use_welford=True]`; call:  Tensor(shape=[1, 1, 32, 64] BFLOAT16 TILE DEVICE DRAM/INTERLEAVED), num_groups=2, core_grid=CoreGrid:ttnn.CoreGrid(x=1, y=1), inplace=False, use_welford=True
  - `fused/test_group_norm.py::test_group_norm_rejects_off_default_tile[tile_shape=(32, 16)-use_welford=False]`; call:  Tensor(shape=[1, 1, 32, 64] BFLOAT16 TILE DEVICE DRAM/INTERLEAVED), num_groups=2, core_grid=CoreGrid:ttnn.CoreGrid(x=1, y=1), inplace=False, use_welford=False
- 2 test(s), the op refuses a call the native op takes: `the op's own check: ValueError: gen_group_norm: a ROW_MAJOR output needs H*W to be a multiple of N`
  - `fused/test_group_norm.py::test_group_norm_block_sharded_non_tile_aligned[row_major_out-N=1-C=256-H=1-W=100-num_groups=32-grid_y=2-grid_x=1-device_params={'l1_small_size': 0}]`; call:  Tensor(shape=[1, 1, 100, 256] BFLOAT16 TILE DEVICE L1/BLOCK_SHARDED), num_groups=32, input_mask=Tensor(shape=[1, 32, 32, 32] BFLOAT8_B TILE DEVICE DRAM/INTERLEAVED), weight=Tensor(shape=[1, 1, 8, 32] BFLOAT16 ROW_MAJOR DEVICE ...
  - `fused/test_group_norm.py::test_group_norm_block_sharded_non_tile_aligned[row_major_out-N=1-C=256-H=1-W=100-num_groups=32-grid_y=2-grid_x=2-device_params={'l1_small_size': 0}]`; call:  Tensor(shape=[1, 1, 100, 256] BFLOAT16 TILE DEVICE L1/BLOCK_SHARDED), num_groups=32, input_mask=Tensor(shape=[1, 32, 32, 32] BFLOAT8_B TILE DEVICE DRAM/INTERLEAVED), weight=Tensor(shape=[1, 1, 8, 32] BFLOAT16 ROW_MAJOR DEVICE ...
- 1 test(s), the op refuses a call the native op takes: `the test expects an error of the native op here; the custom op raises another: the op's own check: ValueError: gen_group_norm: an interleaved input...`
  - `fused/test_group_norm.py::test_group_norm_negative_tests[input_shape=(2, 1, 16, 32)-num_groups=8-msg_pattern=interleaved \(non-sharded\) input must be in TILE layout]`; call:  Tensor(shape=[2, 1, 16, 32] BFLOAT16 ROW_MAJOR DEVICE DRAM/INTERLEAVED), num_groups=8, core_grid=CoreGrid:ttnn.CoreGrid(x=1, y=1), inplace=False
- 1 test(s), the op refuses a call the native op takes: `the test expects an error of the native op here; the custom op raises another: the op's own check: ValueError: gen_group_norm: padded N * H*W must ...`
  - `fused/test_group_norm.py::test_group_norm_rejects_non_tile_aligned_spatial`; call:  Tensor(shape=[1, 1, 16, 320] BFLOAT16 ROW_MAJOR DEVICE L1/BLOCK_SHARDED), num_groups=32, memory_config=MemoryConfig:MemoryConfig(memory_layout=TensorMemoryLayout:: ... p_allocation=0), core_grid=CoreGrid:ttnn.CoreGrid(x=1, y=1)
- 1 test(s), the op refuses a call the native op takes: `the test expects an error of the native op here; the custom op raises another: the op's own check: ValueError: gen_group_norm: a ROW_MAJOR input ne...`
  - `fused/test_group_norm.py::test_group_norm_rejects_per_sample_non_tile_aligned_spatial`; call:  Tensor(shape=[2, 1, 80, 320] BFLOAT16 ROW_MAJOR DEVICE L1/BLOCK_SHARDED), num_groups=32, memory_config=MemoryConfig:MemoryConfig(memory_layout=TensorMemoryLayout:: ... p_allocation=0), core_grid=CoreGrid:ttnn.CoreGrid(x=1, y=1)
- 1 test(s), the op refuses a call the native op takes: `the test expects an error of the native op here; the custom op raises another: the op's own check: ValueError: gen_group_norm: inplace=True needs a...`
  - `fused/test_group_norm.py::test_group_norm_rejects_tile_input_with_inplace`; call:  Tensor(shape=[1, 1, 128, 320] BFLOAT16 TILE DEVICE DRAM/INTERLEAVED), num_groups=32, inplace=True
- 1 test(s), the op refuses a call the native op takes: `the test expects an error of the native op here; the custom op raises another: the op's own check: ValueError: gen_group_norm: input_mask must be a...`
  - `fused/test_group_norm.py::test_group_norm_rejects_host_input_mask`; call:  Tensor(shape=[1, 1, 32, 320] BFLOAT16 TILE DEVICE DRAM/INTERLEAVED), num_groups=32, input_mask=Tensor(shape=[1, 32, 32, 64] BFLOAT16 TILE HOST DRAM/INTERLEAVED), core_grid=CoreGrid:ttnn.CoreGrid(x=1, y=1), inplace=False
- 1 test(s), the op refuses a call the native op takes: `the test expects an error of the native op here; the custom op raises another: the op's own check: ValueError: gen_group_norm: negative_mask must b...`
  - `fused/test_group_norm.py::test_group_norm_rejects_host_negative_mask`; call:  Tensor(shape=[1, 1, 1024, 320] BFLOAT16 ROW_MAJOR DEVICE L1/BLOCK_SHARDED), num_groups=32, input_mask=Tensor(shape=[1, 32, 32, 64] BFLOAT16 TILE DEVICE DRAM/INTERLEAVED), negative_mask=Tensor(shape=[1, 32, 32, 64] BFLOAT16 TIL...
- 1 test(s), the op refuses a call the native op takes: `the test expects an error of the native op here; the custom op raises another: the op's own check: ValueError: gen_group_norm: negative_mask needs ...`
  - `fused/test_group_norm.py::test_group_norm_rejects_negative_mask_with_welford`; call:  Tensor(shape=[1, 1, 1024, 320] BFLOAT16 ROW_MAJOR DEVICE L1/BLOCK_SHARDED), num_groups=32, input_mask=Tensor(shape=[1, 32, 32, 64] BFLOAT16 TILE DEVICE DRAM/INTERLEAVED), negative_mask=Tensor(shape=[1, 32, 32, 64] BFLOAT16 TIL...
- 1 test(s), the op refuses a call the native op takes: `the test expects an error of the native op here; the custom op raises another: the op's own check: ValueError: gen_group_norm: num_groups must be a...`
  - `fused/test_norm_zero_divisor_guards.py::test_group_norm_num_groups_zero`; call:  Tensor(shape=[1, 1, 32, 64] BFLOAT16 ROW_MAJOR DEVICE DRAM/INTERLEAVED), num_groups=0

- For each group find out what the native op does with that call by calling it as a black box on the same
  operands (the result's shape, dtype and values, or the error), and make this op do the same in its single
  program. Typical groups: the keyword `queue_id` (the native operation object takes it in Python and runs
  the call on that command queue: take `queue_id` and `cq_id`, None or an id, and run inside
  `ttnn.command_queue(id)`); a tensor of rank 0, or of a rank above the ones SUPPORTED lists; a DRAM-sharded or
  ND-sharded tensor; non-finite values; a tensor where the op only took a scalar; a dtype pair.
- A test that expects an error: refuse that call as well, with an error type the test accepts.
- Do not narrow SUPPORTED and do not add EXCLUSIONS. A test that cannot pass for a reason outside the op
  (it reads something only the native operation object has): say which and why under 'Verifier notes'.
- How to run a test of the list in this checkout: `scripts/run_safe_pytest.sh -p verify_swap --swap-ops
  gen_group_norm <test id>` with /localdev/kgrujcic/oplib-lab/xfer on PYTHONPATH (the plugin verify_swap.py is there; the
  test ids are paths under tests/ttnn/unit_tests/operations/). Running the native op's tests is allowed; its
  implementation stays closed.
- Acceptance: every test listed above passes with the plugin, or is reported with its reason; the golden
  suite and the measured times unchanged (the lead benches again).

**What must not change**: the outputs and times of the calls that work today.

**Verifier notes**: an entry of the lead, from the native unit tests (tools/verify_summary.sh).

**Outcome** (implementer, partial): in this checkout the two native test files collect 322 tests; 65 failed with the
plugin before, 4 fail now (308 pass, 10 skipped by the tests). Landed: shards that end inside a group period, shards of
several whole samples, a TILE shard with a padded tail and a ROW_MAJOR output, two L1 fallbacks of a shard plan
(staging window for padded sticks, bfloat16 statistic pages for a bfloat16 input under an fp32 DEST), and refusals
that are RuntimeError as well as ValueError with the native wording. No assertion of an immutable test was changed
(every pinned refusal is shared with the native op).
- Reported, not passing (4, Refinement 14b): `test_group_norm_sharded_all_config[<two_pass|tile_reduction>-<row_major|tile>-fp32-...-N=1-C=800-H=16-W=32-num_groups=16-grid_y=1-grid_x=8]`:
  refused by the L1 bound (1.74 MB of 1.0 MB). The reason is inside the op (its per-column statistic row tiles), not
  outside it.
- A refusal the native op does not share (no native test calls it): several samples x H*W not a multiple of 32 x
  TILE shards x ROW_MAJOR output. The native op returns rows displaced by the per-sample padding there (max abs
  difference to torch 3.4, probe_039); this op refuses instead of returning them.

### [x] Refinement 14b — float32 shards as wide as their group period: the per-column statistic row tiles exceed L1

**Goal**: the 4 native unit tests Refinement 14 leaves failing run:
`fused/test_group_norm.py::test_group_norm_sharded_all_config[two_pass-row_major-fp32-gb_fp32-N=1-C=800-H=16-W=32-num_groups=16-grid_y=1-grid_x=8]`,
`[two_pass-tile-fp32-gb_bf16-...]`, `[tile_reduction-row_major-fp32-gb_bf16-...]`, `[tile_reduction-tile-fp32-gb_fp32-...]`
(the same shape and grid). The call: [1, 1, 512, 800] float32, HEIGHT_SHARDED in 8 shards of 64 x 800 (2 x 25 tiles),
num_groups 16, fp32 DEST, ROW_MAJOR in place or TILE. `ttnn.group_norm` runs it; this op answers
`CallRefused: ... needs more L1 per core than the op may use`.

Where the bytes are (probe_037, per core, 1,742,848 B of 1,048,576): the shard and the tile block / output shard,
204,800 B each; then 325 stat tiles of 4096 B = 13 `Wb` at `Wb` = 25: `cb_handoff_out`, `cb_bcast_in`, `cb_work_a`,
`cb_work_b`, `cb_gather` at `2 * Wb` each, `cb_affine_rows` `2 * Wb`, `cb_group_spread` `Wb` (groups of 50 channels:
the group period is the whole width, so the shard cannot be seen as narrower chunks). A stat row tile carries one
valid row of 32.

What Refinement 14 tried: bfloat16 statistic pages (`SHARD_STAT_PAGES_BFLOAT16`) land the bfloat16 twins of these
tests (0.88 MB). For a float32 input they are not taken: the output would lose the precision the caller asked for,
and the plan would still be 1,085,440 B with the packed solve. The 638,976 B left beside the two blocks are 156
float32 tiles = 6 `Wb`; a worker alone holds 8 `Wb` today and the root 13.

The lever (a scheme change, all of it is needed to fit):
- transport the statistic rows packed 32 columns to a tile between kernels and cores: the writer already copies row
  0 of a row tile into a row of the root's gather tile over the NoC, exact for float32 (the packed solve's matmul
  selectors are not: the FPU takes the rows at a bfloat16 mantissa). Hand-off, multicast payload and gather become
  `ceil(Wb / 32)` tiles per statistic and per core row;
- unpack only what a walk reads per column (the pivot rows for centre, then scale and the expanded shift for
  normalize: 3 `Wb`), and take the root's two statistics through its rings one at a time (`Wb` per ring, not `2 * Wb`);
- root-only constants (`cb_group_spread`, `cb_affine_rows`) as bfloat16 0/1 membership tiles and packed affine rows.
- Policy: only where the plan of today does not fit (a plan that fits keeps its buffers and its bits), as
  `_shard_plan` does for its two fallbacks; the same lever would lift the float32 limit of wide interleaved periods.
- Acceptance: the 4 tests pass with the plugin (`scripts/run_safe_pytest.sh -p verify_swap --swap-ops gen_group_norm
  <test id>`, /localdev/kgrujcic/oplib-lab/xfer on PYTHONPATH); a unit test pins the plan and the float32 accuracy
  against torch (the native thresholds of that test: pcc 0.999, frobenius 0.004 two_pass).

**What must not change**: every golden cell that passes today and the bits of its output; the measured times; the
native unit tests that pass with the plugin today (308); one device program per call.

**Verifier notes**: filed by the implementer of Refinement 14 (partial). Numbers are from the plan
(`_select_plan`, probe_037) and the plugin run of 27 Nov.

**Outcome** (implementer): the 4 tests pass with the plugin (all 64 `test_group_norm_sharded_all_config` cases do).
Plan 1,742,848 -> 964,608 B per core. The lever as built differs from the one listed above in one point: the
moments do not travel as packed rows, each core contracts its own rows to group space (one tile per period and
statistic), so the root never holds per-column moment rows and needs no unpack round trip; the pivot and the
scale / shift rows travel packed as listed, and the solve runs on the packed tiles. The membership tiles stay in
the statistic format (bfloat16 pages were not needed to fit). Not lifted here: wide interleaved float32 periods
(the compact scheme is built for the row-major resident block only), and this shard ROW_MAJOR -> ROW_MAJOR out of
place (three blocks, 1,169,408 B compact; no native test calls it).

### [~] Refinement 15 — The native op's own unit tests, with this op in its place

> **The owner's word on the acceptance tests** (27 Nov): `tests/ttnn/unit_tests/operations/gen_group_norm/test_gen_group_norm.py`, and any other test of this op that is
> marked immutable, pin refusals from the op's first spec. The owner of the campaign allowed this: an assertion
> that expects a refusal or an "unsupported" error for a call which this entry (or an earlier native-parity
> entry of this queue) requires to run may be changed by you into an assertion that the call runs and agrees with
> the native op. A refusal that the native op shares stays as it is, and nothing else in those files changes.
> List every changed assertion in the change log. An earlier attempt that stopped on such an assertion is
> unblocked by this: do what it left undone.

**Goal**: the lead ran the nightly unit tests tt-metal keeps for `ttnn.group_norm` with `ttnn.group_norm` replaced by this op (a pytest plugin that hands every call on unchanged).
152 tests reach the op; all of them pass with the native op, 117 pass with this op, 34 fail. The owner's rule: the op takes
every call the native op takes and returns what it returns; a call is refused only where the native op refuses it too.

The failing tests, grouped (the call that failed is shown where the plugin recorded it):

- 7 test(s), the op returns other values than the native op: `Numeric metrics comparison failed: N/N checks passed [..] Max ATOL Delta: N, Max RTOL Delta: inf [..] Relative Frobenius norm N > threshold N [..] ...`
  - `fused/test_two_pass_group_norm.py::test_group_norm_sharded_fp32_large_offset[offset-num_groups=1-affine]`
  - `fused/test_two_pass_group_norm.py::test_group_norm_sharded_fp32_large_offset[offset-num_groups=16-plain]`
  - `fused/test_two_pass_group_norm.py::test_group_norm_sharded_fp32_large_offset[offset-num_groups=16-affine]`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_fp32_large_offset_DRAM[offset-num_groups=1-plain-device_params={'l1_small_size': 0}]`
  - ... and 3 more of this group
- 6 test(s), the op refuses a call the native op takes: `the op's own check: CallRefused: gen_group_norm: this shape needs more LN per core than the op may use (regime resident_row_split does not hold at ...`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_streaming_stats_wrap_DRAM[bank_contiguous-cores_y=8-num_out_blocks=13-dtype=DataType.BFLOAT16-device_params={'l1_small_size': 0}]`; call:  Tensor(shape=[2, 1, 131072, 256] BFLOAT16 TILE DEVICE DRAM
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_streaming_stats_wrap_DRAM[bank_contiguous-cores_y=8-num_out_blocks=13-dtype=DataType.FLOAT32-device_params={'l1_small_size': 0}]`; call:  Tensor(shape=[2, 1, 131072, 256] FLOAT32 TILE DEVICE DRAM/
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_streaming_stats_wrap_DRAM[bank_contiguous-cores_y=8-num_out_blocks=17-dtype=DataType.BFLOAT16-device_params={'l1_small_size': 0}]`; call:  Tensor(shape=[2, 1, 131072, 256] BFLOAT16 TILE DEVICE DRAM
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_streaming_stats_wrap_DRAM[bank_contiguous-cores_y=8-num_out_blocks=17-dtype=DataType.FLOAT32-device_params={'l1_small_size': 0}]`; call:  Tensor(shape=[2, 1, 131072, 256] FLOAT32 TILE DEVICE DRAM/
  - ... and 2 more of this group
- 4 test(s), the op returns other values than the native op: `assert False + where False = <built-in method equal of type object at NxNbNdcN>(tensor([..],\n [..],\n [..],\n ...,\n [..],\n [..],\n [..]]]]), ten...`
  - `fused/test_two_pass_group_norm.py::test_group_norm_sharded_fp32_large_offset[large_positive-num_groups=1-affine]`
  - `fused/test_two_pass_group_norm.py::test_group_norm_sharded_fp32_large_offset[large_positive-num_groups=16-affine]`
  - `fused/test_two_pass_group_norm.py::test_group_norm_sharded_fp32_large_offset[large_negative-num_groups=1-affine]`
  - `fused/test_two_pass_group_norm.py::test_group_norm_sharded_fp32_large_offset[large_negative-num_groups=16-affine]`
- 4 test(s), the op returns other values than the native op: `assert False + where False = <built-in method equal of type object at NxNbNdcN>(tensor([..],\n [..],\n [..] FLOATN TILE DEVICE LN/HEIGHT_SHARDED), ...`
  - `fused/test_two_pass_group_norm.py::test_group_norm_sharded_fp32_large_offset[small_positive-num_groups=1-plain]`
  - `fused/test_two_pass_group_norm.py::test_group_norm_sharded_fp32_large_offset[small_positive-num_groups=16-plain]`
  - `fused/test_two_pass_group_norm.py::test_group_norm_sharded_fp32_large_offset[small_negative-num_groups=1-plain]`
  - `fused/test_two_pass_group_norm.py::test_group_norm_sharded_fp32_large_offset[small_negative-num_groups=16-plain]`
- 4 test(s), the op returns other values than the native op: `assert False + where False = <built-in method equal of type object at NxNcbcNaNdcN>(tensor([..],\n [..],\n [..],\n ...,\n [..],\n [..],\n [..]]]]),...`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_fp32_large_offset_DRAM[large_positive-num_groups=1-affine-device_params={'l1_small_size': 0}]`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_fp32_large_offset_DRAM[large_positive-num_groups=2-affine-device_params={'l1_small_size': 0}]`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_fp32_large_offset_DRAM[large_negative-num_groups=1-affine-device_params={'l1_small_size': 0}]`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_fp32_large_offset_DRAM[large_negative-num_groups=2-affine-device_params={'l1_small_size': 0}]`
- 4 test(s), the op returns other values than the native op: `assert False + where False = <built-in method equal of type object at NxNcbcNaNdcN>(tensor([..],\n [..],\n [..] FLOATN TILE DEVICE DRAM/INTERLEAVED...`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_fp32_large_offset_DRAM[small_positive-num_groups=1-plain-device_params={'l1_small_size': 0}]`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_fp32_large_offset_DRAM[small_positive-num_groups=2-plain-device_params={'l1_small_size': 0}]`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_fp32_large_offset_DRAM[small_negative-num_groups=1-plain-device_params={'l1_small_size': 0}]`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_fp32_large_offset_DRAM[small_negative-num_groups=2-plain-device_params={'l1_small_size': 0}]`
- 3 test(s), the op returns other values than the native op: `Numeric metrics comparison failed: N/N checks passed [..] Max ATOL Delta: N, Max RTOL Delta: inf [..] Relative Frobenius norm N <= threshold N [..]...`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_streaming_stats_wrap_DRAM[strided-cores_y=8-num_out_blocks=13-dtype=DataType.BFLOAT16-device_params={'l1_small_size': 0}]`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_streaming_stats_wrap_DRAM[strided-cores_y=8-num_out_blocks=17-dtype=DataType.BFLOAT16-device_params={'l1_small_size': 0}]`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_streaming_stats_wrap_DRAM[strided-cores_y=8-num_out_blocks=73-dtype=DataType.BFLOAT16-device_params={'l1_small_size': 0}]`
- 1 test(s), the op returns other values than the native op: `Numeric metrics comparison failed: N/N checks passed [..] Max ATOL Delta: N, Max RTOL Delta: N [..] Relative Frobenius norm N > threshold N [..] PC...`
  - `fused/test_two_pass_group_norm.py::test_group_norm_sharded_fp32_large_offset[offset-num_groups=1-plain]`
- 1 test(s), crash or hang: `error beneath the op (decorators.py:N in __call__): RuntimeError: TT_THROW @ /localdev/kgrujcic/oplib-lab/verify/tt_metal/impl/program/program.cpp:...`
  - `fused/test_two_pass_group_norm_dram.py::test_group_norm_interleaved_l1_replay_respects_occupied_l1[device_params={'l1_small_size': 0}]`; call:  Tensor(shape=[1, 1, 65

- For each group find out what the native op does with that call by calling it as a black box on the same
  operands (the result's shape, dtype and values, or the error), and make this op do the same in its single
  program. Typical groups: the keyword `queue_id` (the native operation object takes it in Python and runs
  the call on that command queue: take `queue_id` and `cq_id`, None or an id, and run inside
  `ttnn.command_queue(id)`); a tensor of rank 0, or of a rank above the ones SUPPORTED lists; a DRAM-sharded or
  ND-sharded tensor; non-finite values; a tensor where the op only took a scalar; a dtype pair.
- A test that expects an error: refuse that call as well, with an error type the test accepts.
- Do not narrow SUPPORTED and do not add EXCLUSIONS. A test that cannot pass for a reason outside the op
  (it reads something only the native operation object has): say which and why under 'Verifier notes'.
- How to run a test of the list in this checkout: `scripts/run_safe_pytest.sh -p verify_swap --swap-ops
  gen_group_norm <test id>` with /localdev/kgrujcic/oplib-lab/xfer on PYTHONPATH (the plugin verify_swap.py is there; the
  test ids are paths under tests/ttnn/nightly/unit_tests/operations/). Running the native op's tests is allowed; its
  implementation stays closed.
- Acceptance: every test listed above passes with the plugin, or is reported with its reason; the golden
  suite and the measured times unchanged (the lead benches again).

**What must not change**: the outputs and times of the calls that work today.

**Verifier notes**: an entry of the lead, from the native unit tests (tools/verify_summary.sh).

**Outcome** (implementer, partial): 24 of the 34 listed tests pass now, 10 do not (follow-ups 15b, 15c). In this
checkout, with the plugin: `test_two_pass_group_norm.py` 70 passed of 70; `test_two_pass_group_norm_dram.py` 55
passed, 10 failed, 1 skipped by the test. No axis value added or removed, no EXCLUSIONS, no L1 added.
- Landed, the six float32 groups of the list (24 tests, `test_group_norm_sharded_fp32_large_offset` and
  `test_group_norm_fp32_large_offset_DRAM`, all 40 cases of the two pass): the exact pivot of a float32 input
  (`EXACT_PIVOT`, op_design.md "Exact pivot of a float32 input"). What the native op returns there and this op did
  not: a mean that is large against the spread (1e6 +- 64) keeps its low-order variation (maximum absolute error
  0.30 -> 0.0012 to 0.0031, the native bound is 0.015 / 0.02), and a constant input (1e38, -1e38, 1e-37, -1e-37) gives
  exactly 0, or exactly the bias. Cause: the FPU reads operands at a 10-bit mantissa, and the pivot was a mean taken
  and broadcast by it (measured: pivot 999424 for values around 1e6, variance off by 40 %; 0 for 1e-37; 5.3e36 for
  1e38).
- What changed for calls that work today. bfloat16 inputs: nothing (the knob is float32 only; the kernels compile
  to the code they were). float32 inputs: per block the root's reader decides the regime from 4 elements of each
  group; data that is not tight (no group whose samples agree to 2^-6) takes the plain pivot, and its output is
  bit-identical to the knob off (unit test, 8 plans). Device kernel duration, off / on with ordinary data / exact
  pivot forced: [1,1,4096,256] 29.5 / 29.6 / 29.7 us; [1,1,1024,1024] G 32 43.8 / 45.4 / 53.9 us (native 158 to 165);
  [1,1,32,32] 5.67 / 5.88 / 8.04 us (native 5.2). So: +0 to +3.6 % on ordinary float32 data (one word read and a wait
  on the root), and the exact pivot's own cost (about 2.4 us and 1.2 us per channel column of the block, on the
  root) only on blocks that need it.
- Not passing, 6 + 1 (Refinement 15b): `test_group_norm_streaming_stats_wrap_DRAM[bank_contiguous-cores_y=8-...]`
  (3 block counts x 2 dtypes: [2,1,131072,256], 134 / 268 MB, 1.2 / 2.4 MB per core on 110 cores) and
  `test_group_norm_interleaved_l1_replay_respects_occupied_l1` (850 KiB per core held by another tensor). Both
  need the regime the design defers (`streamed_two_pass`: a block that is not resident); the second also needs
  the plan to see the L1 that is free. The reason is inside the op.
- Not passing, 3 (Refinement 15c): `test_group_norm_streaming_stats_wrap_DRAM[strided-cores_y=8-...-BFLOAT16]`:
  maximum absolute error 0.0525 against 0.05 (Frobenius 0.0033 and PCC 0.999996 pass). The reason is inside the op.
- Seen while running the other two nightly files with the plugin (they are not on the list above; none of them
  is touched by this entry: bfloat16, `exact_pivot` False, the same plans as before): `test_group_norm.py` 469
  passed, 4 failed (L1: [1,1,921600,256] interleaved 4.6 MB per core, twice; [1,1,16384,960] in ROW_MAJOR block
  shards with padded sticks 1.65 MB, twice); `test_group_norm_DRAM.py` 166 passed, 27 failed, 111 skipped (24 L1
  refusals of interleaved inputs of 64 to 512 MB, 2 of block shards, and 1 call the native op refuses and this op
  runs: `test_group_norm_DRAM_rejects_non_uniform_mcast_groups`). Filed with 15b (the L1 ones) and 15d.

### [x] Refinement 15b — An interleaved input that cannot stay resident: the `streamed_two_pass` regime, and the L1 that is free

**Goal**: the calls of the native nightly tests that this op refuses with `this shape needs more L1 per core than
the op may use (regime resident_row_split does not hold at any channel chunking; streamed_two_pass is not built)`
run, and so does the call made while another tensor holds most of L1.

| Tests (paths under tests/ttnn/nightly/unit_tests/operations/fused/) | Call | Today |
|---|---|---|
| `test_two_pass_group_norm_dram.py::test_group_norm_streaming_stats_wrap_DRAM[bank_contiguous-cores_y=8-num_out_blocks=<13,17,73>-dtype=<BFLOAT16,FLOAT32>-...]` (6) | [2, 1, 131072, 256] TILE DRAM interleaved, G 32, weight + bias, fp32 DEST | refused: 1.2 MB (bfloat16) / 2.4 MB (float32) of block per core |
| `test_two_pass_group_norm_dram.py::test_group_norm_interleaved_l1_replay_respects_occupied_l1` (1) | [1, 1, 65536, 256] bfloat16, G 32, 8 x 8 grid; second call with 850 KiB per core of L1 held by another tensor | `TT_THROW` in program.cpp (the CBs do not fit beside the tensor); the test also counts program cache entries: one more for the call under pressure, none for the call after the tensor is freed |
| `test_group_norm_DRAM.py::test_group_norm_DRAM[...]` (24: 6 shapes x two_pass / tile_reduction x specify_grid) | (N, C, H, W) = (1, 512, 512, 512), (1, 256, 512, 512), (1, 256, 515, 512), (1, 64, 1024, 1024), (1, 128, 1024, 1024), (1, 256, 1024, 1024) | refused (L1) |
| `test_group_norm.py::test_group_norm_large_ex_external_cb[specify_grid=<True,False>]` (2) | [1, 1, 921600, 256] bfloat16, G 32, weight + bias | refused: 4.6 MB per core |

The lever (a scheme change; op_design.md, regime table, row `streamed_two_pass`):
- the block of a core is cut into sub-blocks that fit; pass 1 loads a sub-block, centres it and takes its moments
  (the per-chunk centre + moments of the streamed block is this already, with the chunk a run of slots), and lets
  it go; the combine and the solve are unchanged (a gather row per core, or per sub-block as the banked split has
  per slot); pass 2 reads the sub-blocks again, centres and normalises each and stores it. Reader: a second walk
  of the block; compute: centre + normalize per sub-block from a ring of a few sub-blocks instead of the resident
  block (`cb_input_tiles` popped per chunk in both passes); writer: unchanged store.
- `_select_plan`: taken only where no resident plan fits (a plan that fits keeps its split and its bits).
- the L1 budget: `L1_BUDGET_BYTES` is a constant; the occupied-L1 test needs the plan to be chosen from what is
  free on the device at the call (and the program cache keyed by it: the test expects one more entry under
  pressure and the first program again afterwards).
- A float32 input in this regime: its exact pivot (Refinement 15) is per block and does not depend on the block
  being resident; `cb_input_tiles` is unpacked straight to DEST, so pass 2 centres in DEST as pass 1 does.
- Acceptance: the 33 tests above pass with the plugin (`scripts/run_safe_pytest.sh -p verify_swap --swap-ops
  gen_group_norm <test id>`, /localdev/kgrujcic/oplib-lab/xfer on PYTHONPATH), or are reported with their reason;
  a unit test pins the plan (sub-blocks, both passes) on a shape forced into the regime by a small L1 budget and
  the result against the resident plan's.

**What must not change**: every call that runs today keeps its plan, its bits and its time.

**Verifier notes**: filed by the implementer of Refinement 15 (partial). Sizes are from the refusal's plan report.
Also still refused for L1, on a resident shard (not this regime; the split is the caller's):
`test_group_norm.py::test_sdxl_base_group_norm_negative_mask[...(1, 960, 128, 128)...]` and `..._specified[...]`
([1, 1, 16384, 960] bfloat16 ROW_MAJOR in 8 block shards of 120 channels, padded sticks, 1,652,736 B) and
`test_group_norm_DRAM.py::test_sdxl_base_group_norm_split_unit_shapes[...C=512-H=128-W=128...num_splits=1]`,
`test_sdxl_base_group_norm_split_specified[...]`.

**Outcome** (implementer): the regime is built and the plan follows the free L1; 30 of the 33 tests pass with the
plugin in this checkout, 3 run and miss one bound for a reason that is Refinement 15c's. No axis value added or
removed, no EXCLUSIONS.
- Passing: `test_group_norm_DRAM[...]` 24 of 24 (the six shapes, both statistics modes, both grid modes: 272 s);
  `test_group_norm_large_ex_external_cb` 2 of 2; `test_group_norm_interleaved_l1_replay_respects_occupied_l1`
  (its program-cache counts included: one more entry under pressure, none after); and
  `test_group_norm_streaming_stats_wrap_DRAM[bank_contiguous-cores_y=8-...-FLOAT32]` 3 of 3.
- Not passing, 3: `test_group_norm_streaming_stats_wrap_DRAM[bank_contiguous-cores_y=8-num_out_blocks=<13,17,73>-dtype=DataType.BFLOAT16]`.
  The call runs ([2, 1, 131072, 256], sub-blocks of 205 tile rows, 4 per core, 937,984 B per core); Frobenius
  0.0033 and PCC 0.999996 pass; the maximum absolute error is 0.0621 against 0.06 with seed 13 (0.0527 with seed
  17, which passes). Where it is (probe_048): the element x = 4.156, y = 5.125 (a bfloat16 step of 0.031 on both),
  in a group whose pivot is -0.043; every element with |y| < 4 is within 0.044. That is the cause Refinement 15c
  names (d = x - pivot stored on the element's own bfloat16 grid) and its lever applies as it stands: a pivot of
  -0.03125 makes d exact for that element. The three tests are added to 15c's entry. Tried here and removed:
  centring and normalising in one chain in pass 2 with the difference kept in DEST (it does not store d at all);
  measured it is less accurate, not more (float32 maximum error 0.004 -> 0.020, bfloat16 under an fp32 DEST
  relative RMS 0.0024 -> 0.0036): DEST handed back to the FPU as an operand is coarser than a stored tile.
- What was built (op_design.md, *Streamed two pass*; l1_ledger.md, *Regime streamed_two_pass*): one tile column of
  one sample per core (the banked split's shape and, where the columns are the banks, its placement), the rows in
  sub-blocks that are the block's slots; a ring of two sub-blocks in place of the resident block; the reader walks
  the block twice; the compute kernel centres and takes the moments per sub-block, then centres and normalises per
  sub-block; one moment hand-over and one gather row per sub-block; the pivot payload stays in `cb_bcast_in` for
  pass 2. The sub-block is the coarsest that fits (205 / 235 / 199 / 103 tile rows on the four measured shapes).
- The L1 that is free: `L1_BUDGET_BYTES` stays the budget a plan is first chosen against (every call that fits keeps
  its plan and its program); where that plan's CBs would reach an allocated L1 buffer the plan is chosen again
  against the free bytes (16 KiB quanta, part of the program key). On the native test's call that is a resident
  plan of four channel chunks (448,512 B below the 850 KiB tensor), not the streamed one.
- Where the regime does not hold, and the call is still refused with the plan: groups wider than a tile column or
  straddling columns, `H*W` not a multiple of 32, more (sample, tile column) pairs than cores. No test of the
  native suites reaches these at a size that needs the regime; none was seen while running them.
- What did not change (measured): the 11 cases of `perf_guard_gen_group_norm.py` are bit-identical to the commit
  before and within -2.1 to +1.6 % of its device time (one at -8.5 %); the unit directory passes (584 tests in 20
  files); golden slice 136 passed, 184 skipped, 0 failed.
- Device time of the new regime (Blackhole 11 x 10, DEVICE KERNEL DURATION, 3 launches, this op / the native op
  with `use_welford=True` on an 8 x 8 grid): [1,1,262144,256] bfloat16 0.88 / 2.53 ms; [1,1,1048576,256] bfloat16
  3.44 / 9.80 ms; [1,1,1048576,64] bfloat16 1.02 / 2.80 ms; [2,1,131072,256] float32 1.82 / 4.26 ms. Not tried:
  one NoC read per sub-block where the tile columns are the banks (the rows of a column are then one contiguous
  run of a bank), and a writer twin of it.

### [x] Refinement 15c — bfloat16 extremes of a large sample: the centred value loses the pivot

**Goal**: `test_two_pass_group_norm_dram.py::test_group_norm_streaming_stats_wrap_DRAM[strided-cores_y=8-num_out_blocks=<13,17,73>-dtype=DataType.BFLOAT16-...]`
(3 tests) pass: [2, 1, 65536, 64] bfloat16, G 2, weight + bias, fp32 DEST. The native bound is a maximum absolute
error of 0.05 against torch; this op has 0.0525 (seed 17 of the test; Frobenius 0.0033 and PCC 0.999996 pass;
`cores_y` 1 and 4, a quarter of the elements, pass).

Where the error is (probe_044, the test's operands with seed 13): 0.0469 at an element with |y| >= 4, 0.0366 below.
An output in [4, 8) is truncated to a step of 2^-5 = 0.031 when it is packed, here and in the native op. The rest
is this op's own: d = x - pivot is stored back into the bfloat16 block. For |x| >= 4 the step of x is 0.031, the
pivot of zero-mean data is a few thousandths, so the stored d is x again, while the shift (-e * scale) is computed
as if the pivot had been taken off: the element is wrong by about pivot * scale * weight. With the pivot rows made
to average exactly 0 (the second half of each group's channels mirrored in the first tile row) the same call has
0.0398.

The lever: a pivot on the data's own bfloat16 grid (a multiple of the step of the group's largest elements, or 0
when it is smaller than half that step), so that d = x - pivot is exact for the elements whose step is the
coarsest. The root's reader can take the largest exponent of each group from the pivot rows' first elements
(integer work, as the regime word of Refinement 15) and hand the step over; the root rounds the pivot rows to it
(two row-scoped SFPU adds of step * 2^23, on the `Wb` pivot row tiles).
- It changes the bits of bfloat16 outputs (towards torch) and adds work on the root of every bfloat16 call, where
  `test_gen_group_norm_vs_native.py` gates the one-tile case at 1.02 of the native time: measure first; a regime
  word as in Refinement 15 can keep the plain pivot where it is already on the grid.
- Acceptance: the 3 tests pass with the plugin; the golden suite and the gated times hold.

**What must not change**: the gated times; the golden cells that pass.

**Verifier notes**: filed by the implementer of Refinement 15 (partial). Not attempted there: any change of the
bfloat16 pivot changes the output of every bfloat16 call, which that entry forbids.

Added by the implementer of Refinement 15b: three more tests with this cause, which run since the streamed two
pass was built and are part of this entry's acceptance:
`test_two_pass_group_norm_dram.py::test_group_norm_streaming_stats_wrap_DRAM[bank_contiguous-cores_y=8-num_out_blocks=<13,17,73>-dtype=DataType.BFLOAT16-...]`
([2, 1, 131072, 256] bfloat16, G 32, weight + bias, fp32 DEST; regime `streamed_two_pass`). The native bound there is
0.06; this op has 0.0621 with seed 13 at x = 4.156, y = 5.125, pivot of the group -0.043 (probe_048; 0.0527 with
seed 17). Both passes of that regime centre with the same chain as the resident block (pass 2 stores d into the
ring before it is scaled), so a pivot on the data's grid reaches them without a change of their own.

**Outcome** (implementer): full. The six tests of the entry pass with the plugin in this checkout, and with them
both native two-pass files whole: `test_two_pass_group_norm_dram.py` 65 passed, 1 skipped by the test (10 failed
before Refinement 15b, 3 after it); `test_two_pass_group_norm.py` 70 passed. No axis value added or removed, no
EXCLUSIONS, no CB and no L1 byte added.
- What was built (`PIVOT_GRID`, op_design.md *Grid pivot of a bfloat16 input*): the lever of this entry, with the
  step taken per group. The root's reader looks at 4 elements of each group (integer work) and hands over
  c = 1.5 * 2^23 * step on the pages of `cb_handoff_out` (`cb_pivot_rep`, the exact pivot's id); the root rounds the
  pivot rows by (p + c) - c in the fp32 DEST. A group whose samples are tight (one sign, within a quarter of the
  first) gets the data's own step, any other group a step 4 binades above its largest sample: the samples of a
  normal are well below its extremes (the entry's "largest exponent of the first elements" would miss the [4, 8)
  elements it is for), and a tight group must not have its pivot moved by more than its spread.
- Measured, maximum absolute error against torch, knob off -> on (unit test, the native test's operands):
  [2,1,65536,64] G 2 seeds 13 / 17: 0.0464 -> 0.0432, 0.0467 -> 0.0411; groups of 8 channels on [1,1,32768,256]
  G 32: 0.0517 -> 0.0417, 0.0578 -> 0.0428. On mid shapes 0.042 to 0.046 -> 0.027 to 0.034. What is left is the
  output's own truncation to bfloat16 (2^-5 at |y| in [4, 8)), which the native op has too.
- Time. The gated configurations (`test_gen_group_norm_vs_native.py`, 6 of 6 pass: one 4.39 against 4.73 us
  native, mid 35.7 / 92.1, affine_mid 22.1 / 69.8, flux_2_dev_1 40.4 / 390.4, g8_mid 39.8 / 49.2, c48 9.49 /
  10.19) run under a 16-bit DEST and do not take the knob: their programs are what they were. Calls that take it
  (bfloat16, fp32 DEST; device kernel duration, median of 3, off -> on): [1,1,32,32] 5.19 -> 5.66 us;
  [1,1,64,48] G 4 9.65 -> 10.40; [1,1,4096,256] G 32 16.57 -> 16.42; [1,1,1024,1024] G 32 31.15 -> 31.33, G 8
  30.81 -> 31.31; [1,1,16384,256] G 16 40.64 -> 41.05. So: inside the noise from 80 cores up, +0.45 us (whole
  tile-column groups: two scalar SFPU operations inside the spread matmul) to +0.75 us (narrower groups: one
  chain over the pivot row tiles) on calls of one or two cores.
- Where the knob is off (bits and time unchanged): a 16-bit DEST, a float32 input, the spread exchange, groups of
  fewer than 4 channels, and a block of more than 32 narrow groups (the reader's per-group work is serial on the
  pivot there: +14 to +25 % on a 16-column block of 64 to 128 groups, +67 % on 512 one-channel groups, measured
  before the caps were set).
- Not done, findings: (1) under a 16-bit DEST the same loss exists and the rounding does not apply as it stands
  (it needs the 24-bit sum); those cells pass their tolerances and their times are gated, so they were left. (2)
  The remaining fixed cost on one-core calls is the hand-over of the constants (a CB reservation and a wait on the
  root, one `read_tile_value` per column), not the arithmetic; a constant per block as a runtime word would remove
  it but gives up the step per group. (3) The output's truncation at the pack is now the whole error of an
  extreme element; rounding it would be a change of every bfloat16 output and is the native op's behaviour too.

### [x] Refinement 15d — An explicit core_grid the native op refuses for an interleaved input

**Goal**: `test_group_norm_DRAM.py::test_group_norm_DRAM_rejects_non_uniform_mcast_groups` (nightly) passes: the
native op refuses the call with a RuntimeError that names `core_grid`, this op runs it ([2, 1, 144, 768]
bfloat16 TILE, G 32, `core_grid` x = 8, y = 5, `num_out_blocks` 1).

The native rule, as its message states it and as 41 black-box calls confirm (probe_045; N in 1, 2, 3, 4, 6, grid y
in 1 to 8, x in 1, 4, 8, H*W in 96, 144, 1024): with `num_virtual_cols` the channel split this op's `_channel_split`
already computes, `num_virtual_rows = (grid_x // num_virtual_cols) * grid_y` and `Ht` the tile rows of all
samples (N * ceil(H*W / 32)), the call is refused unless `num_virtual_rows <= Ht`, `Ht % num_virtual_rows == 0`
and (`num_virtual_rows <= N` or `num_virtual_rows % N == 0`). (The message says "num_virtual_rows must be
divisible by num_batches"; grids with fewer virtual rows than samples are taken: N 2 y 1, N 4 y 2, N 6 y 5.)
- In `_validate_call`, for an interleaved input with an explicit `core_grid`: refuse with `CallRefused` (a
  RuntimeError) and the native wording ("Requested core_grid (x=.., y=..) is invalid for the input dimensions").
- Before it lands: the golden cells with `core_grid=explicit` and the unit tests that pass a grid must all use
  grids the native op takes (the golden helpers build theirs with the native helper; the unit tests of this op
  were not checked). A grid one of them uses and the native op refuses is a test to correct under the owner's
  word above, not a reason to keep the call.
- Acceptance: the test passes with the plugin; the golden suite is unchanged.

**What must not change**: every call the native op takes.

**Verifier notes**: filed by the implementer of Refinement 15 (partial); the test is not on that entry's list.

**Implementer notes (Refinement 15d)**: full. `_validate_call` refuses, with `CallRefused` and the native wording, an
explicit `core_grid` of an interleaved input with C a multiple of 32 that fails the rule above (`_native_takes_grid`).
The rule was checked again against the native op on 180 further calls (probe_051: N 1 to 4, grid x 1 to 8, y 1 to 8,
`num_out_blocks` None, -1 and 1; 180 of 180 agree). C not a multiple of 32 is left as it was (every grid taken):
there the native virtual columns are not `_channel_split`'s n = 1 (C 48, G 4: grids 2 x 2, 4 x 1, 4 x 3 are taken
by the native op and the rule with n = 1 refuses them), and the entry's bound is every call the native op takes.
Finding, not a follow-up: the native op refuses a few such grids too (C 48, N 2, grid 2 x 3) and refuses C 80, G 5
for another reason on small grids; this op runs them.
