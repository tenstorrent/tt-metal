# Operation Requirements: all_gather_rms_norm

## Definition
- **Formula**: `full = concat_p x[p]` (group-position order along `cluster_axis`), `out[q] = full / sqrt(mean_w(full^2) + eps) * gamma` for every member q of the group; bit-identical to `ttnn.all_gather` + `ttnn.rms_norm` on the perf case.
- **PyTorch Reference**: `eval/golden_tests/all_gather_rms_norm/helpers.py::pytorch_all_gather_rms_norm`
- **Import Path**: `from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm`
- **Function Signature**: `all_gather_rms_norm(input_tensor, *, cluster_axis, gamma=None, epsilon=1e-6, topology=ttnn.Topology.Linear, num_links=None, compute_kernel_config=None, memory_config=None, output_tensor=None) -> ttnn.Tensor`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases, including `test_bit_exact_vs_stock` (0 differing elements vs stock on the perf case).
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N`. A `[~]` partial's follow-up is `Refinement Nb`, `Nc`, …, placed immediately after its parent.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [float32, bfloat16]; **fp32_dest_acc_en**: [True] (float32 + False is an EXCLUSION)
- **SUPPORTED layout**: [TILE]; **alignment**: [tile_aligned]; **rank**: [2, 3, 4]
- **SUPPORTED gamma**: gamma_mode {gamma, no_gamma}, gamma_dtype {float32, bfloat16, "none"}, gamma_layout {TILE, ROW_MAJOR, "none"}
- **SUPPORTED placement / CCL**: memory_layout {INTERLEAVED}; cluster_axis {0, 1}; topology {Linear, Ring}; num_links {1, 2}
- **Cores**: full grid minus the port cores and the hub; one stats core per tile row (stock's statistics, column order), normalize over every worker
- **Transport**: chip-level fabric multicast of each raw slice per direction (no worker relay), per-row landing counters
- **Golden baseline**: 520 supported_pass / 0 supported_fail / 6320 xfail_expected (system mesh 4x1, Linear)
- **Perf (perf case)**: fastest chip 176,985 ns, slowest 178,630 ns (SOL 36,045 ns; stock 222,400 ns)

### [ ] Refinement 1 — Non-tile-aligned per-device shapes

**Goal**: add `h_non_aligned` and `w_non_aligned` to `SUPPORTED["alignment"]`, natively (no host padding / slicing). h_non_aligned: the slices stay tile-aligned along W; the padding rows of the last tile row must not disturb anything (they are row-independent) — likely a validation-only unlock plus a test. w_non_aligned: the slices land at non-tile column offsets of the dense output row (slice p at columns [p·W_local, (p+1)·W_local)): the landed slice tiles must be re-tiled into the dense gathered tiles (column shift across two source tiles) before the statistics (stock runs on the dense row's tiles; the last tile is partial and uses stock's second, partial scaler tile), the mean divides by the true W, and the tile padding of each slice must not enter the sum of squares. The output is the dense concatenation.

**Implementation skill**: /padding-in-ttnn, /partial-scaler-reduce, /memory-layouts

**Verifier notes**: structurally the hardest generality item (it changes what lands where), so it goes first. Keep the statistics a copy of stock's code (layernorm_large_tensor.cpp, `last_tile_is_partial` scaler index) so the bit-exact property carries to non-aligned W. Partial-tick allowed with h_non_aligned only if the w re-tiling is more than a focused pass; file `Refinement 1b` for w then.

**Done when**: every tile-aligned-cell-equivalent with alignment ∈ {h_non_aligned, w_non_aligned} in the golden suite passes, no prior cell regresses, and the bit-exact test still reports 0 differences.

### [ ] Refinement 2 — Sharded input and output (HEIGHT_SHARDED, WIDTH_SHARDED)

**Goal**: add `HEIGHT_SHARDED` and `WIDTH_SHARDED` to `SUPPORTED["memory_layout"]`: an L1-sharded per-device input (read the core's own shard zero-copy with `ttnn.cb_descriptor_from_sharded_tensor` where the reading core owns it, TensorAccessor for remote shards) and the sharded output the golden suite requests for the gathered shape (the landing pages and the in-place normalize write go to the output's shard layout; the fabric multicast writes to sharded L1 pages by NoC address).

**Verifier notes**: no placement skill exists. The port reader reads the own slice through a TensorAccessor already, so the input side is mostly the accessor args; the output side changes the landing addresses (multicast writes go to the same L1 address on every chip, which a replicated sharded output has). Keep the bit-exact path untouched (the perf case is interleaved).

**Done when**: the HEIGHT/WIDTH sharded golden cells pass (OOM-guarded shard geometries are skipped by the harness), no regression, bit-exact test green.

### [ ] Refinement 3 — Speed up the perf-flagged profile (column-order landing + wide normalize tail)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags (1,1,640,1408) bf16, G=4 line (cluster_axis 1), 2 links, gamma TILE bf16, eps 1e-5, HiFi4 + fp32 DEST as the mandatory perf target (SOL 36,045 ns, eth-bound; Phase 0 176,985 ns fastest / 178,630 slowest; stock 222,400). Measured breakdown (zones, single call): transport lands everything at ~112-145 µs; the statistics chain costs ~0.21-0.30 µs/tile (37 µs for a full row) and can only advance in column order. Two OVERLAP levers, measured in the op:
1. **Column-order landing (OVERLAP).** Eastward, the routers favour each chip's own injection, so on chip 3 slices 1 and 2 land interleaved and late (last rows at 136 / 148 µs) and 132 tiles of chain remain after the last landing (tail ~41 µs; chip 0, whose westward order is natural, has ~14 µs). Gate the eastward (fwd) senders: chip p starts its eastward multicast once slices 0..p-1 have passed it (each fwd port multicasts a done increment after its data; the hub releases the fwd ports at p·L of them). Expected: chip 3's tail → ~own slice (~12 µs).
2. **Normalize tail (OVERLAP).** The last row's normalize runs on ~6 workers (≈32 tiles each, ~9 µs after its 1/RMS). Split every row's normalize over all workers by column (1/RMS tiles multicast to the worker grid in row order: a token passed between stats cores), so the work after the last 1/RMS is ~2 tiles per worker.
Relevant catalog entries: `fabric_all_gather` (arrival counters, ordering), `mcast_topology`, `shared_input_reuse` in `ttnn/ttnn/operations/examples/master.md`.

**Calculator**: not modelled — `opgraph.py opgraph_problem.json opgraph_builder.py` estimates 246.7 µs for the current design (rank only) and treats each link as FIFO without router arbitration, so it cannot rank a send-order gate; `pipeline_spec.py` refuses the op (no multicast all-gather). The normalize DRAM pass alone is 28.9 µs (`estimate.py sweep`, record 5c46e214) — the reason it must overlap the transport rather than trail it. Judge by SOL (36.0 µs) and the measured breakdown.

**Done when**: measured device-ns improves on the flagged shape (fastest chip, `perf_focus_measure.py` / eval/ccl_perf protocol), the slowest chip does not regress, `test_bit_exact_vs_stock` still reports 0 differences, the golden suite is green, and no regression across the guard set (one representative per kernel path × layout × placement: fp32 TILE gamma, bf16 RM gamma, no gamma, rank 2, cluster_axis 0).

### [ ] Refinement 4 — Precision corners: bfloat8_b and fp32_dest_acc_en=False

**Goal**: add `bfloat8_b` to `SUPPORTED["dtype"]` and `False` to `SUPPORTED["fp32_dest_acc_en"]` (bf16 / bf8b; float32 + False stays an EXCLUSION). Follow stock's choices at fp32_dest_acc_en=False: block_size 8, Float16_b intermediates (`interm_data_format`), the accumulate CB format from `float32_reduction`; keep the per-row partial sum fp32 wherever the prompt requires it.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**: the host already derives `block_size` and the intermediate format from `fp32_dest_acc_en`; check the multicast chunk size for bfloat8_b pages (1088 B tiles) and the payload math.

**Done when**: the bf8b and fp32_dest_acc_en=False golden cells pass, no regression, bit-exact test green.

### [ ] Refinement 5 — Speed up the statistics chain (perf-flagged profile)

**Type**: perf

**Goal**: on the flagged shape (as Refinement 3), the per-row statistics chain (~0.21 µs/tile when its data is present, 0.3 µs/tile under DRAM contention) bounds the tail after the last in-order landing. Exactness-preserving levers only: keep the fp32 accumulator in DEST between blocks instead of the pack / unpack-to-dest round trip (lossless fp32 either way), deeper `cb_in` / earlier prefetch of the row's landed tiles, fewer reconfigs between the square and reduce phases. Verify bit-exactness after each lever.

**Calculator**: compute-only lever (no split or data-movement change) — not in the calculator's scope; judge by the zone breakdown (AGR-C-STATS per row) and SOL.

**Done when**: measured device-ns improves on the flagged shape, slowest chip not regressed, bit-exact test 0 differences, golden green, guard set not regressed.
