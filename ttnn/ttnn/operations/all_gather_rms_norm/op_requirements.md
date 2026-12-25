# Operation Requirements: all_gather_rms_norm

## Definition
- **Formula**: for every group of G devices along `cluster_axis` (position p), `full = concat_p x[p]` along the last
  dim (W = G * W_local); every member returns `full / sqrt(mean_w(full^2) + eps) * gamma`.
- **PyTorch Reference**: `eval/golden_tests/all_gather_rms_norm/helpers.py::pytorch_all_gather_rms_norm`
  (`torch.nn.functional.rms_norm(full, (W,), gamma, eps)` per group, the full row on every member).
- **Import Path**: `from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm`
- **Function Signature**: `all_gather_rms_norm(input_tensor, *, cluster_axis, gamma=None, epsilon=1e-6,
  topology=ttnn.Topology.Linear, num_links=None, compute_kernel_config=None, memory_config=None, output_tensor=None)
  -> ttnn.Tensor` (per device (..., M, G * W_local)).

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [float32, bfloat16]; **fp32_dest_acc_en**: [True] (float32 + False is an EXCLUSION)
- **SUPPORTED layout**: [TILE]; **memory_layout**: [INTERLEAVED]
- **SUPPORTED shape-derived axes**: alignment = tile_aligned; rank ∈ {2, 3, 4}
- **SUPPORTED op-specific axes**: gamma_mode {gamma, no_gamma}, gamma_dtype {float32, bfloat16, "none"},
  gamma_layout {TILE, ROW_MAJOR, "none"}, cluster_axis {0, 1}, topology {Linear, Ring}, num_links {1, 2}
- **Cores**: the whole grid minus the port cores and the hub (100 workers on the perf case: 20 tile-rows x 5 column
  groups), 4 port cores per chip (2 links x 2 directions), 1 hub
- **Compute config**: `default_compute_kernel_config()` (HiFi4, fp32 DEST); caller's fidelity honoured
- **Golden baseline**: 520 supported_pass, 0 supported_fail, 6320 xfail_expected, 0 drift (system mesh 4x1,
  cluster_axis 0 Linear; Ring and cluster_axis 1 cells are pruned on this box); acceptance test (1x4,
  cluster_axis 1, perf case included) 7/7
- **Perf (perf-focus case, 1x4 line, 2 links)**: fastest chip 155.2 us, slowest 157.4 us (stock 222.4 us; SOL 36.0 us)

### [ ] Refinement 1 — Non-tile-aligned shapes (h_non_aligned, w_non_aligned)

**Goal**: add `"h_non_aligned"` and `"w_non_aligned"` to `SUPPORTED["alignment"]`. H misalignment is row padding
(rows are independent: only the tagger / validate gate and a check that pad rows stay out of the output). W_local
misalignment is structural: the slices land at non-tile column offsets of the dense output row
(`out[..., p*W_local:(p+1)*W_local]`, no padding between slices), so the normalized slices are gathered tile-aligned
(one padded slice per chip) and every chip re-tiles them into the dense output in a final local pass (workers, after
the last arrival); the last tile of each slice is masked out of the sum of squares (partial scaler on the reduce),
and the mean still divides by the true W = G * W_local. The aligned path (the perf case) must stay on its current
schedule (regime predicate: `W_local % 32 != 0`).

**Implementation skill**: /partial-scaler-reduce, /padding-in-ttnn

**Verifier notes**: stands alone (tricky non-tile alignment: the output tile no longer belongs to one chip). Golden
cells: (1,1,32,50), (1,1,64,1000), (2,1,128,100), (1,1,17,50), (4,128,47), (32,17) for W; (1,1,1,384), (1,1,8,1792),
(1,1,17,1280), (1,1,100,512), (1,17,128), (17,64) for H. Small shapes (no perf measurement under the 32-tile rule),
but they must not hang: the re-tiling pass waits for every port's arrivals.

### [ ] Refinement 2 — Sharded placement (HEIGHT_SHARDED, WIDTH_SHARDED)

**Goal**: add `HEIGHT_SHARDED` and `WIDTH_SHARDED` to `SUPPORTED["memory_layout"]`: the per-device input sharded in
L1 across the device's cores, output sharded with the same strategy for the gathered shape (the golden suite passes
`memory_config`). The local shard is consumed zero-copy (`ttnn.cb_descriptor_from_sharded_tensor`): the worker set
becomes the shard grid (HEIGHT: a shard holds full rows; WIDTH: a shard holds a column block of every row — the
column groups and the stats tile already combine per-column-block partials), and the ports, which must stay off the
shard cores, write the gathered slices into the peers' output shards (TensorAccessor over the sharded output; the
chunk walk follows the output's shard pages instead of DRAM bank runs).

**Implementation skill**: /memory-layouts

**Verifier notes**: the hard part is the core budget: the shard grid may cover the port cores, so the plan must
place ports outside it (or fail cleanly with an L1/placement error the golden suite classifies). Re-reading a local
shard through a TensorAccessor does not count as sharding support.

### [ ] Refinement 3 — Speed up the perf-flagged profile (pre-transport chain)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags (1,1,640,1408) bf16 TILE, gamma TILE bf16 (1,1,1,5632), cluster_axis 1,
Linear, num_links 2, HiFi4 + fp32 DEST (Mistral-5-Flash prefill, Blackhole Galaxy 1x4 line) as the perf target; SOL
36.0 us, stock 222.4 us, Phase 0 155.2 us fastest chip. The measured breakdown (chip 0) puts ~32 us of local work in
front of a ~120 us transport (the same as the fabric_all_gather example alone at this size): x read + square/reduce
and the partials publish 10.6 us, the stats multicast 2.3 us, the per-worker stats-tile scatter 9.1 us, rinv +
normalize + own-slice write ~8 us, then the hub's all-done barrier. Shorten that chain and overlap it with the
transport: OVERLAP — release the ports per normalized row block instead of after every worker (the R3 regime row in
op_design.md: the own-ready count becomes per block); local — build the stats tile without the per-element RISC-V
scatter (row-major partial layout + one SFPU column reduce, or a layout the hub multicasts ready-made), coalesce the
x reads (`ttnn/ttnn/operations/examples/master.md`: double_buffer, bank_stagger); TRANSPORT (stats) — direct sends
of the stats block instead of the 3-hop relay where the route's first hop matches the port's direction
(fabric_ring_exchange). No SUPPORTED change.

**Calculator**: `python3 .claude/tools/perf_calculator/opgraph.py ttnn/ttnn/operations/all_gather_rms_norm/opgraph_problem.json ttnn/ttnn/operations/all_gather_rms_norm/opgraph_builder.py --opt scheme=norm_first` -> 136.6 us for the built design (rank 1 of 2; gather_first 178.3 us); measured 157.4 us slowest chip. The transport alone (example) is 120.2 us, so the reachable floor for this design on this line is ~120 us + the unhidden part of the chain.

**Done when**: measured device-ns on the flagged case (fastest chip, `perf_focus_measure.py`) improves beyond the
noise with the slowest chip not regressing, the output stays within 1 bf16 ulp of stock on >= 99.9 % of elements,
the golden suite is green, and no regression on the guard set (one representative per kernel path x layout x
placement: a no-gamma cell, a ROW_MAJOR-gamma cell, an fp32 cell, a 1-link cell).

### [ ] Refinement 4 — Numerical configurability: bfloat8_b and fp32_dest_acc_en=False

**Goal**: add `ttnn.bfloat8_b` to `SUPPORTED["dtype"]` and `False` to `SUPPORTED["fp32_dest_acc_en"]` (bfloat16 /
bfloat8_b; float32 + False stays an EXCLUSION). Intermediate CB formats follow the DEST width (Float16_b with 16-bit
DEST); the fabric carries bfloat8_b pages (run_pages from the page size). The per-row partial sums must stay fp32 on
the wire and when summed whatever the DEST width: with 16-bit DEST the worker cannot sum them in DEST exactly, so the
stats combine needs an fp32 path (e.g. the hub's compute kernel with fp32 DEST, or the partials summed on a core built
with fp32 DEST) — state the chosen path and keep the bfloat16 + True perf path unchanged.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**: cheapest axes but not free: the fp32-sum requirement forbids folding the partials in a 16-bit
DEST.

### [ ] Refinement 5 — Speed up the perf-flagged profile (transport efficiency)

**Type**: perf

**Goal**: same flagged case. TRANSPORT: the W-gather chunks are in-bank page runs of one output row of one slice:
Wt_local / 8 banks = 5-6 bf16 tiles per packet on the perf case, against the 7 a 14 KiB packet holds; the example
moves whole 7-tile packets. Fill the packets (fabric scatter writes of two runs per packet, or a chunk walk across
rows with a staging layout that keeps a run contiguous on the receiver) and re-tune `group` / `inc_every` for the new
chunk count (fabric_all_gather README). Measure the transport alone at this payload as fused-ccl.md requires.

**Calculator**: `opgraph.py ... --opt scheme=norm_first --opt pkt_tiles=5` (current) 136.58 us vs `--opt pkt_tiles=7`
136.63 us: a tie (the link model is byte-bound at these packet sizes and does not price the per-packet cost the
fabric_all_gather payload sweep measured), so it is filed as a tie and the device decides.

**Done when**: measured device-ns improves on the flagged case (fastest chip) with the slowest not regressing, golden
green, no regression on the guard set.
