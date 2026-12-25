# Operation Design: all_gather_rms_norm

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (CCL + compute): all-gather over Fabric 2D + RMSNorm, one `ttnn.generic_op` (one `MeshProgramDescriptor`) per call |
| Goal | Every device of a `cluster_axis` group returns `rms_norm(concat_p x[p], (W,), gamma, eps)`, W = G * W_local, with the sum of squares fp32 end to end and the per-element math equal to stock `ttnn.rms_norm` (layernorm_large_tensor.cpp, RMSNORM, fp32 DEST) |
| Math | `ss[m] = sum_{p,w} x[p][m,w]^2` (fp32); `rinv[m] = rsqrt(ss[m] * (1/W) + eps)`; `out[q][m, p*W_local + w] = (x[p][m,w] * rinv[m]) * gamma[p*W_local + w]` for every member q |
| References | stock: `ttnn/cpp/ttnn/operations/normalization/layernorm/device/kernels/compute/layernorm_large_tensor.cpp`, `layernorm_op_multi_core.cpp` (CB formats); transport: `ttnn/ttnn/operations/examples/fabric_all_gather/program_descriptor_with_inline_kernels.py` (port reader / sender / probe placement copied and adapted); `references/fused-ccl.md`, `blackhole-fabric.md`, `blackhole-ccl-kernels.md` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| cluster_axis | int | yes | 0, 1 (axis size >= 2) | — | host (plan) |
| gamma | Tensor | no | TILE (1,1,1,W) or ROW_MAJOR sticks (1,1,ceil(W/32),32); fp32 / bf16 | None | CT flag + RT addr |
| epsilon | float | no | > 0 | 1e-6 | CT (fp32 bits; device uses bf16 truncation like stock) |
| topology | ttnn.Topology | no | Linear, Ring (Ring needs a wrap link + wrapping fabric config) | Linear | host (schedule) |
| num_links | int | no | 1..discovered usable links on every hop | all usable | host (ports) |
| compute_kernel_config | ComputeConfigDescriptor | no | fp32_dest_acc_en=True (Phase 0); any fidelity | `default_compute_kernel_config()` | compute config |
| memory_config | MemoryConfig | no | DRAM interleaved (Phase 0) | DRAM interleaved | output alloc |
| output_tensor | Tensor | no | per-device (..., M, W), same dtype/layout | None | RT addr |

## Tensors

| | Input x | gamma | Output |
|---|---|---|---|
| Shape (per device) | (..., M, W_local), rank 2-4 | TILE (1,1,1,W) / RM (1,1,ceil(W/32),32) | (..., M, W) |
| Dtype | float32, bfloat16 (Phase 0) | float32, bfloat16 | = input |
| Layout | TILE | TILE or ROW_MAJOR sticks | TILE |
| Memory | DRAM interleaved (Phase 0) | DRAM interleaved | DRAM interleaved |

## Bounds (perf-focus case: (1,1,640,1408) bf16, G=4 line, 2 links, gamma TILE bf16)

| Bound | Value | Source |
|---|---|---|
| Speed of light | **36.0 us** (eth-bound; dram 17.6, noc 0.3) | feature_spec extras `sol_ns_blackhole_quietbox2` (QuietBox 2 link rate 50 GB/s, sol.py) |
| Link rate on this box | 22.5-24 GB/s per link direction | measured: fabric_all_gather example, 1x4_line, 2 links, 640x1408: 120.2 us, busiest link 22.5 GB/s (bh-glx-120-a08u02) |
| Roofline, slowest chip (line end, busiest link 3 shards = 5.41 MB over 2 links) | 112.6 us @ 24 GB/s | 5,406,720 B / (2 x 24 GB/s) |
| Roofline, fastest chip (middle chip, 2 shards inbound on one side) | 75.1 us @ 24 GB/s | 3,604,480 B / 48 GB/s |
| Transport alone (example, no norm) | 120.2 us slowest chip | measured (above) |
| Calculator estimate, chosen design (norm_first) | 136.6 us slowest chip | `opgraph.py opgraph_problem.json opgraph_builder.py --opt scheme=norm_first` |
| Calculator estimate, rejected (gather_first, unpipelined) | 178.3 us | `--opt scheme=gather_first` |
| Stock path being replaced | 222.4 us slowest chip (all_gather 123-132 + rms_norm 90.6) | feature_spec perf case extras |
| **Measured, Phase 0** | **fastest chip 155.2 us, slowest 157.4 us** (4.31x / 4.37x SOL) | `perf_focus_measure.py` (eval/ccl_perf.py protocol, 5 experiments); breakdown: ~32 us local chain before the ~120 us transport |

Calculator notes. `pipeline_spec.py --sweep` refuses this op: its `fabric.pattern` has `direct` (all-to-all) and
`relay` (reduce-scatter) only, no all-gather of a replicated output (`x tensor gamma: axis wg has 176 tiles per chip,
pipeline.axes says None` for every combination); `pipeline_spec.json` keeps the black-box `spec`, the estimate comes
from the hand-written `opgraph_builder.py` (every chip of the line in the graph). Worker DRAM schedules:
`estimate.py sweep --phase Planner` (records in `dm_estimates.json`): x read rank 1 = 110 cores, batch 8, NoC0,
4.39 us; own-slice write rank 1 = 110 cores, batch 8, NoC1, 4.58 us.

## Blocking Model

### Axes

| Axis | Character (+ reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|---------------------|-------------|---------------|-------------|-----------------|--------------|
| chip slice p (W across chips) | dependent (sum of squares over the full W); already split by the caller | — (G = group size) | G | mesh shape | one slice per chip | — |
| tile-row t (M * batch / 32 rows) | independent | `rows_per_worker` | ceil(Mt / n_row_groups) (= 1 for Mt <= workers) | host `plan_workers()` | spread over workers (n_row_groups = min(Mt, workers)) | knob-turn |
| tile-col c within the slice (W_local / 32) | dependent (row reduce) | `col_groups` (NG) = columns split across cores | min(workers // n_row_groups, Wt, 32 // G) | host `plan_workers()` | each worker owns cols [c0, c0+ncols) of its rows | knob-turn |
| compute block along c | — | `compute_block` | 4 (fp32 DEST half-sync) | host CT arg | per worker | knob-turn |
| transport chunk (pages per packet) | — | `run_pages` | min(payload // page, bank run) | host (`ttnn.get_tt_fabric_max_payload_size_bytes()`) | port cores | knob-turn |

Blocking-model reasoning: rows are independent, so they spread over the grid first; with only 20 tile-rows on the
perf case that leaves 100+ cores idle, so the dependent column axis is split too (`col_groups`) and combined: every
(row, col-group) partial (fp32 column vector, 32 floats) joins the cross-chip exchange, and the combine is ONE
SFPU row-reduce over a tile whose columns are the K = G * NG partials (fp32 exact, `ReduceFp32Mode::Accurate`).
Operand reuse: gamma does not vary along t -> resident per worker across its rows (broadcast regime: each worker
reads only its own ncols gamma tiles once). Stall shadow: the ready fence and the stats exchange run while the
workers square/reduce; x stays resident in L1 across the exchange so the normalize pass re-reads nothing from DRAM.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| cb_x_tiles | resident (rows_per_worker * ncols) | whole worker block | no DRAM re-read after the exchange |
| cb_out_tiles | 2 * compute_block | 8 | writer drains block b while compute packs b+1 |
| cb_normed | 2 * compute_block | 8 | x*rinv block b+1 while gamma-mul reads block b |
| port cb_chunks | 2 * group chunks (group = min(8, cb_bytes / (2 chunk))) | 112 KiB budget | read batch k+1 while sending batch k (example's best) |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| stats tile has 32 columns | K = G * col_groups | col_groups <= 32 // G | partials past column 31 lost -> wrong rinv |
| fabric packet | run_pages | <= max_payload // page_bytes and <= in-bank run within one output row | packet larger than router payload: corrupt / hang |
| packet header pool | headers per RISC | group <= 8 (+ none for stats: reuses data headers) | pool exhaustion hang |
| fp32 DEST | compute_block | <= 4 | DEST overflow (helpers clamp) |
| L1 | rows_per_worker * ncols x tiles resident | host check raises if the worker footprint exceeds the budget | allocation failure |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| R1 norm-first: local partials -> fp32 stats relay -> local normalize of own slice -> relay all-gather of the normalized slices | built | tile-aligned, DRAM interleaved, any G >= 2, Linear or Ring | worker = (row group, col group); port chunk = in-bank page run | x read from DRAM once; own slice written once; each remote slice crosses each link it must once (relay); relays re-read landed pages from DRAM (example's store-and-forward) | larger port batches amortize barriers / flushes; larger compute blocks amortize init |
| R2 gather-first: relay the raw slices immediately, stats from landed data, normalize all G slices locally | rejected (calculator 178.3 vs 136.6 us; 4x compute, reads every gathered row back from DRAM) | — | — | output read + written again on every chip | — |
| R3 overlap: send normalized row blocks as they finish (per-row-block readiness instead of the all-workers barrier) | deferred: Phase 0 gives the ports one own-slice-ready signal from the hub; the readiness count is a counter, so per-block signalling is a knob-turn (perf round) | — | row block | same bytes | hides the normalize + write behind the first sends |
| R4 sharded input / output (HEIGHT/WIDTH) | deferred (refinement): reader takes the shard zero-copy, ports read the output shard | memory_layout != INTERLEAVED | shard | — | — |
| R5 non-aligned W_local / H | deferred (refinement): partial-tile mask on the reduce + dense column offsets in the output | alignment != tile_aligned | — | — | — |

### Traffic ranking (per chip, perf case)

| Candidate | DRAM | Fabric (busiest link) | Local compute | Verdict |
|---|---|---|---|---|
| R1 norm-first | read 880 t, write 880 t own + 2640 t landed, relay reads <= 1760 t | 3 shards (line end) | 880 t square/reduce + 880 t normalize | **chosen** |
| R2 gather-first | read 880 + 3520, write 3520 + 2640 landed | 3 shards | 3520 t x 2 passes | rejected |
| split dependent W only within a chip without exchanging partials | impossible: sum spans chips | — | — | — |

### Block schedule

```cpp
// workers (every chip, same cores)
for row in my_rows:  load_x(row) (resident), square_block(row) -> partial_reduce(row) -> publish_partial(row) to hub
wait_stats(); for row in my_rows: combine_stats(row) (SFPU row-reduce of the K partials, x 1/W) -> rinv(row)
                                  for block b: normalize_block(row,b) (x*rinv) -> gamma_block(row,b) -> store_block
signal_done()
// hub: count partials -> release stats senders; count forwarded stats -> release workers; count done -> release port readers
// ports (per link, per direction): fence; [link 0] stats relay (own, then relays, forward landed stats to hub);
//                                   data relay of normalized slices (own from output DRAM, then relays); drain
```

Inits: one `compute_kernel_hw_startup`, helper-owned inits per phase; barriers once per read/write block; one
fabric connection per port, one flush per batch.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| grid-synchronization | the hub barrier (all workers done before the first send) serializes normalize+write before the transport | per-row-block own-ready (R3) |
| stats relay latency | relay adds a hop latency per chip (3 hops on a G=4 line end) | direct multi-hop unicast of the stats where the route matches the port direction |
| relay reads from DRAM | own slice is written to DRAM then read back by the port | port reads own normalized tiles from worker L1 |
| W-gather bank runs | an output row of one slice holds only ~Wt/8 pages per bank (5-6 here) < 7-tile packet | fabric scatter writes of two runs per packet |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| x DRAM -> worker L1 | input dtype tiles | NoC0 TensorAccessor reads, batch `read_block` | resident for both passes |
| x^2 | fp32 (cb_x_squared) | SFPU square in fp32 DEST, packed fp32 | = stock XMM2 (Float32) |
| row partial | fp32 tile, col 0 | FPU reduce_tile SUM ROW, scaler 1.0 (bf16), DEST fp32 accumulation | = stock reduce |
| partial -> hub | 32 x fp32 (128 B) | writer compacts col 0, NoC write to hub S[p][t][g] + sem inc | fp32 on the wire |
| hub -> port -> fabric | fp32 block (Mt * NG * 128 B) | port reads S[p] into its landing slot L[p] (global L1 scratch, same address on every chip), one-hop packets, last packet fused inc of the peer's stats counter | relayed hop by hop like the data |
| landed stats -> hub | fp32 | port NoC-writes L[q] to hub S[q] + inc | hub counts G-1 |
| hub S -> every core | fp32 bytes | hub multicasts the whole stats scratch (G * Mt * NG * 128 B) to the grid, then sets every core's stats-ready semaphore (multicast) | same scratch address on every core |
| scratch -> worker stats tile | fp32 tile, column k = partial k | reader scatters its rows' K vectors into columns of a zeroed tile (local L1) | UnpackToDestFp32 CB |
| combine | fp32 | SFPU REDUCE_ROW (Accurate) x (1/W) -> cb_mean_sq | exact fp32 sum, same order on every core/chip |
| rinv | fp32 | FPU add eps (bf16 col tile), SFPU rsqrt exact, unary bcast col | = stock EX2PE path |
| normalize | fp32 (cb_normed) | FPU mul x * rinv_bcast | = stock XMM * EX2PE (XMM is x exactly) |
| gamma | out dtype | FPU mul, row broadcast | = stock FUSION * GAMMA |
| out -> own output DRAM | out dtype | NoC1 writes at pages r*G*Wt + p*Wt + c | then done -> hub |
| own slice -> peers | out dtype pages | port reader (NoC0) reads in-bank runs of the slice row from output DRAM; sender (NoC1) one packet per run into the same pages of the peer; fused inc every 8th and each entry end | example transport, W-gather walk |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | (row group, col group) block of x tiles |
| Grid | compute grid minus every chip's port cores minus the hub core (same worker set on every chip) |
| Per-core work | rows_per_worker x ncols tiles, ncols = Wt split into NG near-equal contiguous ranges |
| Remainder | rows: ceil split over n_row_groups; cols: first (Wt % NG) groups get one extra |
| Ports | one core per (direction, link) per chip, next to its Ethernet core (probe), as the example |
| Hub | one fixed core (same logical core on every chip) |

## Circular Buffers (workers)

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---|---|---|---|---|---|---|---|---|
| cb_x_tiles | 0 | x tile | rows_per_worker*ncols | resident across the exchange | x dtype | reader | compute | whole call |
| cb_scaler | 1 | bf16 tile | 1 | constant | bf16 | reader | compute | whole call |
| cb_eps | 2 | bf16 tile | 1 | constant (col 0) | bf16 | reader | compute | whole call |
| cb_gamma | 3 | gamma tile | ncols | resident across rows | gamma dtype | reader | compute | pass 2 |
| cb_x_squared | 4 | fp32 tile | ncols | square -> reduce (sequential helpers: whole row) | fp32 | compute | compute | pass 1 |
| cb_partial | 5 | fp32 tile | 2 | one per row, double-buffered | fp32 | compute | writer | pass 1 |
| cb_stats | 6 | fp32 tile | 2 | one per row, zeroed once | fp32 (UnpackToDestFp32) | reader | compute | pass 2 |
| cb_mean_sq | 7 | fp32 tile | 1 | one per row | fp32 | compute | compute | pass 2 |
| cb_rinv | 8 | fp32 tile | 1 | one per row | fp32 | compute | compute | pass 2 |
| cb_rinv_bcast | 9 | fp32 tile | 1 | one per row, held across the row's blocks | fp32 | compute | compute | pass 2 |
| cb_normed | 10 | fp32 tile | 2*compute_block | block pipeline into gamma mul | fp32 | compute | compute | pass 2 (gamma only) |
| cb_out_tiles | 11 | out tile | 2*compute_block | double-buffered writer | out dtype | compute | writer | pass 2 |

Port cores: cb_chunks (index 0) 2 * group * run_pages pages of the output page size (reader -> sender), as the example.
Stats landing (ports), S (hub) and each worker's copy live in one persistent L1 scratch tensor sharded over the whole
grid (same address on every core of every chip), not CBs.

Stage zones: every kernel carries `MaybeDeviceZoneScope("AGR-...")` at its stage boundaries (waits split from work);
they compile in for a breakdown run only (`AGRMS_ZONES=1` -> no `KERNEL_LIB_NO_PERF_ZONES` define), because the
whole-op timing protocol (600 programs per profiler read) loses programs when every RISC also writes stage markers.

## Block Operation Realization / API Mapping

| Block operation | Type | Function | File:Line | Params / knobs |
|---|---|---|---|---|
| square_block | helper | `eltwise_chain(CopyTile, Square, PackTile)` | kernel_lib/eltwise/api/chain.hpp:623, unary/misc.hpp:31 | IterationShape::tiles(ncols); x CopyTile Upfront/None, Offset base row*ncols |
| partial_reduce | helper | `reduce<SUM, REDUCE_ROW>` | kernel_lib/reduce_helpers_compute.hpp:219 | ReduceInputBlockShape::row(ncols) |
| scaler tile | helper | `calculate_and_prepare_reduce_scaler<cb, SUM, REDUCE_ROW>` | kernel_lib/reduce_helpers_dataflow.hpp:96 | — |
| combine_stats | helper | `reduce<SUM, REDUCE_ROW, cb_stats, REDUCE_NO_AUXILIARY_CB, cb_mean_sq, ..., ReduceFp32Mode::Accurate, Native, Collapse, bits(1/W)>` | reduce_helpers_compute.hpp:219, reduce_types.hpp:16 | scale_bits = 1/W |
| rinv | helper | `eltwise_chain(BinaryFpu<Add>, Rsqrt<Exact>, PackTile)` + `unary_bcast<Col>` | chain.hpp:574, broadcast/bcast.hpp:33 | one tile |
| normalize_block / gamma_block | helper | `eltwise_chain(BinaryFpu<Mul>, PackTile)` (gamma: BroadcastDim::Row) | chain.hpp:574 | compute_block |
| eps tile | raw dataflow | `generate_bcast_col_scalar` | ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar.hpp:18 | stock's exact eps tile (bf16 truncation, col 0) |
| partial col-0 compaction, stats scatter | raw dataflow | 32 / K*32 word copies | — | no helper moves a column vector between tile and bytes; 32 positions per vector, not a tile fill |
| fabric transport | raw dataflow (copied) | `WorkerToFabricEdmSender`, packet headers | example `_SENDER_SOURCE` | `run_pages`, `group`, `inc_every` |

Helpers considered and rejected for the raw entries: the eps tile — `prepare_reduce_auxiliary_tile<FirstColumn>`
(reduce_helpers_dataflow.hpp:150) writes column 0 too but rounds instead of truncating fp32 -> bf16 and zeroes the
rest; stock truncates (`scalar >> 16`), and equality with stock is the requirement. Transport: there is no kernel_lib
fabric helper (`kernel_lib/ccl/` covers schedules for the C++ CCL ops, not a generic-op port).

## Broadcast Verification

| Phase | Op | CB_A Valid Region | CB_B Valid Region | Broadcast Dim |
|-------|-----|-------------------|-------------------|---------------|
| rinv | add | cb_mean_sq: Col0 | cb_eps: Col0 | None (col 0 is what is kept) |
| bcast | unary bcast | cb_rinv: Col0 | — | Col -> All |
| normalize | mul | cb_x_tiles: All | cb_rinv_bcast: All | None |
| gamma | mul | cb_normed: All | cb_gamma: Row0 | Row |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| rinv differs between chips of a group | each chip normalizes only its own slice | identical stats tile (same column order, same SFPU reduce) on every core of every chip |
| fp32 partial loses bits in an FPU op | SrcA/SrcB are 19-bit | combine on the SFPU (Accurate) from an UnpackToDestFp32 CB |
| cross-call races on persistent L1 (landing, S) and global semaphores | traced / back-to-back calls | example's ready fence before any send; counters re-armed by decrement; every chip finishing call k implies every chip consumed its stats of call k |
| W-gather pages are not contiguous per slice | slice p occupies columns [p*Wt, (p+1)*Wt) of every output row | chunk walk per output row over in-bank runs (stride = num banks) |
| runtime-arg count not keyed by the program cache | per-core args vary with the schedule | define with the port arg counts (as the example) |
| a link with no chunks (tiny Wt) | links split chunk classes | split over (row, residue) classes; zero-chunk ports still fence and drain |
