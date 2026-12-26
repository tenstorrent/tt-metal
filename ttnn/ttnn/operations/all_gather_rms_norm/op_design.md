# Operation Design: all_gather_rms_norm

## Overview

| Field | Value |
|-------|-------|
| Classification | fused CCL (all-gather over Fabric 2D) + RMSNorm; one `ttnn.generic_op` (one `MeshProgramDescriptor`, one program per chip) per call |
| Goal | every member of a `cluster_axis` group returns `rms_norm(concat_p x[p], (W,), gamma, eps)`, W = G·W_local, **bit-identical to stock `ttnn.all_gather` + `ttnn.rms_norm`** on the perf case |
| Math | `ss[m] = Σ_w full[m,w]²` (fp32, stock's block order); `rinv[m] = rsqrt(ss[m]·(1/W) + eps)`; `out[m,w] = (full[m,w]·rinv[m])·gamma[w]` |
| Scheme | **gather-first**: raw slices are multicast to every chip; statistics run on the full gathered row in column order (a copy of stock's code); the normalize fans out over the grid |
| References | stock compute `ttnn/cpp/ttnn/operations/normalization/layernorm/device/kernels/compute/layernorm_large_tensor.cpp` (statistics copied from lines 295-382), formats from `layernorm_op_multi_core.cpp:665-760,1196-1243`; stock reader `reader_unary_interleaved_ln_large_tensor.cpp:98-118` (scaler, eps tiles); transport adapted from `ttnn/ttnn/operations/examples/fabric_all_gather` (port placement, chunk walk, header ring, ready fence) and the in-tree multicast all-gather (`ttnn/cpp/ttnn/operations/ccl/all_gather/device/kernels/multicast_writer.cpp`: `fabric_set_mcast_route`, hop slot per forwarding direction); earlier pilot branch `opgen/all_gather_rms_norm` (registry, plan, port kernels) |

Why gather-first: the earlier pilot (norm-first: per-chip partial sums combined across chips) measured 155 µs but was
1 ulp from stock in 0.02 % of elements, which fails the model's gate. Bit-exactness needs each row's fp32 sum
accumulated over the full row in stock's block order on one core — so the full raw row must be on every chip.

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| cluster_axis | int | yes | 0, 1 (axis size ≥ 2) | — | host plan |
| gamma | Tensor | no | TILE (1,1,1,W) or ROW_MAJOR sticks (1,1,ceil(W/32),32); fp32 / bf16 | None | CT flags + RT addr |
| epsilon | float | no | > 0 | 1e-6 | RT bits (reader builds stock's eps tile, bf16-truncated) |
| topology | Topology | no | Linear, Ring (Ring validated: wrap link + wrapping fabric) | Linear | host |
| num_links | int | no | 1..usable links on every hop | all usable | host (ports) |
| compute_kernel_config | ComputeConfigDescriptor | no | fp32_dest_acc_en=True (Phase 0), any fidelity | `default_compute_kernel_config()` (HiFi4, fp32 DEST) | compute config |
| memory_config / output_tensor | | no | DRAM interleaved output (Phase 0) | DRAM interleaved | RT addr |

## Tensors

| | x | gamma | out |
|---|---|---|---|
| Shape per device | (..., M, W_local), rank 2-4 | TILE (1,1,1,W) / RM (1,1,ceil(W/32),32) | (..., M, W) |
| Dtype | fp32, bf16 (Phase 0) | fp32, bf16 | = x |
| Layout / memory | TILE, DRAM interleaved | TILE or RM sticks, DRAM | TILE, DRAM interleaved |

## Bounds (perf case: (1,1,640,1408) bf16, G=4 line, 2 links, gamma TILE bf16, eps 1e-5)

| Bound | Value | Source |
|---|---|---|
| Speed of light | 36.0 µs (eth; dram 17.6, noc 0.3) | feature_spec extras (QB2 link rate 50 GB/s, ring) |
| Roofline, this box | **112.6 µs**: the busiest link direction of a 4-line carries 3 slices = 5.41 MB over 2 links at ~24 GB/s each | link rate measured by the fabric_all_gather example on this Galaxy (22.5-24 GB/s) |
| Transport alone (measured) | 120.2 µs | fabric_all_gather example, 1x4 line, 2 links, 640x1408 (earlier pilot) |
| Normalize DRAM pass alone | 28.9 µs if it runs after the transport (7.2 MB read + 7.2 MB written per chip, DRAM-channel bound) | `estimate.py sweep` (dm_estimates.json `5c46e214`, rank 1: 110 cores, batch 8) |
| Calculator, chosen design | 246.7 µs (rank only; the model does not pipeline the row chains with the landings, and charges the whole normalize after the last landing) | `opgraph.py opgraph_problem.json opgraph_builder.py` |
| Stock path replaced | 222.4 µs (all_gather 123-132 + rms_norm 90.6) | feature_spec |
| Earlier pilot (norm-first, not bit-exact) | 155.2 µs fastest chip | its verification report |
| **Measured, Phase 0** | **fastest chip 176,985 ns, slowest 178,630 ns** (4.91x SOL; vs roofline 112.6 µs +64 µs: the tail after the last in-order landing) | `perf_focus_measure.py` (eval/ccl_perf protocol, 5 experiments; the golden `perf_measure.py` collects nothing on this 4x1 system mesh) |
| **Measured, Perf 1** | **fastest chip 149,292 ns, slowest 150,932 ns** (4.14x SOL; stats chain in DEST + FPU square, resident rows L1->L1 normalize, packed scatter packets: changelog Perf 1) | `perf_focus_measure.py` (eval/ccl_perf, 5 experiments) |

Calculator notes. `pipeline_spec.py --sweep` refuses (`tensor x: axis w has 44 tiles per chip, pipeline.axes says
None`: no all-gather of a replicated output; the schema has no multicast pattern) — `pipeline_spec.json` keeps the
black-box spec and the pipeline as built for the record. The estimate is `opgraph.py` (builder in the op dir,
scheme `gather_mcast`; `norm_first` kept as the rejected alternative). The real target is the roofline plus a
short tail: in a line every chip carries ~3 slices on one link direction, so fastest ≈ slowest ≈ 112 µs + the
tail after the last in-order landing (the remaining statistics chain of the last row + its normalize + writes).

## Blocking Model

### Axes

| Axis | Character | Extent knob | Phase 0 | Knob source | Core assignment | Later |
|---|---|---|---|---|---|---|
| chip slice p (W across chips) | dependent (sum over full W), split by the caller; combine = gather (TRANSPORT) | — | G | mesh | each chip multicasts its slice in each direction | — |
| tile-row t (Mt = rows/32) | independent | `rows_per_stats` | ceil(Mt / n_stats), 1 on the perf case | host `plan_work()` | stats rows over the workers | knob |
| column block of the statistics chain | dependent, **sequential** (bit-exact: stock order) | `STATS_BLOCK` | 4 = stock's block_size at fp32 DEST (fixed by exactness, not a perf knob) | host CT | one core per row | — |
| normalize tiles (t, c) | independent (element-wise per tile) | `norm tiles per worker` | ceil(Mt·GWt / N) contiguous flattened | host `plan_work()` | all workers | knob |
| normalize compute block | — | `NORM_BLOCK` | 4 (fp32 DEST half-sync) | host CT | per worker | knob |
| transport chunk | — | `run_pages` | min(payload / page, in-bank run of a row) = 7 tiles cap (6 or 5 here) | host from `ttnn.get_tt_fabric_max_payload_size_bytes()` | port cores | knob |
| arrival signal granularity | — | — | one fused write+inc per (row, link) to the row's stats core | — | — | knob (rows per inc) |

Blocking-model reasoning. Data-moved ranking: the fabric bytes are fixed (every chip needs G-1 raw slices; normalized
slices would be the same bytes but cannot be produced before the full-row statistics). Multicast vs relay: same link
bytes, but multicast needs no worker relay, so no DRAM re-read of landed data and no relay port traffic — chosen.
Within a chip: the statistics read every gathered tile once (DRAM), the normalize reads every tile once more and
writes it once; the alternative "stats core keeps its row resident and normalizes it alone" saves the second read but
puts 176 tiles of normalize on one core per row (20 cores busy, 90 idle) — rejected for Phase 0, kept as a lever
(R3). Splitting the dependent axis across cores + combining is forbidden by exactness. Operand reuse: gamma does not
vary along t → each normalize worker reads only the gamma columns of its range. Stall shadow: statistics run while
the slices land (in column order); the normalize of a row starts as soon as its rinv exists (rows finish one by one
because every chip sends rows in order), overlapping the transport of later rows.

### Buffer-depth knobs

| CB | Depth | Phase 0 | Buys |
|---|---|---|---|
| cb_in (stats x) | 2·STATS_BLOCK | 8 | read block b+1 during square/reduce of b |
| cb_xn (normalize x) / cb_gamma / cb_fusion / cb_out | 2·NORM_BLOCK | 8 | read / compute / write overlap |
| port cb_chunks | 2·group chunks | 112 KiB | reader batch k+1 while sender sends k (example's best) |

### Mechanism caps

| Mechanism | Cap | Clamp | Unclamped |
|---|---|---|---|
| fabric packet | run_pages ≤ payload / page, ≤ in-bank run in one row | host | corrupt / hang |
| header pool (12 per RISC) | group + 1 ≤ 12 | group ≤ 8 | pool hang |
| fp32 DEST | blocks ≤ 4 | constants | DEST overflow |
| landing-counter scratch | rows_per_stats · G ≤ 256 words per core | host raises | overwrite |

### Regimes

| Regime | Status | Predicate | Notes |
|---|---|---|---|
| R1 gather-first, multicast transport, row-chain statistics, wide normalize | **built** | tile-aligned, DRAM interleaved in/out, any G ≥ 2 | the only path |
| R2 norm-first (partials across chips) | rejected: not bit-exact with stock (measured 0.02 % / 1 ulp in the earlier pilot) | — | — |
| R3 stats core keeps its row in L1 and normalizes part of it (saves one DRAM read of its row) | deferred: perf lever | — | Phase 0 keeps the row streaming; the normalize split is a knob |
| R4 Ring schedule using the wrap link | deferred: Phase 0 runs Ring with the line multicast schedule along the group order (correct; Ring cells cannot be tested on this box) | topology == Ring | ranges per direction are host args, so a ring split is a host change |
| R5 sharded input / output | deferred (refinement) | memory_layout != INTERLEAVED | — |
| R6 non-aligned W_local / H | deferred (refinement): slices land at non-tile column offsets → re-tile on landing | alignment != tile_aligned | — |

### Block schedule

```
ports (per direction with a neighbour, per link), every chip:
  sender: open; [link 0] multicast a ready inc to the hub of every chip in its direction; wait GO from the hub;
          for each chunk of the own slice (rows in order, link's share of the (row, bank residue) classes):
             multicast write into the same output pages of every chip in range; the link's last chunk of row t is a
             fused write + inc of counter[slot(t)][p] on row t's stats core (same core and address on every chip)
  reader: read the chunks from the own INPUT into cb_chunks in batches
hub: wait readies from all chips east (resp. west); re-arm; GO to the local ports of that direction
workers (same cores on every chip):
  stats rows t (stats cores): for blocks of 4 global columns in order: wait counter[slot][q] for slice q (q != p),
      read tiles (own slice from input, others from output), stock chain (square -> xmm2, reduce into the fp32
      accumulator CB, x 1/W at the end, + eps, rsqrt, column broadcast) -> rinv tile -> NoC write into the rinv slot
      of every normalize worker covering row t + inc its semaphore
  normalize range: wait own rinv count; per block (<= 4 tiles of one row): x * rinv -> fp32, * gamma (row bcast) ->
      out dtype -> write in place into the output pages
```

### Perf lamps

| Lamp | Why the default may be wrong here | Alternative to measure |
|---|---|---|
| column-order landing | the fabric arbitrates the three slices on a link; the statistics wait for the slowest in-order slice | gate the senders so slices go in column order (row groups) |
| normalize tail | DRAM pass of the last rows after the last landing | R3, more workers for the last rows |
| row-end increments | a fused inc stalls the receiving router (every ~4 chunks here) | inc every 2 rows |
| statistics chain per tile | sequential per row; the tail of the last row is chain-bound | keep the accumulator in DEST between blocks (exact: fp32 round trip is lossless) |

## Dataflow Strategy

| Stage | Format | Mechanism |
|---|---|---|
| own slice → peers | x tiles | port reader (NoC0) reads in-bank runs of the input row; sender (NoC1) `fabric_set_mcast_route` packet per run into the output pages at `t·GWt + p·Wt + c` on every chip in range |
| landing signal | 1 inc per (row, link, slice) | fused write+inc → `counter[slot][p]` on the row's stats core (persistent L1 scratch, same address on every core and chip) |
| stats read | x dtype | NoC0 TensorAccessor reads, one barrier per block of 4 |
| square | fp32 xmm2 | `ckl::eltwise_chain(CopyTile, Square, PackTile)` exactly as stock |
| accumulate | fp32 accumulate CB (UnpackToDestFp32) | stock's raw loop: copy acc → DEST, `reduce_tile` SUM ROW with the bf16 1.0 scaler, ×1/W on the last block |
| rinv | fp32 ex2 → ex2pe | stock: `BinaryFpu Add eps`, `Rsqrt<Exact>`, `unary_bcast<Col>` |
| rinv → workers | fp32 tile 4 KiB | writer: NoC write into each worker's cb_rinv slot (CB address uniform over workers), barrier, semaphore inc |
| normalize | fp32 fusion → out dtype | stock: `BinaryFpu Mul(x, rinv)` → fusion (fp32), `BinaryFpu Mul(fusion, gamma row-bcast)` → out. Stock's x→XMM fp32 copy is skipped: srcA holds x exactly either way (bf16 ⊂ tf32; fp32 copy is lossless) |
| out | out dtype | NoC1 writes in place (each tile written by exactly one worker after its rinv) |

## Work Distribution

| Field | Value |
|---|---|
| Grid | compute grid minus the union of every chip's port cores minus the hub (same worker list on every chip) |
| Stats | n_stats = min(Mt, N) cores, rows_per_stats = ceil(Mt / n_stats), contiguous rows |
| Normalize | n_norm = min(N, Mt·GWt), contiguous ranges of ceil(Mt·GWt / n_norm) flattened tiles |
| Ports | per chip, one per (direction with a neighbour, link), next to its Ethernet core (example placement) |
| Hub | one fixed core (same logical core on every chip) |

## Circular Buffers (workers)

| Name | Idx | Page | Pages | Format | Producer → Consumer |
|---|---|---|---|---|---|
| cb_in | 0 | x tile | 8 | x | reader → compute (stats) |
| cb_scaler | 1 | bf16 tile | 1 | bf16 | reader → compute |
| cb_eps | 2 | bf16 tile | 1 | bf16 | reader → compute |
| cb_xmm2 | 3 | fp32 | 8 | fp32 | compute → compute |
| cb_accumulate | 4 | fp32 | 1 | fp32, UnpackToDestFp32 | compute → compute |
| cb_ex2 | 5 | fp32 | 2 | fp32 | compute → compute |
| cb_ex2pe | 6 | fp32 | 8 | fp32 | compute → writer |
| cb_ex2pe_b | 12 | fp32 | 2 | fp32 | compute → writer (broadcast 1/RMS) |
| cb_rinv | 7 | fp32 | max rows per normalize range | fp32 | remote writers (reader pushes) → compute |
| cb_xn | 8 | x tile | 8 | x | reader → compute (normalize) |
| cb_gamma | 9 | gamma tile | 8 | gamma | reader → compute |
| cb_fusion | 10 | fp32 | 8 | fp32 | compute → compute (gamma only) |
| cb_out | 11 | out tile | 8 | out | compute → writer |

Port cores: cb_chunks (0), 2·group·run_pages output pages. Stage zones `MaybeDeviceZoneScope` at every stage boundary
(waits split from work).

## Block Operation Realization / API Mapping

| Operation | Type | Function | Notes |
|---|---|---|---|
| square | helper | `ckl::eltwise_chain(CopyTile, Square, PackTile)` | stock call copied |
| accumulate / ×1/W | **raw (stock copy)** | `copy_tile`, `reduce_init`, `reduce_tile`, `mul_unary_tile`, `pack_tile` | bit-exactness: `ckl::reduce` (reduce_helpers_compute.hpp) has no cross-block fp32 CB round trip with a final ×scalar in stock's order; the stock raw loop is copied verbatim (layernorm_large_tensor.cpp:331-381) |
| rinv | helper | `eltwise_chain(BinaryFpu<Add>, Rsqrt<Exact>, PackTile)` + `unary_bcast<Col>` | stock call copied |
| normalize | helper | `eltwise_chain(BinaryFpu<Mul>, PackTile)` (gamma: `BroadcastDim::Row`) | stock calls |
| scaler / eps tiles | helper / stock dataflow | `calculate_and_prepare_reduce_scaler`, `generate_bcast_col_scalar` | stock's reader |
| transport | raw (copied) | `WorkerToFabricEdmSender`, headers, `fabric_set_mcast_route` | no kernel_lib fabric helper |

## Broadcast Verification

| Phase | Op | A | B | Bcast |
|---|---|---|---|---|
| rinv | add | ex2: Col0 | eps: Col0 | none |
| bcast | unary | ex2pe: Col0 | — | Col → All |
| normalize | mul | x: All | rinv: All | none |
| gamma | mul | fusion: All | gamma: Row0 | Row |

## Key Risks and Gotchas

| Risk | Mitigation |
|---|---|
| any deviation from stock's op sequence / formats breaks bit-exactness | statistics copied verbatim; same CB formats and unpack modes; bit-exact test vs stock, 3 seeds |
| in-place normalize races | a tile is read by its stats core before rinv exists and rewritten only by its one normalize worker after rinv; remote slices land exactly once per call |
| cross-call writes into a peer still busy | ready fence: no chip sends before every chip in its range has started this call |
| persistent counters | re-armed by decrementing what was consumed; zero at every call boundary |
| multicast reaching the wrong chips | hops placed at the index of the neighbour's forwarding direction (host `get_eth_forwarding_direction`), as the in-tree multicast writer |
| CB address of cb_rinv must be the same on every worker | every worker declares the same CB set |
