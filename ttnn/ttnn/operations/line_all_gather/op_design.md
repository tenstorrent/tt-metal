# Operation Design: line_all_gather

## Overview
All-gather over one axis of a 2D mesh, over Fabric, as one `ttnn.generic_op` (one MeshProgramDescriptor, one program
per chip). Pure page movement: no compute stage. Each device's input shard (1,1,H,W) TILE / DRAM interleaved; every
member of a group along `cluster_axis` returns the G shards concatenated along `dim` (2 or 3) in group-position order.
Cross-device work: **TRANSPORT** only (store-and-forward relay along the line, both directions at once). There is no
local work to overlap it with (OVERLAP: none; the only local stage is the own-shard copy, on its own cores).

Structure: `pipeline_spec.json` (perf-focus black box) + `perf_model/line_all_gather_graph.py` (the design as an opgraph
task graph, see Bounds for why).

## Parameters
| Name | Values | Notes |
|---|---|---|
| dim | 2, 3, -2, -1 | normalized to 2 / 3 |
| cluster_axis | 0, 1 | group = mesh column (0) / row (1) |
| topology | Linear (Ring: refinement) | |
| num_links | 1..usable, None = all usable | discovered with `get_forwarding_link_indices`, min over every hop of every group |
| memory_config | None / DRAM interleaved | |

## Tensors
### Input
Per device (1,1,H,W), bf16 / bf8b / fp32, TILE, DRAM interleaved, H % 32 == W % 32 == 0; page = one tile
(`buffer_aligned_page_size`: 2048 / 1088 / 4096 B).
### Output
Per device (1,1,G*H,W) (dim 2) or (1,1,H,G*W) (dim 3), same dtype / layout, DRAM interleaved, allocated by the op
(same address on every chip, mesh allocation).

## Blocking Model
### Axes
| Axis | Character | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|---|---|---|---|---|---|---|
| group position p (shard owner) | dependent (the gather itself; caller already split it across chips) | — (one shard per chip) | 1 shard / chip | mesh | chips | — |
| shard pages (tile rows x tile cols) | independent (each page is copied, no cross-page math) | `run_pages` = pages per chunk = max_payload // page | 13 bf8b / 7 bf16 / 3 fp32 (14,400 B payload) | `build_mesh_descriptor` from `get_tt_fabric_max_payload_size_bytes()` | links: link l owns input banks l, l+L, ...; directions: each port sends the whole link share | knob-turn (scatter packets: scheme-change) |
| tile row (dim 3 only) | independent | chunk never crosses a row (output contiguity) | rows = Ht | `shard_geometry` | same as above | scatter_write packets join rows (refinement) |

### Buffer-depth knobs
| CB | Depth knob | Phase 0 value | What the depth buys |
|---|---|---|---|
| c_0 chunks (port + copy cores) | `group` = min(MAX_GROUP, CB_BYTES // (2 chunk)) | 4 chunks per batch, 2 batches (112 KiB) | reader fills batch b+1 while the sender flushes batch b; example measured 4/batch best or within 10% at every size |
| arrival counter interval | `INC_EVERY` | 16 (Perf 1; 8 in Phase 0) | relays wake every 8 chunks; fewer fused increments (each stalls the receiving router) |

### Mechanism caps
| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|---|---|---|---|
| fabric packet payload | chunk bytes | run_pages * page <= max_payload | router rejects / corrupts |
| DRAM interleave | chunk pages | consecutive in one bank and one shard row (in and out) | one packet would write non-contiguous pages: wrong data |
| packet header pool | headers per sender | group <= 8 (pool: 12 per RISC) | pool-exhaustion hang |
| router channel | producers per (link, direction) | one sender core each | undefined (one producer per channel) |

### Regimes
| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|---|---|---|---|---|---|
| Linear store-and-forward relay, DRAM landing | built | topology == Linear | chunk = run_pages pages | each input read 1x per direction (2x, local DRAM, ~25 us estimated vs 144 us link floor); output written once; each relayed shard read back once from DRAM per relay hop (G-2 relays) — above the DRAM minimum (S + G S) but off the binding Ethernet cut; Ethernet: end hop carries (G-1) S = the line bound | fewer packets (router pays per packet below ~8 KB) and fewer fused increments |
| Fabric multicast (routers forward, no worker relay) | rejected (Perf 1, measured): bit-exact but +0.4% on the focus case and +0.26% on the biggest call; the end hop carries the same bytes and the routers pay for the multicast | Linear | same | no relay DRAM reads | same |
| Relay from L1 (receiver lands in L1 ring, forwards from L1, writes DRAM locally) | deferred: needs credit flow control (unmeasured round trip); perf idea | Linear | same | removes relay DRAM read-back | — |
| Ring (both ring directions, balanced far shard) | deferred: Ring cells pruned on this box (no wrap); the walk's `part` field and the schedule are the ring's (refinement) | topology == Ring | same | busiest link (G/2 - 1/2) S | — |

### Traffic ranking
1. Relay / multicast along both directions of the line: end hop (G-1) S (the line bound), every other hop less.
   Chosen (relay; multicast tied, deferred).
2. Direct unicast to every destination (fabric routes multi-hop): hop p -> p+1 carries (p+1)(G-1-p) S, 4 S at the
   middle of G=4 vs 2 S: rejected.
3. One direction only: end hop (G-1) S but the far chip waits G-1 hops serially, and half the links idle: rejected.

### Block schedule
Per port core (direction d, link l), entries = own shard then the relayed shards (Linear: toward p+1 shards p, p-1,
..., 0; toward p-1 shards p, p+1, ..., G-1):
```
for entry k:                     // reader (NCRISC)                 // sender (BRISC)
  for chunk in walk(link l):     //   k>0: wait arrival >= thresh    //   wait CB, packet -> peer's output pages
    read_chunk -> CB             //   batch of `group`, 1 barrier    //   every 8th / last: fused write+inc
                                                                     //   flush per batch, pop
```
Fence: ready inc to the peer port that writes into me, wait my ready (one per call). Exit: drain my arrival counter
(expect_in, host-counted) and re-arm by decrement. Copy core per link: read own chunks -> write own slot.

### Perf lamps
| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|---|---|---|
| relay reads from DRAM | adds DRAM latency + NoC traffic on the port core in the relay chain | multicast / L1 forwarding |
| dim 3 chunk = within one row | resolved in Perf 1: a chunk packs the same bank's runs of up to 4 rows as one scatter packet when a row run fits twice (`rows_per_chunk`, `LAG_MULTI_ROW`) | — |
| ready fence round trip | ~one hop latency per call on mid-size cells | fold the fence into the first data packet |

## Bounds (perf-focus case: per chip [1,1,1408,1536] bf8b, G=4, (1,4) FABRIC_2D, 2 links)
| Quantity | ns | Source |
|---|---|---|
| SOL (rated 50 GB/s/link) | ~69,000 | feature_spec extras `sol_ns_blackhole_galaxy` (eth: 3 x 2.30 MB / (2 x 50)) |
| SOL / roofline (measured 24 GB/s/link) | 143,740 | `sol_ns_blackhole_galaxy_measured_links` |
| Chosen design estimate | 157,280 | opgraph (below), relay, rank tie with multicast |
| Measured (Phase 0) | 148,435 | eval/ccl_perf.py, fastest chip |
| Measured (after Perf 1) | 148,095 | same |
| Bare one-hop stream, same bytes (link limit on this box) | 143,500 | perf_experiments/link_rate_knobs |

Calculator runs (Planner):
- `pipeline_spec.py pipeline_spec.json --sweep` -> 58.7 us, 0.409x SOL: **refused in substance** — the spec format has
  no gather pattern; `fabric.pattern=direct` is an all-to-all (each chip ships 1/G of x to each chip, 2.87 MB/chip),
  which moves 1/G of this op's bytes. Recorded, not used.
- `opgraph.py perf_model/focus_problem.json perf_model/line_all_gather_graph.py --opt pattern=relay` -> 157.28 us
  (link-bound, end hops 96%); `--opt pattern=mcast` -> 157.28 us: tie, relay built (in-tree, proven on every fabric
  config), multicast deferred (regime table).
- `estimate.py sweep perf_model/reader_sweep.json --phase Planner` (dm_estimates.json): rank 1 = 14,144 B chunks,
  batch 4: 24.6 us for every own-shard read, far off the 144 us link floor.

## Dataflow Strategy
Reader NCRISC/NoC0 (DRAM -> CB), sender BRISC/NoC1 (CB -> fabric router), copy writer BRISC/NoC1 (CB -> DRAM). Data
lands at its final output address on the receiving chip (no receiver kernel); arrival counters (global semaphores,
same address on every chip) gate relays.

## Work Distribution
Per chip: 2 x L port cores (each placed with the fewest NoC1 hops to its link's Ethernet core, found once per mesh by a
probe program) + L copy cores. Line ends keep a receive-only port per link (drains its counter). All counts (chunks per
entry, increments expected) are computed on the host (`chunks_per_shard`, `_incs`).

## Circular Buffers
| CB | Pages | Format | Cores |
|---|---|---|---|
| c_0 chunks | 2 * group * run_pages | input dtype, page = tile | port + copy cores |
See l1_ledger.md.

## Block Operation Realization
Raw dataflow + raw fabric sender: no kernel_lib helper covers fabric packets / arrival counters (pure movement, no
compute).

## API Mapping
`ttnn.setup_fabric_connection` (host) / `WorkerToFabricEdmSender::build_from_args` (kernel); packets
`to_noc_unicast_write`, `to_noc_fused_unicast_write_atomic_inc`, `to_noc_unicast_atomic_inc`; route
`fabric_set_unicast_route` (2D: by node) or hop count 1 (1D); `TensorAccessor` for every DRAM page.

## Broadcast Verification
N/A (no compute).
## Reduce Direction Verification
N/A.

## Key Risks and Gotchas
- One producer per router channel: one sender core per (direction, link).
- Global semaphores must return to 0 every call (decrement by what was consumed); created once per plan and kept alive
  in the plan cache.
- Every chip's program must hold the same program hash scheme; custom_program_hash keys (signature, chip, addresses).
- Ethernet placement probe reads the cluster descriptor once per mesh (never per call).
