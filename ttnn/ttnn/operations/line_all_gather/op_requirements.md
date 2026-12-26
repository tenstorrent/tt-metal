# Operation Requirements: line_all_gather

## Definition
- **Formula**: for every group of G devices along `cluster_axis` (position p = r for axis 0, c for axis 1),
  `out[q] = concat_p x[p]` along `dim` for every member q.
- **PyTorch Reference**: `torch.cat([x[p] for p in group_order], dim=dim)` on every member (eval/golden_tests/line_all_gather/helpers.py `pytorch_line_all_gather`).
- **Import Path**: `from ttnn.operations.line_all_gather import line_all_gather`
- **Function Signature**: `line_all_gather(input_tensor, *, dim, cluster_axis, topology=ttnn.Topology.Linear, num_links=None, memory_config=None) -> ttnn.Tensor`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N`. Follow-ups of a `[~]` partial are `Refinement Nb`, `Refinement Nc`, … placed right after their parent. The runner's parser matches exactly `Refinement \d+[a-z]?`.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16, bfloat8_b, float32]
- **SUPPORTED layout**: [TILE]; alignment: tile_aligned; memory_layout: INTERLEAVED; buffer_type: DRAM
- **SUPPORTED op-specific axes**: dim ∈ {2, 3}; cluster_axis ∈ {0, 1}; topology ∈ {Linear}; num_links ∈ {1, 2} (None = every usable link)
- **Cores**: per chip 2 x num_links port cores (one per direction and link, next to its Ethernet core) + num_links copy cores
- **Transport**: store-and-forward relay along both line directions, DRAM landing, arrival counters every 8 packets
- **Golden baseline**: 190 / 190 supported cells passing (verify_supported: supported_pass 190, 0 fail; 12 no-axes regression/loose rows all pass)

### [x] Refinement 1 — Ring topology

**Goal**: add `ttnn.Topology.Ring` to `SUPPORTED["topology"]` (TARGET). Ring schedule over the wrap link: toward p+1 G/2 shards (p, p-1, ...), toward p-1 the rest, with the shard opposite each receiver split by bank-set half between the two directions on an even ring (`part` 1 / 2 in the chunk walk — the walk and the reader/sender already carry `part`). Every chip needs a sender in both directions; the wrap hop's links come from `get_forwarding_link_indices`. Validation: Ring along an axis whose fabric config does not wrap it (FABRIC_2D_TORUS_X wraps axis 1, _Y axis 0, _XY both, FABRIC_1D_RING) or of size < 3 raises ValueError (caller error). Must work for any G (4 on a Galaxy's axis 1, 8 on its axis 0).

**Implementation skill**: (none applies; transport scheme from `ttnn/ttnn/operations/examples/fabric_all_gather` `_schedule(ring, balance)`, `references/blackhole-ccl-kernels.md` §8)

**Verifier notes**: Ring golden cells are pruned on this box (4 Galaxy chips in a line: no wrap link, the ring mock emits nothing). What this board can check: the ValueError on the box's line, and the ring schedule's kernels on hardware via a test-only routed wrap (under FABRIC_2D the fabric routes the 3 -> 0 "wrap" hop through the middle chips: slow but functionally the same packets, counters and fences) — add that debug test. The rated-hardware Ring check (a torus config on a wrapped axis) is a verification-report item.

**Outcome**: Ring in SUPPORTED. Balanced ring schedule (`_schedule(p, G, ring=True)`; even G splits the opposite shard
by bank-set half, odd G sends G//2 forward and the rest backward), every chip sends both ways, wrap hop links from
`get_forwarding_link_indices`; Ring along an axis the fabric config does not wrap raises ValueError (a 2-chip ring
runs as a line). Verified bit-exact on hardware through the test-only routed wrap
(test_line_all_gather_ring_debug.py: 8 cells, (1,4) axis 1 and 4x1 axis 0, dims 2/3, bf16/bf8b/fp32, two calls each,
under --dev) and the ValueError on the box's line. Golden Ring cells stay pruned on this box.

### [x] Refinement 2 — dim-3 gathers: full packets across tile rows

**Type**: perf

**Goal**: the dim-3 LOOSE_CASE (model [1792, 5632] bfloat8_b, box shard [1,1,1792,1408], 36 calls a chunk) runs 232.8 us vs a 174.7 us floor at 24 GB/s per link (1.33x) and 1.23x stock (188.9 us), while every dim-2 case is within 1.00-1.04x of its floor. Cause: a chunk must stay inside one output row slot (Wt = 44 tiles: 5-6 pages per bank), so packets are ~6 KB, packet-rate bound (blackhole-fabric rule 1). Lever: `scatter_write` packets carrying 2-4 such runs (consecutive rows of the same bank set) up to the max payload (`NocUnicastScatterCommandHeader`, `references/blackhole-ccl-kernels.md` §3.2), reader unchanged (reads are local); or re-cut the chunk walk so a packet takes the same bank's runs of several rows. The flagged dim-2 case is within 3% of its floor (no headroom to file there), so this perf phase targets the dim-3 loose case. No SUPPORTED change.

**Type note**: catalog `ttnn/ttnn/operations/examples/master.md` T3 `fabric_all_gather` (payload is the dominant knob: 4,352 B payloads were 1.8-2.1x slower at size).

**Calculator**: `opgraph.py perf_model/dim3_problem.json perf_model/line_all_gather_graph.py --opt pattern=relay --opt chunk_tiles=6` 182.2 us vs `chunk_tiles=12` 180.4 us: a tie (the Galaxy preset has no measured per-packet connection floor, so the model cannot see the packet-rate bound the device shows); roofline 174.7 us.

**Outcome**: done in Perf 1 (perf tournament round 1, `dim3_scatter_packets`): 232.8 -> 171.4 us fastest chip (with
INC_EVERY 16), guards flat or better, golden green, bit-exact.

**Done when**: measured device-ns (eval/ccl_perf.py, fastest chip) improves on [1,1,1792,1408] bfloat8_b dim 3 beyond noise, golden suite green (bit-exact), and no regression on the guard set: the perf-focus case [1,1,1408,1536] bf8b dim 2, the biggest call [1,1,1408,7680] bf8b dim 2, [1,1,1408,512] bf16 dim 2, [1,1,384,1408] bf8b dim 2.

### [ ] Refinement 3 — Perf-focus case: startup and tail on the end hops

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags the model's [5632, 1536] bfloat8_b gather (box: per chip [1,1,1408,1536], dim 2, (1,4) FABRIC_2D, Linear, 2 links) as the mandatory perf target. Phase 0: 148.4 us fastest chip vs 143.7 us SOL at the measured 24 GB/s per link (1.03x) and 69 us at the rated 50 GB/s; stock 159.4 us. Zone breakdown: each end-hop port sends 3 shards back to back at ~24 GB/s per link (49 us per shard per link); the ~4.7 us above the floor is the ready fence (0.8-3 us), the first-chunk latency and the drain. Levers (TRANSPORT): fold the ready fence off the critical path (send own-shard data into a peer only after its ready, but start the DRAM reads and the copy before; or a ready that rides the first packet), packet size vs the 14,400 B payload (8,704 B was the FABRIC_2D sweet spot on QB2), multicast instead of relay (ties in the calculator), and anything that pushes a link above the measured 24 GB/s. No SUPPORTED change.

**Calculator**: `opgraph.py perf_model/focus_problem.json perf_model/line_all_gather_graph.py --opt pattern=relay` 157.3 us vs `--opt pattern=mcast` 157.3 us (tie, rank 1 both); roofline 143.7 us at 24 GB/s/link.

**Done when**: measured device-ns improves on the flagged case beyond noise, bit-exact, golden suite green, and no regression on the guard set (biggest call [1,1,1408,7680] bf8b dim 2; dim-3 [1,1,1792,1408]; [1,1,1408,512] bf16; [1,1,384,1408] bf8b).
