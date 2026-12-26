# Changelog: line_all_gather

## Phase 0 — Core implementation

- **SUPPORTED**: dtype {bf16, bf8b, fp32}, TILE, tile_aligned, INTERLEAVED, DRAM, dim {2, 3}, cluster_axis {0, 1},
  topology {Linear}, num_links {1, 2} (None = every usable link, discovered per mesh / fabric config / axis).
- **Scheme**: store-and-forward relay over both directions of the line (adapted from the fabric_all_gather example,
  extended to dim 3 (row-bounded chunks), group-position order and either mesh axis); one port core per (direction,
  link) beside its Ethernet core; copy cores for the own shard; ready fence and arrival counters on global
  semaphores; one generic_op per call; plan cached per (mesh, fabric config, axis, topology, links); descriptors
  cached per (signature, input address, output address), custom_program_hash keyed by both.
- **Accuracy**: bit-exact. Golden: 201 passed / 1 skipped (ring mock: nothing to run on this box); verify_supported
  supported_pass 190, supported_fail 0. test_regression.py all green (stock equality, determinism, cached program with
  new addresses, many signatures, negative dim, num_links=None). 0 differing elements vs stock ttnn.all_gather on the
  perf case for seeds 0, 1, 2.
- **Perf (eval/ccl_perf.py, 5 experiments, fastest chip; G = 4 on (1,4) FABRIC_2D, 2 links)** — reference for later
  work, measured on the zone-instrumented op:

  | case | stock | Phase 0 | /stock | /SOL@50 | /SOL@24 |
  |---|---|---|---|---|---|
  | [1408,1536] bf8b d2 (**focus**) | 159.4 | 148.4 | 0.93 | 2.15 | 1.03 |
  | [1408,7680] bf8b d2 (guard, biggest) | 730.7 | 718.0 | 0.98 | 2.08 | 1.00 |
  | [1408,8192] bf8b d2 | 778.9 | 767.5 | 0.99 | 2.09 | 1.00 |
  | [2048,1408] bf8b d2 | 207.8 | 196.9 | 0.95 | 2.14 | 1.03 |
  | [1408,1024] bf16 d2 | 197.4 | 185.2 | 0.94 | 2.14 | 1.03 |
  | [1792,1408] bf8b d3 | 188.9 | 232.8 | 1.23 | 2.89 | 1.39 |
  | [1408,512] bf16 d2 | 107.9 | 93.6 | 0.87 | 2.16 | 1.04 |
  | [384,1408] bf8b d2 | 41.1 | 42.1 | 1.03 | 2.44 | 1.17 |
  | [1408,5632] bf8b d2 | 542.6 | 528.5 | 0.97 | 2.09 | 1.00 |
  | [704,7680] bf8b d2 | 371.5 | 360.7 | 0.97 | 2.09 | 1.00 |

  (us; SOL from the case extras; stock = ttnn.all_gather(Linear) by the same protocol,
  tests/ttnn/unit_tests/operations/line_all_gather/perf_stock_measure.py.)
- **Breakdown (focus, zones)**: end-hop ports (chip 1 bwd, chip 2 fwd) send 3 shards back to back, ~49 us per shard
  per link = ~24 GB/s per link; ready wait 0.8-3 us; own-shard read 46-49 us per port (paced by the sender); copy
  28-31 us (off the critical path).
- **Tests added**: test_line_all_gather.py (acceptance, 40 cells, both axes), test_line_all_gather_precision_baseline.py
  (exact stats + bit-exact vs stock x 3 seeds), test_line_all_gather_zones.py + perf_zones.py (zone breakdown),
  perf_stock_measure.py (stock baseline), perf_table.py.

## Refinement 1 — Ring topology

- **SUPPORTED**: topology += Ring.
- **Change**: `_schedule(p, G, ring)` (balanced halves on an even ring via the walk's `part`), next/prev wrap, wrap-hop
  links discovered per hop; validate(): Ring needs a fabric config that wraps cluster_axis (FABRIC_2D_TORUS_X: axis 1,
  _Y: axis 0, _XY, FABRIC_1D_RING), else ValueError; G = 2 runs as a line. Kernels unchanged (they already carried
  `part`).
- **Tests**: test_line_all_gather_ring_debug.py — ring kernels on hardware via a test-only routed wrap (the fabric
  carries the 3 -> 0 hop through the middle chips on the other link plane), 8/8 exact incl. repeated calls; ValueError
  on the box's line. Unit dir 56/56; golden slice (regression + 256x1024 cells) 23/23.
- **Not checkable here**: Ring over a physical wrap link (no wrap on this box; golden Ring cells are pruned).

## Perf 1

- **Reference** (before any experiment; eval/ccl_perf.py, 5 experiments, zone-instrumented op at ae85085fc6c, (1,4)
  FABRIC_2D, 14,400 B payload): focus [1,1,1408,1536] bf8b dim 2 — fastest 148.4 us, slowest 148.7 us, not
  dispatch-bound (max gap 0.67 us). Guards: [1408,7680] bf8b 718.0; [1792,1408] bf8b d3 232.8; [1408,512] bf16 93.6;
  [384,1408] bf8b 42.1 (all fastest chip, us).
- **Breakdown** (reused from Stage 3, op kernels unchanged): TRANSPORT-bound. End-hop ports send 3 shards back to back
  at ~49 us per shard per link (~24 GB/s per link per direction); ready wait 0.8-3 us; own-shard DRAM read paced by
  the sender (46-49 us per port, part SOL ~3 us); copy 28-31 us (off the critical path). Gap to the 24 GB/s floor
  143.7 us: 4.7 us (fixed cost); gap to the rated 50 GB/s SOL 69 us: 79 us (link rate).
- **Ranked bottleneck**: TRANSPORT at the link rate on dim 2 (no fixed-cost gap above ~3%); dim 3 1.33x its floor
  (packet-rate: ~6 KB packets). OVERLAP: none (no local work).
- **Portfolio (3 ideas, all TRANSPORT)** and verdicts (eval/ccl_perf.py, 5 experiments, fastest / slowest us):
  1. `link_rate_knobs` — is ~24 GB/s/link the wire or a per-packet cost? **NULL on the link rate**: a bare one-hop
     stream (L1 -> L1, no DRAM) reaches 24.2 GB/s per link one direction, 23.2 both directions, at 14,144 B; time per
     packet scales with bytes down to 8.7 KB (wire/router-bound, ~15 ns per packet overhead), below ~8 KB a ~300 ns
     packet floor. The same bytes as a bare stream take 143.5 / 147.6 us vs the op's 148.4: the op is at the fabric
     limit. Knobs on the focus case: run_pages 10 -> 151.5, 8 -> 162.4 (slower); group 6 / 8 -> 148.8 / 149.4 (slower);
     INC_EVERY 16 -> 148.10 (win, small), 32 -> 147.83 but +2.3-5.6% on small shards (needs a guard; not taken).
     Domain of INC_EVERY 16: everywhere measured (bf8b/bf16, dim 2/3, 64-1792 rows), no exception.
  2. `multicast_transport` — chip-level multicast toward each end instead of the relay: **REGRESSION** (bit-exact, also
     on FABRIC_1D): focus 149.07 / 149.42 (+0.63), biggest 719.90 (+1.86, misses the 718.0 guard). The end hop carries
     the same bytes; multicast handling on the intermediate routers costs ~0.25%. Rejected.
  3. `dim3_scatter_packets` — pack the same bank's runs of up to 4 consecutive tile rows into one scatter-write packet
     (fused scatter + inc for 2 runs, scatter + header-only inc for 3-4): **WIN**: dim 3 232.85 -> 172.57 us
     (1.35x); domain sweep dim 3 [1792,704] bf8b 203.0 -> 93.9, [256,1024] bf8b 32.9 -> 23.6, [1792,704] bf16 229.2 ->
     164.0; one-row walks unchanged.
- **Graduated**: (3) as the one path (walk packs rows wherever a bank's row run fits a packet twice, else the one-row
  walk; the multi-row code is compiled only under `LAG_MULTI_ROW`, set by the host from the same rule, so dim-2
  kernels are the old code) + (1)'s INC_EVERY = 16 everywhere. No carve-outs.
- **Whole op, before -> after (fastest / slowest us)**: focus 148.43 / 148.73 -> **148.10 / 148.42** (compare: win);
  dim 3 [1792,1408] 232.81 -> **171.40** (win, now 0.91x stock 188.9, 0.98x its 174.7 floor at 24 GB/s ... the SOL
  rounding of sol.py); biggest [1408,7680] 718.01 -> 717.88 (win); [1408,512] bf16 93.6 -> 93.3; [384,1408] 42.1 ->
  42.2 (flat); every other case flat or better; no slowest-chip regression. Golden: 201 passed, 1 skipped.
- **Data-movement estimates**: no data-movement schedule was the bottleneck (the reader shortlist in dm_estimates.json
  is 25 us against a 144 us link floor), so nothing was swept or measured against it this round
  (`estimate.py report`: 0 built and measured).

### Helper bypasses — none
(The op has no compute; its raw fabric sender predates this round and no kernel_lib helper covers fabric packets.)

## Perf 2 — stopped early: no lever above noise

- **Reference**: the Perf 1 result (eval/ccl_perf.py, 5 experiments): focus 148.10 / 148.42 us (fastest / slowest).
- **Breakdown re-run** (zones, focus case, after Perf 1; the dim-2 path is unchanged by Perf 1's scatter walk):
  end-hop senders (chip 1 -> 0, chip 2 -> 3) `LAG-TX` 146.3-147.0 us for 3 shards = 3.45 MB per link: 23.6 GB/s per
  link per direction, vs 23.2-23.3 GB/s for a bare one-hop L1 -> L1 stream with both directions busy (Perf 1
  `link_rate_knobs`; the same bytes as a bare stream: 143.5 / 147.6 us). Ready wait (launch skew) 0.8 us on the
  end-hop chain (1.7-2.9 us on chips whose sends are not on the critical path); end chips' drain ends 1.1 us after the
  last send; own-shard reads and the copy (28-32 us) are hidden.
- **Stop rule**: every part is within the noise band of its measured limit — the end-hop transport at the bare-stream
  link rate (the fabric's limit on this box, not an op knob), the fence + drain ~1.9 us = 1.3% of the call (below the
  2-3% noise band). The calculator ranks nothing ahead of the current design (opgraph relay = multicast 157.3 us, and
  multicast measured slower in Perf 1). Remaining gap to the rated SOL (69 us, 2.15x) is the link rate itself.
- **Outcome**: no experiments fanned out; op unchanged.

### Helper bypasses — none
