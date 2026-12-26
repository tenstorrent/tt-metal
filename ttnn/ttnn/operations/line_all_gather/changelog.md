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
