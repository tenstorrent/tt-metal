# Verification report: line_all_gather

## Review (self, as a sceptic)
- Registry: INPUT_TAGGERS {alignment}, SUPPORTED, EXCLUSIONS ([]) inline; validate() is the entry's first call:
  caller errors (rank, leading dims, dim, memory_config, num_links <= 0 / above the discovered links, axis of size 1)
  raise ValueError, then SUPPORTED per axis, then EXCLUSIONS raise the _op_contract refusals. No INVALID in the op.
  Topology referenced as `ttnn.operations.ccl.Topology` at import.
- One dispatch: a single ttnn.generic_op per call (MeshProgramDescriptor, one program per chip); no ttnn CCL op, no
  composite, no host round trip. Pages move whole (bf8b 1088 B tiles with exponents); no compute kernel is dispatched
  (kernels/line_all_gather_compute.cpp is a documented no-op kept for the file layout).
- Design conformance: both directions concurrent; each (direction, link) has its own producer core next to its
  Ethernet core; num_links is honoured exactly (link l owns input banks l, l+L, ...); None = min usable links over
  every hop of every group. Reader and sender batched (4 chunks per barrier / flush); CB double-buffered; L1 bounded
  (112 KiB per core, independent of the shard).
- Host cost: plan (links, placement probe, semaphores) once per (mesh, fabric config, axis, topology, links); the
  descriptor once per (signature, addresses); a hit only allocates the output and dispatches. Never reads files or
  queries the cluster on the per-call path (validate's link check reads the cached discovery).
- Ledger / calculator: l1_ledger.md matches the single CB per core; pipeline_spec.json matches the built op (the
  format cannot express a gather: recorded); opgraph builder in perf_model/.
- Fixed during review: none needed beyond stage zones (added, permanent: LAG-RD-OWN / LAG-RD-RELAY / LAG-TX /
  LAG-TX-READY-WAIT / LAG-DRAIN-WAIT / LAG-COPY).

## CLI categories (generated/solo_golden/line_all_gather/stage3)
supported_pass 190, supported_fail 0, xfail_expected 0, xpass_drift 0, xfail_wrong_mode 0, no_axes_found 12 (the
regression / loose rows, all passed). pytest: 201 passed, 1 skipped (test_ring_mock placeholder: no snake ring here).

## Precision (bit-exact op)
| case | PCC | max abs | mean abs | rel RMS | differing |
|---|---|---|---|---|---|
| [1408,1536] bf8b d2 | 1.0 | 0 | 0 | 0 | 0 |
| [1408,512] bf16 d2 | 1.0 | 0 | 0 | 0 | 0 |
| [1792,1408] bf8b d3 | 1.0 | 0 | 0 | 0 | 0 |

Acceptance criterion — 0 differing elements vs stock ttnn.all_gather(Linear) on every chip, perf case [1,1,1408,1536]
bf8b dim 2, seeds 0, 1, 2: **0 / 0 / 0** (test_bit_exact_vs_stock).

## Recommendations (not refinements)
- The box's links run at ~24 GB/s per link per direction (the dim-2 cases sit at 1.00-1.04x the measured-link floor);
  beating it needs a fabric-level change (router payload / config), not this op.
- Ring can only be validated on hardware with a wrap link (Galaxy TP axis with a torus config, or a QB2 snake ring).

## Final state (after Refinement 1 and Perf 1-2; generated/solo_golden/line_all_gather/final)
- Golden: 201 passed, 1 skipped (ring-mock placeholder), 0 failed / hangs. verify_supported: supported_pass 190,
  supported_fail 0, xpass_drift 0, xfail_wrong_mode 0, no_axes_found 12 (regression + loose rows, all passed).
  SUPPORTED is honest: Ring added in Refinement 1 is pruned from the golden matrix on this box (no wrap link); its
  kernels were verified bit-exact on hardware through the test-only routed wrap (test_line_all_gather_ring_debug.py).
- Acceptance criterion: 0 differing elements vs stock ttnn.all_gather(Linear) on every chip, focus case, seeds 0, 1,
  2 — **0 / 0 / 0** on the final kernels; precision baseline exact (PCC 1, 0 abs error) on 3 shapes.
- Perf (eval/ccl_perf.py, fastest / slowest chip, us; box G = 4, (1,4) FABRIC_2D, 2 links):

  | case | stock | final | /stock | /SOL@50 | /SOL@24 |
  |---|---|---|---|---|---|
  | [1408,1536] bf8b d2 (**focus**, 100 experiments) | 159.4 | **148.11 / 148.43** | 0.93 | 2.15 | 1.03 |
  | [1408,7680] bf8b d2 (biggest, guard) | 730.7 | 717.9 | 0.98 | 2.08 | 1.00 |
  | [1792,1408] bf8b d3 | 188.9 | **171.4** | 0.91 | 2.13 | 1.02 |
  | [1408,512] bf16 d2 | 107.9 | 93.3 | 0.86 | 2.16 | 1.04 |
  | [384,1408] bf8b d2 | 41.1 | 42.2 | 1.03 | 2.45 | 1.17 |
  | [1408,1024] bf16 d2 | 197.4 | 185.2 | 0.94 | 2.14 | 1.03 |
  | [2048,1408] bf8b d2 | 207.8 | 196.8 | 0.95 | 2.14 | 1.03 |
  | [1408,5632] bf8b d2 | 542.6 | 528.1 | 0.97 | 2.09 | 1.00 |
  | [1408,8192] bf8b d2 | 778.9 | 767.1 | 0.98 | 2.09 | 1.00 |
  | [704,7680] bf8b d2 | 371.5 | 360.4 | 0.97 | 2.09 | 1.00 |

  measured - SOL@24 on the focus: +4.4 us; measured - SOL@50: +79 us (the link rate: a bare one-hop stream on this box
  tops out at ~24 GB/s per link per direction, Perf 1 link_rate_knobs, so the rated-rate SOL is out of reach of any op
  using the fabric API here).
- Recommendations: the per-link rate (fabric router / Ethernet on this Galaxy) is the remaining lever for every large
  call; [384,1408] (small) is fixed-cost bound (+1 us over stock): a cheaper fence would help small calls only.
