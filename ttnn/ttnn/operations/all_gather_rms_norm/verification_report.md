# all_gather_rms_norm — verification report

## What was checked / fixed

| Item | Result |
|---|---|
| Registry: INPUT_TAGGERS (alignment, rank), SUPPORTED, EXCLUSIONS inline; validate() first line; "none" gamma sentinel accepted | conformant |
| Bit-exactness with stock (hard requirement) | **0 differing elements on every chip**, 3 seeds (acceptance) + the prompt's distribution (precision test) |
| Writer race on the 1/RMS tile (found in build) | fixed: broadcast into a dedicated fp32 CB |
| Ledger | updated: cb_ex2pe_b added (8 KiB); formats match fp32_dest_acc_en (fp32 intermediates as stock) |
| Golden harness on this box | `eval_test_runner.sh` refuses the clone (ttnn build is a shared symlink); the suite ran through `generated/run_golden.sh` (same pytest plugins, junit → test_results.json, PYTEST_AXES_JSON) then `eval.verify_supported`. The pinned 1x4 perf case and the ring mock do not resolve on this 4x1 system mesh (and their empty parametrization crashes the suite's collection hook), so `test_golden.py::test_op` + `test_regression.py` ran; the perf case runs in the acceptance test and in `perf_focus_measure.py` on an explicit 1x4 mesh |

## Golden suite (verify_supported, system mesh 4x1)

| Category | Count |
|---|---|
| supported_pass | 520 |
| supported_fail | 0 |
| xfail_expected | 6320 |
| xpass_drift | 0 |
| xfail_wrong_mode | 0 |
| invalid_skipped | 17784 |
| no_axes_found (regression tests, passed) | 9 |

Coverage: cluster_axis 0 Linear on the golden matrix (N/S multicast); cluster_axis 1 (E/W multicast, the perf case)
in the acceptance test. Ring cells are pruned (no wrap link) — the Ring path runs the line schedule and is validated
host-side only.

## Precision (test_all_gather_rms_norm_precision_baseline.py, vs fp32 torch; every device identical)

| Shape | dtype | PCC | max abs | mean abs | rel RMS | got/true median | spread p99-p1 |
|---|---|---|---|---|---|---|---|
| (1,1,640,1408) | bf16 | 0.9999985 | 4.22e-2 | 9.95e-4 | 1.88e-3 | 0.99931 | 7.19e-3 |
| (1,1,32,256) | fp32 | 0.9999997 | 1.57e-2 | 9.00e-4 | 1.60e-3 | 0.99864 | 3.37e-3 |
| (2,2,64,64) | bf16 | 0.9999985 | 3.75e-2 | 1.04e-3 | 1.89e-3 | 0.99921 | 7.11e-3 |

## Distance from stock (perf case, ttnn.all_gather + ttnn.rms_norm, HiFi4 + fp32 DEST, eps 1e-5)

| Pair | differing elements | max | rel L2 |
|---|---|---|---|
| all_gather_rms_norm vs stock (precision test distribution) | **0.0000 %** (every chip) | 0 ulp | 0 |
| all_gather_rms_norm vs stock (acceptance, seeds 0/1/2, golden distribution) | **0 elements** (every chip) | 0 | 0 |
| stock vs torch fp32 rounded once | 15.24 % | 1 ulp | 1.92e-3 |

## Performance (perf case, eval/ccl_perf protocol, 1x4 line, 2 links)

| | device ns | / SOL (36,045) | − SOL |
|---|---|---|---|
| fastest chip | 176,985 | 4.91x | 140.9 µs |
| slowest chip | 178,630 | 4.96x | 142.6 µs |
| stock (all_gather + rms_norm) | 222,400 | 6.17x | |

Breakdown (zones, one call): transport to ~112-145 µs (the line's busiest link carries 3 slices; ~24 GB/s per link
direction on this Galaxy, the SOL assumes 50 GB/s on a ring), then the tail: the statistics chain after the last
in-order landing (chip 0 ~14 µs, chip 3 ~41 µs: eastward slices land interleaved) + ~9 µs normalize. Filed as
Refinement 3 (column-order landing, wide normalize) and Refinement 5 (chain speed).

## Recommendations (not refinements)

- Ring on a real torus: Phase 0 runs the line multicast schedule along the group order (correct, ignores the wrap
  link). A ring split (each direction G/2 hops) halves the busiest link — measurable only on a box with wrap links.
- Harness: the 1x4 pinned perf case and the ring mock need a 1x4 system mesh on this box (or `resolve_pinned_mesh`
  accepting the 4x1 descriptor transposed); the empty `test_op_loose` parametrization crashes collection.
- Stats-core rows are dealt contiguously; for Mt > workers several rows run back to back on one core (fine; noted).
