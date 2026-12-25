# all_gather_rms_norm — verification report

## What was fixed during verification

| Finding | Fix |
|---|---|
| Ring accepted on a box with no wrap link: under FABRIC_2D `get_forwarding_link_indices(last, first)` returns links for the long way round | wrap recognised by forwarding direction (last -> first must leave the way first -> second does); otherwise ValueError |
| Stage zones (MaybeDeviceZoneScope) made the eval/ccl_perf.py protocol lose programs (600 programs per profiler read) | zones stay in every kernel, compiled in only for a breakdown run (`AGRMS_ZONES=1`); whole-op runs build without them |
| Golden harness cannot run here as given: eval_test_runner.sh refuses the clone (ttnn build is a shared symlink), and the loose / ring-mock tests collect nothing on a 4x1 system mesh (the pinned 1x4 perf case does not resolve; empty parametrizations crash the suite's collection hook) | `generated/run_golden.sh` runs the same pytest + axes plugin + junit -> test_results.json for test_golden.py::test_op and test_regression.py; the perf case runs in the acceptance test and `perf_focus_measure.py` on an explicitly opened 1x4 mesh |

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

Coverage note: this box exposes the 4 chips as a 4x1 system mesh, so the golden matrix runs cluster_axis=0 Linear;
cluster_axis=1 and Ring cells are pruned (no wrap link; the ring mock needs a 2D box). cluster_axis=1 runs in the
acceptance test (1x4: 7 shapes, both gamma formats, no gamma, fp32, rank 2/3/4, 1 and 2 links). Ring is not
exercised on device here: its schedule is the fabric_all_gather example's (G/2 forward, the rest backward), and the
stats relay uses the same entries.

## Precision (test_all_gather_rms_norm_precision_baseline.py, vs fp32 torch, every device identical)

| Shape | dtype | PCC | max abs | mean abs | rel RMS | got/true median | spread p99-p1 |
|---|---|---|---|---|---|---|---|
| (1,1,640,1408) | bf16 | 0.9999985 | 4.2e-2 | 9.95e-4 | 1.88e-3 | 0.99931 | 7.2e-3 |
| (1,1,32,256) | fp32 | 0.9999997 | 1.6e-2 | 9.0e-4 | 1.60e-3 | 0.99864 | 3.4e-3 |
| (2,2,64,64) | bf16 | 0.9999985 | 3.7e-2 | 1.04e-3 | 1.89e-3 | 0.99921 | 7.1e-3 |

The median ratio below 1 is stock's: the FPU truncates fp32 operands to 19 bits (rinv, and fp32 x), the same in
ttnn.rms_norm (our output equals it, below).

## Distance from stock (perf case: x ~ N(0.05, 0.7) bf16 (1,1,640,1408) per chip, gamma ~ 1 + 0.2 N, eps 1e-5)

| Pair | elements that differ | max | rel L2 |
|---|---|---|---|
| all_gather_rms_norm vs ttnn.all_gather + ttnn.rms_norm | **0.0204 %** | **1 bf16 ulp** | 7.75e-5 |
| stock vs torch fp32 rms_norm rounded once to bf16 | 15.24 % | 1 ulp | 1.92e-3 |
| all_gather_rms_norm vs torch rounded once | 15.22 % | 1 ulp | 1.91e-3 |

Same op sequence and formats as layernorm_large_tensor.cpp; the only difference is the order the fp32 sum of squares
is accumulated in (per worker, then across workers and chips in one SFPU reduce), which moves a rinv across a 19-bit
truncation boundary for a few rows.

## Performance (perf-focus case, eval/ccl_perf.py protocol, 1x4 line, 2 links)

| | device ns | / SOL (36.0 us) | - SOL |
|---|---|---|---|
| fastest chip | 155,184 | 4.31x | 119.1 us |
| slowest chip | 157,381 | 4.37x | 121.3 us |
| stock (all_gather + rms_norm) | 222,400 | 6.17x | |
| transport alone (fabric_all_gather example) | 120,200 (slowest) | 3.34x | |

On a 4-chip line every chip either receives (ends) or sends (middles: the slices for the far end) 3 slices over one
link pair, so all chips are transport-bound alike (fastest ~= slowest). Link rate on this Galaxy: ~22.5-24 GB/s per
link direction (the SOL assumes the QuietBox 2's 50 GB/s and a ring).

## Recommendations (not refinements)

- The golden harness on this box: the perf loose case and the ring mock need a 1x4 system mesh (a mesh graph
  descriptor that the fabric accepts with FABRIC_2D_TORUS_XY on a 4-chip line) — a harness/box configuration item.
- gamma is read by every worker of a column group's 20 row groups (reuse-shared along rows): 20 x 1 tile per worker
  per call; a multicast would save ~1.8 MB of NoC reads per chip but it is off the critical path (overlaps the x read).
