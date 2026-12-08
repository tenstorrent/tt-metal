# swa_halo_attention verification report (Phase 0)

## Review findings fixed

| Finding | Fix |
|---|---|
| Fabric route used a hop count; FABRIC_2D headers route by (mesh, chip) | host passes the peer's FabricNodeId (hop count on 1D fabrics) |
| bf8 ring values off by 1.5 steps (packer rounds the group max into the next binade) | truncate to 6 fraction bits in DEST before the pack |
| Intermittent wrong ring / halo rows | flush after each fabric write (the armed header is rewritten by the next write while its non-blocking send may still read it) |
| Masks tilized on device (an extra device op at first call) | tilized on the host, copied once |
| `torch` imported at module level in ttnn | imported inside the mask builder |

## Registry / golden (generated/solo_golden/swa_halo_attention/stage3)

| Category | Count |
|---|---|
| supported_pass | 2 (golden cell + perf loose case) |
| supported_fail | 0 |
| xfail_expected / xpass_drift / xfail_wrong_mode | 0 / 0 / 0 |
| regression tests (no axes) | 5 pass, 1 fail (trace replay, harness: see below) |

Under `scripts/run_safe_pytest.sh eval/golden_tests/swa_halo_attention/` all 8 pass, including the trace replay.

## Precision (test_swa_halo_attention_precision_baseline.py, all 8 chips, real rows, fp64 reference)

| Chunk | PCC | max abs | mean abs | rel RMS | got/true median (p1..p99) |
|---|---|---|---|---|---|
| steady (1, 5120, 10240) | 0.99999803 | 0.0093 | 0.00023 | 0.0024 | 0.99868 (0.9944..1.0028) |
| SP-wrapped (0, 1280, 6400) | 0.99999803 | 0.0093 | 0.00023 | 0.0024 | 0.99868 (0.9944..1.0028) |
| partial (1, 5120, 9000) | 0.99999803 | 0.0093 | 0.00023 | 0.0024 | 0.99869 (0.9944..1.0028) |

The -0.13% median bias comes from tf32 truncation of fp32 operands in the FPU passes (sub-max, normalize); PCC is
unaffected and equals the composite's 0.999998.

## Perf baseline

| | ns per chip |
|---|---|
| SOL (feature_spec) | 57,940 |
| opgraph estimate, Phase 0 split (kv ×5) / roofline (kv ×1) | 97,800 / 84,200 |
| measured Phase 0 (device kernel duration, 5 warm calls, max over chips) | ~278,400 (min chip ~273,600) |
| measured after Refinements 1-4 | ~192,800 (min chip ~186,000) |
| data-movement floor (compute stubbed) | ~116,000 |
| composite it replaces | 315,000-335,000 |

The gap to the estimate is per-call compute overhead (~10 helper calls per (query tile, head) item): Refinement 1.

## Final run (generated/solo_golden/swa_halo_attention/final, after Refinements 1-4)

supported_pass 2, supported_fail 0, xfail / xpass / wrong-mode 0; regression tests 5/6 under the eval runner (trace
replay: same harness issue), 8/8 under `run_safe_pytest.sh`; acceptance 8/8.

## Recommendations (not refinements)

- **Harness**: `eval/eval_test_runner.sh` cannot run `test_trace_replay_follows_staged_chunks` for any op: its L1
  profiler (`eval/l1_profiling.start_for_item`) disables and clears the program cache per graded test, and trace
  capture requires the warm-up's program in the cache (TT_FATAL "Cannot load new binaries during trace capture"),
  after which the runner reports a hang. Exempt trace tests from L1 capture (or keep the cache enabled).
- The kernel_lib CCL helper's `UnicastWriteChannel::write` should flush (or alternate headers) itself: every caller
  reusing the armed header is exposed to the same race.
- The ring write runs on one core and costs little; if the ring ever grows, split the RMW over the fabric cores.
