# Phase 0 on-device measurement (ttnn-implementer)

Box: Blackhole p150b x8 (LoudBox 2x4, no wrap links). Tool: `scripts/run_safe_pytest.sh --profile --no-py-zones`.

| Case | Topology / axis / G | DEVICE KERNEL DURATION per chip (ns) | Design calc | SOL |
|---|---|---|---|---|
| perf_focus_shape 640x2048x7168, A bf16, W bf8b, scatter_dim -1 | Linear / 1 / 4 | 366,741 - 398,572 (max 398.6 us) | 98.4 us (Ring, C=2) | 61.8 us |

Notes
- The harness perf case (`eval/golden_tests/matmul_reduce_scatter/perf_measure.py`: 640x3072x7168, **A bf8b**) xfails:
  A bfloat8_b is a TARGET knob-turn in op_design.md, not Phase 0 SUPPORTED (`dtype [bfloat16]`).
- The design's 98.4 us figure is for Ring. This cluster has no wrap, so only Linear runs (a longer farthest-first chain).
  The ~4x gap is still too large to blame on topology alone. **Not yet classified**: the next step is ablation
  (stub matmul / operand multicast / fabric send separately and all at once, per /perf-measure) and comparing each
  part with its SOL.
