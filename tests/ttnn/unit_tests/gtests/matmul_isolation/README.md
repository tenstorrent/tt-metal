# Matmul 2D mcast per-kernel isolation (Blackhole)

Tests each kernel of the 2D mcast matmul factory against its dataflow-buffer contract instead of
testing the op as a whole. Readers and writers move bytes, so their checks are bit-exact and need no
golden math; only the compute test compares numbers.

## Tests

| Test | Binary | Real kernels | Replaced by a stand-in | Check |
|---|---|---|---|---|
| `MatmulKernelSurfaceMockDevice.Dump2DMcastKernelSurfaces` | `unit_tests_ttnn_mock_allocator` | none run | — | dumps every kernel's defines, args and buffers per config |
| `MatmulKernelIsolation.ComputeKernelPerClass` | `unit_tests_ttnn` | compute, one core | readers, writer (`feed_stream.cpp`, `feed_in1_drain_out.cpp`) | output vs golden and vs bug goldens |
| `MatmulKernelIsolation.In0ReaderPerConfig` | `unit_tests_ttnn` | in0 sender/receivers, full grid | compute + in1 kernels (`tap_hash.cpp`) | hash of every in0 tile on every core |
| `MatmulKernelIsolation.In1ReaderWriterPerConfig` | `unit_tests_ttnn` | in1 sender/receiver writers, full grid | compute + in0 kernels (`tap_in1_out.cpp`) | hash of every in1/bias tile; every output page |

The isolation tests read configs from `TT_MATMUL_ISOLATE_CASES` (one JSON per line with
`shape_idx`, `knob_idx`, `candidate`) and skip when it is unset. `TT_MATMUL_ISOLATE_INDEX` picks one line.

## Running on the simulator

```
TT_MATMUL_KERNEL_SURFACE_OUT=surface.jsonl ./build_Release/test/ttnn/unit_tests_ttnn_mock_allocator \
    --gtest_filter='*Dump2DMcast*'
python3 tools/cases_from_surface.py surface.jsonl cases.jsonl
export TT_METAL_SIMULATOR=<path to Blackhole libttsim.so>
CASES=$PWD/cases.jsonl OUT=$PWD/in1 TEST=In1ReaderWriterPerConfig tools/sweep.sh
```

`tools/select_reps.py` picks one config per structural class for the compute test;
`tools/analyze_surface.py` reports which kernel defines and flags the dump reached.

## Planted bugs

`tools/mutants.py <dir>` writes the planted-bug kernels and prints, for each, the environment
variable that swaps it in (`TT_MATMUL_ISOLATE_IN0_SENDER_SOURCE`, `TT_MATMUL_ISOLATE_IN1_SENDER_SOURCE`,
`TT_MATMUL_ISOLATE_COMPUTE_SOURCE`) and the test that should catch it. A sweep with the variable set
must fail on every config that reaches the mutated line and pass on the rest.
