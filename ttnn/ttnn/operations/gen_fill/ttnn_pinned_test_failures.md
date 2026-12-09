# ttnn tests that fail with gen_fill swapped in (tests of tt-metal 110f5ad9536, run of 2026-12-09, shim with fallback off)

These pass with ttnn's own op (checked). 7 tests. First error of each kind, then every test id.

## 3 tests: AssertionError: gen_fill: tile shape (32, 16), expected (32, 32)

- tests/ttnn/unit_tests/operations/eltwise/test_fill.py::test_fill_non_default_tile_keeps_neighbors[value=7.0-l1-dtype=DataType.BFLOAT16-tile_32x16]
- tests/ttnn/unit_tests/operations/eltwise/test_fill.py::test_fill_non_default_tile_keeps_neighbors[value=7.0-l1-dtype=DataType.BFLOAT16-tile_8x32]
- tests/ttnn/unit_tests/operations/eltwise/test_fill.py::test_fill_non_default_tile_keeps_neighbors[value=7.0-l1-dtype=DataType.FLOAT32-tile_8x32]

## 3 tests: AssertionError: a neighboring tensor was overwritten assert False  +  where False = <built-in method equal of type object at 0x7fd972f82c00>(tensor([[[[0., 0., 0.,  ..., 0., 0., 0.],\n          [0., 0., 0.,  ..., 0., 0., 0.],\n          [0., 0., 0.,  ..., 0., 0., 0.],\n          ...,\n          [2.,

- tests/ttnn/unit_tests/operations/eltwise/test_fill.py::test_zeros_like_non_default_tile_keeps_neighbors[l1-tile_16x32]
- tests/ttnn/unit_tests/operations/eltwise/test_fill.py::test_zeros_like_non_default_tile_keeps_neighbors[l1-tile_32x16]
- tests/ttnn/unit_tests/operations/eltwise/test_fill.py::test_zeros_like_non_default_tile_keeps_neighbors[l1-tile_8x32]

## 1 tests: AssertionError: Regex pattern did not match.   Expected regex: 'does not support integer input dtype'   Actual message: 'gen_fill: dtype=DataType.INT8 not in SUPPORTED [DataType.FLOAT32, DataType.INT32, DataType.BFLOAT16, DataType.UINT32, DataType.UINT16]'

- tests/ttnn/unit_tests/operations/eltwise/test_unary.py::test_unary_rejects_int8_input[ttnn_op=ttnn.fill-extra_kwargs={'fill_value': 7}]

## Note (Refinement 5): the 3 zeros_like ids are not gen_fill gaps

They never call ttnn.fill or gen_fill. Stock `zeros_like` overruns a non-default-tile target, and on a clean allocator it fails them (alone, in the full file, and in this list without the g6 plugin, on both the base and the slot build). In this list's stock run they passed only because garbage from failed stock fill tests (tensors held by reference cycles of their tracebacks) was still in L1. A `gc.collect()` before them makes stock fail all three. See op_requirements.md, Refinement 5, Outcome.
