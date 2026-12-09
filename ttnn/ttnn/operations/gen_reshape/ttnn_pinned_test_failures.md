# ttnn tests that fail with gen_reshape swapped in (tests of tt-metal 110f5ad9536, run of 2026-12-09, shim with fallback off)

These pass with ttnn's own op (checked). 3 tests. First error of each kind, then every test id.

## 1 tests: RuntimeError: TT_FATAL @ /localdev/pmilojevic/campaign/bh-qb-15/base/tt_metal/impl/tensor/spec/layout/tensor_layout.cpp:85: !shard_align_error.has_value() info: Physical shard shape (120, 10) must be tile {32, 32} sized! backtrace:  --- /localdev/pmilojevic/campaign/bh-qb-15/base/ttnn/ttnn/../../bui

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_reshape_codegen_routing.py::test_reshape_codegen_unsupported_output_memory_config_falls_back

## 1 tests: AssertionError: auto did not run native assert 2 == 1  +  where 2 = <nanobind.nb_bound_method object at 0x7f4c14defa00>()  +    where <nanobind.nb_bound_method object at 0x7f4c14defa00> = MeshDevice(1x1 grid, 1 devices).num_program_cache_entries

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_reshape_codegen_routing.py::test_reshape_codegen_demoted_case_runs_native

## 1 tests: RuntimeError: TT_FATAL @ /localdev/pmilojevic/campaign/bh-qb-15/base/tt_metal/distributed/mesh_workload.cpp:617: !is_capturing_trace info: Cannot load new binaries during trace capture.This program is not yet in program cache. Warm up before capturing a trace.See the operation's hash signature for a

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_reshape_codegen_routing.py::test_reshape_routes_tile_rows_case_under_trace[device_params={'trace_region_size': 32768}]
