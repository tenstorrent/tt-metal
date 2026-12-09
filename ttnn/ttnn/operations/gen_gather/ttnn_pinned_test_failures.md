# ttnn tests that fail with gen_gather swapped in (tests of tt-metal 110f5ad9536, run of 2026-12-09, shim with fallback off)

These pass with ttnn's own op (checked). 23 tests. First error of each kind, then every test id.

## 5 tests: AssertionError: auto routed an out-of-scope case to codegen (program cache grew); expected native fallback assert 2 == 1  +  where 2 = <nanobind.nb_bound_method object at 0x7fbedf6e1e80>()  +    where <nanobind.nb_bound_method object at 0x7fbedf6e1e80> = MeshDevice(1x1 grid, 1 devices).num_program_c

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py::test_gather_codegen_routing[[1, 1, 32, 64]|dim=-1&index=[1, 1, 32, 32]|row_major-bfloat16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py::test_gather_codegen_routing[[1, 1, 32, 64]|dim=-2&index=[1, 1, 16, 64]|row_major-bfloat16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py::test_gather_codegen_routing[[1, 32, 64]|dim=-1&index=[1, 32, 32]|row_major-bfloat16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py::test_gather_codegen_routing[[32, 64]|dim=-1&index=[32, 32]|row_major-bfloat16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py::test_gather_codegen_routing[[1, 151936]|dim=-1&index=[1, 151936]|row_major-bfloat16]

## 1 tests: Failed: DID NOT RAISE <class 'RuntimeError'>

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_codegen_routing.py::test_gather_refuses_an_output_aliasing_an_operand

## 1 tests: AssertionError: Expected one codegen gather, got [] assert 0 == 1  +  where 0 = len([])

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_gather_invalid_indices.py::test_gather_invalid_indices_public_reproduction

## 7 tests: RuntimeError: bad optional access

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_tile_interleaved_to_sharded_no_spec[height-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_tile_interleaved_to_sharded_no_spec[width-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_tile_interleaved_to_sharded_no_spec[block-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_specless_sharded_output_grid_shrinks_height
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_higher_rank_to_sharded_no_spec
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_col_major_orientation_preserved[TILE_same_layout_H_to_H]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_col_major_orientation_preserved[TILE_cross_layout_H_to_W]

## 9 tests: RuntimeError: TT_FATAL @ /localdev/pmilojevic/campaign/bh-qb-15/base/tt_metal/impl/tensor/spec/layout/tensor_layout.cpp:114: memory_config_.shard_spec().has_value() || memory_config_.nd_shard_spec().has_value() info: MemoryConfig must have Shard Spec specified for sharded memory layout backtrace:  -

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_rm_interleaved_to_sharded_no_spec[height-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_rm_interleaved_to_sharded_no_spec[block-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_rm_sharded_in_sharded_no_spec_out
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_rm_width_sharded_index_no_spec_out[orientation=ShardOrientation.ROW_MAJOR-subaligned_out]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_rm_width_sharded_index_no_spec_out[orientation=ShardOrientation.ROW_MAJOR-subaligned_index]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_rm_width_sharded_index_no_spec_out[orientation=ShardOrientation.COL_MAJOR-subaligned_out]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_rm_width_sharded_index_no_spec_out[orientation=ShardOrientation.COL_MAJOR-subaligned_index]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_col_major_orientation_preserved[RM_cross_layout_H_to_W]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_gather.py::test_gather_col_major_orientation_preserved[RM_composite_W49_W_to_H]
