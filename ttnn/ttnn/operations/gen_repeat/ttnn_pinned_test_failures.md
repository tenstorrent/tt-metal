# ttnn tests that fail with gen_repeat swapped in (tests of tt-metal 110f5ad9536, run of 2026-12-09, shim with fallback off)

These fail with gen_repeat swapped in; the check against ttnn's own op was not available, so a test may fail with stock too. 118 tests. First error of each kind, then every test id.

## 1 tests: ValueError: gen_repeat: 2 slots of 786432 B exceed the L1 budget of 1347776 B

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_routing_wide_rm_exceeds_l1[repeat_dims=[1, 1, 1, 3]]

## 2 tests: RuntimeError: TT_THROW @ /localdev/pmilojevic/campaign/bh-qb-15/base/tt_metal/impl/program/program.cpp:2718: tt::exception info: Statically allocated circular buffers in program 208 clash with L1 buffers on core range [0-0 - 3-0]. L1 buffer allocated at 661504 and static circular buffer region ends 

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_rm_cb_plan_follows_live_l1
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_falls_back_when_free_l1_holds_no_slot

## 1 tests: ValueError: gen_repeat: TILE input must use 32x32 tiles, got (16, 16)

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_non_default_tile_routes_to_native[shape_16x16]

## 1 tests: AssertionError: auto routed a non-default tile to codegen (program cache grew); expected native fallback assert 2 == 1  +  where 2 = <nanobind.nb_bound_method object at 0x7f0cbf3889c0>()  +    where <nanobind.nb_bound_method object at 0x7f0cbf3889c0> = MeshDevice(1x1 grid, 1 devices).num_program_cac

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_non_default_tile_routes_to_native[transposed_32x32]

## 41 tests: ValueError: gen_repeat: input must be interleaved in DRAM or L1, got TensorMemoryLayout.HEIGHT_SHARDED in BufferType.L1

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_demotion[[1, 2, 128, 64]@HEIGHT/4x1/ROW_MAJOR/input+output|repeat_dims=[1, 1, 1, 2]|float32|row_major]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_demotion[[1, 2, 128, 64]@HEIGHT/4x1/ROW_MAJOR/input+output|repeat_dims=[1, 1, 1, 2]|bfloat16|row_major]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_demotion[[1, 2, 256, 128]@HEIGHT/8x1/ROW_MAJOR/input|memory_config=BufferType.L1&repeat_dims=[2, 1, 1, 1]|float32|row_major]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_demotion[[1, 2, 256, 128]@HEIGHT/8x1/ROW_MAJOR/input|memory_config=BufferType.L1&repeat_dims=[2, 1, 1, 1]|bfloat16|row_major]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_shard_row_read_hotspot[[1,2]-CoreGrid(y=8,x=1)-l1-bfloat16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_shard_row_read_hotspot[[1,2]-CoreGrid(y=8,x=1)-l1-float32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_shard_row_read_hotspot[[1,2]-CoreGrid(y=1,x=8)-l1-bfloat16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_shard_row_read_hotspot[[1,2]-CoreGrid(y=1,x=8)-l1-float32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_shard_row_read_hotspot[[1,5]-CoreGrid(y=1,x=8)-l1-bfloat16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_shard_row_read_hotspot[[1,5]-CoreGrid(y=1,x=8)-l1-float32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_shard_row_read_hotspot[[1,1]-CoreGrid(y=1,x=4)-l1-bfloat16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_shard_row_read_hotspot[[1,1]-CoreGrid(y=1,x=4)-l1-float32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_shard_row_read_hotspot[[1,2]-CoreGrid(y=1,x=8)-dram-bfloat16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_shard_row_read_hotspot[[1,2]-CoreGrid(y=1,x=8)-dram-float32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_shard_row_read_hotspot[[1,2]-CoreGrid(y=1,x=4)-dram-bfloat16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_shard_row_read_hotspot[[1,2]-CoreGrid(y=1,x=4)-dram-float32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_native_tile_sharded[shape=(1, 1, 128, 64)-repeat_shape=(1, 1, 1, 2)-input_factory=<lambda>-output_factory=_interleaved-id_suffix=tile_height_last_dim]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_native_tile_sharded[shape=(1, 1, 128, 64)-repeat_shape=(1, 1, 1, 2)-input_factory=<lambda>-output_factory=<lambda>-id_suffix=tile_height_to_height_explicit]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_native_rm_height_sharded[shape=(4, 32)-repeat_shape=(1, 2)-id_suffix=rm_height_last_dim]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_native_rm_height_sharded[shape=(4, 32)-repeat_shape=(2, 1)-id_suffix=rm_height_upper_dim]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_sharded_to_derived_spec[rm_height_to_height]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_sharded_to_derived_spec[tile_subtile_height_to_height]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_all_ones_shortcut[tile_height_sharded]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_all_ones_shortcut[rm_height_sharded]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_all_ones_shortcut_sharded_output[height_to_width_nospec]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_all_ones_shortcut_sharded_output[height_rank_expand]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_all_ones_shortcut_nd_sharded_output[nd_to_nd]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_sharded_output[nd_to_nd_last_dim]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_tile_universal_io_matrix[height_to_height_nospec-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_tile_universal_io_matrix[height_to_height_nospec-f32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_rm_universal_io_matrix[height_to_interleaved-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_rm_universal_io_matrix[height_to_interleaved-f32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_higher_rank[rank5_height_sharded]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_default_memory_config[height_default_mc]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_sharded_in_sharded_out_nospec[height_in_height_out_nospec]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_native_col_major_height_sharded_to_sharded_nospec
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_dtype_coverage[f32_tile_height_sharded]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_zero_reps[tile_height_sharded_zero_C]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_composite_edge_cases[shape=(1, 1, 128, 64)-repeat_shape=(1, 1, 1, 2)-in_mc_fn=<lambda>-out_mc_fn=<lambda>-path_id=sharded_mismatched_grids]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_composite_edge_cases[shape=(1, 3, 32, 32)-repeat_shape=(1, 2, 1, 1)-in_mc_fn=<lambda>-out_mc_fn=<lambda>-path_id=higher_dim_not_locally_contained]
- ... 1 more of the same kind

## 17 tests: ValueError: gen_repeat: input must be interleaved in DRAM or L1, got TensorMemoryLayout.WIDTH_SHARDED in BufferType.L1

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_demotion[[1, 2, 64, 128]@WIDTH/4x1/ROW_MAJOR/input|memory_config=BufferType.DRAM&repeat_dims=[2, 1, 1, 1]|bfloat16|row_major]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_demotion[[1, 2, 64, 128]@WIDTH/4x1/ROW_MAJOR/input|memory_config=BufferType.DRAM&repeat_dims=[2, 1, 1, 1]|float32|row_major]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_demotion[[1, 2, 64, 128]@WIDTH/4x1/ROW_MAJOR/input|memory_config=BufferType.L1&repeat_dims=[2, 1, 1, 1]|bfloat16|row_major]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_demotion[[1, 2, 64, 128]@WIDTH/4x1/ROW_MAJOR/input|memory_config=BufferType.L1&repeat_dims=[2, 1, 1, 1]|float32|row_major]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_demotion[[1, 2, 64, 128]@WIDTH/4x1/ROW_MAJOR/input+output|repeat_dims=[2, 1, 1, 1]|bfloat16|row_major]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_demotion[[1, 2, 64, 128]@WIDTH/4x1/ROW_MAJOR/input+output|repeat_dims=[2, 1, 1, 1]|float32|row_major]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_repeat_codegen_routing.py::test_repeat_codegen_win_routes_to_codegen[[1, 2, 64, 128]x[2, 2, 1, 1]-DataType.FLOAT32-Layout.ROW_MAJOR-WIDTH_SHARDED]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_native_tile_sharded[shape=(1, 1, 64, 128)-repeat_shape=(2, 1, 1, 1)-input_factory=<lambda>-output_factory=_interleaved-id_suffix=tile_width_upper_dim]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_rm_block_width_last_dim_composite[shape=(4, 64)-repeat_shape=(1, 2)-input_factory=<lambda>-output_factory=_interleaved-id_suffix=rm_width_last_dim_to_interleaved]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_sharded_to_derived_spec[tile_width_to_width]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_rm_sharded_to_sharded[width_to_width]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_rm_width_sharded_last_dim_non_page_aligned_offset[ld56_r3_c2]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_rm_width_sharded_last_dim_non_page_aligned_offset[ld24_r6_c2]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_tile_universal_io_matrix[width_to_height-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_tile_universal_io_matrix[width_to_height-f32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_default_memory_config[width_default_mc]
- tests/ttnn/unit_tests/operations/data_movement/test_repeat.py::test_repeat_rm_width_sharded_subaligned_shard_rows

## 18 tests: ValueError: gen_repeat: input must be interleaved in DRAM or L1, got TensorMemoryLayout.BLOCK_SHARDED in BufferType.L1

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_native_tile_sharded[shape=(1, 1, 64, 64)-repeat_shape=(1, 1, 2, 1)-input_factory=<lambda>-output_factory=_interleaved-id_suffix=tile_block_h_dim]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_rm_block_width_last_dim_composite[shape=(4, 64)-repeat_shape=(1, 2)-input_factory=<lambda>-output_factory=_interleaved-id_suffix=rm_block_last_dim_to_interleaved]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_composite_fallback[shape=(4, 64)-repeat_shape=(2, 1)-input_factory=<lambda>-output_factory=_interleaved-id_suffix=rm_block_upper_dim_composite]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_composite_fallback[shape=(1, 1, 64, 64)-repeat_shape=(2, 1, 2, 1)-input_factory=<lambda>-output_factory=_interleaved-id_suffix=tile_multi_dim_composite]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_rm_sharded_to_sharded[block_to_block]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_tile_universal_io_matrix[block_to_interleaved-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_tile_universal_io_matrix[block_to_interleaved-f32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_tile_universal_io_matrix[block_default_output-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_tile_universal_io_matrix[block_default_output-f32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_rm_universal_io_matrix[block_to_interleaved-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_rm_universal_io_matrix[block_to_interleaved-f32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_explicit_grid_edge_cases[tile_block_3x2_irregular_H]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_explicit_grid_edge_cases[tile_block_uneven_h96]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_sharded_in_sharded_out_nospec[block_in_block_out_nospec]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_sharded_in_sharded_out_nospec[uneven_block_in_height_out_nospec]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_sharded_in_sharded_out_nospec[col_major_block_in_block_out_nospec]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_sharded_in_sharded_out_nospec[col_major_block_in_height_out_nospec]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_composite_edge_cases[shape=(1, 1, 64, 64)-repeat_shape=(2, 2, 1, 1)-in_mc_fn=<lambda>-out_mc_fn=<lambda>-path_id=composite_with_user_spec]

## 8 tests: ValueError: gen_repeat: memory_config must be interleaved in DRAM or L1, got TensorMemoryLayout.HEIGHT_SHARDED in BufferType.L1

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_interleaved_to_sharded_nospec[tile_H]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_all_ones_shortcut_sharded_output[interleaved_to_height_nospec]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_tile_universal_io_matrix[interleaved_to_height-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_tile_universal_io_matrix[interleaved_to_height-f32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_optional_output_sharded_i2s
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_optional_output_mismatched_shard_spec_raises
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_specless_sharded_output_grid_shrinks_height
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_specless_rm_height_shard_direct_path

## 8 tests: ValueError: gen_repeat: memory_config must be interleaved in DRAM or L1, got TensorMemoryLayout.WIDTH_SHARDED in BufferType.L1

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_interleaved_to_sharded_nospec[tile_W]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_interleaved_to_sharded_nospec[rm_W]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_sharded_preallocated_output[with_tensor_memory_config-fits_2d]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_memory_config_allocation_mode_mismatch_raises[request_source=tensor_derived]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_rm_universal_io_matrix[interleaved_to_width-bf16]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_rm_universal_io_matrix[interleaved_to_width-f32]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_specless_sharded_output_grid_shrinks_width
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_specless_rm_width_shard_l1_alignment_retry

## 5 tests: ValueError: gen_repeat: memory_config must be interleaved in DRAM or L1, got TensorMemoryLayout.BLOCK_SHARDED in BufferType.L1

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_interleaved_to_sharded_nospec[tile_B]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_interleaved_to_sharded_nospec[rm_B]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_interleaved_to_sharded_nospec[rm_B_C_repeat]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_specless_sharded_output_grid_shrinks_block
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_specless_rm_block_shard_tile_fallback

## 1 tests: ValueError: gen_repeat: input must be interleaved in DRAM or L1, got TensorMemoryLayout.HEIGHT_SHARDED in BufferType.DRAM

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_dram_sharded_to_interleaved

## 10 tests: ValueError: gen_repeat: memory_config must be interleaved in DRAM or L1, got TensorMemoryLayout.ND_SHARDED in BufferType.L1

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_all_ones_shortcut_nd_sharded_output[interleaved_to_nd]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_sharded_output[interleaved_to_nd_last_dim]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_sharded_output[interleaved_to_nd_height]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_sharded_output[interleaved_to_nd_round_robin]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_sharded_output[rm_interleaved_to_nd]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_sharded_preallocated_output[with_memory_config-fits_2d]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_sharded_preallocated_output[with_memory_config-round_robin]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_sharded_preallocated_output[with_tensor_memory_config-round_robin]
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_memory_config_conflicts_with_preallocated_output_raises
- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_memory_config_allocation_mode_mismatch_raises[request_source=nd_config]

## 1 tests: ValueError: gen_repeat: memory_config must be interleaved in DRAM or L1, got TensorMemoryLayout.ND_SHARDED in BufferType.DRAM

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_sharded_output[interleaved_to_nd_dram]

## 1 tests: ValueError: gen_repeat: optional_output_tensor must be interleaved in DRAM or L1, got TensorMemoryLayout.WIDTH_SHARDED in BufferType.L1

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_sharded_preallocated_output[prealloc_only-fits_2d]

## 1 tests: ValueError: gen_repeat: optional_output_tensor must be interleaved in DRAM or L1, got TensorMemoryLayout.ND_SHARDED in BufferType.L1

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_nd_sharded_preallocated_output[prealloc_only-round_robin]

## 1 tests: Failed: DID NOT RAISE <class 'RuntimeError'>

- tests/ttnn/nightly/unit_tests/operations/data_movement/test_universal_input_tm_repeat.py::test_repeat_optional_output_aliases_input_raises

## 1 tests: Failed: could not read the dtype/layout table from the <function _make.<locals>.wrapper at 0x7f0cbf796b00> docstring: 'NoneType' object has no attribute 'index'

- tests/ttnn/unit_tests/operations/data_movement/test_repeat.py::test_repeat_docstring_supported_inputs[docstring-unreadable-docstring-unreadable]
