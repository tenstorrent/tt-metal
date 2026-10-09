# Source files for tt_metal api tests
# Module owners should update this file when adding/removing/renaming source files

set(UNIT_TESTS_API_SOURCES
    allocator/test_free_list_opt_allocator.cpp
    allocator/test_l1_banking_allocator.cpp
    allocator/test_overlapped_bank_manager.cpp
    allocator/test_per_core_bank_manager.cpp
    circular_buffer/test_CircularBuffer_allocation.cpp
    circular_buffer/test_CircularBuffer_creation.cpp
    circular_buffer/test_CircularBuffer_non_blocking.cpp
    circular_buffer/test_CircularBuffer_wrapping.cpp
    core_coord/test_CoreRange_adjacent.cpp
    core_coord/test_CoreRange_contains.cpp
    core_coord/test_CoreRange_hash.cpp
    core_coord/test_CoreRange_intersects.cpp
    core_coord/test_CoreRange_iterator.cpp
    core_coord/test_CoreRange_merge.cpp
    core_coord/test_CoreRangeSet_construct.cpp
    core_coord/test_CoreRangeSet_contains.cpp
    core_coord/test_CoreRangeSet_intersects.cpp
    core_coord/test_CoreRangeSet_merge.cpp
    dataflow_buffer/test_alias_dataflow_buffer.cpp
    dataflow_buffer/test_dataflow_buffer_apis.cpp
    dataflow_buffer/test_dataflow_buffer_base.cpp
    dataflow_buffer/test_dataflow_buffer_multinode.cpp
    dataflow_buffer/test_dataflow_buffer_intra.cpp
    dataflow_buffer/test_dataflow_buffer_edge_cases.cpp
    dataflow_buffer/test_dataflow_buffer_overrides.cpp
    dataflow_buffer/test_dataflow_buffer_configs.cpp
    dataflow_buffer/test_dataflow_buffer_disjoint_slots.cpp
    dataflow_buffer/test_borrowed_memory_dataflow_buffer.cpp
    dataflow_buffer/test_experiment_1.cpp
    dataflow_buffer/test_experiment_2.cpp
    dataflow_buffer/test_experiment_3.cpp
    dataflow_buffer/test_experiment_4.cpp
    dataflow_buffer/test_experiment_5.cpp
    dataflow_buffer/test_experiment_6.cpp
    distribution_spec/test_buffer_distribution_spec.cpp
    test_kernel_thread_sync.cpp
    test_banked.cpp
    test_bit_utils.cpp
    test_math.cpp
    test_filesystem_utils.cpp
    test_simulator_target_devices.cpp
    test_tt_memory.cpp
    test_graph_tracking.cpp
    test_cb_statistics.cpp
    test_buffer_region.cpp
    test_compile_time_args.cpp
    test_compile_defines.cpp
    test_compiler_include_paths.cpp
    test_direct.cpp
    test_dram_kernels.cpp
    test_dram_sender_global_cb.cpp
    test_dram_subchannel_helper.cpp
    test_dram_to_l1_multicast.cpp
    test_dram.cpp
    test_global_circular_buffers.cpp
    test_cross_node_dfb.cpp
    test_prefetcher_pipe.cpp
    test_prefetcher_pipe_dram_sender.cpp
    test_global_semaphores.cpp
    test_host_buffer.cpp
    test_kernel_compile_cache.cpp
    test_kernel_creation.cpp
    test_offline_kernel_compile.cpp
    test_memory_pin.cpp
    test_noc.cpp
    test_pinned_memory.cpp
    test_blaze_named_args_hashing.cpp
    test_blaze_named_runtime_args.cpp
    test_runtime_args.cpp
    test_semaphores.cpp
    test_shape_base.cpp
    test_shape.cpp
    test_shard_grid_validation.cpp
    test_sharded_l1_buffer.cpp
    test_simple_dram_buffer.cpp
    test_tensor_accessor_default_page_size.cpp
    test_simple_l1_buffer.cpp
    test_soc_descriptor.cpp
    test_stream_scratch_register.cpp
    test_tile.cpp
    test_tilize_untilize.cpp
    test_worker_config_buffer.cpp
    test_blockfloat_common.cpp
    test_mx_common.cpp
    test_descriptor_patching.cpp
    test_duplicate_kernel.cpp
    test_core_local_mem_api.cpp
    test_scoped_lock_cache.cpp
    test_zero_memory_api.cpp
    disaggregation/test_kv_chunk_address_table.cpp
    disaggregation/test_kv_chunk_table_cache.cpp
)

# Metal 2.0 Host API tests. Their source list lives in metal2_host_api/sources.cmake.
include(${CMAKE_CURRENT_LIST_DIR}/metal2_host_api/sources.cmake)

# tt-emule ASAN sanitizer tests. Their source list is emule-team-owned (see
# CODEOWNERS for tests/tt_metal/tt_metal/api/emule/) and lives in that dir's
# sources.cmake, so adding a new emule api test needs only an emule review — not an
# infra review of this shared file. They build/pass only under the emule backend, so
# they're gated here and stay out of the non-emule unit_tests_api binary.
if(TT_METAL_USE_EMULE)
    include(${CMAKE_CURRENT_LIST_DIR}/emule/sources.cmake)
endif()

# Runtime tensor tests build into their own executable (unit_tests_tensor),
# mirroring unit_tests_ttnn_tensor, so they stay out of the tt-metalium smoke binary.
set(UNIT_TESTS_API_TENSOR_SOURCES
    tensor/common_tensor_test_utils.cpp
    tensor/test_tensor_sharding.cpp
    tensor/test_host_tensor.cpp
    tensor/test_host_tensor_to_layout.cpp
    tensor/test_host_tensor_to_dtype.cpp
    tensor/test_host_tensor_spec_preservation.cpp
    tensor/test_host_tensor_to_tensor_spec.cpp
    tensor/test_mesh_tensor.cpp
    tensor/test_tensor_types.cpp
    tensor/test_tensor_layout.cpp
    tensor/test_create_tensor.cpp
    tensor/test_create_tensor_with_layout.cpp
    tensor/test_tensor_nd_sharding.cpp
    tensor/test_vector_conversion.cpp
)
