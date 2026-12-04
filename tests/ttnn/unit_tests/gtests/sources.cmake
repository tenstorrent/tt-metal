# Source files for ttnn unit tests
# Module owners should update this file when adding/removing/renaming source files

set(UNIT_TESTS_TTNN_SMOKE_SOURCES
    test_reflect.cpp
    sdpa/test_ring_joint_ksplit.cpp
    sdpa/test_ring_mla_packing_plan.cpp
    sdpa/test_sliding_window_work_plan.cpp
    test_to_and_from_json.cpp
    test_sliding_window_infra.cpp
    test_async_runtime.cpp
    conv/test_conv2d.cpp
    test_multi_cq_multi_dev.cpp
    test_multiprod_queue.cpp
    test_command_queue_id_stack.cpp
    test_command_queue_selection.cpp
)

set(UNIT_TESTS_TTNN_BASIC_SOURCES
    test_add.cpp
    test_scalar_lhs_binary.cpp
    test_add_int.cpp
    test_mul_int.cpp
    test_bitwise_scalar_overloads.cpp
    test_broadcast_to.cpp
    test_command_list.cpp
    test_command_list_tensor_prefetcher.cpp
    test_tensor_prefetcher_dispatch_engine.cpp
    test_convert_to_hwc_gather.cpp
    test_eltwise.cpp
    test_gelu_bw_ulp.cpp
    test_gelu_bw_main_ulp.cpp
    test_generic_op.cpp
    test_generic_op_hashing.cpp
    test_generic_op_program_spec.cpp
    test_per_device_program_merge.cpp
    test_spec_per_device_run_args.cpp
    test_spec_global_semaphores.cpp
    test_graph_add.cpp
    test_graph_basic.cpp
    test_levelized_graph.cpp
    test_graph_capture_arguments_transpose.cpp
    test_graph_capture_arguments_untilize_with_unpadding.cpp
    test_graph_query_op_constraints.cpp
    test_graph_query_op_runtime.cpp
    test_launch_operation.cpp
    test_layernorm_stats_selector.cpp
    test_moreh_mean_backward.cpp
    test_moreh_sum_backward.cpp
    test_matmul.cpp
    test_matmul_dram_sharded_placement.cpp
    test_gbdt_model.cpp
    test_matmul_model_candidates.cpp
    test_matmul_model_features.cpp
    test_matmul_model_selector.cpp
    test_sparse_matmul_fp32.cpp
    test_normalization.cpp
    test_noc_bw_perf_model.cpp
    test_op_performance_model.cpp
    test_program_cache_l1.cpp
    test_reduction.cpp
    test_relational_int.cpp
    test_relational_uint.cpp
    test_rsub_int.cpp
    test_interleaved_to_sharded_partial_dram_output.cpp
    test_sort_prim_validation.cpp
    test_codegen_gates_unallocated.cpp
    test_sub_int.cpp
    test_gelu_fw_ulp.cpp
    test_tanh_bw_ulp.cpp
    test_tanh_fw_ulp.cpp
    test_pack_scalar_into_uint32.cpp
    test_work_split_tilize.cpp
    test_runtime_length.cpp
    test_hash_without_rows.cpp
    test_unary_program_hash.cpp
    test_unary_dram_read_plan.cpp
    test_stale_program_hash.cpp
)

set(UNIT_TESTS_TTNN_KERNEL_LIB_SOURCES
    test_mcast_descriptor.cpp
    test_mcast_host_api.cpp
    test_mcast_program.cpp
    test_mcast_program_spec.cpp
    test_mcast_validation_lifecycle.cpp
    test_mcast_wire_topology.cpp
)

set(UNIT_TESTS_TTNN_CCL_SOURCES
    ccl/test_ccl_commands.cpp
    ccl/test_ccl_helpers.cpp
    ccl/test_ccl_llama_rs_signaler.cpp
    ccl/test_ccl_reduce_scatter_host_helpers.cpp
    ccl/test_moe_compute_host_helpers.cpp
    ccl/test_ccl_tensor_slicers.cpp
    ccl/test_erisc_data_mover_with_workers.cpp
    ccl/test_fabric_erisc_data_mover_loopback_with_workers.cpp
    ccl/test_fabric_mux_connection_args.cpp
    ccl/test_sharded_address_generators.cpp
    ccl/test_sharded_address_generators_new.cpp
)

set(UNIT_TESTS_TTNN_CCL_OPS_SOURCES
    ccl/test_persistent_fabric_ccl_ops.cpp
    ccl/test_send_recv_ops.cpp
    sdpa/test_ring_joint_sdpa_programs.cpp
)

set(UNIT_TESTS_TTNN_CCL_MULTI_TENSOR_SOURCES ccl/test_multi_tensor_ccl.cpp)

set(UNIT_TESTS_TTNN_ACCESSOR_SOURCES
    accessor/common.cpp
    accessor/test_accessor_benchmarks.cpp
    accessor/test_tensor_accessor.cpp
    accessor/test_tensor_accessor_on_device.cpp
    accessor/test_tensor_accessor_strided_dfb.cpp
)

set(UNIT_TESTS_TTNN_TENSOR_SOURCES
    tensor/test_create_tensor_multi_device.cpp
    tensor/test_h2d_stream_service.cpp
    tensor/test_d2h_stream_service.cpp
    tensor/test_d2d_stream_service.cpp
    tensor/test_stream_pipeline.cpp
    tensor/test_device_storage_ownership.cpp
    tensor/test_tensor_deallocation.cpp
    tensor/test_distributed_tensor.cpp
    tensor/test_tensor_topology.cpp
    tensor/test_mesh_tensor.cpp
    tensor/test_partition.cpp
    tensor/test_tensor_nd_sharding.cpp
    tensor/test_tensor_serialization.cpp
    tensor/test_tensor_utils.cpp
    tensor/test_random.cpp
    tensor/test_unit_mesh_utils.cpp
    tensor/test_xtensor_adapter.cpp
    tensor/test_unchecked_reinterpret_layout.cpp
    tensor/test_xtensor_conversion.cpp
)

set(TEST_CCL_MULTI_CQ_MULTI_DEVICE_SOURCES multi_thread/test_ccl_multi_cq_multi_device.cpp)

set(UNIT_TESTS_TTNN_EMITC_SOURCES emitc/test_sanity.cpp)

# The replay half of the command-list ladder. It is built as a library that does not link TTNN.
set(COMMAND_LIST_LADDER_REPLAY_SOURCES
    command_list_ladder/seam.cpp
    command_list_ladder/replay_metal.cpp
    command_list_ladder/replay_ttnn.cpp
)

set(UNIT_TESTS_TTNN_COMMAND_LIST_LADDER_SOURCES
    command_list_ladder/metal_programs.cpp
    command_list_ladder/record_metal.cpp
    command_list_ladder/test_ladder.cpp
    command_list_ladder/ttnn_list.cpp
    command_list_ladder/ladder_copy_op.cpp
    command_list_ladder/record_ttnn.cpp
    command_list_ladder/test_ladder_ttnn.cpp
    command_list_ladder/resnet50_cpp.cpp
    command_list_ladder/test_resnet50_port.cpp
    command_list_ladder/record_resnet.cpp
    command_list_ladder/test_ladder_resnet.cpp
)

set(UNIT_TESTS_TTNN_MOCK_ALLOCATOR_SOURCES
    test_query_op_constraints_mock_device.cpp
    test_matmul_model_mock_device.cpp
)
