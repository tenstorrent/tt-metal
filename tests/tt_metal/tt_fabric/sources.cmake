# Source files for tt_metal tt_fabric tests
# Module owners should update this file when adding/removing/renaming source files

set(UNIT_TESTS_FABRIC_SRC
    common/utils.cpp
    common/mock_psd_builder.cpp
    common/fabric_worker_kernel_helpers.cpp
    common/fabric_command_interface.cpp
    common/channel_trimming_test_utils.cpp
    fabric_router/test_routing_tables.cpp
    fabric_router/test_pipeline_builder.cpp
    fabric_router/test_mesh_graph_descriptor.cpp
    fabric_router/test_express_ring_topology.cpp
    fabric_router/test_2d_route_codec.cpp
    fabric_router/test_axis_topology_sweep.cpp
    fabric_router/test_mcast_reverse_tree.cpp
    fabric_router/test_inter_domain_mesh.cpp
    fabric_router/test_physical_grouping_descriptor.cpp
    fabric_router/test_topology_mapper.cpp
    fabric_router/test_topology_mapper_utils.cpp
    fabric_router/test_topology_solver.cpp
    fabric_router/test_topology_sat_encoder.cpp
    fabric_router/test_custom_routing_tables.cpp
    fabric_router/test_multi_host.cpp
    fabric_router/test_fec_decoder_bypass.cpp
    fabric_router/test_connection_registry.cpp
    fabric_router/test_express_connection_wiring.cpp
    fabric_router/test_protected_domain_effects.cpp
    fabric_router/test_fabric_edge_capability.cpp
    fabric_router/test_master_router_selection.cpp
    fabric_router/test_direction_slot_bijection.cpp
    fabric_router/test_router_wiring_rules.cpp
    fabric_router/test_router_turn_set.cpp
    fabric_router/test_injection_policies.cpp
    fabric_router/test_stream_assignment.cpp
    fabric_router/test_fabric_topology_helpers.cpp
    fabric_router/test_fabric_opt_level.cpp
    fabric_router/test_channel_trimming_capture.cpp
    fabric_router/test_channel_trimming_replay.cpp
    fabric_router/test_static_sized_channels_allocator.cpp
    fabric_router/test_named_compile_time_args.cpp
    fabric_router/test_router_channel_layouts.cpp
    fabric_router/test_fabric_host_sync.cpp
    fabric_router/test_router_layouts_mock.cpp
    fabric_router/test_fabric_slot_and_trid_allocators.cpp
    disaggregation/test_kv_chunk_address_table_protobuf.cpp
    fabric_data_movement/test_basic_fabric_apis.cpp
    fabric_data_movement/test_basic_1d_fabric.cpp
    fabric_data_movement/test_mesh_multicast_source_inject.cpp
    fabric_data_movement/test_sparse_mcast_perpage.cpp
    fabric_data_movement/test_basic_fabric_mux.cpp
    fabric_data_movement/test_basic_fabric_mux_v2.cpp
    fabric_data_movement/test_host_rdma.cpp
    fabric_data_movement/test_host_rdma_completions.cpp
    fabric_data_movement/test_host_rdma_services.cpp
    fabric_data_movement/test_fabric_traffic_generator_kernel.cpp
    fabric_data_movement/test_global_semaphore_fabric.cpp
    fabric_data_movement/test_fabric_atomic_flush_ordering.cpp
    fabric_data_movement/test_metal2_fabric_connection.cpp
    fabric_data_movement/test_metal2_mesh_socket.cpp
    fabric_data_movement/test_fabric_connection_rt_args.cpp
    fabric_router/test_physical_descriptor_builder.cpp
    fabric_router/test_control_plane_link_health.cpp
    fabric_router/test_fsd_host_filter.cpp
    fabric_router/test_physical_node_id.cpp
    fabric_router/test_physical_system_descriptor_diff.cpp
    fabric_router/test_link_health.cpp
    graph/test_logical_graph_lowering.cpp
    graph/test_graph_fabric_mock_compile.cpp
    inter_domain/test_domain_protocol.cpp
    inter_domain/test_inter_domain.cpp
)

# The fabric visualizer's common code's tests: no device and no tt_metal.
set(FABRIC_VISUALIZER_COMMON_UNIT_TESTS_SRC
    fabric_visualizer/common/unit/test_describe.cpp
    fabric_visualizer/common/unit/test_names.cpp
    fabric_visualizer/common/unit/test_serialize.cpp
)

# The fabric manifest's device-free tests, in their own binary.
set(FABRIC_MANIFEST_UNIT_TESTS_SRC
    fabric_visualizer/manifest/support/manifest_checks.cpp
    fabric_visualizer/manifest/support/manifest_test_facts.cpp
    fabric_visualizer/manifest/unit/test_model.cpp
    fabric_visualizer/manifest/unit/test_names.cpp
    fabric_visualizer/manifest/unit/test_padding.cpp
    fabric_visualizer/manifest/unit/test_describe_chip.cpp
    fabric_visualizer/manifest/unit/test_reader.cpp
    fabric_visualizer/manifest/unit/test_regions.cpp
    fabric_visualizer/manifest/unit/test_round_trip.cpp
    fabric_visualizer/manifest/unit/test_router_args.cpp
    fabric_visualizer/manifest/unit/test_serialize.cpp
    fabric_visualizer/manifest/unit/test_type_registry.cpp
    fabric_visualizer/manifest/unit/test_validators.cpp
)

# Fabric capture's device-free tests, in their own binary.
set(FABRIC_CAPTURE_UNIT_TESTS_SRC
    fabric_visualizer/capture/unit/test_fabric_capture_files.cpp
    fabric_visualizer/capture/unit/test_fabric_capture_record.cpp
    fabric_visualizer/capture/unit/test_fabric_capture_targets.cpp
)

# Fabric decode's device-free tests, in their own binary.
set(FABRIC_DECODE_UNIT_TESTS_SRC
    fabric_visualizer/manifest/support/manifest_test_facts.cpp
    fabric_visualizer/decode/unit/test_decode_interpret.cpp
    fabric_visualizer/decode/unit/test_decode_mesh_geometry.cpp
    fabric_visualizer/decode/unit/test_decode_read.cpp
    fabric_visualizer/decode/unit/test_decode_slot_states.cpp
    fabric_visualizer/decode/unit/test_decode_stream_registers.cpp
)

# The fabric visualizer's device fixtures: each brings up fabric once per config and runs every component's checks.
set(FABRIC_VISUALIZER_DEVICE_TESTS_SRC
    fabric_visualizer/fixture/visualizer_fixture.cpp
    fabric_visualizer/fixture/test_visualizer_fixtures.cpp
    fabric_visualizer/manifest/device/manifest_live_checks.cpp
    fabric_visualizer/manifest/support/manifest_checks.cpp
    fabric_visualizer/capture/device/capture_live_checks.cpp
)

if(TT_UMD_BUILD_GRENDEL_JTAG)
    list(
        APPEND
        UNIT_TESTS_FABRIC_SRC
        keraunos/co_launched_line.cpp
        keraunos/test_keraunos_co_launched_workers.cpp
        keraunos/test_keraunos_eth_semaphore.cpp
        keraunos/vcluster/manifest.cpp
        keraunos/vcluster/descriptors.cpp
        keraunos/vcluster/test_vcluster_manifest.cpp
        keraunos/vcluster/test_vcluster_descriptors.cpp
        keraunos/vcluster/test_vcluster_line.cpp
        keraunos/vcluster/test_vcluster_metal_desc.cpp
    )
endif()

set(UNIT_TESTS_PHYSICAL_DISCOVERY_SRC physical_discovery/test_physical_system_descriptor.cpp)

set(TEST_SYSTEM_HEALTH_SMOKE_SOURCES system_health/test_system_health.cpp)

set(TEST_FABRIC_SMOKE_SOURCES fabric_data_movement/test_basic_fabric_smoke.cpp)
