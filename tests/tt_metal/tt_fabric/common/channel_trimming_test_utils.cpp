// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "channel_trimming_test_utils.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/fabric/fabric.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "impl/dispatch/slow_dispatch.hpp"
#include "impl/context/metal_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"

#include "fabric_fixture.hpp"

namespace tt::tt_fabric::fabric_router_tests {

namespace {

// Packet data helpers shared by the sender and the receiver: the last word of every 16B packet word carries a value
// that counts up from a PRNG seed.
#define UNICAST_TRAFFIC_PACKET_DATA_HELPERS                                                              \
    "inline uint32_t prng_next(uint32_t n) {\n"                                                          \
    "    uint32_t x = n;\n"                                                                              \
    "    x ^= x << 13;\n"                                                                                \
    "    x ^= x >> 17;\n"                                                                                \
    "    x ^= x << 5;\n"                                                                                 \
    "    return x;\n"                                                                                    \
    "}\n"                                                                                                \
    "constexpr uint32_t kPacketWordStrideWords = tt::tt_fabric::PACKET_WORD_SIZE_BYTES / sizeof(uint32_t);\n"

// Sends num_packets packets of packet_payload_size_bytes over the fabric connection bound as fabric::to_receiver, to
// consecutive addresses from target_address on core (noc_x, noc_y) of the destination chip; then writes its status.
constexpr const char* kUnicastSenderSource = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "hostdev/fabric_edm_packet_header.hpp"
)" UNICAST_TRAFFIC_PACKET_DATA_HELPERS R"(
void kernel_main() {
    tt_l1_ptr uint32_t* const test_results = reinterpret_cast<tt_l1_ptr uint32_t*>(get_arg(args::test_results_addr));
    const uint32_t test_results_size_bytes = get_arg(args::test_results_size_bytes);
    uint32_t target_address = get_arg(args::target_address);
    const uint32_t source_l1_buffer_address = get_arg(args::source_l1_buffer_address);
    const uint32_t packet_payload_size_bytes = get_arg(args::packet_payload_size_bytes);
    const uint32_t num_packets = get_arg(args::num_packets);
    uint32_t time_seed = get_arg(args::time_seed);
    const uint32_t noc_x = get_arg(args::noc_x);
    const uint32_t noc_y = get_arg(args::noc_y);

    auto connection = tt::tt_fabric::WorkerToFabricEdmSender::build_from_binding(fabric::to_receiver);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* packet_header = PacketHeaderPool::allocate_header();
    zero_l1_buf((uint32_t*)packet_header, sizeof(PACKET_HEADER_TYPE));
    connection.open();
#if defined(FABRIC_2D)
    fabric_set_unicast_route(
        (HybridMeshPacketHeader*)packet_header, get_arg(args::dst_dev_id), get_arg(args::dst_mesh_id));
#else
    fabric_set_unicast_route<false>((LowLatencyPacketHeader*)packet_header, get_arg(args::num_hops));
#endif

    zero_l1_buf(test_results, test_results_size_bytes);
    test_results[TT_FABRIC_STATUS_INDEX] = TT_FABRIC_STATUS_STARTED;

    for (uint32_t i = 0; i < num_packets; i++) {
        time_seed = prng_next(time_seed);
        packet_header->to_noc_unicast_write(
            tt::tt_fabric::NocUnicastCommandHeader{get_noc_addr(noc_x, noc_y, target_address)},
            packet_payload_size_bytes);
        target_address += packet_payload_size_bytes;

        tt_l1_ptr uint32_t* addr =
            reinterpret_cast<tt_l1_ptr uint32_t*>(source_l1_buffer_address) + (kPacketWordStrideWords - 1);
        uint32_t value = time_seed;
        for (uint32_t w = 0; w < packet_payload_size_bytes / 16; w++) {
            *addr = value++;
            addr += kPacketWordStrideWords;
        }

        connection.wait_for_empty_write_slot();
        connection.send_payload_without_header_non_blocking_from_address(
            source_l1_buffer_address, packet_payload_size_bytes);
        connection.send_payload_blocking_from_address((uint32_t)packet_header, sizeof(PACKET_HEADER_TYPE));
    }

    connection.close();
    noc_async_write_barrier();
    test_results[TT_FABRIC_STATUS_INDEX] = TT_FABRIC_STATUS_PASS;
}
)";

// Waits for each of the num_packets packets that the sender writes from target_address, checks its data, and writes
// its status.
constexpr const char* kUnicastReceiverSource = R"(
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include "hostdevcommon/fabric_common.h"
)" UNICAST_TRAFFIC_PACKET_DATA_HELPERS R"(
void kernel_main() {
    tt_l1_ptr uint32_t* const test_results = reinterpret_cast<tt_l1_ptr uint32_t*>(get_arg(args::test_results_addr));
    const uint32_t test_results_size_bytes = get_arg(args::test_results_size_bytes);
    const uint32_t target_address = get_arg(args::target_address);
    const uint32_t packet_payload_size_bytes = get_arg(args::packet_payload_size_bytes);
    const uint32_t num_packets = get_arg(args::num_packets);
    uint32_t time_seed = get_arg(args::time_seed);

    zero_l1_buf(test_results, test_results_size_bytes);
    test_results[TT_FABRIC_STATUS_INDEX] = TT_FABRIC_STATUS_STARTED;

    const uint32_t num_words = packet_payload_size_bytes / 16;
    tt_l1_ptr uint32_t* start_addr = reinterpret_cast<tt_l1_ptr uint32_t*>(target_address);
    volatile tt_l1_ptr uint32_t* poll_addr =
        reinterpret_cast<tt_l1_ptr uint32_t*>(target_address + packet_payload_size_bytes - 4);
    bool match = true;
    for (uint32_t i = 0; i < num_packets && match; i++) {
        time_seed = prng_next(time_seed);
        const uint32_t last_val = time_seed + num_words - 1;
        WAYPOINT("FPW");
        while (last_val != *poll_addr) {
            invalidate_l1_cache();
        }
        WAYPOINT("FPD");
        invalidate_l1_cache();
        tt_l1_ptr uint32_t* addr = start_addr + (kPacketWordStrideWords - 1);
        for (uint32_t w = 0; w < num_words; w++) {
            if (*addr != time_seed + w) {
                match = false;
                break;
            }
            addr += kPacketWordStrideWords;
        }
        start_addr += packet_payload_size_bytes / 4;
        poll_addr += packet_payload_size_bytes / 4;
    }
    test_results[TT_FABRIC_STATUS_INDEX] = match ? TT_FABRIC_STATUS_PASS : TT_FABRIC_STATUS_DATA_MISMATCH;
}
)";

#undef UNICAST_TRAFFIC_PACKET_DATA_HELPERS

tt::tt_metal::KernelSpec MakeDataMovementKernel(const std::string& name, const char* source) {
    using namespace tt::tt_metal;
    return KernelSpec{
        .unique_id = KernelSpecName{name},
        .source = KernelSpec::SourceCode{source},
        .num_threads = 1,
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0},
            },
    };
}

// A workload on `device` that runs `kernel` alone on `core`, with common runtime args `args`.
tt::tt_metal::distributed::MeshWorkload MakeSingleKernelWorkload(
    tt::tt_metal::distributed::MeshDevice& device,
    tt::tt_metal::KernelSpec kernel,
    const tt::tt_metal::CoreCoord& core,
    const std::vector<std::pair<std::string, uint32_t>>& args,
    std::optional<tt::tt_metal::experimental::FabricConnectionsSpec> connection = std::nullopt) {
    using namespace tt::tt_metal;
    for (const auto& [name, _] : args) {
        kernel.runtime_arg_schema.common_runtime_arg_names.push_back(name);
    }
    ProgramSpec spec;
    spec.name = kernel.unique_id.get();
    spec.work_units = {WorkUnitSpec{.name = kernel.unique_id.get(), .kernels = {kernel.unique_id}, .target_nodes = core}};
    if (connection.has_value()) {
        kernel.advanced_options.fabric_connection_bindings = {tt::tt_metal::experimental::FabricConnectionBinding{
            .fabric_connections_spec_name = connection->unique_id, .accessor_name = connection->unique_id.get()}};
        spec.advanced_options.fabric_connections = {std::move(*connection)};
    }
    ProgramRunArgs run_args;
    ProgramRunArgs::KernelRunArgs kernel_args{.kernel = kernel.unique_id};
    for (const auto& [name, value] : args) {
        kernel_args.common_runtime_arg_values.insert({name, value});
    }
    run_args.kernel_run_args.push_back(std::move(kernel_args));
    spec.kernels = {std::move(kernel)};

    distributed::MeshWorkload workload(device, spec);
    workload.get_programs().begin()->second.set_program_run_args(run_args);
    return workload;
}

}  // namespace

UnicastTrafficResult run_unicast_traffic_bw_nodes(
    FabricNodeId src_fabric_node_id, FabricNodeId dst_fabric_node_id, uint32_t num_hops, uint32_t num_packets) {
    using tt::tt_metal::experimental::Fabric1DTargets;
    using tt::tt_metal::experimental::Fabric2DTargets;
    using tt::tt_metal::experimental::FabricConnectionsSpec;
    using tt::tt_metal::experimental::FabricConnectionsSpecName;

    tt::tt_metal::CoreCoord sender_logical_core = {0, 0};
    tt::tt_metal::CoreCoord receiver_logical_core = {1, 0};

    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();

    ChipId src_physical = control_plane.get_physical_chip_id_from_fabric_node_id(src_fabric_node_id);
    ChipId dst_physical = control_plane.get_physical_chip_id_from_fabric_node_id(dst_fabric_node_id);

    // The fabric connection goes to the first-hop neighbor, in the forwarding direction towards dst.
    // The sender kernel uses its num_hops/dst_chip_id runtime args to forward further.
    auto forwarding_dir_opt = control_plane.get_forwarding_direction(src_fabric_node_id, dst_fabric_node_id);
    if (!forwarding_dir_opt.has_value()) {
        return UnicastTrafficResult{{}, {}, FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 0), 0, true};
    }

    // The connection destination is the first-hop neighbor (which equals dst for 1-hop)
    FabricNodeId connection_dst = dst_fabric_node_id;
    if (num_hops > 1) {
        auto first_hop_neighbors = control_plane.get_intra_chip_neighbors(src_fabric_node_id, *forwarding_dir_opt);
        if (first_hop_neighbors.empty()) {
            return UnicastTrafficResult{{}, {}, FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 0), 0, true};
        }
        connection_dst = FabricNodeId(src_fabric_node_id.mesh_id, first_hop_neighbors[0]);
    }

    const auto& available_links = get_forwarding_link_indices(
        *BaseFabricFixture::devices_map_.at(src_physical), src_fabric_node_id, connection_dst);
    if (available_links.empty()) {
        return UnicastTrafficResult{{}, {}, FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 0), 0, true};
    }
    uint32_t link_idx = available_links[0];

    auto dir_eth_chans =
        control_plane.get_active_fabric_eth_channels_in_direction(src_fabric_node_id, *forwarding_dir_opt);
    chan_id_t edm_port = dir_eth_chans[link_idx];

    const auto& sender_device = BaseFabricFixture::devices_map_.at(src_physical);
    const auto& receiver_device = BaseFabricFixture::devices_map_.at(dst_physical);
    tt::tt_metal::CoreCoord receiver_virtual_core =
        receiver_device->worker_core_from_logical_core(receiver_logical_core);

    const auto topology = control_plane.get_fabric_context().get_fabric_topology();
    const bool is_2d_fabric = topology == Topology::Mesh || topology == Topology::Torus;

    auto worker_mem_map = BaseFabricFixture::generate_worker_mem_map(sender_device, topology);
    uint32_t time_seed = std::chrono::system_clock::now().time_since_epoch().count();

    // A 1D connection targets the forwarding direction; a 2D one targets the first-hop neighbor.
    FabricConnectionsSpec connection{
        .unique_id = FabricConnectionsSpecName{"to_receiver"},
        .targets = is_2d_fabric ? FabricConnectionsSpec::FabricTargets{Fabric2DTargets{connection_dst}}
                                : FabricConnectionsSpec::FabricTargets{Fabric1DTargets{*forwarding_dir_opt}},
        .links = {{sender_logical_core, link_idx}}};

    auto sender_workload = MakeSingleKernelWorkload(
        *sender_device,
        MakeDataMovementKernel("unicast_sender", kUnicastSenderSource),
        sender_logical_core,
        {{"test_results_addr", worker_mem_map.test_results_address},
         {"test_results_size_bytes", worker_mem_map.test_results_size_bytes},
         {"target_address", worker_mem_map.target_address},
         {"source_l1_buffer_address", worker_mem_map.source_l1_buffer_address},
         {"packet_payload_size_bytes", worker_mem_map.packet_payload_size_bytes},
         {"num_packets", num_packets},
         {"time_seed", time_seed},
         {"noc_x", static_cast<uint32_t>(receiver_virtual_core.x)},
         {"noc_y", static_cast<uint32_t>(receiver_virtual_core.y)},
         {"num_hops", num_hops},
         {"dst_dev_id", dst_fabric_node_id.chip_id},
         {"dst_mesh_id", *dst_fabric_node_id.mesh_id}},
        std::move(connection));

    auto receiver_workload = MakeSingleKernelWorkload(
        *receiver_device,
        MakeDataMovementKernel("unicast_receiver", kUnicastReceiverSource),
        receiver_logical_core,
        {{"test_results_addr", worker_mem_map.test_results_address},
         {"test_results_size_bytes", worker_mem_map.test_results_size_bytes},
         {"target_address", worker_mem_map.target_address},
         {"packet_payload_size_bytes", worker_mem_map.packet_payload_size_bytes},
         {"num_packets", num_packets},
         {"time_seed", time_seed}});

    // Launch the receiver, then the sender, and wait for both.
    tt::tt_metal::distributed::EnqueueMeshWorkload(receiver_device->mesh_command_queue(0), receiver_workload, false);
    tt::tt_metal::distributed::EnqueueMeshWorkload(sender_device->mesh_command_queue(0), sender_workload, false);
    tt::tt_metal::distributed::Finish(sender_device->mesh_command_queue(0));
    tt::tt_metal::distributed::Finish(receiver_device->mesh_command_queue(0));

    // Validate sender/receiver status
    std::vector<uint32_t> sender_status;
    std::vector<uint32_t> receiver_status;

    tt_metal::slow_dispatch::ReadFromL1(
        *sender_device,
        sender_logical_core,
        worker_mem_map.test_results_address,
        worker_mem_map.test_results_size_bytes,
        sender_status,
        CoreType::WORKER);

    tt_metal::slow_dispatch::ReadFromL1(
        *receiver_device,
        receiver_logical_core,
        worker_mem_map.test_results_address,
        worker_mem_map.test_results_size_bytes,
        receiver_status,
        CoreType::WORKER);

    EXPECT_EQ(sender_status[TT_FABRIC_STATUS_INDEX], TT_FABRIC_STATUS_PASS);
    EXPECT_EQ(receiver_status[TT_FABRIC_STATUS_INDEX], TT_FABRIC_STATUS_PASS);

    return UnicastTrafficResult{src_physical, dst_physical, src_fabric_node_id, dst_fabric_node_id, edm_port, false};
}

MeshPathResult find_1d_path_with_hops(uint32_t num_hops) {
    // Walk the 1D chain from chip 0 using get_forwarding_direction to determine
    // the actual forward direction at each hop. In 1D mode, get_forwarding_link_indices
    // returns links for ANY destination (all traffic goes "forward"), so we can't use
    // it to distinguish neighbors. Instead, we ask for the forwarding direction towards
    // an unvisited chip, then get the neighbor in that direction.
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    auto mesh_shape = control_plane.get_physical_mesh_shape(MeshId{0});
    uint32_t num_chips = mesh_shape.mesh_size();

    FabricNodeId current(MeshId{0}, 0);
    std::vector<FabricNodeId> path = {current};

    for (uint32_t hop = 0; hop < num_hops; hop++) {
        // Find the furthest unvisited chip to use as a forwarding target.
        // Using the LAST unvisited chip avoids picking a direct neighbor, which would
        // cause get_forwarding_direction to return the 2D shortest-path direction
        // instead of the 1D chain forward direction.
        FabricNodeId target(MeshId{0}, 0);
        bool found_target = false;
        for (int i = num_chips - 1; i >= 0; i--) {
            bool visited = std::any_of(
                path.begin(), path.end(), [&](const FabricNodeId& n) { return n.chip_id == static_cast<uint32_t>(i); });
            if (!visited) {
                target = FabricNodeId(MeshId{0}, static_cast<uint32_t>(i));
                found_target = true;
                break;
            }
        }
        if (!found_target) {
            log_warning(tt::LogTest, "find_1d_path_with_hops: no unvisited chip at hop {}", hop);
            return MeshPathResult{current, current, {}, RoutingDirection::E, false};
        }

        // Get the forward direction from current towards the target
        auto fwd_dir = control_plane.get_forwarding_direction(current, target);
        if (!fwd_dir.has_value()) {
            log_warning(
                tt::LogTest,
                "find_1d_path_with_hops: no forwarding direction from chip_id={} to chip_id={} at hop {}",
                current.chip_id,
                target.chip_id,
                hop);
            return MeshPathResult{current, current, {}, RoutingDirection::E, false};
        }

        // Get the actual neighbor in the forward direction
        auto neighbors = control_plane.get_intra_chip_neighbors(current, *fwd_dir);
        if (neighbors.empty()) {
            log_warning(
                tt::LogTest,
                "find_1d_path_with_hops: no neighbor in direction {} from chip_id={} at hop {}",
                static_cast<int>(*fwd_dir),
                current.chip_id,
                hop);
            return MeshPathResult{current, current, {}, RoutingDirection::E, false};
        }

        FabricNodeId next(current.mesh_id, neighbors[0]);
        path.push_back(next);
        current = next;
    }

    return MeshPathResult{path.front(), path.back(), path, RoutingDirection::E, true};
}

MeshPathResult find_2d_path_with_transit(bool require_deadlock_avoidance_last_hop) {
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto& fabric_context = control_plane.get_fabric_context();
    auto mesh_shape = control_plane.get_physical_mesh_shape(MeshId{0});
    uint32_t num_chips = mesh_shape.mesh_size();

    for (uint32_t src = 0; src < num_chips; ++src) {
        for (uint32_t dst = 0; dst < num_chips; ++dst) {
            if (src == dst) {
                continue;
            }
            FabricNodeId src_node(MeshId{0}, src);
            FabricNodeId dst_node(MeshId{0}, dst);
            auto route = control_plane.get_canonical_intramesh_route(src_node, dst_node);
            auto direction = control_plane.get_forwarding_direction(src_node, dst_node);
            // We want a route with at least 3 nodes (src, transit, dst) and a valid direction
            if (route.size() < 3 || !direction.has_value()) {
                continue;
            }
            // With require_deadlock_avoidance_last_hop, only accept a route whose last hop (transit -> dst) runs on
            // an axis where the transit router keeps deadlock avoidance, i.e. a torus ring axis.
            if (require_deadlock_avoidance_last_hop) {
                const FabricNodeId& transit_node = route[route.size() - 2];
                auto last_hop_direction = control_plane.get_forwarding_direction(transit_node, dst_node);
                if (!last_hop_direction.has_value() ||
                    !fabric_context.need_deadlock_avoidance_support(
                        control_plane,
                        transit_node,
                        control_plane.routing_direction_to_eth_direction(*last_hop_direction))) {
                    continue;
                }
            }
            return MeshPathResult{src_node, dst_node, std::move(route), *direction, true};
        }
    }

    return MeshPathResult{FabricNodeId(MeshId{0}, 0), FabricNodeId(MeshId{0}, 0), {}, RoutingDirection::E, false};
}

}  // namespace tt::tt_fabric::fabric_router_tests
