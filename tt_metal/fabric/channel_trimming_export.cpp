// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exports per-router channel trimming capture data as YAML.
//
// Output is per-rank: each process exports only its local meshes and writes
//   <logs_dir>/generated/reports/channel_trimming_capture/rank_<world_rank>.yaml
// so that ranks sharing a filesystem (same-host multi-rank, NFS multi-host) do not clobber
// each other. See channel_trimming_io.hpp for the path conventions.
//
// Output schema (per rank file):
//
//   channel_trimming_capture:
//     chip_<id>:
//       eth_channel_<id>:
//         direction: <EAST|WEST|NORTH|SOUTH|Z>
//         router: m0.c6.E.p0                           # mesh, chip, facing, routing plane
//         senders:                                     # every sender channel it has, used or not
//           - {name: vc0/worker, id: 0}                # id: its bit and id below, always the stock layout's
//           - {name: vc0/fwd<W, id: 1}                 # fed by the chip's router facing W (1D: vc0/fwd)
//         sender_channel_used_bitfield: 0x001F        # bit per sender channel, set if used
//         sender_channels:                             # details for each used sender channel
//           - id: 0
//             min_packet_size_bytes: 128
//             max_packet_size_bytes: 4096
//             forwarded_from_receiver_vcs: [0, 1]      # VCs that forwarded to this sender
//         sender_channel_forwarded_to_by_vc:           # per-VC bitfield of which sender channels received forwards
//           - vc: 0
//             bitfield: 0x001F
//           - vc: 1
//             bitfield: 0x0000
//         receiver_channel_data_forwarded_bitfield: 0x0003  # bit per receiver channel, set if forwarded data
//         noc_send_types_by_vc:                        # per-VC bitfield of NOC send types observed
//           - vc: 0
//             types: [NOC_UNICAST_WRITE, NOC_UNICAST_INLINE_WRITE]
//           - vc: 1
//             types: []

#include "channel_trimming_export.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>

#include <enchantum/enchantum.hpp>
#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <yaml-cpp/yaml.h>

#include "context/metal_env_impl.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include "tt_metal/fabric/builder/fabric_builder_config.hpp"
#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include "tt_metal/fabric/channel_trimming_io.hpp"
#include "tt_metal/fabric/compute_mesh_router_builder.hpp"
#include "tt_metal/fabric/graph/fabric_graph_types.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_trimming_types.hpp"
#include "tt_metal/impl/context/metal_context.hpp"
#include "tt_metal/llrt/rtoptions.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"
#include "hostdevcommon/fabric_common.h"

#include <tt-umd/types/core_coordinates.hpp>

namespace tt::tt_fabric {

namespace {

using CaptureResults = FabricDatapathUsageL1Results<
    true,
    builder_config::MAX_NUM_VCS,
    builder_config::num_max_sender_channels_without_vc2_forwarding>;

const char* noc_send_type_to_string(uint8_t type) {
    switch (type) {
        case NocSendType::NOC_UNICAST_WRITE: return "NOC_UNICAST_WRITE";
        case NocSendType::NOC_UNICAST_INLINE_WRITE: return "NOC_UNICAST_INLINE_WRITE";
        case NocSendType::NOC_UNICAST_ATOMIC_INC: return "NOC_UNICAST_ATOMIC_INC";
        case NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC: return "NOC_FUSED_UNICAST_ATOMIC_INC";
        case NocSendType::NOC_UNICAST_SCATTER_WRITE: return "NOC_UNICAST_SCATTER_WRITE";
        case NocSendType::NOC_MULTICAST_WRITE: return "NOC_MULTICAST_WRITE";
        case NocSendType::NOC_MULTICAST_ATOMIC_INC: return "NOC_MULTICAST_ATOMIC_INC";
        case NocSendType::NOC_UNICAST_READ: return "NOC_UNICAST_READ";
        case NocSendType::NOC_SPARSE_MCAST_WRITE: return "NOC_SPARSE_MCAST_WRITE";
        default: return "UNKNOWN";
    }
}

const char* direction_to_string(eth_chan_directions dir) {
    switch (dir) {
        case eth_chan_directions::EAST: return "EAST";
        case eth_chan_directions::WEST: return "WEST";
        case eth_chan_directions::NORTH: return "NORTH";
        case eth_chan_directions::SOUTH: return "SOUTH";
        case eth_chan_directions::Z: return "Z";
        default: return "UNKNOWN";
    }
}

void emit_sender_channels(
    YAML::Emitter& emitter,
    const CaptureResults& capture) {
    uint16_t used_bitfield = capture.sender_channel_used_bitfield_by_vc;
    emitter << YAML::Key << "sender_channel_used_bitfield" << YAML::Value
            << fmt::format("0x{:04X}", used_bitfield);

    emitter << YAML::Key << "sender_channels" << YAML::Value << YAML::BeginSeq;
    std::vector<size_t> forwarded_from_vcs;
    forwarded_from_vcs.reserve(builder_config::MAX_NUM_VCS);
    for (size_t ch = 0; ch < builder_config::num_max_sender_channels_without_vc2_forwarding; ch++) {
        if (!(used_bitfield & (1u << ch))) {
            continue;
        }
        emitter << YAML::BeginMap;
        emitter << YAML::Key << "id" << YAML::Value << ch;
        emitter << YAML::Key << "min_packet_size_bytes" << YAML::Value
                << capture.sender_channel_min_packet_size_seen_bytes_by_vc[ch];
        emitter << YAML::Key << "max_packet_size_bytes" << YAML::Value
                << capture.sender_channel_max_packet_size_seen_bytes_by_vc[ch];

        // Collect VCs that forward to this sender channel
        forwarded_from_vcs.clear();
        for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; vc++) {
            if (capture.sender_channel_forwarded_to_bitfield_by_vc[vc] & (1u << ch)) {
                forwarded_from_vcs.push_back(vc);
            }
        }
        emitter << YAML::Key << "forwarded_from_receiver_vcs" << YAML::Value;
        emitter << YAML::Flow << YAML::BeginSeq;
        for (auto vc : forwarded_from_vcs) {
            emitter << vc;
        }
        emitter << YAML::EndSeq;

        emitter << YAML::EndMap;
    }
    emitter << YAML::EndSeq;
}

void emit_sender_forwarded_to_bitfields(
    YAML::Emitter& emitter,
    const CaptureResults& capture) {
    emitter << YAML::Key << "sender_channel_forwarded_to_by_vc" << YAML::Value << YAML::BeginSeq;
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; vc++) {
        emitter << YAML::BeginMap;
        emitter << YAML::Key << "vc" << YAML::Value << vc;
        emitter << YAML::Key << "bitfield" << YAML::Value
                << fmt::format("0x{:04X}", capture.sender_channel_forwarded_to_bitfield_by_vc[vc]);
        emitter << YAML::EndMap;
    }
    emitter << YAML::EndSeq;
}

void emit_receiver_channels(
    YAML::Emitter& emitter,
    const CaptureResults& capture) {
    uint16_t fwd_bitfield = capture.receiver_channel_data_forwarded_bitfield_by_vc;
    emitter << YAML::Key << "receiver_channel_data_forwarded_bitfield" << YAML::Value
            << fmt::format("0x{:04X}", fwd_bitfield);
}

void emit_noc_send_types(
    YAML::Emitter& emitter,
    const CaptureResults& capture) {
    emitter << YAML::Key << "noc_send_types_by_vc" << YAML::Value << YAML::BeginSeq;
    for (size_t vc = 0; vc < builder_config::MAX_NUM_VCS; vc++) {
        emitter << YAML::BeginMap;
        emitter << YAML::Key << "vc" << YAML::Value << vc;

        uint16_t type_bitfield = capture.used_noc_send_type_by_vc_bitfield[vc];
        emitter << YAML::Key << "types" << YAML::Value;
        emitter << YAML::Flow << YAML::BeginSeq;
        for (uint8_t t = 0; t <= NocSendType::NOC_SEND_TYPE_LAST; t++) {
            if (type_bitfield & (1u << t)) {
                emitter << noc_send_type_to_string(t);
            }
        }
        emitter << YAML::EndSeq;

        emitter << YAML::EndMap;
    }
    emitter << YAML::EndSeq;
}

// The senders the stock builder gives a router, by its channel numbers, which are the capture's ids.
CapturedRouter stock_captured_router(
    const FabricContext& fabric_context,
    const ControlPlane& control_plane,
    const FabricNodeId& node,
    chan_id_t eth_chan,
    eth_chan_directions facing) {
    const auto direction = control_plane.eth_direction_to_routing_direction(facing);
    const auto shape = stock_router_vc_shape(fabric_context, control_plane, node, direction);
    const builder::RouterProducerSlots slots(facing, shape.producer_sender_counts());
    CapturedRouter out{
        .router = graph::router_id(
            node, graph::PortDirection{direction}, control_plane.get_routing_plane_id(node, eth_chan))};
    for (uint32_t vc = 0; vc < shape.num_vcs; ++vc) {
        for (uint32_t i = 0; i < shape.sender_counts[vc]; ++i) {
            const uint32_t id = shape.flat_sender_id(vc, i);
            std::string name = "fwd";
            if (shape.host_rdma_channel == id) {
                name = "host_rdma";
            } else if (slots.worker_channel(vc) == i) {
                name = "worker";
            } else if (const auto producer = slots.producer_at(vc, i);
                       producer.has_value() && fabric_context.is_2D_routing_enabled()) {
                name = fmt::format(
                    "fwd<{}", enchantum::to_string(control_plane.eth_direction_to_routing_direction(*producer)));
            }
            out.senders.push_back({.name = fmt::format("vc{}/{}", vc, name), .id = id, .channel = id});
        }
    }
    return out;
}

}  // namespace

CaptureResults in_stock_ids(const CaptureResults& own, const CapturedRouter& router) {
    // its forwarded-to bits, which name other routers' channels, are recorded in the file's ids (captured_sender_id)
    CaptureResults out = own;
    out.sender_channel_used_bitfield_by_vc = 0;
    out.sender_channel_min_packet_size_seen_bytes_by_vc.fill(std::numeric_limits<uint16_t>::max());
    out.sender_channel_max_packet_size_seen_bytes_by_vc.fill(0);
    for (const auto& s : router.senders) {
        if (own.is_sender_channel_used(s.channel)) {
            out.sender_channel_used_bitfield_by_vc |= static_cast<uint16_t>(1u << s.id);
            out.sender_channel_min_packet_size_seen_bytes_by_vc.at(s.id) =
                own.sender_channel_min_packet_size_seen_bytes_by_vc.at(s.channel);
            out.sender_channel_max_packet_size_seen_bytes_by_vc.at(s.id) =
                own.sender_channel_max_packet_size_seen_bytes_by_vc.at(s.channel);
        }
    }
    return out;
}

void emit_captured_router(
    YAML::Emitter& emitter, const ChannelTrimmingOverrides& own, const CapturedRouter& router, const char* direction) {
    const CaptureResults capture = in_stock_ids(own, router);
    emitter << YAML::Key << "direction" << YAML::Value << direction;
    emitter << YAML::Key << "router" << YAML::Value << router.router;
    emitter << YAML::Key << "senders" << YAML::Value << YAML::BeginSeq;
    for (const auto& s : router.senders) {
        emitter << YAML::Flow << YAML::BeginMap << YAML::Key << "name" << YAML::Value << s.name << YAML::Key << "id"
                << YAML::Value << s.id << YAML::EndMap;
    }
    emitter << YAML::EndSeq;
    emit_sender_channels(emitter, capture);
    emit_sender_forwarded_to_bitfields(emitter, capture);
    emit_receiver_channels(emitter, capture);
    emit_noc_send_types(emitter, capture);
}

CapturedRouter captured_router_of(
    const FabricContext& fabric_context,
    const ControlPlane& control_plane,
    const FabricNodeId& node,
    chan_id_t eth_chan,
    eth_chan_directions facing) {
    const auto& own = fabric_context.get_builder_context().get_captured_routers();
    const auto it = own.find(make_override_key(control_plane.get_physical_chip_id_from_fabric_node_id(node), eth_chan));
    return it != own.end() ? it->second : stock_captured_router(fabric_context, control_plane, node, eth_chan, facing);
}

void export_channel_trimming_capture(tt::tt_metal::MetalEnvImpl& env) {
    const auto& rtoptions = env.get_rtoptions();
    const auto& cluster = env.get_cluster();
    const auto& control_plane = env.get_control_plane();

    // Guard: capture must be enabled via runtime option
    if (!rtoptions.get_enable_channel_trimming_capture()) {
        return;
    }

    if (cluster.is_mock_or_emulated()) {
        return;
    }

    // Guard: capture buffer must be allocated
    const auto& builder_ctx = control_plane.get_fabric_context().get_builder_context();
    auto buffer_map = builder_ctx.get_telemetry_and_metadata_buffer_map();
    if (!buffer_map.channel_trimming_capture.is_enabled()) {
        return;
    }

    size_t capture_addr = buffer_map.channel_trimming_capture.l1_address;
    size_t capture_size = buffer_map.channel_trimming_capture.size_bytes;

    YAML::Emitter emitter;
    emitter << YAML::BeginMap;
    emitter << YAML::Key << "channel_trimming_capture" << YAML::Value << YAML::BeginMap;

    auto& umd_cluster = const_cast<tt::umd::Cluster&>(*cluster.get_driver());

    const auto& mesh_graph = control_plane.get_mesh_graph();
    for (const auto& mesh_id : control_plane.get_local_mesh_id_bindings()) {
        for (const auto& mesh_coord : control_plane.get_coord_range(mesh_id, MeshScope::LOCAL)) {
            auto fabric_chip_id = mesh_graph.coordinate_to_chip(mesh_id, mesh_coord);
            FabricNodeId fabric_node_id(mesh_id, fabric_chip_id);
            ChipId chip_id = control_plane.get_physical_chip_id_from_fabric_node_id(fabric_node_id);

            // Export only the channels that the control plane admitted into the
            // current fabric topology. This avoids mixing "locally visible ETH
            // cores" with the smaller set of fabric-routed channels.
            const auto active_channels = control_plane.get_active_fabric_eth_channels(fabric_node_id);
            if (active_channels.empty()) {
                continue;
            }

            cluster.l1_barrier(chip_id);

            emitter << YAML::Key << fmt::format("chip_{}", chip_id) << YAML::Value << YAML::BeginMap;

            const auto& soc_desc = umd_cluster.get_soc_descriptor(chip_id);
            for (const auto& [channel_id, direction] : active_channels) {
                tt::umd::CoreCoord eth_core = soc_desc.get_eth_core_for_channel(channel_id, tt::CoordSystem::LOGICAL);

                std::vector<std::byte> buffer(capture_size);
                umd_cluster.read_from_device(buffer.data(), chip_id, eth_core, capture_addr, capture_size);

                CaptureResults capture{};
                std::memcpy(&capture, buffer.data(), std::min(capture_size, sizeof(CaptureResults)));

                emitter << YAML::Key << fmt::format("eth_channel_{}", channel_id) << YAML::Value << YAML::BeginMap;
                emit_captured_router(
                    emitter,
                    capture,
                    captured_router_of(
                        control_plane.get_fabric_context(), control_plane, fabric_node_id, channel_id, direction),
                    direction_to_string(direction));
                emitter << YAML::EndMap;
            }

            emitter << YAML::EndMap;
        }
    }

    emitter << YAML::EndMap;
    emitter << YAML::EndMap;

    // Write to file (per-rank filename — ranks may share a filesystem, see header comment)
    std::filesystem::path output_path = get_channel_trimming_capture_path(rtoptions.get_logs_dir());
    std::filesystem::create_directories(output_path.parent_path());

    std::ofstream out_file(output_path);
    if (!out_file.is_open()) {
        log_warning(tt::LogFabric, "Failed to open output file for channel trimming capture: {}", output_path.string());
        return;
    }
    out_file << emitter.c_str();
    out_file.close();

    log_info(tt::LogFabric, "Channel trimming capture data written to: {}", output_path.string());
}

}  // namespace tt::tt_fabric
