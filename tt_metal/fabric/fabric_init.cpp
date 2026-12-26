// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/fabric/fabric.hpp>

#include "tt-metalium/execution/slow_dispatch.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_builder.hpp"
#include "tt_metal/fabric/fabric_init.hpp"
#include "tt_metal/fabric/mcast_reverse_tree.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "impl/context/context_types.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "impl/dispatch/dispatch_core_common.hpp"
#include "impl/program/program_impl.hpp"
#include "llrt/metal_soc_descriptor.hpp"
#include "tt-metalium/mesh/multihost/distributed_context.hpp"
#include <tt-logger/tt-logger.hpp>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <string>

// hack for test_basic_fabric_apis.cpp
// https://github.com/tenstorrent/tt-metal/issues/20000
// TODO: delete this once tt_fabric_api.h fully support low latency feature
extern "C" bool isFabricUnitTest() __attribute__((weak));
bool isFabricUnitTest() { return false; }

namespace tt::tt_fabric {

std::unique_ptr<FabricBuildSession> begin_fabric_build_session(tt::tt_metal::MetalEnvImpl& env_impl) {
    if (!tt_fabric::is_tt_fabric_config(env_impl.get_fabric_config())) {
        return nullptr;
    }
    auto& fabric_context = env_impl.get_control_plane().get_fabric_context();
    fabric_context.get_builder_context().clear_router_channel_layouts();
    fabric_context.get_builder_context().set_inter_domain_ports({});
    return create_fabric_build_session(fabric_context);
}

std::optional<FabricDeviceBuild> build_fabric_routers(
    tt::tt_metal::MetalEnvImpl& env_impl,
    const tt::tt_metal::DispatchCoreConfig& dispatch_core_config,
    tt::tt_metal::IDevice* device,
    const FabricBuildSession& session) {
    if (env_impl.get_control_plane().fabric_uses_flat_addressing()) {
        // Horizon uses NOC crossbar for inter-chip communication; no ERISC fabric firmware needed.
        return std::nullopt;
    }
    auto& fabric_context = env_impl.get_control_plane().get_fabric_context();
    FabricDeviceBuild build;
    build.program = std::make_unique<tt::tt_metal::Program>(
        std::make_shared<tt::tt_metal::detail::ProgramImpl>(tt::tt_metal::extract_context_id(device)));

    // The launch's session picks the builder: the graph's, or the default FabricBuilder.
    build.builder = session.make_device_builder(
        device, *build.program, fabric_context, tt::tt_metal::get_core_type_from_config(dispatch_core_config));
    TT_FATAL(build.builder != nullptr, "Fabric build session returned a null FabricBuilder");

    build.builder->discover_channels();
    build.builder->create_routers();
    if (!build.builder->has_routers()) {
        return std::nullopt;
    }
    build.builder->connect_routers();
    build.builder->compile_ancillary_kernels();
    build.builder->choose_master_router();
    return build;
}

void check_fabric_launch_headers(const std::vector<RouterChannelLayouts::LaunchHeader>& headers) {
    std::string failed, launches;
    bool mismatch = false;
    for (size_t rank = 0; rank < headers.size(); ++rank) {
        const auto& header = headers[rank];
        if (header.status != 0) {
            failed += fmt::format("{}{}", failed.empty() ? "" : ", ", rank);
        }
        mismatch |= header.launch_generation != headers[0].launch_generation;
        launches += fmt::format(" rank {}: config {} launch {};", rank, header.fabric_config, header.launch_generation);
    }
    TT_FATAL(failed.empty(), "fabric launch: rank {} failed the phase-1 build (see its log)", failed);
    TT_FATAL(!mismatch, "fabric launch: ranks disagree on the launch:{}", launches);
}

void exchange_fabric_router_channel_layouts(tt::tt_metal::MetalEnvImpl& env_impl, const std::exception_ptr& phase1_error) {
    const RouterChannelLayouts::LaunchHeader header{
        .status = phase1_error ? 1u : 0u, .fabric_config = static_cast<uint32_t>(env_impl.get_fabric_config())};
    const auto& context = env_impl.full_world_distributed_context();
    if (phase1_error) {
        if (*context.size() == 1) {
            std::rethrow_exception(phase1_error);
        }
        try {
            std::rethrow_exception(phase1_error);
        } catch (const std::exception& e) {
            log_error(tt::LogFabric, "fabric launch: phase-1 build failed: {}", e.what());
        } catch (...) {
            log_error(tt::LogFabric, "fabric launch: phase-1 build failed with an unknown exception");
        }
    }
    env_impl.get_control_plane().get_fabric_context().get_builder_context().exchange_router_channel_layouts(
        context, header, check_fabric_launch_headers);
}

std::unique_ptr<tt::tt_metal::Program> compile_fabric_program(
    tt::tt_metal::MetalEnvImpl& env_impl, tt::tt_metal::IDevice* device, FabricDeviceBuild build) {
    build.builder->create_kernels();
    if (env_impl.get_control_plane().get_fabric_context().get_rtoptions().get_generate_fabric_manifest()) {
        build.builder->publish_manifest_chip();
    }
    build.program->impl().compile(
        device, env_impl.get_control_plane().get_fabric_context().get_rtoptions().get_fast_dispatch());
    return std::move(build.program);
}

void configure_fabric_cores(tt::tt_metal::MetalEnvImpl& env_impl, tt::tt_metal::IDevice* device) {
    auto soc_desc = env_impl.get_cluster().get_soc_desc(device->id());
    if (soc_desc.get_arch() == tt::ARCH::QUASAR &&
        soc_desc.get_arch_descriptor().get_ip_variant() == tt::IpVariant::HORIZON) {
        return;  // Horizon uses crossbar; no ERISC cores to configure.
    }
    const auto& control_plane = env_impl.get_control_plane();
    const auto fabric_node_id = control_plane.get_fabric_node_id_from_physical_chip_id(device->id());
    auto router_chans_and_direction = control_plane.get_active_fabric_eth_channels(fabric_node_id);
    const auto& fabric_context = control_plane.get_fabric_context();
    const auto& builder_context = fabric_context.get_builder_context();
    const auto routing_table_addr = env_impl.get_hal().get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH, tt::tt_metal::HalL1MemAddrType::ROUTING_TABLE);
    std::vector<uint32_t> vc2_route_table;
    std::vector<uint32_t> vc2_chip_map;
    for (const auto& port : builder_context.get_inter_domain_ports()) {
        if (port.node == fabric_node_id && port.has_router) {
            router_chans_and_direction.insert({port.eth_chan, eth_chan_directions::COUNT});
            // VC2 routes over the domain as a 2D mesh: no wraps, so no dateline needed
            if (vc2_route_table.empty()) {
                const auto& domain = fabric_context.get_inter_domain_mesh();
                const auto chip = domain.domain_chip.at(fabric_node_id);
                const auto cols = domain.shape()[1];
                const auto table = line_route_table_2d(
                    *domain.mesh_graph, MeshId{0}, static_cast<int>(chip / cols), static_cast<int>(chip % cols));
                vc2_route_table.resize(sizeof(table) / sizeof(uint32_t));
                std::memcpy(vc2_route_table.data(), &table, sizeof(table));
                // in exit_node_table, for each mesh id m up to the largest: where its chips' domain ids start (entry
                // m) and end (entry m + 1), none for a mesh the domain does not have; then those ids, mesh by mesh,
                // each at its mesh's start + its chip id
                const auto meshes = control_plane.get_mesh_graph().get_mesh_ids();
                if (domain.translates()) {
                    std::vector<uint32_t> map(**std::max_element(meshes.begin(), meshes.end()) + 2);
                    for (const auto& [node, _] : domain.domain_chip) {
                        ++map[*node.mesh_id + 1];
                    }
                    map[0] = static_cast<uint32_t>(map.size());
                    std::partial_sum(map.begin(), map.end(), map.begin());
                    TT_FATAL(map.back() <= 255, "inter-domain: the chip map's {} entries exceed 255", map.back());
                    map.resize(map.back());
                    for (const auto& [node, domain_chip] : domain.domain_chip) {
                        const uint32_t mesh = *node.mesh_id;
                        TT_FATAL(
                            node.chip_id < map[mesh + 1] - map[mesh],
                            "inter-domain: mesh {} has chip {} but only {} chips",
                            mesh,
                            node.chip_id,
                            map[mesh + 1] - map[mesh]);
                        map[map[mesh] + node.chip_id] = static_cast<uint32_t>(domain_chip);
                    }
                    const std::vector<uint8_t> bytes(map.begin(), map.end());
                    vc2_chip_map.resize((bytes.size() + 3) / 4);
                    std::memcpy(vc2_chip_map.data(), bytes.data(), bytes.size());
                }
            }
            const auto core = soc_desc.get_eth_core_for_channel(port.eth_chan, CoordSystem::LOGICAL);
            tt::tt_metal::detail::WriteToDeviceL1(
                device,
                core,
                routing_table_addr + offsetof(routing_l1_info_t, route_table_2d),
                vc2_route_table,
                CoreType::ETH);
            if (!vc2_chip_map.empty()) {
                tt::tt_metal::detail::WriteToDeviceL1(
                    device,
                    core,
                    routing_table_addr + offsetof(routing_l1_info_t, exit_node_table),
                    vc2_chip_map,
                    CoreType::ETH);
            }
        }
    }
    if (builder_context.get_intermesh_vc_config().vc2_forwards) {
        for (const auto& l : fabric_context.get_inter_domain_mesh().vc2_links) {
            if (l.a == fabric_node_id || l.b == fabric_node_id) {
                router_chans_and_direction.insert(
                    {l.a == fabric_node_id ? l.a_chan : l.b_chan, eth_chan_directions::COUNT});
            }
        }
    }
    const auto addresses_to_clear = builder_context.get_fabric_router_addresses_to_clear();
    const auto& router_config = builder_context.get_fabric_router_config();
    std::vector<uint32_t> router_zero_buf(router_config.router_buffer_clear_size_words, 0);
    // The router trusts a sender channel's connection semaphore to read "unused" at start, which only the last run's
    // teardown guarantees. A router's channels move with its own sender counts, so start every run from zero.
    std::vector<uint32_t> sender_bookkeeping_zeros(
        (router_config.sender_channels_bookkeeping_end - router_config.sender_channels_bookkeeping_start) /
            sizeof(uint32_t),
        0);
    for (const auto& [router_chan, _] : router_chans_and_direction) {
        auto router_logical_core = soc_desc.get_eth_core_for_channel(router_chan, CoordSystem::LOGICAL);
        for (const auto& address : addresses_to_clear) {
            tt::tt_metal::detail::WriteToDeviceL1(device, router_logical_core, address, router_zero_buf, CoreType::ETH);
        }
        tt::tt_metal::detail::WriteToDeviceL1(
            device,
            router_logical_core,
            router_config.sender_channels_bookkeeping_start,
            sender_bookkeeping_zeros,
            CoreType::ETH);
        if (router_config.inter_domain_ctrl_address != 0) {
            std::vector<uint32_t> ctrl_zeros(router_config.inter_domain_ctrl_size / sizeof(uint32_t), 0);
            tt::tt_metal::detail::WriteToDeviceL1(
                device, router_logical_core, router_config.inter_domain_ctrl_address, ctrl_zeros, CoreType::ETH);
        }
    }
}

}  // namespace tt::tt_fabric
