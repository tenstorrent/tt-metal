// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_describe.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <reflect>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/physical_system_descriptor.hpp"
#include <tt_stl/assert.hpp>
#include <tt-umd/arch/architecture_implementation.hpp>

#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/packet_header_types.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_build_identity.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_time.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/llrt/hal.hpp"

namespace tt::tt_fabric::manifest {

namespace {

using tt::tt_metal::FWMailboxMsg;
using tt::tt_metal::HalL1MemAddrType;
using tt::tt_metal::HalProgrammableCoreType;

uint32_t get_hal_l1_address(const tt::tt_metal::Hal& hal, HalL1MemAddrType area_id) {
    return static_cast<uint32_t>(hal.get_dev_addr(HalProgrammableCoreType::ACTIVE_ETH, area_id));
}

uint32_t get_hal_l1_size(const tt::tt_metal::Hal& hal, HalL1MemAddrType area_id) {
    return hal.get_dev_size(HalProgrammableCoreType::ACTIVE_ETH, area_id);
}

// The whole L1 of the Ethernet core a router runs on: the HAL's BASE area on an active Ethernet core.
L1Range describe_eth_core_l1(const tt::tt_metal::Hal& hal) {
    return L1Range{
        .address = get_hal_l1_address(hal, HalL1MemAddrType::BASE),
        .size_bytes = get_hal_l1_size(hal, HalL1MemAddrType::BASE),
    };
}

// The bytes one T takes up in a router core's L1: the HAL's size for a HAL codegen layout, sizeof otherwise.
template <typename T>
uint32_t get_l1_element_size(const tt::tt_metal::Hal& hal) {
    if constexpr (is_hal_layout_v<T>) {
        return static_cast<uint32_t>(hal.get_fabric_msgs_factory(HalProgrammableCoreType::ACTIVE_ETH).size_of<T>());
    } else {
        return l1_element_size<T>();
    }
}

// A HAL L1 area holding a whole number of Ts, as many as the HAL's size holds.
template <typename T>
L1At<T> describe_hal_l1_area(const tt::tt_metal::Hal& hal, HalL1MemAddrType area_id) {
    const uint32_t area_size = get_hal_l1_size(hal, area_id);
    const uint32_t element_size = get_l1_element_size<T>(hal);
    TT_FATAL(
        area_size >= element_size && area_size % element_size == 0,
        "Fabric manifest: the HAL's {} area is {} bytes, which is not a whole number of its {}-byte {}",
        visualizer::lower_enum_name(area_id),
        area_size,
        element_size,
        get_manifest_type_name<T>());
    return register_l1_region<T>(get_hal_l1_address(hal, area_id), area_size / element_size, element_size);
}

// `region`, marked for capture to read in every round as well as in its full read.
template <typename T>
L1At<T> mark_multi_sampled(L1At<T> region, MultiSampleRole role) {
    region.multi_sampled = role;
    return region;
}

// A base firmware word, whose address the HAL keeps among its Ethernet firmware mailbox values; null when it is 0.
std::optional<L1At<uint32_t>> describe_base_fw_word(const tt::tt_metal::Hal& hal, tt::tt_metal::FWMailboxMsg word) {
    const uint32_t address = hal.get_eth_fw_mailbox_val(word);
    if (address == 0) {
        return std::nullopt;
    }
    return register_l1_region<uint32_t>(address);
}

// The kernel picks its heartbeat word's address by architecture: Blackhole's, or else Wormhole's.
L1At<uint32_t> describe_heartbeat_word(tt::ARCH arch) {
    return register_l1_region<uint32_t>(
        arch == tt::ARCH::BLACKHOLE ? FABRIC_KERNEL_HEARTBEAT_ADDR_BLACKHOLE : FABRIC_KERNEL_HEARTBEAT_ADDR_WORMHOLE);
}

// How the kernel writes its heartbeat word, from fabric's heartbeat constants.
HeartbeatProtocol describe_heartbeat_protocol() {
    return HeartbeatProtocol{
        .magic = FABRIC_KERNEL_HEARTBEAT_MAGIC,
        .magic_mask = FABRIC_KERNEL_HEARTBEAT_MAGIC_MASK,
        .period_iters = FABRIC_KERNEL_HEARTBEAT_PERIOD_ITERS,
    };
}

// Every L1 area on the router cores of the HAL's architecture. An optional area is null when the architecture
// doesn't have it.
ArchAreas describe_arch_areas(const tt::tt_metal::Hal& hal) {
    // A new member of ArchAreas needs an initializer here; the build warns of a missing designated initializer only
    // with -Wextra, so the count is checked instead.
    static_assert(reflect::size<ArchAreas>() == 9, "describe_arch_areas: describe every member of ArchAreas");
    return ArchAreas{
        // The word moves every period_iters passes of the router's loop, stuck or not.
        .heartbeat = mark_multi_sampled(describe_heartbeat_word(hal.get_arch()), MultiSampleRole::LOOP_HEARTBEAT),
        // Multi-sampled whole: every ERISC's heartbeats and router state, and the bandwidth counts, whatever each
        // ERISC's telemetry options say it writes.
        .fabric_telemetry = mark_multi_sampled(
            describe_hal_l1_area<fabric_msgs::FabricTelemetry>(hal, HalL1MemAddrType::FABRIC_TELEMETRY),
            MultiSampleRole::FABRIC_TELEMETRY),
        .routing_table = describe_hal_l1_area<fabric_msgs::routing_l1_info_t>(hal, HalL1MemAddrType::ROUTING_TABLE),
        .eth_fw_mailbox = hal.get_supports_eth_fw_mailbox()
                              ? std::optional(describe_hal_l1_area<uint32_t>(hal, HalL1MemAddrType::ETH_FW_MAILBOX))
                              : std::nullopt,
        .base_fw_port_status = describe_base_fw_word(hal, FWMailboxMsg::PORT_STATUS),
        .base_fw_train_status = describe_base_fw_word(hal, FWMailboxMsg::TRAIN_STATUS),
        .base_fw_retrain_count = describe_base_fw_word(hal, FWMailboxMsg::RETRAIN_COUNT),
        .base_fw_rx_link_up = describe_base_fw_word(hal, FWMailboxMsg::RX_LINK_UP),
        .base_fw_postcode = describe_base_fw_word(hal, FWMailboxMsg::POSTCODE),
    };
}

CoreRegisters describe_core_registers(const tt::tt_metal::Hal& hal) {
    const auto arch = hal.get_arch();
    CoreRegisters out{
        .soft_reset = {.address = hal.get_risc_soft_reset_addr()},
        .wall_clock_low = {.address = hal.get_wall_clock_low_addr()},
        .wall_clock_high = {.address = hal.get_wall_clock_high_addr()},
    };
    TT_FATAL(
        out.soft_reset.address != 0 && out.wall_clock_low.address != 0 && out.wall_clock_high.address != 0,
        "Fabric manifest: the HAL gives no soft reset or wall clock address on {}",
        visualizer::lower_enum_name(arch));
    const auto umd_arch = tt::umd::ArchitectureImplementation::create(arch);
    TT_FATAL(
        umd_arch != nullptr, "Fabric manifest: UMD has no soft reset bits for {}", visualizer::lower_enum_name(arch));
    constexpr std::array k_eriscs = {tt::umd::RiscType::ERISC0, tt::umd::RiscType::ERISC1};
    const uint32_t num_eriscs = hal.get_num_physical_risc_processors(HalProgrammableCoreType::ACTIVE_ETH);
    TT_FATAL(
        num_eriscs > 0 && num_eriscs <= k_eriscs.size(),
        "Fabric manifest: the HAL gives {} ERISCs on {}, but the manifest has soft reset bits for 1 to {}",
        num_eriscs,
        visualizer::lower_enum_name(arch),
        k_eriscs.size());
    out.soft_reset.reset_masks.reserve(num_eriscs);
    for (uint32_t erisc = 0; erisc < num_eriscs; ++erisc) {
        out.soft_reset.reset_masks.push_back(umd_arch->get_soft_reset_reg_value(k_eriscs[erisc]));
    }
    return out;
}

// The registered name of the packet header type the run's routers use: the one the routing mode and its template
// argument pick.
std::string describe_packet_header(const FabricContext& fabric_context) {
    return visit_packet_header_type(
        fabric_context.get_packet_header_config(),
        []<typename Header>(std::type_identity<Header>) { return std::string(get_manifest_type_name<Header>()); });
}

// What fabric init zeroes in every router's L1 before launch.
std::vector<L1Range> describe_host_clears(const FabricBuilderContext& builder_context) {
    const auto size_bytes = static_cast<uint32_t>(
        builder_context.get_fabric_router_config().router_buffer_clear_size_words * sizeof(uint32_t));
    std::vector<L1Range> clears;
    for (const size_t address : builder_context.get_fabric_router_addresses_to_clear()) {
        clears.push_back({.address = static_cast<uint32_t>(address), .size_bytes = size_bytes});
    }
    return clears;
}

}  // namespace

FabricManifestContext get_fabric_manifest_context(const FabricContext& fabric_context) {
    TT_FATAL(fabric_context.has_builder_context(), "Fabric manifest: the fabric routers have not been built");
    return {
        .control_plane = fabric_context.get_control_plane(),
        .cluster = fabric_context.get_cluster(),
        .fabric_context = fabric_context,
        .builder_context = fabric_context.get_builder_context(),
    };
}

RunInfo describe_run(const FabricManifestContext& manifest_context, const std::string& run_id) {
    using tt_metal::distributed::multihost::DistributedContext;
    // The whole job's communicator, not the current world: tt-run can split a job into sub-contexts, and each
    // sub-context's ranks start again from 0.
    const auto world = DistributedContext::get_world_context();
    const auto& subcontext_world = DistributedContext::get_current_world();
    std::optional<Subcontext> subcontext;
    if (const auto subcontext_id = subcontext_world->subcontext_id(); subcontext_id.has_value()) {
        subcontext = Subcontext{
            .id = static_cast<uint32_t>(**subcontext_id),
            .rank = static_cast<uint32_t>(*subcontext_world->rank()),
            .size = static_cast<uint32_t>(*subcontext_world->size()),
        };
    }
    return RunInfo{
        .run_id = run_id,
        .mpi_rank = static_cast<uint32_t>(*world->rank()),
        .world_size = static_cast<uint32_t>(*world->size()),
        .subcontext = subcontext,
        .host_name = manifest_context.control_plane.get_physical_system_descriptor().my_host_name(),
        .written_at = visualizer::get_utc_now_iso8601(),
        .build = visualizer::get_build_identity(),
    };
}

FabricInfo describe_fabric(const FabricManifestContext& manifest_context) {
    const auto& control_plane = manifest_context.control_plane;
    const auto& fabric_context = manifest_context.fabric_context;
    const auto& builder_context = manifest_context.builder_context;
    tt::tt_metal::FabricSettings config = control_plane.get_fabric_settings();
    if (config.num_routing_planes == std::numeric_limits<uint8_t>::max()) {
        config.num_routing_planes = std::nullopt;
    }
    const Routing routing =
        fabric_context.is_2D_routing_enabled()
            ? Routing{Routing2D{.route_buffer_size = fabric_context.get_2d_pkt_hdr_route_buffer_size()}}
            : Routing{Routing1D{.extension_words = fabric_context.get_1d_pkt_hdr_extension_words()}};
    return FabricInfo{
        .config = config,
        .topology = fabric_context.get_fabric_topology(),
        .routing = routing,
        .packet_header = describe_packet_header(fabric_context),
        .packet_header_size_bytes = fabric_context.get_fabric_packet_header_size_bytes(),
        .max_payload_size_bytes = fabric_context.get_fabric_max_payload_size_bytes(),
        .channel_buffer_size_bytes = fabric_context.get_fabric_channel_buffer_size_bytes(),
        .multi_txq = builder_context.get_fabric_router_config().multi_txq_enabled(),
        .host_clears = describe_host_clears(builder_context),
        .intermesh_vc = builder_context.get_intermesh_vc_config(),
        .credit_transport = builder_context.get_credit_transport_plan(),
    };
}

Arch describe_arch(const FabricManifestContext& manifest_context) {
    const tt::tt_metal::Hal& hal = manifest_context.fabric_context.get_hal();
    return Arch{
        .name = hal.get_arch(),
        .l1 = describe_eth_core_l1(hal),
        .l1_areas = describe_arch_areas(hal),
        .heartbeat_protocol = describe_heartbeat_protocol(),
        .core_registers = describe_core_registers(hal),
        .fabric_telemetry_version = fabric_msgs::FABRIC_TELEMETRY_VERSION,
        .noc_address =
            {
                .local_bits = hal.get_noc_addr_local_bits(),
                .node_id_bits = hal.get_noc_addr_node_id_bits(),
            },
    };
}

ManifestFacts describe_manifest(const FabricManifestContext& manifest_context, const std::string& run_id) {
    return ManifestFacts{
        .run = describe_run(manifest_context, run_id),
        .fabric = describe_fabric(manifest_context),
        .arch = describe_arch(manifest_context),
        .meshes = describe_meshes(manifest_context),
    };
}

}  // namespace tt::tt_fabric::manifest
