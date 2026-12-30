// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <internal/host_rdma_services.hpp>

#include <algorithm>
#include <utility>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>

#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/host_rdma/host_rdma.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"

namespace tt::tt_metal::internal {

namespace {

namespace host_rdma = tt::tt_fabric::host_rdma;
using tt::tt_fabric::FabricNodeId;

static_assert(HostRdmaChipService::FLOWS == host_rdma::FLOWS_PER_DOMAIN);

std::string node_name(const FabricNodeId& node) { return fmt::format("{}:{}", *node.mesh_id, node.chip_id); }

// Every fabric node of the mesh graph: this rank's meshes and its peers' (get_user_physical_mesh_ids covers only the
// meshes this rank holds, which would leave a pipeline's other stages unreachable).
std::vector<FabricNodeId> all_nodes(const tt::tt_fabric::ControlPlane& control_plane) {
    std::vector<FabricNodeId> nodes;
    const auto& mesh_graph = control_plane.get_mesh_graph();
    for (const auto mesh : mesh_graph.get_mesh_ids()) {
        const auto chips_in_mesh = mesh_graph.get_mesh_shape(mesh).mesh_size();
        for (uint32_t chip = 0; chip < chips_in_mesh; ++chip) {
            nodes.emplace_back(mesh, chip);
        }
    }
    return nodes;
}

}  // namespace

struct HostRdmaServices::Impl {
    std::shared_ptr<distributed::MeshDevice> mesh_device;
    MetalContext* context = nullptr;
    // Per local chip, in step: the service and what a client needs of it.
    std::vector<std::shared_ptr<host_rdma::HostRdmaService>> services;
    std::vector<HostRdmaChipService> chips;
};

HostRdmaServices::HostRdmaServices(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

HostRdmaServices::~HostRdmaServices() { stop(); }

std::unique_ptr<HostRdmaServices> HostRdmaServices::start(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, uint32_t domain) {
    TT_FATAL(mesh_device != nullptr, "The host_rdma services need a mesh device");
    auto impl = std::make_unique<Impl>();
    impl->mesh_device = mesh_device;
    MetalContext& context = mesh_device->impl().metal_context();
    impl->context = &context;
    const auto& hal = context.hal();
    const auto& cluster = context.get_cluster();
    const auto& control_plane = context.get_control_plane();
    TT_FATAL(
        context.rtoptions().get_enable_fabric_host_rdma(),
        "The host_rdma services need the fabric's host_rdma channel: set TT_METAL_ENABLE_FABRIC_HOST_RDMA=1 before "
        "the fabric is configured");
    TT_FATAL(
        hal.has_programmable_core_type(HalProgrammableCoreType::DRAM),
        "The host_rdma services run on DRAM programmable cores, which this architecture lacks");

    const std::vector<FabricNodeId> nodes = all_nodes(control_plane);
    const auto by_chip = host_rdma::HostRdmaService::create(mesh_device, host_rdma::ServiceCore::Dram, domain);
    // Keep the published descriptors and counter rows in local mesh order, even on a permuted mesh.
    for (const auto* device : mesh_device->get_devices()) {
        const auto chip_id = device->id();
        const auto& service = by_chip.at(chip_id);
        service->open_channels_toward(nodes);
        const host_rdma::ServiceInfo info = service->info();
        const host_rdma::CompletionRegion completions = service->completion_region();
        HostRdmaChipService chip{
            .asic_id = cluster.get_unique_chip_ids().at(chip_id),
            .domain = info.domain,
            .mesh_id = *info.node.mesh_id,
            .chip_id = info.node.chip_id,
            .service_x = static_cast<uint32_t>(info.virtual_core.x),
            .service_y = static_cast<uint32_t>(info.virtual_core.y),
            .service_on_dram = info.on_dram,
            .service_l1_noc_offset = info.l1_noc_offset,
            .layout_addr = info.layout_addr,
            .entries = {},
            .completions_x = static_cast<uint32_t>(completions.virtual_core.x),
            .completions_y = static_cast<uint32_t>(completions.virtual_core.y),
            .completions_addr = completions.addr,
            .completion_slots = host_rdma::MAX_DOMAINS,
            .flows_per_slot = host_rdma::FLOWS_PER_DOMAIN,
            .own_domain_slot = host_rdma::OWN_DOMAIN_SLOT,
        };
        for (const auto& [node, channels] : info.channels_toward) {
            chip.entries[node_name(node)] = channels;
        }
        chip.dram_read_alignment = info.dram_read_alignment;
        for (const auto& core : info.dram_cores) {
            chip.dram_cores.emplace_back(static_cast<uint32_t>(core.x), static_cast<uint32_t>(core.y));
        }
        for (const auto& [id, slot] : info.sources) {
            chip.sources[id] = slot;
        }
        chip.transfer_row = info.transfer_row;
        impl->services.push_back(service);
        impl->chips.push_back(std::move(chip));
    }

    std::unique_ptr<HostRdmaServices> services(new HostRdmaServices(std::move(impl)));
    log_info(tt::LogFabric, "host_rdma: {}", services->describe());
    return services;
}

const std::vector<HostRdmaChipService>& HostRdmaServices::chips() const { return impl_->chips; }

std::vector<std::array<uint32_t, HostRdmaChipService::FLOWS>> HostRdmaServices::read_completions(
    uint32_t source) const {
    std::vector<std::array<uint32_t, HostRdmaChipService::FLOWS>> rows;
    rows.reserve(impl_->services.size());
    for (const auto& service : impl_->services) {
        std::array<uint32_t, HostRdmaChipService::FLOWS> row{};
        for (uint32_t flow = 0; flow < row.size(); ++flow) {
            row[flow] = service->completions(source, flow);
        }
        rows.push_back(row);
    }
    return rows;
}

void HostRdmaServices::clear_transfers() {
    for (const auto& service : impl_->services) {
        service->clear_transfers();
    }
}

void HostRdmaServices::stop() {
    if (!impl_) {
        return;
    }
    // Each service's destructor tells its kernel to terminate and waits for it.
    impl_->services.clear();
    impl_->chips.clear();
}

std::string HostRdmaServices::describe() const {
    std::string out = fmt::format("{} service(s)", impl_->chips.size());
    for (const HostRdmaChipService& chip : impl_->chips) {
        size_t channels = 0;
        for (const auto& [node, entries] : chip.entries) {
            channels = std::max<size_t>(channels, *std::max_element(entries.begin(), entries.end()) + 1);
        }
        out += fmt::format(
            "; asic {:#x} node {}:{} of domain {} on DRAM core ({},{}) layout {:#x}, {} channel(s) toward {} node(s), "
            "completions at {:#x}",
            chip.asic_id,
            chip.mesh_id,
            chip.chip_id,
            chip.domain,
            chip.service_x,
            chip.service_y,
            chip.layout_addr,
            channels,
            chip.entries.size(),
            chip.completions_addr);
    }
    return out;
}

}  // namespace tt::tt_metal::internal
