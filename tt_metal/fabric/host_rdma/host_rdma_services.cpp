// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <internal/host_rdma_services.hpp>

#include <algorithm>
#include <unordered_map>
#include <utility>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>
#include <tt_stl/small_vector.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/mesh_device_view.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/device/device_impl.hpp"
#include "llrt/hal.hpp"
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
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

// The first DRAM core metal takes on `chip` whose NIU is in stream mode on the NoC the fabric routers credit the
// service on (HostRdmaService's placement rule). Under TT_METAL_DRAM_KERNEL_SEATS, metal takes only the seats that
// names.
CoreCoord service_core_of(MetalContext& context, ChipId chip) {
    const auto& soc_desc = context.get_cluster().get_soc_desc(chip);
    const auto& router_config =
        context.get_control_plane().get_fabric_context().get_builder_context().get_fabric_router_config();
    const uint32_t credit_noc = router_config.requires_forced_assignment_to_noc1() ? 1 : 0;
    for (const CoreCoord& logical : soc_desc.get_metal_dram_cores(tt::CoordSystem::LOGICAL)) {
        const uint8_t noc2axi_nius =
            soc_desc.get_dram_endpoint_noc_mask(soc_desc.get_physical_dram_core_from_logical(logical));
        if (((noc2axi_nius >> credit_noc) & 1u) == 0) {
            return logical;
        }
    }
    TT_THROW(
        "Chip {} has no DRAM core for the host_rdma service on NOC{} (see TT_METAL_DRAM_KERNEL_SEATS)",
        chip,
        credit_noc);
}

}  // namespace

struct HostRdmaServices::Impl {
    std::shared_ptr<distributed::MeshDevice> mesh_device;
    MetalContext* context = nullptr;
    // One unit submesh per coordinate of the mesh, in the same order on every rank.
    std::vector<std::shared_ptr<distributed::MeshDevice>> unit_meshes;
    // Per local chip, in step: the service and what a client needs of it.
    std::vector<std::shared_ptr<host_rdma::HostRdmaService>> services;
    // Per local chip: the mesh that held it before start, given back after its unit submesh closes.
    std::vector<std::pair<Device*, std::shared_ptr<distributed::MeshDevice>>> owners;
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
    ttsl::SmallVector<uint32_t> unit_dims(mesh_device->shape().dims(), 1);
    const distributed::MeshShape unit_shape(unit_dims);
    // TODO #20966: a submesh takes its devices' mesh back-pointer; each local chip gets back the mesh that held it (the
    // one the model runs on), which slow dispatch validates against and the profiler reads.
    std::unordered_map<ChipId, std::shared_ptr<distributed::MeshDevice>> owners;
    for (IDevice* device : mesh_device->get_devices()) {
        owners[device->id()] = device->get_mesh_device();
    }
    // Creating a submesh splits the mesh's communicator and closing one is collective too, so every rank creates the
    // same unit submeshes in the same order: one per coordinate of the whole mesh, its own chips and its peers'. Only a
    // submesh with a local chip gets a service; the others are kept to close in step.
    for (const distributed::MeshCoordinate& coord : distributed::MeshCoordinateRange(mesh_device->shape())) {
        auto unit_mesh = mesh_device->create_submesh(unit_shape, coord);
        const std::vector<Device*> local = unit_mesh->impl().get_devices();
        impl->unit_meshes.push_back(unit_mesh);
        if (local.empty()) {
            continue;
        }
        const ChipId chip_id = local.front()->id();
        local.front()->set_mesh_device(owners.at(chip_id));
        impl->owners.emplace_back(local.front(), owners.at(chip_id));

        // The service zeroes its completion counters as it starts.
        auto service = host_rdma::HostRdmaService::create(
            unit_mesh, service_core_of(context, chip_id), host_rdma::ServiceCore::Dram, domain);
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
        for (const auto& [id, entry] : info.domains) {
            chip.domains[id] = entry;
        }
        for (const auto& [id, slot] : info.sources) {
            chip.sources[id] = slot;
        }
        impl->services.push_back(std::move(service));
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

void HostRdmaServices::stop() {
    if (!impl_) {
        return;
    }
    // Each service's destructor tells its kernel to terminate and waits for it.
    impl_->services.clear();
    impl_->chips.clear();
    // Closing a unit submesh points its chip at the submesh's parent; give each chip back the mesh that held it.
    impl_->unit_meshes.clear();
    for (const auto& [device, owner] : impl_->owners) {
        device->set_mesh_device(owner);
    }
    impl_->owners.clear();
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
