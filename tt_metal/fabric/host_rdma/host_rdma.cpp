// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/host_rdma/host_rdma.hpp"

#include <algorithm>
#include <chrono>

#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-umd/driver_atomics.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/utils/math.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <hostdevcommon/fabric_common.h>

#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "impl/program/slow_dispatch.hpp"
#include "llrt/hal.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"
#include "tt_metal/distributed/core_writer.hpp"
#include "tt_metal/distributed/mesh_device_impl.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/builder/fabric_builder_helpers.hpp"
#include "tt_metal/fabric/builder/fabric_stream_assignment.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/host_rdma_service_abi.hpp"
#include <internal/fabric/inter_domain.hpp>

namespace tt::tt_fabric::host_rdma {

struct ServiceKernel {
    ServiceCore core = ServiceCore::Dram;
    // Dram: launched by slow dispatch.
    std::unique_ptr<tt_metal::Program> program;
    // Tensix: enqueued on the mesh command queue.
    std::unique_ptr<tt_metal::distributed::MeshWorkload> workload;
};

namespace {

namespace sabi = tt::tt_fabric::host_rdma::service_abi;

std::unique_ptr<tt_metal::distributed::MeshWorkload> launch_on_tensix(
    tt_metal::distributed::MeshDevice& mesh_device,
    tt_metal::IDevice& device,
    tt_metal::CoreCoord logical_core,
    uint32_t layout_addr) {
    tt_metal::Program program = tt_metal::CreateProgram();
    const auto kernel = tt_metal::CreateKernel(
        program,
        "tt_metal/fabric/impl/kernels/host_rdma_service.cpp",
        logical_core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = tt_metal::NOC::RISCV_0_default});
    tt_metal::SetRuntimeArgs(program, kernel, logical_core, {layout_addr});
    auto workload = std::make_unique<tt_metal::distributed::MeshWorkload>();
    const tt_metal::distributed::MeshCoordinate coord = mesh_device.get_view().find_device(device.id());
    workload->add_program(tt_metal::distributed::MeshCoordinateRange(coord, coord), std::move(program));
    tt_metal::distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), *workload, /*blocking=*/false);
    return workload;
}

std::unique_ptr<tt_metal::Program> launch_on_dram(
    tt_metal::distributed::MeshDevice& mesh_device,
    tt_metal::IDevice& device,
    tt_metal::CoreCoord logical_core,
    tt_metal::NOC noc,
    uint32_t layout_addr) {
    auto program = std::make_unique<tt_metal::Program>(tt_metal::CreateProgram(mesh_device));
    // A DRAM-core kernel is not given the fabric defines (the packet header's routing mode) by its build.
    const auto kernel = tt_metal::CreateKernel(
        *program,
        "tt_metal/fabric/impl/kernels/host_rdma_service.cpp",
        logical_core,
        tt_metal::DramConfig{
            .noc = noc,
            .defines = mesh_device.impl().metal_context().get_control_plane().get_fabric_kernel_defines(),
            .opt_level = tt_metal::KernelBuildOptLevel::O2});
    tt_metal::SetRuntimeArgs(*program, kernel, logical_core, {layout_addr});
    program->impl().compile(&device, /*force_slow_dispatch=*/true);
    tt_metal::slow_dispatch::WriteRuntimeArgsToDevice(device, *program, /*force_slow_dispatch=*/true);
    tt_metal::slow_dispatch::LaunchProgramAsync(device, *program, /*force_slow_dispatch=*/true);
    return program;
}

std::unique_ptr<ServiceKernel> launch_service_kernel(
    tt_metal::distributed::MeshDevice& mesh_device,
    tt_metal::IDevice& device,
    tt_metal::CoreCoord logical_core,
    ServiceCore core,
    tt_metal::NOC dram_noc,
    uint32_t layout_addr) {
    auto kernel = std::make_unique<ServiceKernel>();
    kernel->core = core;
    if (core == ServiceCore::Dram) {
        kernel->program = launch_on_dram(mesh_device, device, logical_core, dram_noc, layout_addr);
    } else {
        kernel->workload = launch_on_tensix(mesh_device, device, logical_core, layout_addr);
    }
    return kernel;
}

// Waits for the service kernel to exit. The caller has told it to terminate.
void finish_service_kernel(
    tt_metal::distributed::MeshDevice& mesh_device, tt_metal::IDevice& device, const ServiceKernel& kernel) {
    if (kernel.core == ServiceCore::Dram) {
        tt_metal::slow_dispatch::WaitProgramDone(device, *kernel.program);
    } else {
        tt_metal::distributed::Finish(mesh_device.mesh_command_queue(0));
    }
}

// The first DRAM core metal takes on `chip` whose NIU is in stream mode on the NoC the fabric routers credit the
// service on. Under TT_METAL_DRAM_KERNEL_SEATS, metal takes only the seats that names.
tt_metal::CoreCoord dram_service_core(tt::tt_metal::MetalContext& context, ChipId chip) {
    const auto& soc_desc = context.get_cluster().get_soc_desc(chip);
    const auto& router_config =
        context.get_control_plane().get_fabric_context().get_builder_context().get_fabric_router_config();
    const uint32_t credit_noc = router_config.requires_forced_assignment_to_noc1() ? 1 : 0;
    for (const tt_metal::CoreCoord& logical : soc_desc.get_metal_dram_cores(tt::CoordSystem::LOGICAL)) {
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

// The chip's place among the mesh graph's chips, which every process of the domain counts the same.
std::optional<uint32_t> link_row(const MeshGraph& mesh_graph, FabricNodeId node) {
    uint32_t row = node.chip_id;
    for (const MeshId mesh : mesh_graph.get_mesh_ids()) {
        if (*mesh < *node.mesh_id) {
            row += static_cast<uint32_t>(mesh_graph.get_mesh_shape(mesh).mesh_size());
        }
    }
    return row < sabi::MAX_LINK_ROWS ? std::optional(row) : std::nullopt;
}

std::vector<tt_metal::CoreCoord> dram_cores(const tt::Cluster& cluster, ChipId chip) {
    std::vector<tt_metal::CoreCoord> cores;
    for (const tt::umd::CoreCoord& core :
         cluster.get_soc_desc(chip).get_cores(CoreType::DRAM, tt::CoordSystem::TRANSLATED)) {
        cores.emplace_back(core.x, core.y);
    }
    return cores;
}

sabi::ChannelEntry inactive_channel_entry(const fabric_connection_info_t& router) {
    sabi::ChannelEntry entry{};
    entry.direction = router.edm_direction;
    entry.router_x = router.edm_noc_x;
    entry.router_y = router.edm_noc_y;
    entry.slots_base = router.edm_buffer_base_addr;
    entry.num_slots = router.num_buffers_per_channel;
    entry.slot_bytes = router.buffer_size_bytes;
    entry.free_slots_stream = router.worker_free_slots_stream_id;
    entry.connection_semaphore_addr = router.edm_connection_handshake_addr;
    entry.connection_info_addr = router.edm_worker_location_info_addr;
    entry.producer_cursor_addr = router.buffer_index_semaphore_id;
    return entry;
}

// The owner's view of the service core's L1: posted writes through its CoreWriter, reads through the cluster.
class OwnerServiceL1 final : public ServiceL1 {
public:
    OwnerServiceL1(
        const tt_metal::distributed::CoreWriter& writer,
        const tt::Cluster& cluster,
        ChipId chip,
        tt_metal::CoreCoord core,
        uint64_t l1_noc_offset) :
        writer_(writer), cluster_(cluster), chip_(chip), core_(core), l1_noc_offset_(l1_noc_offset) {}
    void write(uint32_t addr, const void* src, size_t bytes) override {
        writer_.write(src, static_cast<uint32_t>(bytes), addr);
    }
    void read(uint32_t addr, void* dst, size_t bytes) const override {
        cluster_.read_core(dst, static_cast<uint32_t>(bytes), tt_cxy_pair(chip_, core_), addr + l1_noc_offset_);
    }
    void fence() override { tt_driver_atomics::sfence(); }

private:
    const tt_metal::distributed::CoreWriter& writer_;
    const tt::Cluster& cluster_;
    ChipId chip_;
    tt_metal::CoreCoord core_;
    uint64_t l1_noc_offset_;
};

}  // namespace

std::map<ChipId, std::shared_ptr<HostRdmaService>> HostRdmaService::create(
    const std::shared_ptr<tt_metal::distributed::MeshDevice>& mesh_device,
    ServiceCore core,
    DomainId domain,
    tt_metal::CoreCoord tensix_core) {
    TT_FATAL(mesh_device != nullptr, "The host_rdma service needs a mesh device");
    // Posters write neighbouring bytes of the posted counts. On Wormhole the driver rewrites the whole word.
    TT_FATAL(
        mesh_device->arch() == tt::ARCH::BLACKHOLE,
        "The host_rdma service runs on Blackhole only, not on {}",
        mesh_device->arch());
    // Tensix teardown finishes the entire mesh queue. Waiting on a sibling persistent kernel (or on
    // a barrier with another rank) before that sibling is signalled would deadlock.
    TT_FATAL(
        core != ServiceCore::Tensix ||
            (mesh_device->num_devices() == 1 && !tt_metal::distributed::UsingDistributedEnvironment()),
        "A Tensix host_rdma service requires a single-device mesh and a single process");
    tt::tt_metal::MetalContext& context = mesh_device->impl().metal_context();
    std::map<ChipId, std::shared_ptr<HostRdmaService>> services;
    std::optional<CompletionRegion> region;
    for (tt_metal::IDevice* device : mesh_device->get_devices()) {
        const tt_metal::CoreCoord logical_core =
            core == ServiceCore::Dram ? dram_service_core(context, device->id()) : tensix_core;
        auto service =
            std::shared_ptr<HostRdmaService>(new HostRdmaService(mesh_device, device, logical_core, core, domain));
        // A source uses its own region for the destination atomic. Check before any channel opens.
        const auto current = service->completion_region();
        TT_FATAL(
            !region || *region == current,
            "Inconsistent host_rdma completion placement on chip {} in domain {} (check TT_METAL_DRAM_KERNEL_SEATS)",
            device->id(),
            domain);
        region = current;
        services.emplace(device->id(), std::move(service));
    }
    return services;
}

HostRdmaService::HostRdmaService(
    std::shared_ptr<tt_metal::distributed::MeshDevice> mesh_device,
    tt_metal::IDevice* device,
    tt_metal::CoreCoord logical_core,
    ServiceCore core,
    DomainId domain) :
    mesh_device_(std::move(mesh_device)),
    device_(device),
    context_(mesh_device_->impl().metal_context()),
    cluster_(context_.get_cluster()),
    chip_(device_->id()),
    core_(core) {
    const auto& hal = context_.hal();
    const auto& fabric_context = context_.get_control_plane().get_fabric_context();
    node_ = context_.get_control_plane().get_fabric_node_id_from_physical_chip_id(chip_);
    const bool on_dram = core_ == ServiceCore::Dram;
    const auto hal_core =
        on_dram ? tt::tt_metal::HalProgrammableCoreType::DRAM : tt::tt_metal::HalProgrammableCoreType::TENSIX;
    const auto unreserved =
        on_dram ? tt::tt_metal::HalL1MemAddrType::UNRESERVED : tt::tt_metal::HalL1MemAddrType::DEFAULT_UNRESERVED;
    tt_metal::NOC dram_noc = tt_metal::NOC::NOC_0;
    if (on_dram) {
        TT_FATAL(
            hal.has_programmable_core_type(hal_core),
            "The host_rdma service on a DRAM core needs DRAM programmable cores");
        virtual_core_ = device_->virtual_core_from_logical_core(logical_core, CoreType::DRAM);
        // Metal runs firmware on, and holds the seat of, only the DRAM cores it takes.
        const auto metal_cores = cluster_.get_soc_desc(chip_).get_metal_dram_cores(tt::CoordSystem::TRANSLATED);
        TT_FATAL(
            std::find(metal_cores.begin(), metal_cores.end(), virtual_core_) != metal_cores.end(),
            "DRAM core {} of chip {} is not one metal takes (see TT_METAL_DRAM_KERNEL_SEATS)",
            logical_core.str(),
            chip_);
        // The router credits the service at a plain L1 address on its own NoC, which reaches DRAM-core L1 only
        // through a NIU in stream mode.
        const auto& router_config = fabric_context.get_builder_context().get_fabric_router_config();
        dram_noc = router_config.requires_forced_assignment_to_noc1() ? tt_metal::NOC::NOC_1 : tt_metal::NOC::NOC_0;
        const uint8_t noc2axi_nius = cluster_.get_soc_desc(chip_).get_dram_endpoint_noc_mask(virtual_core_);
        TT_FATAL(
            ((noc2axi_nius >> static_cast<uint8_t>(dram_noc)) & 1u) == 0,
            "DRAM core {} of chip {} serves DRAM on NOC{}, which the fabric routers credit the host_rdma service on",
            logical_core.str(),
            chip_,
            static_cast<uint32_t>(dram_noc));
    } else {
        virtual_core_ = device_->worker_core_from_logical_core(logical_core);
    }
    l1_noc_offset_ = hal.get_l1_noc_offset(hal_core);

    const uint32_t l1_base = static_cast<uint32_t>(hal.get_dev_addr(hal_core, unreserved));
    const uint32_t l1_end = l1_base + static_cast<uint32_t>(hal.get_dev_size(hal_core, unreserved));
    layout_addr_ = tt::align(l1_base, sabi::LAYOUT_ALIGNMENT);
    const uint32_t routing_table_addr = tt::align(layout_addr_ + sizeof(sabi::Layout), sabi::LAYOUT_ALIGNMENT);
    const uint32_t routing_table_bytes = on_dram ? static_cast<uint32_t>(sizeof(routing_l1_info_t)) : 0;
    const uint32_t dram_read_alignment = hal.get_read_alignment(tt::tt_metal::HalMemType::DRAM);
    // Keeps every packet's source aligned if its request's is.
    const uint32_t payload_alignment = std::max(sabi::NOC_ALIGNMENT, dram_read_alignment);
    const uint32_t fabric_payload = static_cast<uint32_t>(fabric_context.get_fabric_max_payload_size_bytes());
    TT_FATAL(
        fabric_payload >= payload_alignment,
        "The host_rdma service needs fabric packets of at least {} B, the alignment of its reads, not {} B (see "
        "FabricRouterConfig::max_packet_payload_size_bytes)",
        payload_alignment,
        fabric_payload);
    max_payload_ = tt::round_down(fabric_payload, payload_alignment);
    const uint32_t staging_alignment = std::max(sabi::LAYOUT_ALIGNMENT, dram_read_alignment);
    const uint32_t staging_addr = tt::align(routing_table_addr + routing_table_bytes, staging_alignment);
    // Staging is the rest of the core's L1. A slot's header is padded so that its payload has the DRAM read alignment.
    const uint32_t header_bytes = static_cast<uint32_t>(fabric_context.get_fabric_packet_header_size_bytes());
    const uint32_t header_pad = (dram_read_alignment - header_bytes % dram_read_alignment) % dram_read_alignment;
    const uint32_t staging_stride = tt::align(header_pad + header_bytes + fabric_payload, staging_alignment);
    TT_FATAL(
        staging_addr + staging_stride <= l1_end,
        "The host_rdma service's control blocks leave no room in its core's L1 for a packet of {} B",
        staging_stride);
    const uint32_t staging_slots = std::min(sabi::WINDOW, (l1_end - staging_addr) / staging_stride);

    const ServiceInfo info{
        .node = node_,
        .domain = domain,
        .virtual_core = virtual_core_,
        .on_dram = on_dram,
        .l1_noc_offset = l1_noc_offset_,
        .layout_addr = layout_addr_,
        .channels_toward = {},
        .dram_read_alignment = dram_read_alignment,
        .dram_cores = dram_cores(cluster_, chip_),
        .domains = {},
        .sources = {{domain, OWN_DOMAIN_SLOT}},
        .link_row = link_row(context_.get_control_plane().get_mesh_graph(), node_)};

    auto layout = std::make_unique<sabi::Layout>();
    layout->header.staging_addr = staging_addr;
    layout->header.staging_stride = staging_stride;
    layout->header.staging_slots = staging_slots;
    layout->header.max_payload = max_payload_;
    if (on_dram) {
        const auto routing_table_source = device_->worker_core_from_logical_core(tt_metal::CoreCoord{0, 0});
        layout->header.routing_table_addr = routing_table_addr;
        layout->header.routing_table_src_x = static_cast<uint32_t>(routing_table_source.x);
        layout->header.routing_table_src_y = static_cast<uint32_t>(routing_table_source.y);
    }
    writer_ = std::make_unique<tt_metal::distributed::CoreWriter>(
        cluster_, chip_, virtual_core_, staging_addr, l1_noc_offset_, "host_rdma service");
    client_ = std::make_unique<HostRdmaClient>(
        std::make_unique<OwnerServiceL1>(*writer_, cluster_, chip_, virtual_core_, l1_noc_offset_), info);
    writer_->write(layout.get(), sizeof(sabi::Layout), layout_addr_);
    tt_driver_atomics::sfence();
    barrier_service_core();

    // Launch last. A throwing constructor would never run the destructor that signals this kernel.
    kernel_ = launch_service_kernel(*mesh_device_, *device_, logical_core, core_, dram_noc, layout_addr_);
}

void HostRdmaService::barrier_service_core() const {
    if (core_ == ServiceCore::Dram) {
        cluster_.l1_barrier(chip_);
    } else {
        cluster_.l1_barrier(chip_, {virtual_core_});
    }
}

HostRdmaService::~HostRdmaService() noexcept {
    try {
        publish_word(layout_addr_ + offsetof(sabi::Header, terminate), 1);
        finish_service_kernel(*mesh_device_, *device_, *kernel_);
    } catch (const std::exception& e) {
        log_warning(tt::LogFabric, "host_rdma: stopping the service on chip {} failed: {}", chip_, e.what());
    } catch (...) {
        log_warning(
            tt::LogFabric, "host_rdma: stopping the service on chip {} failed with an unknown exception", chip_);
    }
}

uint32_t HostRdmaService::channel_addr(uint32_t entry) const {
    return layout_addr_ + offsetof(sabi::Layout, channels) + entry * static_cast<uint32_t>(sizeof(sabi::ChannelEntry));
}

void HostRdmaService::add_domain(DomainId domain, const DomainCompletions& completions) {
    TT_FATAL(
        domain != client_->info().domain,
        "The host_rdma service on {} counts writes into its own domain {} already",
        node_,
        domain);
    TT_FATAL(
        !client_->info().domains.contains(domain),
        "The host_rdma service on {} writes into domain {} already: remove it first",
        node_,
        domain);
    TT_FATAL(
        completions.slot < sabi::MAX_DOMAINS,
        "Completion slot {} is past the {} a domain hands out",
        completions.slot,
        sabi::MAX_DOMAINS);
    client_->add_domain(domain, completions);
}

void HostRdmaService::remove_domain(DomainId domain) {
    TT_FATAL(domain != client_->info().domain, "The host_rdma service on {} can't leave its own domain", node_);
    client_->remove_domain(domain);
}

void HostRdmaService::add_source(DomainId source, uint32_t slot) {
    TT_FATAL(slot < sabi::MAX_DOMAINS, "Completion slot {} is past the {} a domain hands out", slot, sabi::MAX_DOMAINS);
    const auto& sources = client_->info().sources;
    TT_FATAL(!sources.contains(source), "The chip of {} counts writes from domain {} already", node_, source);
    for (const auto& [other, taken] : sources) {
        TT_FATAL(taken != slot, "Completion slot {} on {} belongs to domain {}", slot, node_, other);
    }
    clear_completions(slot);
    client_->add_source(source, slot);
}

void HostRdmaService::remove_source(DomainId source) {
    TT_FATAL(source != client_->info().domain, "The host_rdma service on {} always counts its own domain", node_);
    const auto& sources = client_->info().sources;
    const auto it = sources.find(source);
    if (it == sources.end()) {
        return;
    }
    clear_completions(it->second);
    client_->remove_source(source);
}

void HostRdmaService::clear_completions(uint32_t slot) {
    constexpr auto row = static_cast<uint32_t>(sizeof(sabi::CompletionRow));
    zero_counters(completion_region().addr + slot * row, row);
}

void HostRdmaService::clear_transfers() {
    zero_counters(client_->info().link_completions().addr, sizeof(sabi::Layout::link_completions));
    client_->restart_transfers();
}

void HostRdmaService::zero_counters(uint32_t addr, size_t bytes) {
    const std::vector<uint32_t> zeros(bytes / sizeof(uint32_t));
    tt_driver_atomics::sfence();
    writer_->write(zeros.data(), static_cast<uint32_t>(bytes), addr);
    tt_driver_atomics::sfence();
    barrier_service_core();
}

uint32_t HostRdmaService::read_word(uint32_t addr) const {
    uint32_t value = 0;
    cluster_.read_core(&value, sizeof(value), tt_cxy_pair(chip_, virtual_core_), addr + l1_noc_offset_);
    return value;
}

void HostRdmaService::publish_word(uint32_t addr, uint32_t value) {
    tt_driver_atomics::sfence();
    writer_->write(&value, sizeof(value), addr);
    tt_driver_atomics::sfence();
}

void HostRdmaService::channels_toward(FabricNodeId dst) {
    if (client_->info().channels_toward.contains(dst)) {
        return;
    }
    TT_FATAL(dst != node_, "A host_rdma write goes to another chip (the destination is the source, {})", node_);
    // All of them at once: a flow picks among them, so one opened later would move flows to another router.
    open_channels_toward(std::span<const FabricNodeId>(&dst, 1));
    TT_FATAL(client_->info().channels_toward.contains(dst), "No router on {} forwards toward {}", node_, dst);
}

void HostRdmaService::open_channels_toward(std::span<const FabricNodeId> destinations) {
    for (const FabricNodeId& dst : destinations) {
        if (dst == node_) {
            continue;
        }
        for (const chan_id_t eth_chan : context_.get_control_plane().get_forwarding_eth_chans_to_chip(node_, dst)) {
            client_->add_channel(dst, channel_on(eth_chan));
        }
    }
}

uint32_t HostRdmaService::channel_on(chan_id_t eth_chan) {
    const auto& control_plane = context_.get_control_plane();
    for (const Channel& ch : channels_) {
        if (ch.eth_chan == eth_chan) {
            return ch.entry;
        }
    }
    TT_FATAL(
        channels_.size() < sabi::MAX_CHANNELS,
        "The host_rdma service on chip {} serves at most {} routers",
        chip_,
        sabi::MAX_CHANNELS);
    const auto& fabric_context = control_plane.get_fabric_context();
    const Channel ch{.entry = static_cast<uint32_t>(channels_.size()), .eth_chan = eth_chan};
    const fabric_connection_info_t router = control_plane.get_host_rdma_connection_info(node_, eth_chan);
    const size_t header_bytes = fabric_context.get_fabric_packet_header_size_bytes();
    TT_FATAL(
        router.buffer_size_bytes >= header_bytes + max_payload_,
        "The router on eth chan {} takes packets of {} B, too few for the service's {} B of payload",
        eth_chan,
        router.buffer_size_bytes,
        max_payload_);

    const sabi::ChannelEntry entry = inactive_channel_entry(router);
    cluster_.write_core(
        &entry,
        offsetof(sabi::ChannelEntry, queue),
        tt_cxy_pair(chip_, virtual_core_),
        channel_addr(ch.entry) + l1_noc_offset_);
    barrier_service_core();
    // Entries open in order and none closes, so this one completes the mask.
    publish_word(
        layout_addr_ + offsetof(sabi::Layout, header) + offsetof(sabi::Header, active_channels), (2u << ch.entry) - 1);
    log_debug(
        tt::LogFabric,
        "host_rdma: service on chip {} serves {} eth chan {} as entry {} ({} slots)",
        chip_,
        node_,
        eth_chan,
        ch.entry,
        entry.num_slots);
    channels_.push_back(ch);
    return ch.entry;
}

void HostRdmaService::write(const WriteRequest& request) { write_batch(std::span<const WriteRequest>(&request, 1)); }

void HostRdmaService::write_batch(std::span<const WriteRequest> requests) {
    for (const auto& request : requests) {
        // A peer domain's fabric nodes can reuse this domain's numbers: only the service's own domain checks them.
        if (request.dst_domain.value_or(client_->info().domain) == client_->info().domain) {
            channels_toward(request.dst);
        }
    }
    client_->write_batch(requests);
}

std::vector<LinkFence> HostRdmaService::write_transfer(std::span<const WriteRequest> writes) {
    for (const auto& write : writes) {
        channels_toward(write.dst);
    }
    return client_->write_transfer(writes);
}

size_t HostRdmaService::try_write_transfer(std::span<const WriteRequest> writes, std::vector<LinkFence>& fences) {
    for (const auto& write : writes) {
        channels_toward(write.dst);
    }
    return client_->try_write_transfer(writes, fences);
}

void HostRdmaService::drain() { client_->drain(); }

std::string HostRdmaService::describe() const {
    std::string out = fmt::format(
        "service on chip {} core {}: heartbeat {}",
        chip_,
        virtual_core_.str(),
        read_word(layout_addr_ + offsetof(sabi::Header, heartbeat)));
    sabi::Header header{};
    cluster_.read_core(&header, sizeof(header), tt_cxy_pair(chip_, virtual_core_), layout_addr_ + l1_noc_offset_);
    for (const auto& ch : channels_) {
        sabi::ChannelEntry entry{};
        cluster_.read_core(
            &entry,
            offsetof(sabi::ChannelEntry, queue),
            tt_cxy_pair(chip_, virtual_core_),
            channel_addr(ch.entry) + l1_noc_offset_);
        out += fmt::format(
            "; eth chan {}: {} requests waiting, {} consumed, router credits {} ({} slots)",
            ch.eth_chan,
            static_cast<uint8_t>(header.posted[ch.entry] - entry.consumed),
            entry.consumed,
            entry.credits,
            entry.num_slots);
    }
    return out;
}

void add_completions_to_metadata(
    internal::InterDomainMetadata& metadata, const HostRdmaService& service, DomainId peer) {
    const auto& sources = service.info().sources;
    const auto slot = sources.find(peer);
    TT_FATAL(slot != sources.end(), "Domain {} has no completion slot here: add_source first", peer);
    const CompletionRegion region = service.completion_region();
    metadata.completion_region_base = region.addr;
    metadata.assigned_domain_credit_slot = slot->second;
    metadata.flows_per_domain = sabi::FLOWS_PER_DOMAIN;
    metadata.completion_core_x = static_cast<uint32_t>(region.virtual_core.x);
    metadata.completion_core_y = static_cast<uint32_t>(region.virtual_core.y);
}

DomainCompletions completions_from_metadata(const internal::InterDomainMetadata& peer) {
    TT_FATAL(
        peer.flows_per_domain == sabi::FLOWS_PER_DOMAIN,
        "Domain {} counts {} flows per source domain, this build {}",
        peer.domain_id,
        peer.flows_per_domain,
        sabi::FLOWS_PER_DOMAIN);
    return DomainCompletions{
        .region =
            CompletionRegion{
                .virtual_core = tt_metal::CoreCoord(peer.completion_core_x, peer.completion_core_y),
                .addr = peer.completion_region_base},
        .slot = peer.assigned_domain_credit_slot};
}

}  // namespace tt::tt_fabric::host_rdma
