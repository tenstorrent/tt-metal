// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_metal/fabric/host_rdma/host_rdma.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>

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

namespace tt::tt_fabric::host_rdma {

struct ServiceKernel {
    ServiceCore core = ServiceCore::Dram;
    // Dram: launched by slow dispatch.
    std::unique_ptr<tt_metal::Program> program;
    // Tensix: enqueued on the mesh command queue.
    std::unique_ptr<tt_metal::distributed::MeshWorkload> workload;
};

namespace {

// exp 13 (measurement only): the test service's mode, or -1 for the library service.
int test_service_mode() {
    const char* v = std::getenv("TT_FDP_TEST_SERVICE");
    if (v == nullptr || v[0] == '\0') {
        return -1;
    }
    const std::string mode(v);
    if (mode == "data") {
        return 0;
    }
    if (mode == "l1") {
        return 1;
    }
    if (mode == "replay") {
        return 2;
    }
    TT_THROW("TT_FDP_TEST_SERVICE must be data, l1 or replay, not '{}'", mode);
}

namespace sabi = tt::tt_fabric::host_rdma::service_abi;

// How long drain() waits on a device-posted channel (the client's own timeout covers host-posted ones).
constexpr std::chrono::seconds kDevicePostedDrainTimeout{10};

std::unique_ptr<tt_metal::distributed::MeshWorkload> launch_on_tensix(
    tt_metal::distributed::MeshDevice& mesh_device, tt_metal::CoreCoord logical_core, uint32_t layout_addr) {
    tt_metal::Program program = tt_metal::CreateProgram();
    const auto kernel = tt_metal::CreateKernel(
        program,
        service_kernel_source(),
        logical_core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt_metal::NOC::RISCV_0_default,
            .defines = service_kernel_extra_defines()});
    tt_metal::SetRuntimeArgs(program, kernel, logical_core, {layout_addr});
    auto workload = std::make_unique<tt_metal::distributed::MeshWorkload>();
    workload->add_program(tt_metal::distributed::MeshCoordinateRange(mesh_device.shape()), std::move(program));
    tt_metal::distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), *workload, /*blocking=*/false);
    return workload;
}

std::unique_ptr<tt_metal::Program> launch_on_dram(
    tt_metal::distributed::MeshDevice& mesh_device,
    tt_metal::CoreCoord logical_core,
    tt_metal::NOC noc,
    uint32_t layout_addr) {
    auto program = std::make_unique<tt_metal::Program>(tt_metal::CreateProgram(mesh_device));
    // A DRAM-core kernel is not given the fabric defines (the packet header's routing mode) by its build.
    auto defines = mesh_device.impl().metal_context().get_control_plane().get_fabric_kernel_defines();
    for (const auto& [name, value] : service_kernel_extra_defines()) {
        defines[name] = value;
    }
    const auto kernel = tt_metal::CreateKernel(
        *program,
        service_kernel_source(),
        logical_core,
        tt_metal::DramConfig{.noc = noc, .defines = defines, .opt_level = tt_metal::KernelBuildOptLevel::O2});
    tt_metal::SetRuntimeArgs(*program, kernel, logical_core, {layout_addr});
    auto* device = mesh_device.get_devices().front();
    program->impl().compile(device, /*force_slow_dispatch=*/true);
    tt_metal::slow_dispatch::WriteRuntimeArgsToDevice(*device, *program, /*force_slow_dispatch=*/true);
    tt_metal::slow_dispatch::LaunchProgramAsync(*device, *program, /*force_slow_dispatch=*/true);
    return program;
}

std::unique_ptr<ServiceKernel> launch_service_kernel(
    tt_metal::distributed::MeshDevice& mesh_device,
    tt_metal::CoreCoord logical_core,
    ServiceCore core,
    tt_metal::NOC dram_noc,
    uint32_t layout_addr) {
    auto kernel = std::make_unique<ServiceKernel>();
    kernel->core = core;
    if (core == ServiceCore::Dram) {
        kernel->program = launch_on_dram(mesh_device, logical_core, dram_noc, layout_addr);
    } else if (core == ServiceCore::Tensix) {
        kernel->workload = launch_on_tensix(mesh_device, logical_core, layout_addr);
    }  // TensixInCallerProgram: the caller launches the kernel in its own program.
    return kernel;
}

// Waits for the service kernel to exit. The caller has told it to terminate.
void finish_service_kernel(tt_metal::distributed::MeshDevice& mesh_device, const ServiceKernel& kernel) {
    if (kernel.core == ServiceCore::TensixInCallerProgram) {
        return;  // The caller waits for its own program.
    }
    if (kernel.core == ServiceCore::Dram) {
        tt_metal::slow_dispatch::WaitProgramDone(*mesh_device.get_devices().front(), *kernel.program);
    } else {
        tt_metal::distributed::Finish(mesh_device.mesh_command_queue(0));
    }
}

sabi::Channel inactive_channel_entry(const fabric_connection_info_t& router, uint32_t max_payload) {
    sabi::Channel entry{};
    entry.max_payload = tt::round_down(max_payload, sabi::NOC_ALIGNMENT);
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

std::shared_ptr<HostRdmaService> HostRdmaService::create(
    std::shared_ptr<tt_metal::distributed::MeshDevice> mesh_device,
    tt_metal::CoreCoord logical_core,
    ServiceCore core) {
    TT_FATAL(mesh_device != nullptr, "The host_rdma service needs a mesh device");
    return std::shared_ptr<HostRdmaService>(new HostRdmaService(std::move(mesh_device), logical_core, core));
}

HostRdmaService::HostRdmaService(
    std::shared_ptr<tt_metal::distributed::MeshDevice> mesh_device,
    tt_metal::CoreCoord logical_core,
    ServiceCore core) :
    mesh_device_(std::move(mesh_device)),
    context_(mesh_device_->impl().metal_context()),
    cluster_(context_.get_cluster()),
    core_(core) {
    const auto& hal = context_.hal();
    const auto& fabric_context = context_.get_control_plane().get_fabric_context();
    TT_FATAL(mesh_device_->get_devices().size() == 1, "The host_rdma service runs on a unit mesh (one chip)");
    chip_ = mesh_device_->get_devices().front()->id();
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
        virtual_core_ = mesh_device_->virtual_core_from_logical_core(logical_core, CoreType::DRAM);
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
        virtual_core_ = mesh_device_->worker_core_from_logical_core(logical_core);
    }
    l1_noc_offset_ = hal.get_l1_noc_offset(hal_core);

    const uint32_t l1_base = static_cast<uint32_t>(hal.get_dev_addr(hal_core, unreserved));
    const uint32_t l1_end = l1_base + static_cast<uint32_t>(hal.get_dev_size(hal_core, unreserved));
    layout_addr_ = tt::align(l1_base, sabi::LAYOUT_ALIGNMENT);
    const uint32_t routing_table_addr = tt::align(layout_addr_ + sizeof(sabi::Layout), sabi::LAYOUT_ALIGNMENT);
    const uint32_t routing_table_bytes = on_dram ? static_cast<uint32_t>(sizeof(routing_l1_info_t)) : 0;
    const uint32_t staging_addr = tt::align(routing_table_addr + routing_table_bytes, sabi::LAYOUT_ALIGNMENT);
    // The kernel pads each slot's header so its payload is PAYLOAD_ALIGNMENT aligned.
    const uint32_t staging_stride = tt::align(
        static_cast<uint32_t>(fabric_context.get_fabric_channel_buffer_size_bytes()) + sabi::PAYLOAD_ALIGNMENT,
        sabi::LAYOUT_ALIGNMENT);
    TT_FATAL(
        staging_addr + sabi::WINDOW * staging_stride <= l1_end,
        "The host_rdma service core's L1 cannot hold {} staging slots of {} B",
        sabi::WINDOW,
        staging_stride);

    auto layout = std::make_unique<sabi::Layout>();
    layout->header.staging_addr = staging_addr;
    layout->header.staging_stride = staging_stride;
    if (on_dram) {
        const auto routing_table_source = mesh_device_->worker_core_from_logical_core(tt_metal::CoreCoord{0, 0});
        layout->header.routing_table_addr = routing_table_addr;
        layout->header.routing_table_src_x = static_cast<uint32_t>(routing_table_source.x);
        layout->header.routing_table_src_y = static_cast<uint32_t>(routing_table_source.y);
    }
    writer_ = std::make_unique<tt_metal::distributed::CoreWriter>(
        cluster_, chip_, virtual_core_, staging_addr, l1_noc_offset_, "host_rdma service");
    writer_->write(layout.get(), sizeof(sabi::Layout), layout_addr_);
    tt_driver_atomics::sfence();
    barrier_service_core();

    kernel_ = launch_service_kernel(*mesh_device_, logical_core, core_, dram_noc, layout_addr_);
    client_ = std::make_unique<HostRdmaClient>(
        std::make_unique<OwnerServiceL1>(*writer_, cluster_, chip_, virtual_core_, l1_noc_offset_),
        ServiceInfo{
            .node = node_,
            .virtual_core = virtual_core_,
            .on_dram = on_dram,
            .l1_noc_offset = l1_noc_offset_,
            .layout_addr = layout_addr_,
            .channels_toward = {}});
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
        finish_service_kernel(*mesh_device_, *kernel_);
        if (test_service_mode() >= 0) {
            log_test_service_counters();
        }
    } catch (const std::exception& e) {
        log_warning(tt::LogFabric, "host_rdma: stopping the service on chip {} failed: {}", chip_, e.what());
    } catch (...) {
        log_warning(
            tt::LogFabric, "host_rdma: stopping the service on chip {} failed with an unknown exception", chip_);
    }
}

uint32_t HostRdmaService::channel_addr(uint32_t entry) const {
    return layout_addr_ + offsetof(sabi::Layout, channels) + entry * static_cast<uint32_t>(sizeof(sabi::Channel));
}

// exp 13: the test service writes its counters to the header's pad at exit, pad[8] = 1 last. An in-program service
// exits on its own after `terminate`, so wait for the flag.
void HostRdmaService::log_test_service_counters() const {
    const uint32_t pad = layout_addr_ + offsetof(sabi::Header, pad);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (read_word(pad + 8 * sizeof(uint32_t)) != 1) {
        if (std::chrono::steady_clock::now() > deadline) {
            log_warning(tt::LogFabric, "TESTSVC chip={}: the test service did not write its counters", chip_);
            return;
        }
    }
    uint32_t w[8];
    for (uint32_t i = 0; i < 8; i++) {
        w[i] = read_word(pad + i * sizeof(uint32_t));
    }
    if (const char* icount = std::getenv("TT_FDP_TEST_SERVICE_ICOUNT"); icount != nullptr && icount[0] != '\0') {
        const uint32_t staging = read_word(layout_addr_ + offsetof(sabi::Header, staging_addr));
        static constexpr const char* kSteps[] = {
            "pass", "retire", "fill", "req", "header", "read", "send", "slot", "write", "cal"};
        std::string line = fmt::format(
            "TESTICOUNT chip={} kind={} packets={}",
            chip_,
            read_word(staging) & 0xFF,
            read_word(staging + sizeof(uint32_t)));
        for (uint32_t i = 0; i < std::size(kSteps); i++) {
            line += fmt::format(
                " {}={}/{}",
                kSteps[i],
                read_word(staging + (2 + 2 * i) * sizeof(uint32_t)),
                read_word(staging + (3 + 2 * i) * sizeof(uint32_t)));
        }
        log_info(tt::LogFabric, "{}", line);
    }
    if (const char* pmc = std::getenv("TT_FDP_TEST_SERVICE_PMC"); pmc != nullptr && pmc[0] != '\0') {
        log_info(
            tt::LogFabric,
            "TESTPMC chip={} window_packets={} cycles={} instret={} ev3={} ev4={} sel3={} sel4={} packets={}",
            chip_,
            w[0],
            w[1],
            w[2],
            w[3],
            w[4],
            w[5],
            w[6],
            w[7]);
        return;
    }
    if (const char* prof = std::getenv("TT_FDP_TEST_SERVICE_PROFILE"); prof != nullptr && prof[0] == '1') {
        log_info(
            tt::LogFabric,
            "TESTPROF chip={} packets={} busy={} retire={} send={} idle={} form={} read={} slot_load={}",
            chip_,
            w[0],
            w[1],
            w[2],
            w[3],
            w[4],
            w[5],
            w[6],
            w[7]);
        return;
    }
    log_info(
        tt::LogFabric,
        "TESTSVC chip={} mode={} packets={} slot_waits={} wait_cycles={} span_cycles={} route_writes={} "
        "starve_cycles={} window_fulls={} delay_env={}",
        chip_,
        w[0],
        w[1],
        w[2],
        w[3],
        w[4],
        w[5],
        w[6],
        w[7],
        std::getenv("TT_FDP_TEST_SERVICE_DELAY") != nullptr ? std::getenv("TT_FDP_TEST_SERVICE_DELAY") : "0");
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

void HostRdmaService::channel_toward(FabricNodeId dst) {
    if (client_->info().channels_toward.contains(dst)) {
        return;
    }
    TT_FATAL(dst != node_, "A host_rdma write goes to another chip (the destination is the source, {})", node_);
    const auto eth_chans = context_.get_control_plane().get_forwarding_eth_chans_to_chip(node_, dst);
    TT_FATAL(!eth_chans.empty(), "No router on {} forwards toward {}", node_, dst);
    client_->add_channel(dst, host_channel_on(eth_chans.front()));
}

void HostRdmaService::open_channels_toward(std::span<const FabricNodeId> destinations) {
    for (const FabricNodeId& dst : destinations) {
        if (dst == node_) {
            continue;
        }
        for (const chan_id_t eth_chan : context_.get_control_plane().get_forwarding_eth_chans_to_chip(node_, dst)) {
            client_->add_channel(dst, host_channel_on(eth_chan));
        }
    }
}

uint32_t HostRdmaService::host_channel_on(chan_id_t eth_chan) {
    const uint32_t entry = channel_on(eth_chan);
    TT_FATAL(
        !channels_[entry].device_posts,
        "host_rdma: eth chan {} on chip {} was handed to a device core; the host cannot post on it",
        eth_chan,
        chip_);
    return entry;
}

// On the exit chip, the link's own router; elsewhere the router toward the exit chip on the link's routing plane, so
// the packets reach the exit chip on the plane whose router owns the link.
uint32_t HostRdmaService::channel_out_by(const internal::InterDomainPort& exit) {
    const auto& out_by = client_->info().channels_out_by;
    if (const auto it = out_by.find({exit.node, exit.eth_chan}); it != out_by.end()) {
        return it->second;
    }
    TT_FATAL(
        exit.has_router && exit.link_trained,
        "host_rdma: inter-domain port {} chan {} has no router (link trained: {})",
        exit.node,
        exit.eth_chan,
        exit.link_trained);
    chan_id_t eth_chan = exit.eth_chan;
    if (exit.node != node_) {
        const auto& control_plane = context_.get_control_plane();
        const auto direction = control_plane.get_forwarding_direction(node_, exit.node);
        TT_FATAL(direction.has_value(), "No router on {} forwards toward the exit chip {}", node_, exit.node);
        const auto eth_chans = control_plane.get_active_fabric_eth_channels_in_direction(node_, *direction);
        TT_FATAL(
            exit.plane < eth_chans.size(),
            "{} has {} routers toward {}, none on the exit link's routing plane {}",
            node_,
            eth_chans.size(),
            exit.node,
            exit.plane);
        eth_chan = eth_chans[exit.plane];
    }
    const uint32_t entry = host_channel_on(eth_chan);
    client_->add_exit_channel(exit, entry);
    return entry;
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
    const uint32_t max_payload = static_cast<uint32_t>(std::min<size_t>(
        fabric_context.get_fabric_max_payload_size_bytes(),
        router.buffer_size_bytes - fabric_context.get_fabric_packet_header_size_bytes()));

    const sabi::Channel entry = inactive_channel_entry(router, max_payload);
    cluster_.write_core(
        &entry,
        offsetof(sabi::Channel, queue),
        tt_cxy_pair(chip_, virtual_core_),
        channel_addr(ch.entry) + l1_noc_offset_);
    barrier_service_core();
    publish_word(channel_addr(ch.entry) + offsetof(sabi::Channel, active), 1);
    // Info level (exp 09): runs record which link each host_rdma flow binds and its packet size.
    log_info(
        tt::LogFabric,
        "host_rdma: service on chip {} serves {} eth chan {} as entry {} ({} slots, {} B payload per packet)",
        chip_,
        node_,
        eth_chan,
        ch.entry,
        entry.num_slots,
        entry.max_payload);
    channels_.push_back(ch);
    return ch.entry;
}

void HostRdmaService::write(const WriteRequest& request) { write_batch(std::span<const WriteRequest>(&request, 1)); }

void HostRdmaService::write_batch(std::span<const WriteRequest> requests) {
    for (const auto& request : requests) {
        if (request.exit.has_value()) {
            channel_out_by(*request.exit);
        } else {
            channel_toward(request.dst);
        }
    }
    client_->write_batch(requests);
}

void HostRdmaService::drain() {
    client_->drain();
    const auto deadline = std::chrono::steady_clock::now() + kDevicePostedDrainTimeout;
    for (const auto& ch : channels_) {
        if (!ch.device_posts) {
            continue;
        }
        // The device core owns `produced`; read both counters from the channel.
        const uint32_t base = channel_addr(ch.entry);
        while (read_word(base + offsetof(sabi::Channel, consumed)) !=
               read_word(base + offsetof(sabi::Channel, produced))) {
            TT_FATAL(
                std::chrono::steady_clock::now() < deadline,
                "host_rdma: the service on chip {} did not drain in {} s: {}",
                chip_,
                std::chrono::duration_cast<std::chrono::seconds>(kDevicePostedDrainTimeout).count(),
                describe());
        }
    }
}

DevicePostingChannel HostRdmaService::hand_channel_to_device(const WriteRequest& example) {
    TT_FATAL(
        !client_->info().channels_toward.contains(example.dst),
        "host_rdma: the channel toward {} on chip {} already carries host requests",
        example.dst,
        chip_);
    TT_FATAL(example.dst != node_, "A host_rdma write goes to another chip (the destination is the source, {})", node_);
    const auto eth_chans = context_.get_control_plane().get_forwarding_eth_chans_to_chip(node_, example.dst);
    TT_FATAL(!eth_chans.empty(), "No router on {} forwards toward {}", node_, example.dst);
    // Opened on the service but never registered with the client, so no host request can use it.
    const uint32_t entry = channel_on(eth_chans.front());
    Channel& ch = channels_[entry];
    TT_FATAL(
        !ch.device_posts && read_word(channel_addr(entry) + offsetof(sabi::Channel, produced)) == 0,
        "host_rdma: the channel toward {} on chip {} is already in use (host requests or another device core)",
        example.dst,
        chip_);
    ch.device_posts = true;
    return DevicePostingChannel{
        .service_virtual_core = virtual_core_,
        .channel_l1_addr = channel_addr(entry),
        .request = encode_request(example, node_)};
}

std::string HostRdmaService::describe() const {
    std::string out = fmt::format(
        "service on chip {} core {}: heartbeat {}",
        chip_,
        virtual_core_.str(),
        read_word(layout_addr_ + offsetof(sabi::Header, heartbeat)));
    for (const auto& ch : channels_) {
        sabi::Channel entry{};
        cluster_.read_core(
            &entry,
            offsetof(sabi::Channel, queue),
            tt_cxy_pair(chip_, virtual_core_),
            channel_addr(ch.entry) + l1_noc_offset_);
        out += fmt::format(
            "; eth chan {}: produced {}, consumed {}, router credits {} ({} slots)",
            ch.eth_chan,
            entry.produced,
            entry.consumed,
            entry.credits,
            entry.num_slots);
    }
    return out;
}

const char* service_kernel_source() {
    return test_service_mode() >= 0 ? "tests/tt_metal/tt_fabric/test_infra/kernels/host_rdma_test_service.cpp"
                                    : kServiceKernelSource;
}

std::map<std::string, std::string> service_kernel_extra_defines() {
    const int mode = test_service_mode();
    if (mode < 0) {
        return {};
    }
    std::map<std::string, std::string> defines{{"TEST_SERVICE_MODE", std::to_string(mode)}};
    if (const char* delay = std::getenv("TT_FDP_TEST_SERVICE_DELAY"); delay != nullptr && delay[0] != '\0') {
        defines["TEST_SERVICE_DELAY"] = std::to_string(std::stoul(delay));
    }
    if (const char* prof = std::getenv("TT_FDP_TEST_SERVICE_PROFILE"); prof != nullptr && prof[0] == '1') {
        defines["TEST_SERVICE_PROFILE"] = "1";
    }
    // TT_FDP_TEST_SERVICE_PMC=<ev3>,<ev4>: the PMC window (selects as in TT_METAL_PROFILE_RISCV_PMC, hex or decimal).
    if (const char* pmc = std::getenv("TT_FDP_TEST_SERVICE_PMC"); pmc != nullptr && pmc[0] != '\0') {
        const std::string sel(pmc);
        const auto comma = sel.find(',');
        defines["TEST_SERVICE_PMC_EV3"] = std::to_string(std::stoul(sel.substr(0, comma), nullptr, 0));
        defines["TEST_SERVICE_PMC_EV4"] =
            comma == std::string::npos ? "0" : std::to_string(std::stoul(sel.substr(comma + 1), nullptr, 0));
    }
    if (const char* icount = std::getenv("TT_FDP_TEST_SERVICE_ICOUNT"); icount != nullptr && icount[0] != '\0') {
        defines["TEST_SERVICE_ICOUNT"] = std::string(1, icount[0]);
    }
    if (const char* group = std::getenv("TT_FDP_TEST_SERVICE_GROUP"); group != nullptr && group[0] != '\0') {
        defines["TEST_SERVICE_GROUP"] = std::to_string(std::stoul(group));
    }
    if (const char* opt = std::getenv("TT_FDP_TEST_SERVICE_OPT"); opt != nullptr && opt[0] != '\0') {
        defines["TEST_SERVICE_OPT"] = std::to_string(std::stoul(opt));
    }
    if (const char* flush = std::getenv("TT_FDP_TEST_SERVICE_FLUSH"); flush != nullptr && flush[0] != '\0') {
        defines["TEST_SERVICE_FLUSH"] = std::string(1, flush[0]);
    }
    return defines;
}

}  // namespace tt::tt_fabric::host_rdma
