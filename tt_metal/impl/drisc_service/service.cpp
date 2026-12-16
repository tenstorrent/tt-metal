// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/drisc_service/service.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <sys/mman.h>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-umd/system_memory/sysmem_buffer.hpp>
#include <tt-umd/system_memory/system_memory_allocator.hpp>
#include <tt-umd/cluster_descriptor.hpp>
#include <tt-umd/driver_atomics.hpp>
#include <tt-umd/io_window/io_window.hpp>
#include <tt-umd-workload/cluster.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/buffers/dram_sender_topology.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/drisc_service/kernel/l1_layout.hpp"
#include "internal/tt-1xx/blackhole/noc/noc_parameters.h"
#include "llrt/metal_soc_descriptor.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_cluster.hpp"
#include "llrt/tt_elffile.hpp"
#include <tt-metalium/mesh/mesh_device.hpp>

namespace tt::tt_metal::internal::drisc_service {

namespace {

// The Blackhole PCIe tile passes NoC addresses below this to PCIe unchanged (KMD's noc_dma_limit).
constexpr uint64_t pcie_direct_window_end = 1ULL << 58;

// Written so a large IOVA cannot wrap the sum past the check.
bool below_pcie_direct_window_end(uint64_t iova, uint64_t size) {
    return iova <= pcie_direct_window_end && size <= pcie_direct_window_end - iova;
}

// Covers a launching client's whole attach, the longest any client holds the gate.
constexpr std::chrono::milliseconds gate_timeout{4 * abi::BOOT_TIMEOUT_MS};

// Issue windows this process holds, per chip; at most max_windows_per_chip each.
std::mutex window_count_mutex;
std::unordered_map<ChipId, uint32_t> window_count;

uint32_t pcie_noc_xy(tt::umd::Cluster& cluster, ChipId chip) {
    const auto pcie = cluster.get_soc_descriptor(chip).get_cores(CoreType::PCIE, CoordSystem::TRANSLATED);
    TT_FATAL(!pcie.empty(), "drisc_service: chip {} has no PCIe core", chip);
    return abi::noc_xy(pcie.front().x, pcie.front().y);
}

static_assert(max_clients_per_seat == abi::MAX_CLIENTS);
static_assert(queue_capacity == abi::CLIENT_QUEUE_CAPACITY);
static_assert(max_batch_copies == abi::BATCH_MAX_COMMANDS);
static_assert(stream_max_recv == abi::STREAM_MAX_RECV);
static_assert(stream_max_loads == abi::STREAM_MAX_LOADS);
static_assert(stream_max_txn_bytes == l1::BOUNCE_BUFFER_SIZE / 2);
static_assert(stream_dram_alignment == DRAM_ALIGNMENT);
static_assert(num_nocs == NUM_NOCS);
static_assert(__builtin_popcount(abi::NOC_ALIGNMENT) == 1, "validate_command checks it with a mask");

// The kernel trusts every field.
void validate_command(const abi::KernelCommand& command) {
    TT_FATAL(command.size != 0, "drisc_service: copy size is 0");
    TT_FATAL(
        (command.src_addr & (abi::NOC_ALIGNMENT - 1)) == 0 && (command.dst_addr & (abi::NOC_ALIGNMENT - 1)) == 0,
        "drisc_service: src {:#x} and dst {:#x} must be {} B aligned",
        command.src_addr,
        command.dst_addr,
        abi::NOC_ALIGNMENT);
    const uint64_t distance =
        command.src_addr < command.dst_addr ? command.dst_addr - command.src_addr : command.src_addr - command.dst_addr;
    TT_FATAL(
        (abi::command_kind(command) == abi::CMD_SINGLE && command.src_noc_xy_addr != command.dst_noc_xy_addr) ||
            distance >= command.size,
        "drisc_service: src {:#x} and dst {:#x} overlap over {} B",
        command.src_addr,
        command.dst_addr,
        command.size);
}

template <typename Done>
bool wait_until(std::chrono::milliseconds timeout, Done done) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!done()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

std::string elf_path(const std::string& root, uint32_t noc) {
    return fmt::format("{}runtime/hw/lib/blackhole/drisc_service_noc{}.elf", root, noc);
}

ll_api::ElfFile load_service_image(const std::string& path) {
    ll_api::ElfFile image;
    image.ReadImage(path);
    uint64_t build_vaddr = 0;
    const std::span<std::byte> bytes = image.GetSectionContents(abi::BUILD_BLOCK_SECTION, build_vaddr);
    TT_FATAL(
        bytes.size() >= sizeof(abi::KernelBuildBlock),
        "drisc_service: {} has no {} section",
        path,
        abi::BUILD_BLOCK_SECTION);
    abi::KernelBuildBlock build{};
    std::memcpy(&build, bytes.data(), sizeof(build));
    TT_FATAL(build.magic == abi::BUILD_BLOCK_MAGIC, "drisc_service: {} has an unstamped build block", path);
    TT_FATAL(
        build.abi_version == abi::ABI_VERSION,
        "drisc_service: {} was built for ABI version {}, host is {}",
        path,
        build.abi_version,
        abi::ABI_VERSION);
    return image;
}

bool service_image_valid(const std::string& path) {
    if (!std::filesystem::is_regular_file(path)) {
        return false;
    }
    try {
        ll_api::ElfFile image;
        image.ReadImage(path);
        uint64_t build_vaddr = 0;
        const std::span<std::byte> bytes = image.GetSectionContents(abi::BUILD_BLOCK_SECTION, build_vaddr);
        if (bytes.size() < sizeof(abi::KernelBuildBlock)) {
            return false;
        }
        abi::KernelBuildBlock build{};
        std::memcpy(&build, bytes.data(), sizeof(build));
        return build.magic == abi::BUILD_BLOCK_MAGIC && build.abi_version == abi::ABI_VERSION;
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace

void UnmapPages::operator()(void* va) const noexcept { ::munmap(va, size); }

namespace {

std::unique_ptr<void, UnmapPages> map_host_pages(size_t size) {
    void* va = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    TT_FATAL(va != MAP_FAILED, "drisc_service: mapping {} bytes of host memory failed: {}", size, std::strerror(errno));
    return std::unique_ptr<void, UnmapPages>(va, UnmapPages{size});
}

uint64_t pin_host_pages(ExitWrite& exit_write, void* va, size_t size) {
    const uint64_t iova = exit_write.pin(va, size);
    TT_FATAL(
        below_pcie_direct_window_end(iova, size),
        "drisc_service: host pages got IOVA {:#x}, past the {:#x} the PCIe tile passes through",
        iova,
        pcie_direct_window_end);
    return iova;
}

}  // namespace

std::unique_ptr<tt::umd::SysmemBuffer> allocate_host_buffer(
    tt::umd::Cluster& cluster, ChipId chip, size_t size, uint64_t& device_addr) {
    auto* allocator = cluster.get_chip(chip)->get_system_memory_allocator();
    TT_FATAL(allocator != nullptr, "drisc_service: chip {} has no system memory allocator", chip);
    // Never bound to the NoC: KMD hands out iATU regions from address 0 up, and tt-metal requires its own at 0.
    auto buffer = allocator->allocate_buffer(size, /*bind_to_noc=*/false);
    TT_FATAL(
        below_pcie_direct_window_end(buffer->get_iova(), size),
        "drisc_service: host buffer on chip {} got IOVA {:#x}, past the {:#x} its PCIe tile passes through. KMD 2.9 "
        "hands out 64-bit IOVAs once a chip's low 4 GiB runs out (tt-kmd#268): use KMD 2.10, or dma_address_bits=58",
        chip,
        buffer->get_iova(),
        pcie_direct_window_end);
    device_addr = buffer->get_iova();
    std::memset(buffer->get_va(), 0, size);
    return buffer;
}

namespace {

uint16_t noc_xy_addr(const tt::umd::CoreCoord& core) { return static_cast<uint16_t>(abi::noc_xy(core.x, core.y)); }

// Every NoC endpoint of DRAM view `bank`, TRANSLATED.
std::array<uint16_t, abi::BANK_ENDPOINTS> bank_endpoints(const metal_SocDescriptor& soc, ChipId chip, uint32_t bank) {
    TT_FATAL(
        soc.get_grid_size(tt::CoreType::DRAM).y == abi::BANK_ENDPOINTS,
        "drisc_service: chip {} has {} endpoints per DRAM bank, not {}",
        chip,
        soc.get_grid_size(tt::CoreType::DRAM).y,
        abi::BANK_ENDPOINTS);
    const int channel = static_cast<int>(soc.get_channel_for_dram_view(static_cast<int>(bank)));
    std::array<uint16_t, abi::BANK_ENDPOINTS> endpoints{};
    for (uint32_t sub = 0; sub < endpoints.size(); sub++) {
        endpoints[sub] =
            noc_xy_addr(soc.get_dram_core_for_channel(channel, static_cast<int>(sub), tt::CoordSystem::TRANSLATED));
    }
    return endpoints;
}

// `bank_fields` placed on the DRISC at `logical`, driving `noc`. Throws when DRISC firmware keeps that NoC's NIU in
// NOC2AXI mode: only a stream-mode NIU lets the DRISC start NoC transfers.
Seat place_seat(const metal_SocDescriptor& soc, Seat bank_fields, uint32_t noc, const CoreCoord& logical) {
    const CoreCoord translated = soc.get_physical_dram_core_from_logical(logical);
    const tt::umd::CoreCoord core{translated.x, translated.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED};
    const uint8_t mask = soc.get_dram_endpoint_noc_mask(translated);
    TT_FATAL(
        ((mask >> noc) & 1u) == 0,
        "drisc_service: chip {} bank {} NoC{} seat {} must keep that NIU in NOC2AXI mode (mask {:#x})",
        bank_fields.chip,
        bank_fields.bank,
        noc,
        core.str(),
        mask);
    const tt::umd::CoreCoord noc0 = soc.translate_coord_to(core, tt::CoordSystem::NOC0);
    Seat seat = bank_fields;
    seat.noc = noc;
    seat.translated = core;
    seat.id.noc0_x = static_cast<uint32_t>(noc0.x);
    seat.id.noc0_y = static_cast<uint32_t>(noc0.y);
    seat.noc2axi_mask = mask;
    const CoreCoord endpoint = soc.get_preferred_worker_core_for_dram_view(static_cast<int>(seat.bank), noc);
    seat.bank_endpoint = abi::noc_xy(endpoint.x, endpoint.y);
    return seat;
}

}  // namespace

std::array<Seat, num_nocs> bank_seats(
    tt::umd::Cluster& cluster, ChipId chip, const metal_SocDescriptor& soc, uint32_t bank) {
    TT_FATAL(
        bank < soc.get_num_dram_views(),
        "drisc_service: bank {} is out of range; chip {} has {} DRAM banks",
        bank,
        chip,
        soc.get_num_dram_views());
    const std::vector<CoreCoord> logical = dram_sender_logical_cores(soc, bank, chip);
    const Seat bank_fields{
        .chip = chip,
        .bank = bank,
        .id = {.asic_id = cluster.get_cluster_description()->get_chip_unique_ids().at(chip)},
        .bank_size = soc.dram_view_size,
        .bank_noc_xy_addr = bank_endpoints(soc, chip, bank)};
    std::array<Seat, num_nocs> seats{};
    for (uint32_t noc = 0; noc < seats.size(); noc++) {
        seats[noc] = place_seat(soc, bank_fields, noc, logical.at(1 - noc));
    }
    // Single writer per bank (SYSIP-400): only the free seat (NoC1) accesses GDDR MC registers, managing all 3 ports:
    // [0] NoC0 seat (noc1_sender), [1] NoC1 seat (free_sender), [2] ordinary (worker_endpoint[0]).
    seats[0].mpfe_ports = {0, 0, 0};
    seats[1].mpfe_ports = {
        static_cast<uint8_t>(soc.get_gddr_mpfe_port(logical.at(1))),
        static_cast<uint8_t>(soc.get_gddr_mpfe_port(logical.at(0))),
        static_cast<uint8_t>(soc.get_gddr_mpfe_port(CoreCoord{bank, 0}))};
    return seats;
}

const tt::llrt::RunTimeOptions& runtime_options() {
    static const tt::llrt::RunTimeOptions options;
    return options;
}

metal_SocDescriptor soc_descriptor(tt::umd::Cluster& cluster, ChipId chip) {
    tt::umd::SocDescriptor soc = cluster.get_soc_descriptor(chip);
    TT_FATAL(soc.arch == tt::ARCH::BLACKHOLE, "drisc_service: chip {} is not Blackhole", chip);
    soc.device_descriptor_file_path =
        get_soc_description_file(tt::ARCH::BLACKHOLE, tt::TargetDevice::Silicon, runtime_options());
    return metal_SocDescriptor(soc, tt::BoardType::UNKNOWN, read_mrisc_noc2axi_ports(cluster.get_tt_device(chip)));
}

SeatClientImpl::SeatClientImpl(
    tt::umd::Cluster& cluster,
    const Seat& seat,
    const ll_api::ElfFile& image,
    IssuePath issue_path,
    MpfeWeights mpfe_weights,
    std::optional<DeviceControlPage> device_page) :
    seat_(seat),
    core_(cluster, seat.chip, seat.translated),
    control_page_memory_(device_page ? nullptr : map_host_pages(abi::CONTROL_PAGE_SIZE)),
    batch_memory_(device_page ? nullptr : map_host_pages(abi::BATCH_REGION_SIZE)),
    control_page_(static_cast<abi::ControlPage*>(control_page_memory_.get())),
    batch_slots_(static_cast<abi::KernelCommand*>(batch_memory_.get())),
    pcie_noc_xy_addr_(pcie_noc_xy(cluster, seat.chip)),
    issue_path_(issue_path),
    mpfe_weights_(mpfe_weights),
    device_page_(device_page) {
    for (uint32_t p = 0; p < num_mpfe_ports; p++) {
        TT_FATAL(
            mpfe_weights_[p] <= max_mpfe_weight,
            "drisc_service: chip {} bank {} MPFE port[{}] weight {} exceeds max {}",
            seat.chip,
            seat.bank,
            p,
            mpfe_weights_[p],
            max_mpfe_weight);
    }
    gate_.emplace(seat.id, gate_timeout);
    lock_ = SeatLock::try_acquire_client(seat.id);
    TT_FATAL(
        lock_.has_value(),
        "drisc_service: chip {} bank {} NoC{} seat {} is held exclusively (tt-metal DRAM programmable cores such as "
        "the tensor prefetcher)",
        seat.chip,
        seat.bank,
        seat.noc,
        seat.translated.str());
    gen_ = gate_->next_gen(abi::SLOT_GEN_MASK);

    switch (classify()) {
        case Kernel::Stopped: launch(image, 0); break;
        case Kernel::Running: join(image); break;
        case Kernel::Hung:
            TT_FATAL(
                lock_->sole(),
                "drisc_service: the kernel on chip {} DRISC {} is hung or another build, and serves other clients: {}",
                seat.chip,
                seat.translated.str(),
                describe_state());
            // A core that never ran the service (fresh boot, or metal used it last) is not worth a warning.
            if (abi::is_service_state(state())) {
                log_warning(
                    tt::LogMetal,
                    "drisc_service: chip {} DRISC {} has no client and a hung kernel; relaunching: {}",
                    seat.chip,
                    seat.translated.str(),
                    describe_state());
            }
            launch(image, 0);
            break;
    }
    const auto status = mpfe_status();
    if (((status[0] | status[1] | status[2]) & abi::MPFE_STATUS_MISMATCH_BIT) != 0) {
        log_warning(
            tt::LogMetal,
            "drisc_service: chip {} bank {} NoC{} DRISC {} MPFE verify mismatch after attach: "
            "mpfe_status [{:#x},{:#x},{:#x}]",
            seat.chip,
            seat.bank,
            seat.noc,
            seat.translated.str(),
            status[0],
            status[1],
            status[2]);
    }
    lock_->share();
    gate_.reset();
}

// Running means the kernel serves slots now, with a build of this ABI. Anything else that is not STOPPED, such as a
// launch that died before the kernel booted, is hung.
SeatClientImpl::Kernel SeatClientImpl::classify() const {
    if (state() == abi::SERVICE_STOPPED) {
        return Kernel::Stopped;
    }
    const uint32_t before = l1_heartbeat();
    std::this_thread::sleep_for(std::chrono::milliseconds(abi::ALIVE_PROBE_MS));
    const uint32_t now = state();
    if (now == abi::SERVICE_STOPPED) {
        return Kernel::Stopped;
    }
    abi::KernelBuildBlock build{};
    core_.read_l1(abi::L1CommandBlockLayout::build_addr, &build, sizeof(build));
    const bool serving = now == abi::SERVICE_RUNNING || now == abi::SERVICE_STOPPING;
    const bool ours = build.magic == abi::BUILD_BLOCK_MAGIC && build.abi_version == abi::ABI_VERSION;
    return serving && ours && l1_heartbeat() != before ? Kernel::Running : Kernel::Hung;
}

// A slot whose ack is not ATTACH is free: its last client was freed, or its request was never answered.
void SeatClientImpl::join(const ll_api::ElfFile& image) {
    std::optional<uint32_t> slot;
    const bool found = wait_until(std::chrono::milliseconds(abi::ATTACH_TIMEOUT_MS), [&] {
        for (uint32_t s = 0; s < abi::MAX_CLIENTS; s++) {
            if (abi::slot_word_type(core_.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(s))) != abi::SLOT_ATTACH) {
                slot = s;
                return true;
            }
        }
        return false;
    });
    TT_FATAL(
        found,
        "drisc_service: all {} client slots on chip {} DRISC {} are in use",
        abi::MAX_CLIENTS,
        seat_.chip,
        seat_.translated.str());
    request_attach(*slot);
    // The kernel attaches the request or, having missed it in its last scan, stops; then this client launches it.
    bool stopped = false;
    const bool answered = wait_until(std::chrono::milliseconds(abi::ATTACH_TIMEOUT_MS), [&] {
        if (acked()) {
            return true;
        }
        stopped = state() == abi::SERVICE_STOPPED;
        return stopped;
    });
    if (stopped) {
        exit_write_.reset();
        launch(image, *slot);
        return;
    }
    if (!answered) {
        const std::string state_text = describe_state();
        if (!withdraw_attach()) {
            leak_host_buffers();
        }
        exit_write_.reset();
        TT_THROW(
            "drisc_service: chip {} DRISC {} did not ack slot {} gen {}: {}",
            seat_.chip,
            seat_.translated.str(),
            *slot,
            gen_,
            state_text);
    }
}

bool SeatClientImpl::withdraw_attach() {
    const uint32_t request_addr = abi::L1CommandBlockLayout::request_addr(slot_);
    core_.write_l1_u32(request_addr, abi::slot_word(abi::SLOT_FREE, 0));
    tt_driver_atomics::sfence();
    (void)core_.read_l1_u32(request_addr);  // returns once the clear has landed
    const uint32_t heartbeat_before = l1_heartbeat();
    core_.write_l1_u32(abi::L1CommandBlockLayout::exit_mailbox_addr(slot_), abi::slot_word(abi::SLOT_DETACH, gen_));
    const auto timeout = std::chrono::milliseconds(abi::DETACH_TIMEOUT_MS);
    // The kernel bumps the heartbeat as it starts a scan, so a new value means the scan running at the read is over
    // and the next one sees the clear. A kernel that stopped had no client.
    if (!wait_until(timeout, [&] { return l1_heartbeat() != heartbeat_before || state() == abi::SERVICE_STOPPED; })) {
        return false;
    }
    return !acked() || wait_until(timeout, [&] { return !acked(); });
}

void SeatClientImpl::launch(const ll_api::ElfFile& image, uint32_t slot) {
    core_.force_stop();
    core_.load(image);
    abi::L1CommandBlock block{};
    block.header.bank_size = seat_.bank_size;
    std::copy(seat_.bank_noc_xy_addr.begin(), seat_.bank_noc_xy_addr.end(), block.header.bank_noc_xy_addr);
    block.header.noc2axi_niu_mask = seat_.noc2axi_mask;
    std::copy(seat_.mpfe_ports.begin(), seat_.mpfe_ports.end(), block.header.mpfe_ports);
    core_.write_l1(abi::L1CommandBlockLayout::base_addr, &block, sizeof(block));
    request_attach(slot);
    core_.write_l1_u32(abi::L1CommandBlockLayout::state_addr, abi::SERVICE_BOOTING);
    core_.start();
    launched_ = true;
    if (!wait_until(std::chrono::milliseconds(abi::BOOT_TIMEOUT_MS), [&] { return acked(); })) {
        const std::string state_text = describe_state();
        // Stopped before the cleanup write unpins the pages, so a kernel that booted late cannot still write them.
        core_.force_stop();
        core_.write_l1_u32(abi::L1CommandBlockLayout::state_addr, abi::SERVICE_STOPPED);
        exit_write_.reset();
        TT_THROW(
            "drisc_service: the kernel launched on chip {} DRISC {} did not ack slot {}: {}",
            seat_.chip,
            seat_.translated.str(),
            slot,
            state_text);
    }
}

// The exit write is armed before the request, so a client that dies from here on is detached by the KMD.
void SeatClientImpl::request_attach(uint32_t slot) {
    slot_ = slot;
    exit_write_ = std::make_unique<ExitWrite>(
        core_, abi::L1CommandBlockLayout::exit_mailbox_addr(slot), abi::slot_word(abi::SLOT_DETACH, gen_));
    abi::NocEndpoint control_page{};
    if (device_page_.has_value()) {
        control_page = abi::NocEndpoint{device_page_->local_addr, device_page_->noc_xy_addr};
    } else {
        control_page_device_addr_ = pin_host_pages(*exit_write_, control_page_memory_.get(), abi::CONTROL_PAGE_SIZE);
        batch_device_addr_ = pin_host_pages(*exit_write_, batch_memory_.get(), abi::BATCH_REGION_SIZE);
        control_page = abi::NocEndpoint{control_page_device_addr_, pcie_noc_xy_addr_};
    }
    core_.write_l1(abi::L1CommandBlockLayout::control_page_addr(slot), &control_page, sizeof(control_page));
    const bool manages_mpfe = seat_.mpfe_ports[0] != 0 || seat_.mpfe_ports[1] != 0 || seat_.mpfe_ports[2] != 0;
    const uint32_t packed_weights =
        manages_mpfe ? abi::pack_mpfe_weights(mpfe_weights_[0], mpfe_weights_[1], mpfe_weights_[2]) : 0u;
    core_.write_l1_u32(abi::L1CommandBlockLayout::mpfe_weights_addr(slot), packed_weights);
    core_.write_l1_u32(abi::L1CommandBlockLayout::doorbell_addr(slot), 0);
    // Zero per-slot CMD_STREAM receiver ACK slots (8 x 16 B) while holding SeatGate on a free/reset slot so stale L1
    // values from prior runs or clients can never bypass GRANT pacing.
    constexpr std::array<uint32_t, abi::STREAM_MAX_RECV * 4> zero_stream_acks{};
    core_.write_l1(
        l1::stream_ack_addr(slot, 0),
        zero_stream_acks.data(),
        static_cast<uint32_t>(zero_stream_acks.size() * sizeof(uint32_t)));
    tt_driver_atomics::sfence();
    core_.write_l1_u32(abi::L1CommandBlockLayout::request_addr(slot), abi::slot_word(abi::SLOT_ATTACH, gen_));
}

// The leaked cleanup fd closes at process exit: its DETACH then frees the slot if the kernel still holds it, and is
// ignored if a newer client has it, unless it overwrites that client's own DETACH.
void SeatClientImpl::leak_host_buffers() {
    std::ignore = exit_write_.release();
    std::ignore = control_page_memory_.release();
    std::ignore = batch_memory_.release();
}

bool SeatClientImpl::acked() const {
    return core_.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(slot_)) == abi::slot_word(abi::SLOT_ATTACH, gen_);
}

SeatClientImpl::~SeatClientImpl() {
    if (!device_page_.has_value()) {
        try {
            drain_until(std::chrono::steady_clock::now() + std::chrono::milliseconds(abi::DETACH_TIMEOUT_MS));
        } catch (const std::exception& e) {
            log_error(tt::LogMetal, "drisc_service: drain at detach failed: {}", e.what());
        }
    }
    bool freed = false;
    // Held until the KMD's own DETACH is sent, so no client takes the freed slot and has its DETACH overwritten.
    try {
        gate_.emplace(seat_.id, gate_timeout);
        // Not through exit_write_: closing its fd unpins the control page and batch, which must wait for FREED.
        core_.write_l1_u32(abi::L1CommandBlockLayout::exit_mailbox_addr(slot_), abi::slot_word(abi::SLOT_DETACH, gen_));
        freed = wait_until(std::chrono::milliseconds(abi::DETACH_TIMEOUT_MS), [&] { return !acked(); });
        if (freed) {
            bool any_other_attached = false;
            for (uint32_t s = 0; s < abi::MAX_CLIENTS; s++) {
                if (abi::slot_word_type(core_.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(s))) ==
                    abi::SLOT_ATTACH) {
                    any_other_attached = true;
                    break;
                }
            }
            bool stopped = false;
            if (!any_other_attached) {
                stopped = wait_until(
                    std::chrono::milliseconds(abi::DETACH_TIMEOUT_MS), [&] { return state() == abi::SERVICE_STOPPED; });
            }
            const auto status = mpfe_status();
            bool mismatch = false;
            bool bad_restore = false;
            for (uint32_t p = 0; p < num_mpfe_ports; p++) {
                mismatch |= (status[p] & abi::MPFE_STATUS_MISMATCH_BIT) != 0;
                if (stopped && seat_.mpfe_ports[p] != 0) {
                    bad_restore |=
                        ((status[p] >> abi::MPFE_STATUS_EXPECTED_SHIFT) & abi::MPFE_STATUS_EXPECTED_MASK) != 0 ||
                        (status[p] & abi::MPFE_STATUS_OBSERVED_MASK) != 0;
                }
            }
            if (mismatch || bad_restore) {
                log_warning(
                    tt::LogMetal,
                    "drisc_service: chip {} bank {} NoC{} DRISC {} MPFE verify mismatch after {}: "
                    "mpfe_status [{:#x},{:#x},{:#x}]",
                    seat_.chip,
                    seat_.bank,
                    seat_.noc,
                    seat_.translated.str(),
                    stopped ? "exit restore" : "detach",
                    status[0],
                    status[1],
                    status[2]);
            }
        } else {
            log_error(
                tt::LogMetal,
                "drisc_service: chip {} DRISC {} did not free slot {} gen {}; leaking its host buffers: {}",
                seat_.chip,
                seat_.translated.str(),
                slot_,
                gen_,
                describe_state());
        }
    } catch (const std::exception& e) {
        log_error(tt::LogMetal, "drisc_service: detach failed; leaking its host buffers: {}", e.what());
    }
    if (!freed) {
        leak_host_buffers();
    }
    exit_write_.reset();
    // Before the gate frees, so the next gate holder's sole() does not count a client that is leaving.
    lock_.reset();
    gate_.reset();
    if (window_ != nullptr) {
        window_.reset();
        const std::lock_guard lock(window_count_mutex);
        window_count[seat_.chip]--;
    }
}

// Every DRAM endpoint resolves to the bank's endpoint for the seat's NoC, so one endpoint names the bank.
bool SeatClientImpl::in_own_bank(const abi::NocEndpoint& endpoint, uint32_t size) const {
    return endpoint.noc_xy_addr == seat_.bank_endpoint && size <= seat_.bank_size &&
           endpoint.local_addr <= seat_.bank_size - size;
}

abi::KernelCommand SeatClientImpl::prepare(const Copy& copy) const {
    const abi::NocEndpoint src = resolve(copy.src);
    const abi::NocEndpoint dst = resolve(copy.dst);
    const bool local =
        (copy.size & (abi::LOCAL_SIZE_ALIGN - 1)) == 0 && in_own_bank(src, copy.size) && in_own_bank(dst, copy.size);
    const abi::KernelCommand command = local ? abi::make_local_command(src.local_addr, dst.local_addr, copy.size)
                                             : abi::make_single_command(src, dst, copy.size);
    validate_command(command);
    return command;
}

std::optional<uint64_t> SeatClientImpl::issue(const Copy& copy) { return post(prepare(copy)); }

std::optional<uint64_t> SeatClientImpl::post(const abi::KernelCommand& command) {
    if (in_flight() >= abi::CLIENT_QUEUE_CAPACITY) {
        return std::nullopt;
    }
    const uint32_t entry_addr = abi::L1CommandBlockLayout::command_queue_addr(slot_) +
                                (issued_ & (abi::CLIENT_QUEUE_CAPACITY - 1)) * sizeof(abi::KernelCommand);
    const uint32_t doorbell = static_cast<uint32_t>(issued_ + 1);
    if (issue_path_ == IssuePath::Window && !window_tried_) {
        window_tried_ = true;
        const std::lock_guard lock(window_count_mutex);
        uint32_t& count = window_count[seat_.chip];
        if (count < max_windows_per_chip) {
            window_ = core_.map_l1(tt::umd::HostMemoryCaching::WC, abi::L1CommandBlockLayout::end_addr);
            count += window_ != nullptr ? 1 : 0;
        }
    }
    if (window_ != nullptr) {
        // Each write leaves as one PCIe burst. The first sfence puts the entry ahead of the doorbell; the second sends
        // the doorbell now rather than whenever the write-combining buffer drains.
        window_->write_aligned(entry_addr, &command, sizeof(command));
        tt_driver_atomics::sfence();
        window_->write_aligned(abi::L1CommandBlockLayout::doorbell_addr(slot_), &doorbell, sizeof(doorbell));
        tt_driver_atomics::sfence();
    } else {
        core_.write_l1(entry_addr, &command, sizeof(command));
        tt_driver_atomics::sfence();
        core_.write_l1_u32(abi::L1CommandBlockLayout::doorbell_addr(slot_), doorbell);
    }
    return ++issued_;
}

std::optional<uint64_t> SeatClientImpl::issue_batch(std::span<const Copy> copies) {
    TT_FATAL(
        !copies.empty() && copies.size() <= abi::BATCH_MAX_COMMANDS,
        "drisc_service: a batch carries 1 to {} copies, got {}",
        abi::BATCH_MAX_COMMANDS,
        copies.size());
    if (in_flight() >= abi::CLIENT_QUEUE_CAPACITY) {
        return std::nullopt;
    }
    const uint32_t entry = issued_ & (abi::CLIENT_QUEUE_CAPACITY - 1);
    // The entry is free, and nothing is posted unless every copy passes.
    std::ranges::transform(
        copies, batch_slots_ + entry * abi::BATCH_MAX_COMMANDS, [this](const Copy& copy) { return prepare(copy); });
    const abi::NocEndpoint batch_slot{batch_device_addr_ + entry * abi::BATCH_SLOT_SIZE, pcie_noc_xy_addr_};
    return post(abi::make_batch_command(batch_slot, static_cast<uint32_t>(copies.size())));
}

uint32_t SeatClientImpl::in_flight() const { return static_cast<uint32_t>(issued_) - done_count(); }

uint32_t SeatClientImpl::done_count() const {
    return control_page_ == nullptr ? 0u : std::atomic_ref(control_page_->done_count).load(std::memory_order_acquire);
}

void SeatClientImpl::drain_until(std::chrono::steady_clock::time_point deadline) const {
    while (in_flight() > 0) {
        TT_FATAL(
            std::chrono::steady_clock::now() < deadline,
            "drisc_service: drain timed out on chip {} DRISC {}: {} issued, {} in flight, {}",
            seat_.chip,
            seat_.translated.str(),
            issued_,
            in_flight(),
            describe_state());
    }
}

uint32_t SeatClientImpl::state() const { return core_.read_l1_u32(abi::L1CommandBlockLayout::state_addr); }

uint32_t SeatClientImpl::heartbeat() const {
    return control_page_ == nullptr ? 0u : std::atomic_ref(control_page_->heartbeat).load(std::memory_order_relaxed);
}

uint32_t SeatClientImpl::l1_heartbeat() const { return core_.read_l1_u32(abi::L1CommandBlockLayout::heartbeat_addr); }

std::array<uint32_t, num_mpfe_ports> SeatClientImpl::mpfe_status() const {
    return {
        core_.read_l1_u32(abi::L1CommandBlockLayout::mpfe_status_addr(0)),
        core_.read_l1_u32(abi::L1CommandBlockLayout::mpfe_status_addr(1)),
        core_.read_l1_u32(abi::L1CommandBlockLayout::mpfe_status_addr(2))};
}

std::string SeatClientImpl::describe_state() const {
    const auto status = mpfe_status();
    const auto seat = device_seat();
    const uint32_t bell = core_.read_l1_u32(seat.doorbell_addr);
    const uint32_t q = seat.command_queue_addr + ((bell - 1u) & 7u) * 24u;
    const uint32_t desc = seat.stream_desc_addr + ((bell - 1u) & 3u) * 64u;
    return fmt::format(
        "state {:#x} heartbeat {} free pull TRIDs {} mpfe_status [{:#x},{:#x},{:#x}] slot {} request {:#x} ack {:#x} "
        "exit {:#x} done_count {} doorbell {} base {} blocks {} grants [{},{},{},{}] heartbeat_after {}",
        state(),
        l1_heartbeat(),
        core_.read_l1_u32(abi::L1CommandBlockLayout::free_pull_trid_count_addr),
        status[0],
        status[1],
        status[2],
        slot_,
        core_.read_l1_u32(abi::L1CommandBlockLayout::request_addr(slot_)),
        core_.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(slot_)),
        core_.read_l1_u32(abi::L1CommandBlockLayout::exit_mailbox_addr(slot_)),
        done_count(),
        bell,
        core_.read_l1_u32(q + 8u),
        core_.read_l1_u32(desc + 32u),
        core_.read_l1_u32(seat.stream_ack_base),
        core_.read_l1_u32(seat.stream_ack_base + 16u),
        core_.read_l1_u32(seat.stream_ack_base + 32u),
        core_.read_l1_u32(seat.stream_ack_base + 48u),
        l1_heartbeat());
}

SeatClient::SeatClient(std::unique_ptr<SeatClientImpl> impl) : impl_(std::move(impl)) {}
SeatClient::~SeatClient() = default;
std::optional<uint64_t> SeatClient::issue(const Copy& copy) { return impl_->issue(copy); }
std::optional<uint64_t> SeatClient::issue_batch(std::span<const Copy> copies) { return impl_->issue_batch(copies); }
uint32_t SeatClient::in_flight() const { return impl_->in_flight(); }
uint32_t SeatClient::done_count() const { return impl_->done_count(); }
uint64_t SeatClient::completed() const { return impl_->completed(); }
bool SeatClient::done(uint64_t ticket) const { return impl_->done(ticket); }
void SeatClient::drain(std::chrono::milliseconds timeout) const {
    impl_->drain_until(std::chrono::steady_clock::now() + timeout);
}
bool SeatClient::running() const { return impl_->state() == abi::SERVICE_RUNNING; }
uint32_t SeatClient::heartbeat() const { return impl_->heartbeat(); }
std::array<uint32_t, num_mpfe_ports> SeatClient::mpfe_status() const { return impl_->mpfe_status(); }
std::string SeatClient::describe_state() const { return impl_->describe_state(); }
// cmd-stream port: host helpers the flat op's own DRISC path declares (unused here: that path stays off in this tree)
std::pair<uint32_t, uint32_t> SeatClient::translated_xy() const { return impl_->translated_xy(); }
bool stream_service_available() { return false; }
StreamMailboxAddrs stream_mailbox_addrs() { return {0u, 0u, 0u, l1::BOUNCE_BUFFER_SIZE}; }
uint32_t seat_noc_hops_to_worker(ChipId chip, uint32_t bank, uint32_t noc, uint32_t w_tr_x, uint32_t w_tr_y) {
    // (as in 4bb63df2534: our DRISC plan places the gate/up cores by these hops; kept so both trees place alike)
    const auto& soc = tt::tt_metal::MetalContext::instance().get_cluster().get_soc_desc(chip);
    const auto gsz = soc.grid_size;
    const CoreCoord seat_log = dram_seat_logical_core(soc, bank, noc, chip);
    const CoreCoord seat_tr = soc.get_physical_dram_core_from_logical(seat_log);
    const auto seat_n0 = soc.translate_coord_to(
        tt::umd::CoreCoord(seat_tr.x, seat_tr.y, tt::CoreType::DRAM, tt::CoordSystem::TRANSLATED),
        tt::CoordSystem::NOC0);
    const auto w_n0 = soc.translate_coord_to(
        tt::umd::CoreCoord(w_tr_x, w_tr_y, tt::CoreType::TENSIX, tt::CoordSystem::TRANSLATED), tt::CoordSystem::NOC0);
    const uint32_t dx = noc == 0 ? (w_n0.x + gsz.x - seat_n0.x) % gsz.x : (seat_n0.x + gsz.x - w_n0.x) % gsz.x;
    const uint32_t dy = noc == 0 ? (w_n0.y + gsz.y - seat_n0.y) % gsz.y : (seat_n0.y + gsz.y - w_n0.y) % gsz.y;
    return dx + dy;
}
DeviceSeat SeatClient::device_seat() const { return impl_->device_seat(); }

DeviceSeat SeatClientImpl::device_seat() const {
    return DeviceSeat{
        .drisc_x = static_cast<uint32_t>(seat_.translated.x),
        .drisc_y = static_cast<uint32_t>(seat_.translated.y),
        .noc = seat_.noc,
        .slot = slot_,
        .gen = gen_,
        .command_queue_addr = abi::L1CommandBlockLayout::command_queue_addr(slot_),
        .doorbell_addr = abi::L1CommandBlockLayout::doorbell_addr(slot_),
        .bank_noc_xy_addr = seat_.bank_endpoint,
        .bank_size = seat_.bank_size,
        .stream_desc_addr = l1::stream_desc_addr(slot_, 0),
        .stream_ack_base = l1::stream_ack_addr(slot_, 0),
        .stream_loads_addr = l1::stream_loads_addr(slot_),
    };
}

tt::umd::Cluster& metal_umd_cluster() { return *tt::tt_metal::MetalContext::instance().get_cluster().get_driver(); }

void at_mesh_close(tt::tt_metal::distributed::MeshDevice& mesh_device, std::function<void()> hook) {
    mesh_device.impl().add_close_hook(std::move(hook));
}

std::array<std::pair<uint32_t, uint32_t>, num_nocs> bank_seat_noc0_xy(ChipId chip, uint32_t bank) {
    auto& cluster = metal_umd_cluster();
    const metal_SocDescriptor soc = soc_descriptor(cluster, chip);
    const auto seats = bank_seats(cluster, chip, soc, bank);
    return {{
        {seats[0].id.noc0_x, seats[0].id.noc0_y},
        {seats[1].id.noc0_x, seats[1].id.noc0_y},
    }};
}

std::pair<uint32_t, uint32_t> worker_noc0_xy(ChipId chip, uint32_t logical_x, uint32_t logical_y) {
    auto& cluster = metal_umd_cluster();
    const auto noc0 = cluster.get_soc_descriptor(chip).translate_coord_to(
        tt::umd::CoreCoord(logical_x, logical_y, tt::CoreType::TENSIX, tt::CoordSystem::LOGICAL),
        tt::CoordSystem::NOC0);
    return {static_cast<uint32_t>(noc0.x), static_cast<uint32_t>(noc0.y)};
}

bool seats_acquirable(tt::tt_metal::distributed::MeshDevice& mesh_device, uint32_t num_banks) {
    if (num_banks == 0 || mesh_device.arch() != tt::ARCH::BLACKHOLE) {
        return false;
    }
    try {
        const auto& ctx = tt::tt_metal::MetalContext::instance();
        // Watcher's Tensix NoC sanitizer rejects inline DW writes to DRAM cores and writes to DRISC mailbox/queue L1.
        if (ctx.rtoptions().get_watcher_enabled()) {
            return false;
        }
        const auto& metal_cluster = ctx.get_cluster();
        if (metal_cluster.get_target_device_type() != tt::TargetDevice::Silicon) {
            return false;
        }
        auto* umd = metal_cluster.get_driver().get();
        if (umd == nullptr) {
            return false;
        }
        const auto* cluster_desc = umd->get_cluster_description();
        if (cluster_desc == nullptr) {
            return false;
        }
        const auto devices = mesh_device.get_devices();
        if (devices.empty()) {
            return false;
        }
        const std::string& root = runtime_options().get_root_dir();
        if (!service_image_valid(elf_path(root, 0)) || !service_image_valid(elf_path(root, 1))) {
            return false;
        }
        for (auto* dev : devices) {
            const ChipId chip = dev->id();
            if (!cluster_desc->is_chip_mmio_capable(chip)) {
                return false;
            }
            const metal_SocDescriptor& soc = metal_cluster.get_soc_desc(chip);
            if (num_banks > soc.get_num_dram_views()) {
                return false;
            }
            for (uint32_t bank = 0; bank < num_banks; ++bank) {
                const auto seats = bank_seats(*umd, chip, soc, bank);
                for (uint32_t noc = 0; noc < num_nocs; ++noc) {
                    const auto lock = SeatLock::try_acquire_client(seats[noc].id);
                    if (!lock.has_value()) {
                        return false;
                    }
                    const DriscCore core(*umd, chip, seats[noc].translated);
                    const uint32_t st = core.read_l1_u32(abi::L1CommandBlockLayout::state_addr);
                    if (st == abi::SERVICE_RUNNING || st == abi::SERVICE_STOPPING) {
                        abi::KernelBuildBlock build{};
                        core.read_l1(abi::L1CommandBlockLayout::build_addr, &build, sizeof(build));
                        const bool ours =
                            build.magic == abi::BUILD_BLOCK_MAGIC && build.abi_version == abi::ABI_VERSION;
                        if (!ours) {
                            if (!lock->sole()) {
                                return false;
                            }
                            continue;
                        }
                        bool has_free_slot = false;
                        for (uint32_t s = 0; s < abi::MAX_CLIENTS; ++s) {
                            if (abi::slot_word_type(core.read_l1_u32(abi::L1CommandBlockLayout::ack_addr(s))) !=
                                abi::SLOT_ATTACH) {
                                has_free_slot = true;
                                break;
                            }
                        }
                        if (!has_free_slot) {
                            return false;
                        }
                    } else if (st != abi::SERVICE_STOPPED && !lock->sole()) {
                        return false;
                    }
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        log_debug(tt::LogMetal, "drisc_service: seats_acquirable probe failed: {}", e.what());
        return false;
    }
}

Client::Client(
    tt::umd::Cluster& cluster,
    ChipId chip,
    std::vector<uint32_t> banks,
    IssuePath issue_path,
    MpfeWeights mpfe_weights,
    std::function<std::optional<DeviceControlPage>(uint32_t bank, uint32_t noc)> device_page) :
    cluster_(&cluster),
    chip_(chip),
    banks_(std::move(banks)),
    pcie_noc_xy_(static_cast<uint16_t>(pcie_noc_xy(cluster, chip))) {
    TT_FATAL(!banks_.empty(), "drisc_service: a client needs at least one bank");
    for (uint32_t p = 0; p < num_mpfe_ports; p++) {
        TT_FATAL(
            mpfe_weights[p] <= max_mpfe_weight,
            "drisc_service: MPFE port[{}] weight {} exceeds max {}",
            p,
            mpfe_weights[p],
            max_mpfe_weight);
    }
    std::sort(banks_.begin(), banks_.end());
    banks_.erase(std::unique(banks_.begin(), banks_.end()), banks_.end());
    const metal_SocDescriptor soc = soc_descriptor(cluster, chip);
    for (int bank = 0; bank < static_cast<int>(soc.get_num_dram_views()); bank++) {
        std::array<uint16_t, num_nocs> noc_xy{};
        for (uint32_t noc = 0; noc < num_nocs; noc++) {
            const CoreCoord endpoint = soc.get_preferred_worker_core_for_dram_view(bank, noc);
            noc_xy[noc] = static_cast<uint16_t>(abi::noc_xy(endpoint.x, endpoint.y));
        }
        bank_bases_.push_back(Endpoint(soc.get_address_offset(bank), noc_xy));
    }
    const std::string& root = runtime_options().get_root_dir();
    if (runtime_options().get_disable_precompiled_fw()) {
        static std::once_flag warned;
        std::call_once(warned, [&] {
            log_warning(
                tt::LogMetal,
                "drisc_service: TT_METAL_DISABLE_PRECOMPILED_FW does not rebuild {}; after editing the service kernel, "
                "rebuild the drisc_service_elf target",
                elf_path(root, 0));
        });
    }
    const std::array<ll_api::ElfFile, num_nocs> images = {
        load_service_image(elf_path(root, 0)), load_service_image(elf_path(root, 1))};
    std::vector<Seat> seats;
    seats.reserve(num_nocs * banks_.size());
    for (const uint32_t bank : banks_) {
        const std::array<Seat, num_nocs> pair = bank_seats(cluster, chip, soc, bank);
        seats.insert(seats.end(), pair.begin(), pair.end());
    }
    seats_.reserve(seats.size());
    for (const Seat& seat : seats) {
        const MpfeWeights seat_weights = (seat.noc == 1) ? mpfe_weights : MpfeWeights{};
        std::optional<DeviceControlPage> page = device_page ? device_page(seat.bank, seat.noc) : std::nullopt;
        seats_.push_back(std::unique_ptr<SeatClient>(new SeatClient(
            std::make_unique<SeatClientImpl>(cluster, seat, images[seat.noc], issue_path, seat_weights, page))));
    }
}

Client::~Client() = default;

void Client::drain(std::chrono::milliseconds timeout) const {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (const auto& seat : seats_) {
        seat->impl_->drain_until(deadline);
    }
}

SeatClient& Client::seat(uint32_t bank, uint32_t noc) {
    const auto it = std::lower_bound(banks_.begin(), banks_.end(), bank);
    TT_FATAL(it != banks_.end() && *it == bank, "drisc_service: bank {} is not one of this client's banks", bank);
    TT_FATAL(noc < num_nocs, "drisc_service: NoC {} is not below {}", noc, num_nocs);
    return *seats_[num_nocs * (it - banks_.begin()) + noc];
}

Endpoint Client::dram(uint32_t bank, uint64_t offset) const {
    TT_FATAL(
        bank < bank_bases_.size(),
        "drisc_service: bank {} is out of range; chip {} has {} DRAM banks",
        bank,
        chip_,
        bank_bases_.size());
    return bank_bases_[bank].at_offset(offset);
}

Endpoint Client::host(uint64_t device_addr) const { return Endpoint(device_addr, {pcie_noc_xy_, pcie_noc_xy_}); }

Endpoint Client::l1(const tt::umd::CoreCoord& core, uint64_t addr) const {
    TT_FATAL(core.core_type == tt::CoreType::TENSIX, "drisc_service: core {} is not a Tensix", core.str());
    const uint16_t noc_xy =
        noc_xy_addr(cluster_->get_soc_descriptor(chip_).translate_coord_to(core, tt::CoordSystem::TRANSLATED));
    return Endpoint(addr, {noc_xy, noc_xy});
}

}  // namespace tt::tt_metal::internal::drisc_service
