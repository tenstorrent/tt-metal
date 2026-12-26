// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/sockets/d2h_socket.hpp>
#include <internal/service/service_core_manager.hpp>
#include <internal/l1_ecc_halt.hpp>
#include "tt_metal/distributed/mesh_socket_utils.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_env_impl.hpp"
#include <tt-metalium/experimental/sockets/named_shm.hpp>
#include "tt_metal/distributed/hd_socket_connector_state.hpp"
#include <tt-metalium/experimental/sockets/hd_socket_descriptor.hpp>
#include "tt_metal/distributed/pcie_core_writer.hpp"
#include "tt_metal/distributed/noc_pinned_buffer.hpp"
#include <tt-metalium/experimental/sockets/shm_resource_tracker.hpp>
#include <tt-umd/driver_atomics.hpp>
#include "tt_metal/impl/buffers/d2h_socket_internal.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/debug/inspector/inspector.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"
#include "tt_metal/llrt/l2cpu_lim.hpp"  // kL2cpuLimBase / kL2cpuLimTlbEnd
#ifdef TT_METAL_USE_EMULE
#include "emulated_program_runner.hpp"  // emule::pump_device
#endif
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/utils/math.hpp>
#include <internal/mesh_device.hpp>
#include <tt-logger/tt-logger.hpp>
#include "impl/dispatch/host_cq.hpp"
#include "impl/threading/thread_pool.hpp"
#include <tt-umd/io_window/io_window.hpp>
#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#else
// The hugepage D2H path requires explicit cache-line eviction (_mm_clflush + _mm_lfence)
// because device PCIe writes may be non-snooped on WH.  This is x86-specific.
// init_host_buffer_hugepage() will TT_FATAL before any of these are reached on non-x86;
// stubs exist solely to allow the translation unit to compile.
static inline void _mm_clflush(const void*) noexcept {
    TT_THROW("D2H hugepage cache flush is x86-only and should never be reached on this architecture");
}
static inline void _mm_lfence() noexcept {
    TT_THROW("D2H hugepage cache flush is x86-only and should never be reached on this architecture");
}
#endif

namespace tt::tt_metal::distributed {

namespace {

// `_mm_clflush` invalidates one host cache line; 64 B is the line size on typical x86-64.
constexpr uint32_t k_x86_clflush_line_bytes = 64;

// Drive the device forward one step from a host socket credit-wait loop. Simulator co-steps the umd
// clock; emule pumps the parked fiber scheduler so a kernel blocked on this host-fed socket resumes.
void advance_d2h_simulator_socket_device(MeshDevice* mesh_device, const MeshCoordinate& device_coord) {
    if (mesh_device == nullptr) {
        return;
    }

    auto& cluster = mesh_device->impl().metal_env().get_cluster();
#ifdef TT_METAL_USE_EMULE
    if (cluster.get_target_device_type() == tt::TargetDevice::Emule) {
        tt::tt_metal::emule::pump_device();
        return;
    }
#endif
    if (cluster.get_target_device_type() != tt::TargetDevice::Simulator) {
        return;
    }

    cluster.advance_device_execution(internal::get_device(*mesh_device, device_coord)->id());
}

}  // namespace

D2HSocket::PinnedBufferInfo D2HSocket::init_host_buffer(
    const std::shared_ptr<MeshDevice>& mesh_device,
    const MeshCoordinateRangeSet& device_range,
    uint32_t pcie_alignment,
    const std::string& shm_name) {
    // Buffer layout: [data_region (fifo_size bytes)][bytes_sent (4 bytes)][HDSocketConnectorState]
    uint32_t total_buffer_size_bytes = fifo_size_ + sizeof(uint32_t);
    uint32_t total_buffer_size_words = total_buffer_size_bytes / sizeof(uint32_t);
    size_t page_size = sysconf(_SC_PAGESIZE);
    // Reserve room for HDSocketConnectorState past the pinned region, aligned up
    // to its own alignment requirement so the reinterpret_cast<> in connect() is
    // well-defined. The pinned HostBuffer view below still spans only
    // [data | bytes_sent], so the device never touches the state struct.
    connector_state_offset_ = align(total_buffer_size_bytes, alignof(HDSocketConnectorState));
    size_t alloc_size = align(connector_state_offset_ + sizeof(HDSocketConnectorState), page_size);

    void* aligned_ptr = nullptr;
    if (process_scope_ == ProcessScope::InProcess) {
        // Without an IOMMU the driver pins only physically contiguous pages: a FIFO over one page is backed by one
        // transparent huge page (TT_METAL_D2H_SOCKET_HUGEPAGE=0 keeps the plain mapping).
        const char* hugepage_switch = std::getenv("TT_METAL_D2H_SOCKET_HUGEPAGE");
        const bool contiguous = alloc_size > page_size &&
                                !(hugepage_switch != nullptr && std::strcmp(hugepage_switch, "0") == 0) &&
                                !mesh_device->impl().metal_env().get_cluster().is_iommu_enabled();
        constexpr size_t huge_page_size = size_t{2} << 20;
        if (contiguous) {
            alloc_size = align(alloc_size, huge_page_size);
        }
        const size_t map_size = contiguous ? alloc_size + huge_page_size : alloc_size;
        void* p = mmap(nullptr, map_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        TT_FATAL(
            p != MAP_FAILED, "Anonymous mmap failed for D2H socket buffer ({} B): {}", map_size, std::strerror(errno));
        if (contiguous) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(p);
            const uintptr_t start = align(base, huge_page_size);
            if (start > base) {
                munmap(p, start - base);
            }
            const size_t tail = base + map_size - (start + alloc_size);
            if (tail > 0) {
                munmap(reinterpret_cast<void*>(start + alloc_size), tail);
            }
            p = reinterpret_cast<void*>(start);
            madvise(p, alloc_size, MADV_HUGEPAGE);
        }
        // Before pinning, which fixes the pages in place: a FIFO on another NUMA node reads at half the bandwidth.
        // Worker senders keep the default placement.
        if (sender_core_type_ != HalProgrammableCoreType::TENSIX) {
            // Huge pages make a large FIFO faster to pin and raise its bandwidth.
            madvise(p, alloc_size, MADV_HUGEPAGE);
            bind_memory_to_numa_node(
                p,
                alloc_size,
                static_cast<int>(mesh_device->impl().metal_env().get_cluster().get_numa_node_for_device(
                    internal::get_device(*mesh_device, sender_core_.device_coord)->id())));
        }
        if (contiguous) {
            std::memset(p, 0, alloc_size);  // faults the huge page in before the pin
        }
        aligned_ptr = p;
        host_buffer_ = std::shared_ptr<uint32_t[]>(
            static_cast<uint32_t*>(p), [alloc_size](uint32_t* ptr) { munmap(ptr, alloc_size); });
    } else {
        shm_ = std::make_unique<NamedShm>(NamedShm::create(shm_name, alloc_size));
        aligned_ptr = shm_->ptr();
        // NamedShm::create zero-initializes the region; no explicit memset needed.
        host_buffer_ = std::shared_ptr<uint32_t[]>(static_cast<uint32_t*>(aligned_ptr), [](uint32_t*) {});
    }
    TT_FATAL(
        reinterpret_cast<uintptr_t>(aligned_ptr) % pcie_alignment == 0,
        "System Memory Allocation Error: D2H socket buffer must be aligned to the PCIe alignment.");
    bytes_sent_ptr_ = host_buffer_.get() + (fifo_size_ / sizeof(uint32_t));

    const NocPinnedBuffer pinned = pin_host_memory_for_noc(
        *mesh_device,
        device_range,
        ttsl::Span<uint32_t>(host_buffer_.get(), total_buffer_size_words),
        internal::get_device(*mesh_device, sender_core_.device_coord)->id(),
        "D2H socket");
    pinned_memory_ = pinned.pinned_memory;
    return PinnedBufferInfo{
        .pcie_xy_enc = pinned.pcie_xy_enc,
        .addr_lo = static_cast<uint32_t>(pinned.addr & 0xFFFFFFFFull),
        .addr_hi = static_cast<uint32_t>(pinned.addr >> 32)};
}

bool D2HSocket::hugepage_fallback_supported_on_host() {
#if defined(__x86_64__) || defined(__i386__)
    return true;
#else
    return false;
#endif
}

D2HSocket::PinnedBufferInfo D2HSocket::init_host_buffer_hugepage(const std::shared_ptr<MeshDevice>& mesh_device) {
#if !defined(__x86_64__) && !defined(__i386__)
    // This path needs explicit cache management for WB memory under non-snooped PCIe DMA, and
    // only the x86 sequence (clflush + lfence) is implemented here. The equivalent exists on
    // other ISAs — dc civac on aarch64, cbo.flush/cbo.inval from Zicbom on riscv64 — so this
    // is a gap in this file rather than a property of those hosts (see #65283). Until it is
    // filled, callers must gate on hugepage_fallback_supported_on_host() rather than reaching
    // here; evaluate_realtime_profiler_eligibility() does.
    TT_FATAL(false, "D2H hugepage path is not supported on non-x86 architectures");
    return {};
#endif
    using_hugepage_ = true;

    auto* device = internal::get_device(*mesh_device, sender_core_.device_coord);
    auto device_id = device->id();
    AuxRegionAllocator& aux_region_allocator = cq_backing(*device).aux_region_allocator();
    TT_FATAL(
        aux_region_allocator.has_d2h_fallback_reserve(),
        "D2H socket on device {} needs the hugepage fallback (no 64-bit PCIe addressing and no IOMMU), but the "
        "device's command queues have no fallback reserve; DRAM-backed command queues don't provide one.",
        device_id);

    auto [data_host_ptr, data_dev_addr] = aux_region_allocator.allocate(fifo_size_);
    hugepage_data_host_ptr_ = static_cast<uint32_t*>(data_host_ptr);
    std::memset(hugepage_data_host_ptr_, 0, fifo_size_);

    auto& env = mesh_device->impl().metal_env();
    const auto& cluster = env.get_cluster();
    const auto& hal = env.get_hal();
    ChipId mmio_device_id = cluster.get_associated_mmio_device(device_id);
    const auto& soc = cluster.get_soc_desc(mmio_device_id);
    const auto& pcie_cores = soc.get_cores(CoreType::PCIE, CoordSystem::NOC0);
    TT_ASSERT(!pcie_cores.empty());
    auto pcie_xy = pcie_cores.front();
    uint32_t pcie_xy_enc = hal.noc_xy_pcie64_encoding(pcie_xy.x, pcie_xy.y);

    // One D2HSocket is created per profiler/host-device channel, so this fires once per socket
    // rather than once per program run; at info level it drowns out real signal in test logs
    // with hundreds of otherwise-identical lines (see galaxy/t3000 CI: hundreds of occurrences
    // per job). The fallback itself is expected on WH x86 hosts, so debug is sufficient here.
    log_debug(
        tt::LogMetal,
        "D2HSocket: Using hugepage fallback for device {} "
        "(data_dev_addr=0x{:x}, pcie_xy_enc=0x{:x})",
        device_id,
        data_dev_addr,
        pcie_xy_enc);

    return PinnedBufferInfo{.pcie_xy_enc = pcie_xy_enc, .addr_lo = data_dev_addr, .addr_hi = 0};
}

void D2HSocket::init_config_buffer(const std::shared_ptr<MeshDevice>& mesh_device) {
    validate_host_socket_allocation(*mesh_device, sender_core_);
    const SocketSenderSize sender_size(mesh_device->impl().metal_env().get_hal().get_alignment(HalMemType::L1));
    uint32_t config_buffer_size = sender_size.md_size_bytes + sender_size.ack_size_bytes + sender_size.enc_size_bytes;

    auto shard_params = ShardSpecBuffer(
        CoreRangeSet(CoreRange(sender_core_.core_coord)), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});

    DeviceLocalBufferConfig config_buffer_specs = {
        .page_size = config_buffer_size,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_params, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = std::nullopt,
        .sub_device_id = std::nullopt,
    };

    ReplicatedBufferConfig config_mesh_buffer_specs{
        .size = config_buffer_size,
    };

    std::optional<DeviceAddr> preallocated_addr;
    auto& svc = mesh_device->impl().metal_context().get_service_core_manager();
    auto* sender_device = mesh_device->is_local(sender_core_.device_coord)
                              ? internal::get_device(*mesh_device, sender_core_.device_coord)
                              : nullptr;
    if (sender_device && svc.claimed_cores(sender_device->id()).contains(sender_core_.core_coord)) {
        svc_config_l1_addr_ = svc.allocate_l1(sender_device, sender_core_.core_coord, config_buffer_size);
        preallocated_addr = svc_config_l1_addr_;
    }

    config_buffer_ =
        MeshBuffer::create(config_mesh_buffer_specs, config_buffer_specs, mesh_device.get(), preallocated_addr);
    config_buffer_address_ = config_buffer_->address();
}

void D2HSocket::write_socket_metadata(
    const std::shared_ptr<MeshDevice>& mesh_device,
    const PinnedBufferInfo& data_info,
    const PinnedBufferInfo& bytes_sent_info) const {
    const SocketSenderSize sender_size(mesh_device->impl().metal_env().get_hal().get_alignment(HalMemType::L1));
    const uint32_t total_config_bytes =
        sender_size.md_size_bytes + sender_size.ack_size_bytes + sender_size.enc_size_bytes;

    std::vector<uint32_t> config_data(total_config_bytes / sizeof(uint32_t), 0);
    config_data[0] = 0;                        // bytes_sent
    config_data[1] = 1;                        // num_downstreams
    config_data[2] = 0;                        // write_ptr (offset from downstream_fifo_addr)
    config_data[3] = bytes_sent_info.addr_lo;  // downstream_bytes_sent_addr
    config_data[4] = data_info.addr_lo;        // downstream_fifo_addr
    config_data[5] = fifo_size_;               // fifo_total_size
    config_data[6] = 1;                        // is_d2h

    uint32_t host_addr_offset = (sender_size.md_size_bytes + sender_size.ack_size_bytes) / sizeof(uint32_t);
    config_data[host_addr_offset] = bytes_sent_info.addr_hi;
    config_data[host_addr_offset + 1] = data_info.addr_hi;
    config_data[host_addr_offset + 2] = data_info.pcie_xy_enc;

    if (is_l2cpu_) {
        // L2CPU has no MeshBuffer-backed config and no fast-dispatch path; write the
        // blob directly to the caller-provided LIM address.
        const auto& cluster = mesh_device->impl().metal_env().get_cluster();
        const uint32_t device_id = internal::get_device(*mesh_device, sender_core_.device_coord)->id();
        cluster.write_core(
            config_data.data(),
            total_config_bytes,
            tt_cxy_pair(device_id, sender_core_.core_coord),
            config_buffer_address_);
        return;
    }

    // External-config ctor skips MeshBuffer allocation; use direct L1 write. Standard
    // ctor owns config_buffer_; use fast-dispatch WriteShard like pre-RT-profiler path.
    if (config_buffer_) {
        distributed::WriteShard(
            mesh_device->mesh_command_queue(0), config_buffer_, config_data, sender_core_.device_coord, true);
    } else if (sender_core_type_ != HalProgrammableCoreType::TENSIX) {
        auto& env = mesh_device->impl().metal_env();
        const ChipId device_id = internal::get_device(*mesh_device, sender_core_.device_coord)->id();
        env.get_cluster().write_core(
            config_data.data(),
            total_config_bytes,
            tt_cxy_pair(device_id, sender_virtual_core(*mesh_device, device_id)),
            config_buffer_address_ + env.get_hal().get_l1_noc_offset(sender_core_type_));
    } else {
        IDevice* device = internal::get_device(*mesh_device, sender_core_.device_coord);
        tt::tt_metal::detail::WriteToDeviceL1(
            device, sender_core_.core_coord, config_buffer_address_, config_data, CoreType::WORKER);
    }
}

CoreCoord D2HSocket::sender_virtual_core(const MeshDevice& mesh_device, ChipId device_id) const {
    if (sender_core_type_ == HalProgrammableCoreType::TENSIX) {
        return mesh_device.worker_core_from_logical_core(sender_core_.core_coord);
    }
    return mesh_device.impl().metal_env().get_cluster().get_virtual_coordinate_from_physical_coordinates(
        device_id, sender_core_.core_coord);
}

void D2HSocket::init_sender_tlb(const std::shared_ptr<MeshDevice>& mesh_device) {
    TT_FATAL(mesh_device, "init_sender_tlb requires a MeshDevice (owner path only; connectors use PCIeCoreWriter).");

    auto& env = mesh_device->impl().metal_env();
    auto& cluster = env.get_cluster();
    const uint32_t sender_device_id = internal::get_device(*mesh_device, sender_core_.device_coord)->id();
    CoreCoord sender_virtual_core_coord;

    // Mock/emulated chips have no device to map, so they skip the window creation below (guarded by
    // !is_mock_or_emulated()) and fall through to the cluster.write_core() dynamic writer.
    // SWEmuleChip backs that with real memory-backed I/O; MockChip never invokes pcie_writer_ at
    // runtime (only socket construction / JIT), so the installed writer is harmless there.

    if (is_l2cpu_) {
        // sender_core_.core_coord is already a TRANSLATED L2CPU NOC coord, so no
        // logical->virtual translation is applied. The window is anchored at the LIM
        // base rather than at 0, because LIM does not start at 0.
        sender_virtual_core_coord = sender_core_.core_coord;
        if (!cluster.is_mock_or_emulated()) {
            sender_core_window_ = cluster.get_driver()->create_io_window(
                sender_device_id,
                cluster.get_soc_desc(sender_device_id)
                    .get_coord_at(sender_virtual_core_coord, tt::CoordSystem::TRANSLATED),
                ll_api::kL2cpuLimBase,
                {.size = ll_api::kL2cpuLimTlbSize});
        }
    } else {
        sender_virtual_core_coord = this->sender_virtual_core(*mesh_device, sender_device_id);
    }

    if (is_l2cpu_ && !cluster.is_mock_or_emulated()) {
        // The L2CPU window is anchored at the LIM base, so absolute addresses are
        // converted to window-relative offsets before write_block(). Mock/emule
        // have no window and fall through to the write_core() path below.
        const uint64_t l2cpu_window_base = sender_core_window_->get_target_config().addr;
        pcie_writer_ = [this, l2cpu_window_base](void* data, uint32_t num_bytes, uint64_t device_addr) {
            sender_core_window_->write_block(device_addr - l2cpu_window_base, data, num_bytes);
        };
    } else if (env.get_hal().get_arch() == tt::ARCH::BLACKHOLE && !cluster.is_mock_or_emulated()) {
        // Only this path uses a window of our own, so it is also the only path that reserves one:
        // a window is a finite hardware TLB held for the socket's lifetime, and the write_core
        // fallback below needs none. Anchored at the core type's L1 NOC offset (0 for a Tensix
        // core, DRAM_L1_NOC_OFFSET for a DRISC sender, whose L1 sits above the GDDR in the core's
        // address space), so a write addresses the sender's L1 by its device address, and Blackhole
        // reaches the whole L1 through it — no reconfig per write.
        sender_core_window_ = cluster.get_driver()->create_io_window(
            sender_device_id,
            cluster.get_soc_desc(sender_device_id).get_coord_at(sender_virtual_core_coord, tt::CoordSystem::TRANSLATED),
            /*addr=*/env.get_hal().get_l1_noc_offset(sender_core_type_));
        pcie_writer_ = [this](void* data, uint32_t num_bytes, uint64_t device_addr) {
            sender_core_window_->write_block(device_addr, data, num_bytes);
        };
    } else {
        // Wormhole B0 may require the driver to reconfigure a window for each write,
        // since the device address space is not mapped this way. A DRISC sender's L1 is
        // addressed at the DRAM core's L1 NOC offset (0 for Tensix).
        const uint64_t l1_noc_offset = env.get_hal().get_l1_noc_offset(sender_core_type_);
        pcie_writer_ = [&cluster, sender_device_id, sender_virtual_core_coord, l1_noc_offset](
                           void* data, uint32_t num_bytes, uint64_t device_addr) {
            cluster.write_core(
                data, num_bytes, tt_cxy_pair(sender_device_id, sender_virtual_core_coord), device_addr + l1_noc_offset);
        };
    }
}

void D2HSocket::init_common(const std::shared_ptr<MeshDevice>& mesh_device) {
    MeshCoordinateRangeSet sender_device_range_set;
    sender_device_range_set.merge(MeshCoordinateRange(sender_core_.device_coord));

    const uint32_t pcie_alignment = pcie_alignment_;

    // The hugepage fallback segfaults on mock (sysmem is stubbed); force the pinned path.
    const auto& cluster = mesh_device->impl().metal_env().get_cluster();
    bool can_use_pinned_memory =
        !cluster.needs_d2h_hugepage_fallback() || cluster.get_target_device_type() == tt::TargetDevice::Mock;

    PinnedBufferInfo data_info;
    PinnedBufferInfo bytes_sent_info;

    if (can_use_pinned_memory) {
        std::string shm_name = generate_shm_name("d2h");
        data_info = init_host_buffer(mesh_device, sender_device_range_set, pcie_alignment, shm_name);
        uint64_t bytes_sent_addr = (static_cast<uint64_t>(data_info.addr_hi) << 32 | data_info.addr_lo) + fifo_size_;
        bytes_sent_info = data_info;
        bytes_sent_info.addr_lo = static_cast<uint32_t>(bytes_sent_addr & 0xFFFFFFFFull);
        bytes_sent_info.addr_hi = static_cast<uint32_t>(bytes_sent_addr >> 32);

        // Map the persistent connector-state struct living past the pinned region.
        // NamedShm::create zero-initialized the page; we stamp the version and set
        // clean_shutdown=1 so the first connect() sees "no prior crash" (the owner
        // side has nothing to recover from). Paths without a named SHM region
        // (anonymous backing, hugepage fallback) cannot be exported, so
        // connector_state_ stays null there.
        if (shm_) {
            connector_state_ =
                reinterpret_cast<HDSocketConnectorState*>(static_cast<uint8_t*>(shm_->ptr()) + connector_state_offset_);
            connector_state_->version = kHDSocketConnectorStateVersion;
            connector_state_->clean_shutdown = 1;
        }
    } else {
        data_info = init_host_buffer_hugepage(mesh_device);

        auto* device = internal::get_device(*mesh_device, sender_core_.device_coord);
        auto [bs_host_ptr, bs_dev_addr] = cq_backing(*device).aux_region_allocator().allocate(sizeof(uint32_t));
        hugepage_bytes_sent_host_ptr_ = static_cast<volatile uint32_t*>(bs_host_ptr);
        *const_cast<uint32_t*>(hugepage_bytes_sent_host_ptr_) = 0;

        bytes_sent_info = data_info;
        bytes_sent_info.addr_lo = bs_dev_addr;
        bytes_sent_info.addr_hi = 0;
    }

    write_socket_metadata(mesh_device, data_info, bytes_sent_info);
    init_sender_tlb(mesh_device);

    const SocketSenderSize sender_size(mesh_device->impl().metal_env().get_hal().get_alignment(HalMemType::L1));
    bytes_acked_device_offset_ = sender_size.md_size_bytes;

    enable_mock_flow_control(*mesh_device);
}

D2HSocket::D2HSocket(
    const std::shared_ptr<MeshDevice>& mesh_device,
    const MeshCoreCoord& sender_core,
    uint32_t fifo_size,
    ProcessScope scope) :
    sender_core_(sender_core),
    fifo_size_(fifo_size),
    pcie_alignment_(mesh_device->impl().metal_env().get_hal().get_alignment(HalMemType::HOST)),
    process_scope_(scope),
    mesh_device_(mesh_device.get()),
    rank_owns_endpoint_(rank_owns_host_socket_endpoint(mesh_device.get(), sender_core)) {
    // Checked on every rank before the collective allocation so co-owners fail together.
    TT_FATAL(fifo_size_ % pcie_alignment_ == 0, "FIFO size must be PCIe-aligned.");
    init_config_buffer(mesh_device);
    // Co-owners reserve the config buffer together; only the sender owner maps host memory.
    if (!rank_owns_endpoint_) {
        return;
    }
    init_common(mesh_device);
    Inspector::host_socket_created(
        config_buffer_.get(), sender_core_, /*is_sender=*/true, fifo_size_, /*data_buffer_address=*/0);
}

D2HSocket::D2HSocket(
    const std::shared_ptr<MeshDevice>& mesh_device,
    const MeshCoreCoord& sender_core,
    uint32_t fifo_size,
    ExternalConfigBuffer external_config,
    ProcessScope scope) :
    sender_core_(sender_core),
    fifo_size_(fifo_size),
    pcie_alignment_(mesh_device->impl().metal_env().get_hal().get_alignment(HalMemType::HOST)),
    process_scope_(scope),
    mesh_device_(mesh_device.get()),
    rank_owns_endpoint_(rank_owns_host_socket_endpoint(mesh_device.get(), sender_core)) {
    TT_FATAL(fifo_size_ % pcie_alignment_ == 0, "FIFO size must be PCIe-aligned.");
    TT_FATAL(external_config.address != 0, "External config buffer address must be non-zero.");
    const uint32_t l1_alignment = mesh_device->impl().metal_env().get_hal().get_alignment(HalMemType::L1);
    TT_FATAL(
        external_config.address % l1_alignment == 0,
        "External config buffer address 0x{:x} must be L1-aligned ({} B).",
        external_config.address,
        l1_alignment);
    config_buffer_address_ = external_config.address;
    sender_core_type_ = external_config.sender_core_type;
    // Not collective, unlike the standard constructor: the profilers construct these sockets per local device.
    if (!rank_owns_endpoint_) {
        return;
    }
    init_common(mesh_device);
}

D2HSocket::D2HSocket(
    MeshDevice& mesh_device,
    const MeshCoreCoord& sender_core,
    uint32_t fifo_size,
    const MeshBuffer& l1_buffer,
    uint32_t l1_offset,
    ProcessScope scope) :
    D2HSocket(
        mesh_device.shared_from_this(),
        sender_core,
        fifo_size,
        ExternalConfigBuffer{
            .address = static_cast<uint32_t>(host_socket_l1_region_address(
                mesh_device,
                sender_core,
                l1_buffer,
                l1_offset,
                required_config_buffer_size(mesh_device.impl().metal_env().get_hal().get_alignment(HalMemType::L1))))},
        scope) {}

D2HSocket::D2HSocket(
    MeshDevice& mesh_device, const MeshCoreCoord& sender_l2cpu, uint32_t fifo_size, uint32_t config_buffer_address) :
    sender_core_(sender_l2cpu),
    fifo_size_(fifo_size),
    pcie_alignment_(mesh_device.impl().metal_env().get_hal().get_alignment(HalMemType::HOST)),
    mesh_device_(&mesh_device),
    rank_owns_endpoint_(rank_owns_host_socket_endpoint(&mesh_device, sender_l2cpu)),
    is_l2cpu_(true) {
    // Helpers below still take a shared_ptr; the socket itself stores only a raw
    // MeshDevice* and does not extend the device's lifetime.
    const auto mesh_device_ptr = mesh_device.shared_from_this();
    TT_FATAL(
        mesh_device.impl().metal_env().get_hal().get_arch() == tt::ARCH::BLACKHOLE,
        "L2CPU D2H sockets are only supported on Blackhole architectures.");
    TT_FATAL(config_buffer_address != 0, "L2CPU config buffer LIM address must be non-zero.");

    const uint32_t l1_alignment = mesh_device.impl().metal_env().get_hal().get_alignment(HalMemType::L1);
    TT_FATAL(
        config_buffer_address % l1_alignment == 0,
        "L2CPU config buffer LIM address 0x{:x} must be L1-aligned ({} B).",
        config_buffer_address,
        l1_alignment);

    // The caller-supplied coordinate is taken as an already-TRANSLATED L2CPU NOC
    // coord, so a wrong value would silently write the socket blob to another
    // core and pick up that core's TLB base. Check membership rather than trust it.
    {
        const auto& cluster = mesh_device.impl().metal_env().get_cluster();
        const uint32_t device_id = internal::get_device(*mesh_device_ptr, sender_core_.device_coord)->id();
        const auto l2cpu_cores =
            cluster.get_soc_desc(device_id).get_cores(tt::CoreType::L2CPU, tt::CoordSystem::TRANSLATED);
        const bool is_l2cpu_core = std::any_of(l2cpu_cores.begin(), l2cpu_cores.end(), [this](const auto& c) {
            return c.x == sender_core_.core_coord.x && c.y == sender_core_.core_coord.y;
        });
        TT_FATAL(
            is_l2cpu_core,
            "({}, {}) is not an L2CPU tile on device {}. sender_l2cpu.core_coord must be the TRANSLATED NOC coord of "
            "an L2CPU tile.",
            sender_core_.core_coord.x,
            sender_core_.core_coord.y,
            device_id);
    }

    // The sender_socket_md blob is written through the L2CPU IoWindow, and
    // notify_sender() later routes config_buffer_address_ + bytes_acked_device_offset_
    // through the same window (subtracting its base). An address outside the window
    // passes the alignment check above but then underflows or trips the window's
    // bounds check on the first acknowledgement, so reject it up front.
    const uint64_t config_end =
        static_cast<uint64_t>(config_buffer_address) + required_config_buffer_size(l1_alignment);
    TT_FATAL(
        config_buffer_address >= ll_api::kL2cpuLimBase && config_end <= ll_api::kL2cpuLimTlbEnd,
        "L2CPU D2H config buffer [0x{:x}, 0x{:x}) must lie inside the IoWindow [0x{:x}, 0x{:x}).",
        config_buffer_address,
        config_end,
        ll_api::kL2cpuLimBase,
        ll_api::kL2cpuLimTlbEnd);
    TT_FATAL(fifo_size_ > 0 && fifo_size_ % pcie_alignment_ == 0, "FIFO size must be non-zero and PCIe-aligned.");

    config_buffer_address_ = config_buffer_address;
    init_common(mesh_device_ptr);
}

uint32_t D2HSocket::required_config_buffer_size(uint32_t l1_alignment) {
    const SocketSenderSize sender_size(l1_alignment);
    return sender_size.md_size_bytes + sender_size.ack_size_bytes + sender_size.enc_size_bytes;
}

D2HSocket::~D2HSocket() noexcept {
    // An owning service holds the mesh by shared_ptr, so a socket can outlive close(): the mesh
    // object is alive but its command queues are gone, its service cores are already released and
    // the host FIFO window is unmapped. Each device-side step then costs a full barrier timeout and
    // a failed L1 release, per socket, so gate them on the mesh actually being open.
    const bool device_live = mesh_device_ != nullptr && mesh_device_->is_initialized();
    try {
        if (!exported_ && device_live) {
            barrier(1000);
        }
    } catch (const std::exception& e) {
        log_warning(LogMetal, "D2HSocket destructor: barrier failed with exception: {}", e.what());
    } catch (...) {
        log_warning(LogMetal, "D2HSocket destructor: barrier failed with unknown exception");
    }
    if (svc_config_l1_addr_.has_value() && device_live) {
        try {
            config_buffer_.reset();
            auto& svc = mesh_device_->impl().metal_context().get_service_core_manager();
            auto* sender_device = internal::get_device(*mesh_device_, sender_core_.device_coord);
            svc.deallocate_l1(sender_device, sender_core_.core_coord, svc_config_l1_addr_.value());
        } catch (const std::exception& e) {
            log_warning(LogMetal, "D2HSocket destructor: service-core L1 release failed: {}", e.what());
        } catch (...) {
            log_warning(LogMetal, "D2HSocket destructor: service-core L1 release failed with unknown exception");
        }
    }
    // Mark a clean shutdown so the next connector sees clean_shutdown=1. A process
    // that exits without running this destructor (crash, _exit, kill) leaves the
    // 0 written by connect()/owner-construct in place, signalling unclean exit.
    // connector_state_ is null in hugepage fallback mode (no SHM region).
    if (connector_state_) {
        connector_state_->clean_shutdown = 1;
    }
    if (is_owner_ && !using_hugepage_) {
        pinned_memory_.reset();
        if (shm_) {
            shm_->unlink();
        }
        if (!descriptor_path_.empty()) {
            if (std::remove(descriptor_path_.c_str()) == 0 || errno == ENOENT) {
                ShmResourceTracker::instance().untrack_file(descriptor_path_);
            }
        }
    }
}

void D2HSocket::set_page_size(uint32_t page_size) {
    TT_FATAL(pcie_alignment_ > 0, "PCIe alignment not initialized.");
    TT_FATAL(page_size % pcie_alignment_ == 0, "Page size must be PCIE-aligned.");
    TT_FATAL(page_size <= fifo_size_, "Page size must be less than or equal to the FIFO size.");

    // tt::align() uses a bitwise-OR formula that only produces correct
    // results when alignment is a power of two. Socket page sizes can be
    // non-power-of-two (e.g. 2560 = 5×512 for some shard sizes), where
    // tt::align(5120, 2560) returns 7168 instead of 5120. Use modular
    // arithmetic so this works for any positive alignment.
    uint32_t next_fifo_rd_ptr =
        ((read_ptr_ + page_size - 1) / page_size) * page_size;
    uint32_t fifo_page_aligned_size = fifo_size_ - (fifo_size_ % page_size);

    if (next_fifo_rd_ptr >= fifo_page_aligned_size) {
        uint32_t bytes_adjustment = fifo_size_ - next_fifo_rd_ptr;
        uint32_t bytes_recv = bytes_sent_ - bytes_acked_;

        tt::tt_metal::internal::DeviceErrorWatch error_watch(mesh_device_);
        while (bytes_recv < bytes_adjustment) {
            error_watch.poll();
            // On mock, synthesize the wrap padding that bytes_acked_ consumes below.
            if (mock_flow_control_enabled_) {
                simulate_device_sent(bytes_adjustment);
            }
            volatile uint32_t bytes_sent_value = using_hugepage_ ? *hugepage_bytes_sent_host_ptr_ : bytes_sent_ptr_[0];
            bytes_recv = bytes_sent_value - bytes_acked_;
            bytes_sent_ = bytes_sent_value;
        }
        bytes_acked_ += bytes_adjustment;
        next_fifo_rd_ptr = 0;
    }
    read_ptr_ = next_fifo_rd_ptr;
    page_size_ = page_size;
    fifo_curr_size_ = fifo_page_aligned_size;
    if (connector_state_) {
        connector_state_->page_size = page_size_;
        connector_state_->fifo_curr_size = fifo_curr_size_;
        connector_state_->bytes_acked = bytes_acked_;
        connector_state_->read_ptr = read_ptr_;
    }
}

bool D2HSocket::has_data(std::optional<uint32_t> num_bytes_to_check) {
    validate_host_socket_access(rank_owns_endpoint_, sender_core_);
    TT_FATAL(page_size_ > 0, "Page size must be set before checking for data.");
    uint32_t num_bytes = num_bytes_to_check.value_or(page_size_);
    if (read_ptr_ + num_bytes >= fifo_curr_size_) {
        num_bytes += fifo_size_ - fifo_curr_size_;
    }
    tt_driver_atomics::mfence();
    volatile uint32_t bytes_sent_value = bytes_sent_ptr_[0];
    bytes_sent_ = bytes_sent_value;
    uint32_t bytes_recv = bytes_sent_value - bytes_acked_;
    return bytes_recv >= num_bytes;
}

void D2HSocket::wait_for_bytes(uint32_t num_bytes) {
    if (read_ptr_ + num_bytes >= fifo_curr_size_) {
        num_bytes += fifo_size_ - fifo_curr_size_;
    }
    uint32_t bytes_recv = bytes_sent_ - bytes_acked_;
    tt::tt_metal::internal::DeviceErrorWatch error_watch(mesh_device_);
    while (bytes_recv < num_bytes) {
        error_watch.poll();
        // On mock, synthesize exactly the wrap-adjusted bytes this read needs.
        if (mock_flow_control_enabled_) {
            simulate_device_sent(num_bytes);
        }
        advance_d2h_simulator_socket_device(mesh_device_, sender_core_.device_coord);
        if (using_hugepage_) {
            _mm_clflush(const_cast<void*>(reinterpret_cast<const volatile void*>(hugepage_bytes_sent_host_ptr_)));
            _mm_lfence();
            uint32_t bytes_sent_value = *hugepage_bytes_sent_host_ptr_;
            bytes_recv = bytes_sent_value - bytes_acked_;
            bytes_sent_ = bytes_sent_value;
        } else {
            tt_driver_atomics::mfence();
            volatile uint32_t bytes_sent_value = bytes_sent_ptr_[0];
            bytes_recv = bytes_sent_value - bytes_acked_;
            bytes_sent_ = bytes_sent_value;
        }
    }
}

void D2HSocket::enable_mock_flow_control(const MeshDevice& mesh_device) {
    // Emule executes the sender, so only Mock needs simulated sends.
    if (mesh_device.impl().metal_env().get_cluster().get_target_device_type() != tt::TargetDevice::Mock) {
        return;
    }
    // Simulated sends are observed through bytes_sent_ptr_, so mock must stay on the pinned path.
    TT_FATAL(!using_hugepage_, "Mock D2H sockets must use the pinned path, not the hugepage fallback.");

    // Simulate sends only for blocking waits. Consuming one restores sent == acked, so reads
    // complete while non-blocking checks and drain APIs continue to report an empty socket.
    mock_flow_control_enabled_ = true;
    bytes_sent_ptr_ = &mock_bytes_sent_;
    mock_bytes_sent_ = bytes_acked_;
}

void D2HSocket::pop_bytes(uint32_t num_bytes) {
    if (read_ptr_ + num_bytes >= fifo_curr_size_) {
        read_ptr_ = read_ptr_ + num_bytes - fifo_curr_size_;
        bytes_acked_ += num_bytes + fifo_size_ - fifo_curr_size_;
    } else {
        read_ptr_ += num_bytes;
        bytes_acked_ += num_bytes;
    }
    // Crash-safe persistence for the next driver process. Null in hugepage
    // fallback mode, which doesn't support cross-process attach.
    if (connector_state_) {
        connector_state_->bytes_acked = bytes_acked_;
        connector_state_->read_ptr = read_ptr_;
    }
}

uint32_t D2HSocket::discard_pending_pages() {
    validate_host_socket_access(rank_owns_endpoint_, sender_core_);
    TT_FATAL(page_size_ > 0, "Page size must be set before discarding pages.");
    uint32_t bytes_sent_value;
    if (using_hugepage_) {
        _mm_clflush(const_cast<void*>(reinterpret_cast<const volatile void*>(hugepage_bytes_sent_host_ptr_)));
        _mm_lfence();
        bytes_sent_value = *hugepage_bytes_sent_host_ptr_;
    } else {
        tt_driver_atomics::mfence();
        bytes_sent_value = bytes_sent_ptr_[0];
    }
    bytes_sent_ = bytes_sent_value;
    uint32_t bytes_recv = bytes_sent_value - bytes_acked_;
    uint32_t pages = bytes_recv / page_size_;
    if (pages == 0) {
        return 0;
    }
    uint32_t bytes_to_discard = pages * page_size_;
    this->pop_bytes(bytes_to_discard);
    notify_sender();
    return pages;
}

void D2HSocket::notify_sender() {
    uint32_t bytes_acked_addr = config_buffer_address_ + bytes_acked_device_offset_;
    pcie_writer_(&bytes_acked_, sizeof(bytes_acked_), bytes_acked_addr);
    tt_driver_atomics::sfence();
}

void D2HSocket::barrier(std::optional<uint32_t> timeout_ms) {
    if (mesh_device_ && !mesh_device_->is_local(sender_core_.device_coord)) {
        return;
    }
    // A connector process drains the FIFO: it advances read_ptr and bytes_acked in
    // the shared connector state (and notify_sender PCIe-writes bytes_acked to the
    // device's config buffer), leaving the owner's in-process bytes_acked_/read_ptr_
    // behind. Refresh them from the shared state so the owner's barrier observes the
    // connector's drain progress; without this the device kernel may stall thinking
    // the FIFO is full while the new connector waits for fresh data. For a fresh
    // socket this copies 0 over 0 — a no-op.
    auto refresh_connector_read_state = [this]() {
        if (connector_state_) {
            bytes_acked_ = connector_state_->bytes_acked;
            read_ptr_ = connector_state_->read_ptr;
        }
    };
    auto read_bytes_sent = [this]() -> uint32_t {
        if (using_hugepage_) {
            _mm_clflush(const_cast<void*>(reinterpret_cast<const volatile void*>(hugepage_bytes_sent_host_ptr_)));
            _mm_lfence();
            return *hugepage_bytes_sent_host_ptr_;
        }
        tt_driver_atomics::mfence();
        return bytes_sent_ptr_[0];
    };

    refresh_connector_read_state();
    volatile uint32_t bytes_sent_value = read_bytes_sent();
    auto start_time = std::chrono::high_resolution_clock::now();
    tt::tt_metal::internal::DeviceErrorWatch error_watch(mesh_device_);
    while (bytes_acked_ - bytes_sent_value != 0) {
        error_watch.poll();
        refresh_connector_read_state();
        bytes_sent_value = read_bytes_sent();
        if (timeout_ms.has_value()) {
            auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::high_resolution_clock::now() - start_time)
                                  .count();
            if (elapsed_ms > timeout_ms.value()) {
                error_watch.check_now();
                TT_THROW(
                    "Timeout waiting for host to acknowledge data over D2H socket. Bytes sent: {}, Bytes "
                    "acknowledged: {}. Barrier was potentially issued on host before all required reads were "
                    "completed.",
                    bytes_sent_,
                    bytes_sent_value);
            }
        }
    }
    // The next read's wait starts from bytes_sent_.
    bytes_sent_ = bytes_sent_value;
}

void D2HSocket::read(void* data, uint32_t num_pages, bool notify_sender) {
    validate_host_socket_access(rank_owns_endpoint_, sender_core_);
    TT_FATAL(page_size_ > 0, "Page size must be set before reading.");
    uint32_t num_bytes = num_pages * page_size_;
    TT_FATAL(num_bytes <= fifo_curr_size_, "Cannot read more pages than the socket FIFO size.");
    this->wait_for_bytes(num_bytes);
    this->read_available(data, num_bytes, notify_sender);
}

void D2HSocket::read_available(void* data, uint32_t num_bytes, bool notify_sender) {
    uint32_t head_bytes = num_bytes;
    if (read_ptr_ + num_bytes > fifo_curr_size_) {
        head_bytes = fifo_curr_size_ - read_ptr_;
    }
    uint32_t tail_bytes = num_bytes - head_bytes;

    uint32_t* base = using_hugepage_ ? hugepage_data_host_ptr_ : host_buffer_.get();
    uint32_t* src = base + (read_ptr_ / sizeof(uint32_t));
    if (using_hugepage_) {
        for (uint32_t i = 0; i < head_bytes; i += k_x86_clflush_line_bytes) {
            _mm_clflush(reinterpret_cast<char*>(src) + i);
        }
        for (uint32_t i = 0; i < tail_bytes; i += k_x86_clflush_line_bytes) {
            _mm_clflush(reinterpret_cast<char*>(base) + i);
        }
        _mm_lfence();
    }
    std::memcpy(data, src, head_bytes);
    if (tail_bytes > 0) {
        std::memcpy(static_cast<char*>(data) + head_bytes, base, tail_bytes);
    }
    this->pop_bytes(num_bytes);

    if (notify_sender) {
        this->notify_sender();
    }
}

bool D2HSocket::try_read_impl(void* data, uint32_t num_pages, bool notify_sender) {
    validate_host_socket_access(rank_owns_endpoint_, sender_core_);
    TT_FATAL(page_size_ > 0, "Page size must be set before reading.");
    uint32_t num_bytes = num_pages * page_size_;
    TT_FATAL(num_bytes <= fifo_curr_size_, "Cannot read more pages than the socket FIFO size.");
    uint32_t bytes_required = num_bytes;
    if (read_ptr_ + num_bytes >= fifo_curr_size_) {
        bytes_required += fifo_size_ - fifo_curr_size_;
    }

    uint32_t bytes_sent_value;
    if (using_hugepage_) {
        _mm_clflush(const_cast<void*>(reinterpret_cast<const volatile void*>(hugepage_bytes_sent_host_ptr_)));
        _mm_lfence();
        bytes_sent_value = *hugepage_bytes_sent_host_ptr_;
    } else {
        tt_driver_atomics::mfence();
        bytes_sent_value = bytes_sent_ptr_[0];
    }
    bytes_sent_ = bytes_sent_value;
    if (bytes_sent_value - bytes_acked_ < bytes_required) {
        advance_d2h_simulator_socket_device(mesh_device_, sender_core_.device_coord);
        return false;
    }

    this->read_available(data, num_bytes, notify_sender);
    return true;
}

void D2HSocket::pop(uint32_t num_pages, bool notify_sender) {
    validate_host_socket_access(rank_owns_endpoint_, sender_core_);
    this->pop_bytes(num_pages * page_size_);
    if (notify_sender) {
        this->notify_sender();
    }
}

uint32_t D2HSocket::bytes_sent() const {
    validate_host_socket_access(rank_owns_endpoint_, sender_core_);
    if (using_hugepage_) {
        _mm_clflush(const_cast<void*>(reinterpret_cast<const volatile void*>(hugepage_bytes_sent_host_ptr_)));
        _mm_lfence();
        return *hugepage_bytes_sent_host_ptr_;
    }
    return std::atomic_ref<uint32_t>(*bytes_sent_ptr_).load(std::memory_order_acquire);
}

uint32_t D2HSocket::pages_available() {
    validate_host_socket_access(rank_owns_endpoint_, sender_core_);
    TT_FATAL(page_size_ > 0, "Page size must be set before checking available pages.");
    uint32_t bytes_sent_value;
    if (using_hugepage_) {
        _mm_clflush(const_cast<void*>(reinterpret_cast<const volatile void*>(hugepage_bytes_sent_host_ptr_)));
        _mm_lfence();
        bytes_sent_value = *hugepage_bytes_sent_host_ptr_;
    } else {
        tt_driver_atomics::mfence();
        bytes_sent_value = bytes_sent_ptr_[0];
    }
    bytes_sent_ = bytes_sent_value;
    uint32_t bytes_recv = bytes_sent_value - bytes_acked_;
    return bytes_recv / page_size_;
}

std::span<std::byte> D2HSocket::host_fifo() const {
    validate_host_socket_access(rank_owns_endpoint_, sender_core_);
    TT_FATAL(!using_hugepage_, "D2HSocket::host_fifo: the hugepage fallback is not cache-coherent; use read()");
    return {reinterpret_cast<std::byte*>(host_buffer_.get()), fifo_size_};
}

std::vector<MeshCoreCoord> D2HSocket::get_active_cores() const { return {sender_core_}; }

MeshDevice* D2HSocket::get_mesh_device() const { return mesh_device_; }

std::string D2HSocket::export_descriptor(const std::string& socket_id) {
    auto desc = populate_descriptor();
    descriptor_path_ = descriptor_path_for_socket("d2h", socket_id);
    desc.write_to_file(descriptor_path_);
    ShmResourceTracker::instance().track_file(descriptor_path_);
    exported_ = true;
    return descriptor_path_;
}

HDSocketDescriptor D2HSocket::populate_descriptor() const {
    validate_host_socket_access(rank_owns_endpoint_, sender_core_);
    TT_FATAL(is_owner_, "Only the owner process can populate a socket descriptor.");
    // The descriptor schema has no fields for the L2CPU LIM address, so a connector
    // could not rebuild the device side. Checked here rather than in export_descriptor()
    // so the D2HSocketService aggregation path is covered too.
    TT_FATAL(!is_l2cpu_, "Descriptor export is not supported for L2CPU D2H sockets.");
    TT_FATAL(shm_ && shm_->is_open(), "Cannot populate descriptor: shared memory is not initialized.");

    HDSocketDescriptor desc;
    desc.populate_from_owner("d2h", *shm_, fifo_size_, config_buffer_address_, mesh_device_, sender_core_);
    desc.bytes_sent_offset = fifo_size_;
    desc.bytes_acked_device_offset = bytes_acked_device_offset_;
    desc.connector_state_offset = connector_state_offset_;
    return desc;
}

std::unique_ptr<D2HSocket> D2HSocket::connect(const std::string& socket_id, std::optional<uint32_t> timeout_ms) {
    auto desc = HDSocketDescriptor::wait_and_read(
        descriptor_path_for_socket("d2h", socket_id), "d2h", timeout_ms.value_or(10000));
    return connect_from_descriptor(desc);
}

std::unique_ptr<D2HSocket> D2HSocket::connect_from_descriptor(const HDSocketDescriptor& desc) {
    auto socket = std::unique_ptr<D2HSocket>(new D2HSocket());
    socket->is_owner_ = false;
    socket->fifo_size_ = desc.fifo_size;
    socket->config_buffer_address_ = desc.config_buffer_address;
    socket->pcie_alignment_ = desc.pcie_alignment;
    MeshCoordinate device_coord =
        desc.mesh_coord.empty()
            ? MeshCoordinate(0, 0)
            : MeshCoordinate(ttsl::SmallVector<uint32_t>(desc.mesh_coord.begin(), desc.mesh_coord.end()));
    socket->sender_core_ = MeshCoreCoord(device_coord, CoreCoord(desc.core_x, desc.core_y));
    socket->bytes_acked_device_offset_ = desc.bytes_acked_device_offset;

    socket->shm_ = std::make_unique<NamedShm>(NamedShm::open(desc.shm_name, desc.shm_size));
    socket->host_buffer_ = std::shared_ptr<uint32_t[]>(static_cast<uint32_t*>(socket->shm_->ptr()), [](uint32_t*) {});
    socket->bytes_sent_ptr_ = static_cast<uint32_t*>(socket->shm_->ptr()) + (desc.bytes_sent_offset / sizeof(uint32_t));

    socket->pcie_writer_instance_ =
        std::make_unique<PCIeCoreWriter>(desc.device_id, desc.virtual_core_x, desc.virtual_core_y);
    socket->pcie_writer_ = socket->pcie_writer_instance_->get_pcie_writer();

    // Restore connector-mutable state left behind by any prior driver process.
    // First connector after owner-init sees an all-zero struct (version stamped
    // by the owner), which matches a fresh socket.
    TT_FATAL(
        desc.connector_state_offset + sizeof(HDSocketConnectorState) <= desc.shm_size,
        "Descriptor connector_state_offset out of range for SHM size {}.",
        desc.shm_size);
    socket->connector_state_offset_ = desc.connector_state_offset;
    socket->connector_state_ = reinterpret_cast<HDSocketConnectorState*>(
        static_cast<uint8_t*>(socket->shm_->ptr()) + desc.connector_state_offset);
    TT_FATAL(
        socket->connector_state_->version == kHDSocketConnectorStateVersion,
        "HDSocketConnectorState version mismatch: got {}, expected {}.",
        socket->connector_state_->version,
        kHDSocketConnectorStateVersion);
    // Capture the prior process's clean_shutdown before overwriting it. A 0 here
    // means the previous connector exited without running its destructor (crash,
    // _exit, kill); callers can query had_clean_prior_shutdown() to react (e.g.
    // call discard_pending_pages() to drop stale data).
    socket->prior_clean_shutdown_ = (socket->connector_state_->clean_shutdown != 0);
    if (!socket->prior_clean_shutdown_) {
        log_warning(
            LogMetal,
            "D2HSocket::connect: prior connector process exited without running its destructor. State has been "
            "recovered from SHM, but stale pages may be pending in the FIFO; consider discard_pending_pages().");
    }
    socket->connector_state_->clean_shutdown = 0;
    socket->page_size_ = socket->connector_state_->page_size;
    socket->fifo_curr_size_ = socket->connector_state_->fifo_curr_size;
    socket->bytes_acked_ = socket->connector_state_->bytes_acked;
    socket->read_ptr_ = socket->connector_state_->read_ptr;
    // bytes_sent_ is the cached copy of the device-written counter that already
    // lives in SHM. Read it live so wait_for_bytes() sees fresh data immediately.
    socket->bytes_sent_ = socket->bytes_sent_ptr_[0];

    // Reconcile the device-side bytes_acked with the restored SHM value. The
    // previous driver process may have died between pop_bytes (SHM flushed)
    // A previous connector can advance bytes_acked/read_ptr in SHM and then exit between that update
    // and notify_sender (PCIe write to the device's config buffer), leaving
    // the device's bytes_acked behind. Without this, the device kernel may
    // stall thinking the FIFO is full while the new connector waits for fresh
    // data. For a fresh socket this writes 0 over 0 — a no-op.
    socket->notify_sender();

    return socket;
}

}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::experimental::detail {

bool D2HSocketTryReadAccess::try_read(
    distributed::D2HSocket& socket, void* data, uint32_t num_pages, bool notify_sender) {
    return socket.try_read_impl(data, num_pages, notify_sender);
}

}  // namespace tt::tt_metal::experimental::detail
