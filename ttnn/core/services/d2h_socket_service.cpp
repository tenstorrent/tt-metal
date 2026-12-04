// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/services/d2h_socket_service.hpp"
#include "ttnn/core.hpp"

#include <algorithm>
#include <bit>
#include <optional>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <exception>
#include <set>
#include <thread>
#include <type_traits>
#include <variant>
#include <unordered_set>

#include <tt_stl/assert.hpp>
#include <tt_stl/reflection.hpp>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <internal/service/service_core_manager.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/memory/utils/memory_pin.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include "socket_service_common.hpp"
#include "tensor/tensor_ops.hpp"
#include <tt-metalium/experimental/sockets/d2h_stream_service_descriptor.hpp>
#include <tt-metalium/experimental/sockets/hd_socket_descriptor.hpp>
#include <tt-metalium/experimental/sockets/shm_resource_tracker.hpp>
#include <internal/mesh_device.hpp>
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/global_semaphore.hpp"

namespace tt::tt_metal {

namespace {

distributed::MeshComposerConfig derive_composer_config(const distributed::MeshMapperConfig& mapper_config) {
    ttsl::SmallVector<int> dims;
    for (const auto& p : mapper_config.placements) {
        std::visit(
            [&dims](auto&& arg) {
                using T = std::decay_t<decltype(arg)>;
                if constexpr (std::is_same_v<T, distributed::MeshMapperConfig::Shard>) {
                    dims.push_back(arg.dim);
                }
            },
            p);
    }
    return distributed::MeshComposerConfig{.dims = dims, .mesh_shape_override = mapper_config.mesh_shape_override};
}

// ---------------------------------------------------------------------------
// D2H split-kernel chunk plan (reader/writer pipeline).
//
// Like the shared ChunkPlan but adds slot_count: the data-CB depth (in full
// socket-page slots) that lets the reader stage DRAM pages ahead while the
// writer drains earlier ones into the host-pinned socket FIFO. Mirrors the
// H2DChunkPlan approach: size the socket page to a few NOC bursts (capped by
// max_socket_page_size_bytes), then fill the remaining service-core L1 with
// slots above a double-buffering floor.
// ---------------------------------------------------------------------------

constexpr uint32_t kD2HNocBurstBytes = 16u * 1024;
constexpr uint32_t kD2HTargetReadBursts = 8;  // default socket-page target ~= 8 bursts (128 KB)
constexpr uint32_t kD2HSlotCap = 64;          // upper bound on data-CB slots
constexpr uint32_t kD2HMinDataSlots = 2;      // double-buffering floor (reader/writer overlap)
constexpr uint32_t kMetadataRingMinSlots = 4;
constexpr uint32_t kTeardownBarrierMs = 5000;
// Service-core control words, one per L1-aligned slot so kernels can read them over the NoC: [0] terminate,
// [1] abandon data the host never read.
constexpr uint32_t kTerminationWords = 2;
// Metadata ring header, same spacing: [0] records sent (writer kernel), [1] records claimed (ack op).
constexpr uint32_t kRingHeaderWords = 2;

// The data CB (program allocator, bottom-up) and the service-core scratch
// (ServiceCoreManager, top-down) share the unreserved L1 with no cross-allocator
// overflow check. This reserve holds back headroom for the socket config buffer
// and post-plan scratch words (termination, worker-sync counters, metadata
// staging) plus a safety pad. Generous on purpose (>> their sum).
constexpr uint64_t kD2HServiceScratchReserveBytes = 16u * 1024;

struct D2HChunkPlan {
    uint32_t socket_page_size;  // bytes per socket page (== pages_per_chunk * tensor_page_size)
    uint32_t num_socket_pages;  // socket pages per full transfer (== tensor_num_pages / pages_per_chunk)
    uint32_t pages_per_chunk;   // tensor pages drained per socket page
    uint32_t slot_count;        // full-page data-CB slots backing the reader/writer pipeline
};

D2HChunkPlan derive_d2h_chunk_plan(
    uint32_t tensor_page_size, uint32_t tensor_num_pages, uint64_t usable_cb_l1_bytes, uint64_t page_budget_hint) {
    TT_FATAL(tensor_page_size > 0, "D2HStreamService: tensor page size must be > 0");
    TT_FATAL(tensor_num_pages > 0, "D2HStreamService: tensor must have at least one page");
    TT_FATAL(
        tensor_page_size <= usable_cb_l1_bytes,
        "D2HStreamService: tensor page {} B exceeds service-core CB L1 budget {} B; "
        "use a layout with smaller pages",
        tensor_page_size,
        usable_cb_l1_bytes);
    TT_FATAL(
        page_budget_hint == 0 || page_budget_hint >= tensor_page_size,
        "D2HStreamService: max_socket_page_size_bytes ({} B) must be >= the tensor page size ({} B); "
        "the socket page can't be smaller than one tensor page (pass 0 to auto-size)",
        page_budget_hint,
        tensor_page_size);

    const uint64_t burst_target = static_cast<uint64_t>(kD2HTargetReadBursts) * kD2HNocBurstBytes;
    const uint64_t requested = page_budget_hint > 0 ? page_budget_hint : burst_target;
    const uint64_t page_budget = std::min<uint64_t>(requested, usable_cb_l1_bytes / kD2HMinDataSlots);

    uint32_t pages_per_chunk = std::max<uint32_t>(1, static_cast<uint32_t>(page_budget / tensor_page_size));
    pages_per_chunk = std::min(pages_per_chunk, tensor_num_pages);
    while (pages_per_chunk > 1 && (tensor_num_pages % pages_per_chunk) != 0) {
        --pages_per_chunk;
    }
    const uint32_t socket_page_size = pages_per_chunk * tensor_page_size;

    const uint32_t slots_l1_max = static_cast<uint32_t>(usable_cb_l1_bytes / socket_page_size);
    const uint32_t slot_count = std::min(slots_l1_max, kD2HSlotCap);
    if (slot_count < kD2HMinDataSlots) {
        log_warning(
            tt::LogOp,
            "D2HStreamService: tensor page {} B leaves only {} CB slot(s) in {} B of L1; "
            "reader/writer overlap disabled (use a smaller per-shard page to double-buffer)",
            tensor_page_size,
            slot_count,
            usable_cb_l1_bytes);
    }
    return D2HChunkPlan{
        .socket_page_size = socket_page_size,
        .num_socket_pages = tensor_num_pages / pages_per_chunk,
        .pages_per_chunk = pages_per_chunk,
        .slot_count = slot_count,
    };
}

struct D2HWorkerSyncArgs {
    bool enabled = false;
    uint32_t transfer_done_sem_addr = 0;
    uint32_t write_ack_counter_addr = 0;
    uint32_t mcast_noc_x_start = 0;
    uint32_t mcast_noc_y_start = 0;
    uint32_t mcast_noc_x_end = 0;
    uint32_t mcast_noc_y_end = 0;
    uint32_t num_workers = 0;
};

struct D2HMetadataArgs {
    bool enabled = false;
    uint32_t metadata_size_bytes = 0;
    uint32_t metadata_l1_addr = 0;
    uint32_t ring_slots = 1;
    uint32_t slot_stride = 0;
    uint32_t data_offset = 0;
};

// The writer half owns the D2H socket and runs on RISCV_1's default NOC.
// Named distinctly from H2D's kWriterNoc to avoid ODR clash in unity builds.
constexpr NOC kD2HWriterNoc = NOC::RISCV_1_default;

// Order a worker-grid multicast box for the NOC the reader will issue the multicast on.
// (Same logic as H2D's set_worker_mcast_corners: NOC 0 leads low, NOC 1 leads high.)
void set_d2h_worker_mcast_corners(D2HWorkerSyncArgs& args, NOC noc, CoreCoord start_phys, CoreCoord end_phys) {
    const bool reverse = (noc == NOC::NOC_1);
    const CoreCoord lead = reverse ? end_phys : start_phys;
    const CoreCoord trail = reverse ? start_phys : end_phys;
    args.mcast_noc_x_start = static_cast<uint32_t>(lead.x);
    args.mcast_noc_y_start = static_cast<uint32_t>(lead.y);
    args.mcast_noc_x_end = static_cast<uint32_t>(trail.x);
    args.mcast_noc_y_end = static_cast<uint32_t>(trail.y);
}

// Usable service-core L1 for the data CB, given the service core's measured free L1
// (`free_l1_bytes` == svc.bytes_available()), after reserving kD2HServiceScratchReserveBytes.
// The caller measures free_l1_bytes BEFORE constructing sockets, so it's the full unreserved
// region -- the socket config buffer and the post-plan scratch words aren't allocated yet, but
// the reserve is sized to cover them. Keeps the CB from colliding with the top-down scratch.
uint64_t service_core_cb_l1_budget(uint64_t free_l1_bytes) {
    const uint64_t reserved = kD2HServiceScratchReserveBytes;
    TT_FATAL(
        free_l1_bytes > reserved,
        "D2HStreamService: service-core free L1 ({} B) too small for reservations ({} B)",
        free_l1_bytes,
        reserved);
    return free_l1_bytes - reserved;
}

// Builds the two-kernel persistent D2H program for one socket / device buffer: a reader on
// RISCV_0 (DRAM -> data CB) and a writer on RISCV_1 (data CB -> host-pinned socket FIFO),
// connected by a multi-slot data CB. Splitting the phases onto two RISCs lets the reader
// stage ahead while the writer drains.
//
// Reader CT-arg layout (must stay in sync with persistent_d2h_reader.cpp):
//   [0]  num_socket_pages
//   [1]  input_tensor_page_size
//   [2]  pages_per_chunk
//   [3]  data_cbuf_index
//   [4]  worker_sync_enabled             (uint32 0/1)
//   [5]  transfer_done_sem_addr
//   [6]  write_ack_counter_addr
//   [7]  worker_mcast_noc_x_start         (corners ordered for RISCV_0's default NOC)
//   [8]  worker_mcast_noc_y_start
//   [9]  worker_mcast_noc_x_end
//   [10] worker_mcast_noc_y_end
//   [11] num_workers
//   [12..] TensorAccessorArgs
// Reader RT-arg layout:
//   [0]  termination_semaphore_addr
//   [1]  input_tensor_addr
//
// Writer CT-arg layout (must stay in sync with persistent_d2h_writer.cpp):
//   [0]  socket_page_size
//   [1]  num_socket_pages
//   [2]  data_cbuf_index
//   [3]  metadata_enabled                (uint32 0/1)
//   [4]  metadata_l1_addr                (region base: header word, then the record ring)
//   [5]  metadata_size_bytes             (uint32, actual meaningful bytes; 0 if disabled)
//   [6]  metadata_ring_slots
//   [7]  metadata_slot_stride            (bytes per ring slot)
//   [8]  metadata_data_offset            (bytes from the region base to slot 0)
// Writer RT-arg layout:
//   [0]  socket_config_addr
//   [1]  termination_semaphore_addr
Program build_persistent_d2h_program(
    distributed::MeshDevice& mesh_device,
    const Buffer* device_buffer,
    const CoreCoord& sender_core,
    uint32_t socket_config_buffer_address,
    uint32_t termination_semaphore_addr,
    const D2HChunkPlan& plan,
    uint32_t tensor_page_size,
    DataType dtype,
    bool tensor_enabled,
    const D2HWorkerSyncArgs& worker_sync,
    const D2HMetadataArgs& metadata) {
    auto program = CreateProgram(mesh_device);

    constexpr tt::CBIndex data_cb_index = tt::CBIndex::c_0;
    const auto data_format = datatype_to_dataformat_converter(dtype);

    // Data CB: slot_count full socket pages so the reader can stage ahead of the writer.
    auto data_cb_cfg = CircularBufferConfig(plan.slot_count * plan.socket_page_size, {{data_cb_index, data_format}})
                           .set_page_size(data_cb_index, plan.socket_page_size);
    CreateCircularBuffer(program, sender_core, data_cb_cfg);

    auto tensor_accessor_args =
        tensor_enabled ? TensorAccessorArgs(*device_buffer) : TensorAccessorArgs(static_cast<const Buffer*>(nullptr));
    auto tensor_accessor_compile_args = tensor_accessor_args.get_compile_time_args();

    // --- Reader (RISCV_0): DRAM reads + worker-sync handshake ---
    std::vector<uint32_t> reader_ct_args = {
        plan.num_socket_pages,
        tensor_page_size,
        plan.pages_per_chunk,
        static_cast<uint32_t>(data_cb_index),
        static_cast<uint32_t>(worker_sync.enabled ? 1u : 0u),
        worker_sync.transfer_done_sem_addr,
        worker_sync.write_ack_counter_addr,
        worker_sync.mcast_noc_x_start,
        worker_sync.mcast_noc_y_start,
        worker_sync.mcast_noc_x_end,
        worker_sync.mcast_noc_y_end,
        worker_sync.num_workers,
    };
    reader_ct_args.insert(
        reader_ct_args.end(), tensor_accessor_compile_args.begin(), tensor_accessor_compile_args.end());

    auto reader_kernel = CreateKernel(
        program,
        "models/demos/deepseek_v3_b1/micro_ops/host_io/kernels/persistent_d2h_reader.cpp",
        sender_core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = reader_ct_args,
        });
    SetRuntimeArgs(
        program,
        reader_kernel,
        sender_core,
        {termination_semaphore_addr, tensor_enabled ? static_cast<uint32_t>(device_buffer->address()) : 0u});

    // --- Writer (RISCV_1): socket PCIe writes + metadata ---
    std::vector<uint32_t> writer_ct_args = {
        plan.socket_page_size,
        plan.num_socket_pages,
        static_cast<uint32_t>(data_cb_index),
        static_cast<uint32_t>(metadata.enabled ? 1u : 0u),
        metadata.metadata_l1_addr,
        metadata.metadata_size_bytes,
        metadata.ring_slots,
        metadata.slot_stride,
        metadata.data_offset,
    };

    auto writer_kernel = CreateKernel(
        program,
        "models/demos/deepseek_v3_b1/micro_ops/host_io/kernels/persistent_d2h_writer.cpp",
        sender_core,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1,
            .noc = kD2HWriterNoc,
            .compile_args = writer_ct_args,
        });
    SetRuntimeArgs(program, writer_kernel, sender_core, {socket_config_buffer_address, termination_semaphore_addr});

    return program;
}

inline void require_d2h_owner(bool is_owner, const char* api) {
    TT_FATAL(
        is_owner,
        "{}: this getter is owner-only. The connector-mode service (built via "
        "D2HStreamService::connect) has no MeshDevice and cannot dispatch worker "
        "workloads, so the worker-sync addresses it would return are "
        "meaningless. Call this from the owner process instead.",
        api);
}

}  // namespace

D2HStreamService::D2HStreamService(const std::shared_ptr<distributed::MeshDevice>& mesh_device, Config cfg) :
    mesh_device_(mesh_device), cfg_(std::move(cfg)) {
    TT_FATAL(mesh_device_ != nullptr, "D2HStreamService: mesh_device must not be null");
    TT_FATAL(cfg_.fifo_size_bytes > 0, "D2HStreamService: fifo_size_bytes must be > 0");
    TT_FATAL(
        tensor_enabled() || cfg_.metadata_size_bytes > 0,
        "D2HStreamService: metadata-only mode (absent global_spec) requires metadata_size_bytes > 0");
    TT_FATAL(
        cfg_.metadata_size_bytes == 0 || cfg_.worker_cores.has_value(),
        "D2HStreamService: metadata_size_bytes={} requires Config::worker_cores to be set",
        cfg_.metadata_size_bytes);

    if (cfg_.worker_cores.has_value()) {
        const auto& wr = cfg_.worker_cores.value();
        num_workers_ = (wr.end_coord.x - wr.start_coord.x + 1) * (wr.end_coord.y - wr.start_coord.y + 1);
        TT_FATAL(num_workers_ >= 1, "D2HStreamService: worker_cores must contain at least one core");
        if (cfg_.metadata_size_bytes > 0) {
            if (cfg_.metadata_master_core.has_value()) {
                const auto& mf = cfg_.metadata_master_core.value();
                TT_FATAL(
                    mf.x >= wr.start_coord.x && mf.x <= wr.end_coord.x && mf.y >= wr.start_coord.y &&
                        mf.y <= wr.end_coord.y,
                    "D2HStreamService: metadata_master_core ({}, {}) must lie within worker_cores {}",
                    mf.x,
                    mf.y,
                    wr);
                metadata_master_core_ = mf;
            } else {
                metadata_master_core_ = wr.start_coord;
            }
        }
    }

    std::vector<distributed::MeshCoordinate> coords;
    if (tensor_enabled()) {
        if (cfg_.mapper == nullptr) {
            ttsl::SmallVector<distributed::MeshMapperConfig::Placement> replicate_all(
                mesh_device_->shape().dims(), distributed::MeshMapperConfig::Replicate{});
            cfg_.mapper = ttnn::distributed::create_mesh_mapper(
                *mesh_device_, distributed::MeshMapperConfig{.placements = std::move(replicate_all)});
        }
        mapper_ = std::move(cfg_.mapper);

        const auto distributed_dummy = (*mapper_)(make_zero_host_tensor(*cfg_.global_spec));
        const auto& per_shard_spec = distributed_dummy.tensor_spec();
        const auto& topology = distributed_dummy.tensor_topology();

        device_tensor_ = ttnn::create_device_tensor(per_shard_spec, mesh_device_.get(), topology);
        per_shard_spec_ = device_tensor_.tensor_spec();

        if (cfg_.composer_config.has_value()) {
            composer_ = ttnn::distributed::create_mesh_composer(*mesh_device_, cfg_.composer_config.value());
        } else {
            const auto comp_cfg = derive_composer_config(mapper_->config());
            // Skip auto-composer when partial-shard mapper dims != mesh dims.
            const auto effective_mesh = mapper_->config().mesh_shape_override.value_or(mesh_device_->shape());
            if (!comp_cfg.dims.empty() && comp_cfg.dims.size() == effective_mesh.dims()) {
                composer_ = ttnn::distributed::create_mesh_composer(*mesh_device_, comp_cfg);
            }
        }
        // Only the chips this process drives: on a mesh several hosts share ([RING,RING] seam stage) each host
        // builds its own service over its own chips and drains its own shards; the op skips the others.
        for (const auto& c : topology.mesh_coords()) {
            if (mesh_device_->is_local(c)) {
                coords.push_back(c);
            }
        }
    } else {
        // Metadata-only (layer acks): every chip this process drives. On a mesh several hosts share ([RING,RING]
        // seam stage) the co-owners' chips are theirs; each host builds its own service if it needs one.
        for (const auto& c : distributed::MeshCoordinateRange(mesh_device_->shape())) {
            if (mesh_device_->is_local(c)) {
                coords.push_back(c);
            }
        }
    }

    auto& svc = tt::tt_metal::internal::service_core_manager(*mesh_device_);
    for (const auto& coord : coords) {
        auto* d = tt::tt_metal::internal::get_device(*mesh_device_, coord);
        auto claimable = svc.get_claimable_cores(d);
        TT_FATAL(!claimable.empty(), "D2HStreamService: no claimable service core on device at coord {}", coord);
        const CoreCoord chosen = claimable.front();
        svc.claim(d, {chosen});
        service_cores_.emplace(coord, chosen);
    }

    // Also claim service cores under MeshDevice id for CB validation across mesh reopens.
    {
        const auto mesh_claimed = svc.claimed_cores(mesh_device_->id());
        std::unordered_set<CoreCoord> registered;
        for (const auto& [coord, core] : service_cores_) {
            if (!mesh_claimed.contains(core) && !registered.contains(core)) {
                svc.claim(mesh_device_.get(), {core});
                registered.insert(core);
            }
        }
        mesh_id_claimed_cores_.assign(registered.begin(), registered.end());
    }

    // Derive the chunk plan BEFORE constructing sockets, so socket_page_size is known in time
    // to set on the sockets. L1 layout is uniform across coords, so a representative service
    // core suffices.
    auto* rep_device = tt::tt_metal::internal::get_device(*mesh_device_, coords.front());
    const uint64_t service_core_free_l1 = svc.bytes_available(rep_device, service_cores_.at(coords.front()));
    const uint64_t usable_cb_l1 = service_core_cb_l1_budget(service_core_free_l1);

    D2HChunkPlan plan;
    uint32_t tensor_page_size = 0;
    if (tensor_enabled()) {
        tensor_page_size = device_tensor_.buffer()->page_size();
        const uint32_t tensor_num_pages = device_tensor_.buffer()->num_pages();
        plan = derive_d2h_chunk_plan(tensor_page_size, tensor_num_pages, usable_cb_l1, cfg_.max_socket_page_size_bytes);
    } else {
        // Metadata-only: no tensor, no DRAM pages. num_socket_pages == 0 makes the reader's
        // read loop a no-op and marks metadata-only on the wire; the writer pushes only the
        // metadata page. socket_page_size must be PCIe-aligned; slot_count must be >= 1 for a
        // valid (though unused) data-CB config.
        const uint32_t pcie_align = hal::get_pcie_alignment();
        plan = D2HChunkPlan{
            .socket_page_size = static_cast<uint32_t>(
                tt::align(static_cast<DeviceAddr>(cfg_.metadata_size_bytes), static_cast<DeviceAddr>(pcie_align))),
            .num_socket_pages = 0,
            .pages_per_chunk = 0,
            .slot_count = kD2HMinDataSlots,
        };
    }

    socket_page_size_ = plan.socket_page_size;
    num_socket_pages_ = plan.num_socket_pages;
    slot_count_ = plan.slot_count;

    TT_FATAL(
        cfg_.metadata_size_bytes <= socket_page_size_,
        "D2HStreamService: metadata_size_bytes={} exceeds derived socket_page_size={}",
        cfg_.metadata_size_bytes,
        socket_page_size_);

    // Belt-and-suspenders L1 guard: the data CB (program allocator, bottom-up) and the service-core
    // scratch (ServiceCoreManager, top-down) share the unreserved region with no cross-allocator check.
    const uint64_t data_cb_bytes = static_cast<uint64_t>(plan.slot_count) * plan.socket_page_size;
    TT_FATAL(
        data_cb_bytes + kD2HServiceScratchReserveBytes <= service_core_free_l1,
        "D2HStreamService: data CB {} B + scratch reserve {} B exceeds service-core free L1 {} B",
        data_cb_bytes,
        kD2HServiceScratchReserveBytes,
        service_core_free_l1);

    log_debug(
        tt::LogOp,
        "D2HStreamService L1: socket_page={} B, pages_per_chunk={}, num_socket_pages={}, slots={}, "
        "data_cb={} B, usable_for_cb={} B, fifo={} B",
        plan.socket_page_size,
        plan.pages_per_chunk,
        plan.num_socket_pages,
        plan.slot_count,
        data_cb_bytes,
        usable_cb_l1,
        cfg_.fifo_size_bytes);

    sockets_.reserve(coords.size());
    for (const auto& coord : coords) {
        sockets_.push_back(std::make_unique<distributed::D2HSocket>(
            mesh_device_, distributed::MeshCoreCoord(coord, service_cores_.at(coord)), cfg_.fifo_size_bytes));
    }

    for (auto& s : sockets_) {
        s->set_page_size(plan.socket_page_size);
    }

    std::vector<uint32_t> zero_word{0};
    const uint32_t termination_bytes = kTerminationWords * hal::get_l1_alignment();
    std::vector<uint32_t> zero_termination(termination_bytes / sizeof(uint32_t), 0);
    for (const auto& coord : coords) {
        auto* d = tt::tt_metal::internal::get_device(*mesh_device_, coord);
        const CoreCoord chosen = service_cores_.at(coord);
        const DeviceAddr sem_addr = svc.allocate_l1(d, chosen, termination_bytes);
        termination_addrs_.emplace(coord, sem_addr);
        tt::tt_metal::detail::WriteToDeviceL1(d, chosen, static_cast<uint32_t>(sem_addr), zero_termination);
    }

    for (const auto& coord : coords) {
        auto* d = tt::tt_metal::internal::get_device(*mesh_device_, coord);
        const CoreCoord chosen = service_cores_.at(coord);
        const DeviceAddr addr = svc.allocate_l1(d, chosen, sizeof(uint32_t));
        write_ack_addrs_.emplace(coord, addr);
        tt::tt_metal::detail::WriteToDeviceL1(d, chosen, static_cast<uint32_t>(addr), zero_word);
    }

    if (cfg_.worker_cores.has_value()) {
        const auto& worker_range = cfg_.worker_cores.value();

        transfer_done_sem_.emplace(ttnn::global_semaphore::create_global_semaphore(
            mesh_device_.get(), CoreRangeSet(worker_range), /*initial_value=*/0, BufferType::L1));

        if (cfg_.metadata_size_bytes > 0) {
            const uint32_t l1_align = hal::get_l1_alignment();

            const DeviceAddr aligned_shard_size =
                tt::align(static_cast<DeviceAddr>(cfg_.metadata_size_bytes), static_cast<DeviceAddr>(l1_align));
            const CoreRangeSet shard_grid(worker_range);
            distributed::DeviceLocalBufferConfig worker_metadata_local = {
                .page_size = aligned_shard_size,
                .buffer_type = BufferType::L1,
                .sharding_args = BufferShardingArgs(
                    ShardSpecBuffer(shard_grid, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {num_workers_, 1}),
                    TensorMemoryLayout::HEIGHT_SHARDED),
                .bottom_up = std::nullopt,
                .sub_device_id = std::nullopt,
            };
            distributed::MeshBufferConfig worker_metadata_mesh = distributed::ReplicatedBufferConfig{
                .size = aligned_shard_size * static_cast<DeviceAddr>(num_workers_),
            };
            metadata_worker_buffer_ =
                distributed::MeshBuffer::create(worker_metadata_mesh, worker_metadata_local, mesh_device_.get());
            metadata_worker_l1_addr_ = metadata_worker_buffer_->address();
        }
    } else {
        num_workers_ = 1;
    }

    if (cfg_.metadata_size_bytes > 0) {
        const uint32_t l1_align = hal::get_l1_alignment();
        metadata_slot_stride_ = static_cast<uint32_t>(
            tt::align(static_cast<DeviceAddr>(cfg_.metadata_size_bytes), static_cast<DeviceAddr>(l1_align)));
        if (cfg_.metadata_ring) {
            // The data CB is sized from service-core L1 before the ring is placed; only the metadata-only CB is
            // small enough to leave the ring room.
            TT_FATAL(
                !tensor_enabled(),
                "D2HStreamService: metadata_ring requires a metadata-only service (global_spec=None)");
            // Sized so the ack op waits only once the socket FIFO and the ring are both full. A power of two, so
            // slot k % slots stays consistent when the 32-bit record counters wrap.
            const uint32_t fifo_pages = std::max<uint32_t>(1u, cfg_.fifo_size_bytes / socket_page_size_);
            metadata_ring_slots_ = std::bit_ceil(std::max<uint32_t>(kMetadataRingMinSlots, fifo_pages + slot_count_));
            metadata_data_offset_ = kRingHeaderWords * l1_align;
        } else {
            metadata_ring_slots_ = 1;
            metadata_data_offset_ = 0;
        }
        const DeviceAddr region_bytes =
            static_cast<DeviceAddr>(metadata_data_offset_) +
            static_cast<DeviceAddr>(metadata_ring_slots_) * static_cast<DeviceAddr>(metadata_slot_stride_);
        for (const auto& coord : coords) {
            auto* d = tt::tt_metal::internal::get_device(*mesh_device_, coord);
            const CoreCoord chosen = service_cores_.at(coord);
            const DeviceAddr addr = svc.allocate_l1(d, chosen, region_bytes);
            metadata_input_addrs_.emplace(coord, addr);
            std::vector<uint8_t> zero_meta(region_bytes, 0);
            tt::tt_metal::detail::WriteToDeviceL1(d, chosen, static_cast<uint32_t>(addr), zero_meta, CoreType::WORKER);
        }
        metadata_scratch_.assign(socket_page_size_, std::byte{0});
    }

    workload_ = std::make_unique<distributed::MeshWorkload>();
    for (auto& s : sockets_) {
        const auto core = s->get_active_cores()[0];
        const Buffer* dbuf = nullptr;
        if (tensor_enabled()) {
            dbuf = device_tensor_.mesh_buffer().get_device_buffer(core.device_coord);
            TT_FATAL(dbuf != nullptr, "D2HStreamService: device buffer missing for coord {}", core.device_coord);
        }
        const uint32_t term_addr = static_cast<uint32_t>(termination_addrs_.at(core.device_coord));

        D2HWorkerSyncArgs worker_sync;
        worker_sync.write_ack_counter_addr = static_cast<uint32_t>(write_ack_addrs_.at(core.device_coord));
        // Host-only path: default num_workers=0 would free-run the sender.
        worker_sync.num_workers = num_workers_;
        if (cfg_.worker_cores.has_value()) {
            const auto& worker_range = cfg_.worker_cores.value();
            auto* d = tt::tt_metal::internal::get_device(*mesh_device_, core.device_coord);
            const auto start_phys = d->worker_core_from_logical_core(worker_range.start_coord);
            const auto end_phys = d->worker_core_from_logical_core(worker_range.end_coord);
            worker_sync.enabled = true;
            worker_sync.transfer_done_sem_addr = static_cast<uint32_t>(transfer_done_sem_->address());
            // The reader (RISCV_0) issues the multicast; order corners for its default NOC.
            set_d2h_worker_mcast_corners(worker_sync, NOC::RISCV_0_default, start_phys, end_phys);
        }

        D2HMetadataArgs metadata;
        if (cfg_.metadata_size_bytes > 0) {
            metadata.enabled = true;
            metadata.metadata_size_bytes = cfg_.metadata_size_bytes;
            metadata.metadata_l1_addr = static_cast<uint32_t>(metadata_input_addrs_.at(core.device_coord));
            metadata.ring_slots = metadata_ring_slots_;
            metadata.slot_stride = metadata_slot_stride_;
            metadata.data_offset = metadata_data_offset_;
        }

        auto program = build_persistent_d2h_program(
            *mesh_device_,
            dbuf,
            core.core_coord,
            s->get_config_buffer_address(),
            term_addr,
            plan,
            tensor_page_size,
            tensor_enabled() ? device_tensor_.dtype() : DataType::UINT8,
            tensor_enabled(),
            worker_sync,
            metadata);
        workload_->add_program(distributed::MeshCoordinateRange(core.device_coord), std::move(program));
    }

    EnqueueMeshWorkload(ttnn::core::current_mesh_command_queue(*mesh_device_), *workload_, /*blocking=*/false);
    start_host_read_workers();
}

D2HStreamService::D2HStreamService(
    Config cfg,
    std::vector<std::unique_ptr<distributed::D2HSocket>> sockets,
    uint32_t socket_page_size,
    uint32_t num_socket_pages) :
    is_owner_(false), cfg_(std::move(cfg)) {
    TT_FATAL(!sockets.empty(), "D2HStreamService(connector): sockets vector must not be empty");
    TT_FATAL(
        cfg_.mapper != nullptr || !cfg_.global_spec.has_value(),
        "D2HStreamService(connector): mapper must be pre-built when a tensor payload is configured");
    TT_FATAL(socket_page_size > 0, "D2HStreamService(connector): socket_page_size must be > 0");
    TT_FATAL(
        num_socket_pages > 0 || cfg_.metadata_size_bytes > 0,
        "D2HStreamService(connector): num_socket_pages must be > 0 unless metadata-only (metadata_size_bytes > 0)");

    mapper_ = std::move(cfg_.mapper);
    socket_page_size_ = socket_page_size;
    num_socket_pages_ = num_socket_pages;
    sockets_ = std::move(sockets);
    for (auto& s : sockets_) {
        s->set_page_size(socket_page_size_);
    }

    if (cfg_.global_spec.has_value()) {
        const auto distributed_dummy = (*mapper_)(make_zero_host_tensor(*cfg_.global_spec));
        per_shard_spec_ = distributed_dummy.tensor_spec();
    }

    if (cfg_.metadata_size_bytes > 0) {
        metadata_scratch_.assign(socket_page_size_, std::byte{0});
    }
    start_host_read_workers();
}

D2HStreamService::~D2HStreamService() {
    // mesh_device_ is a shared_ptr, so the mesh can still be alive but already CLOSED when the last
    // reference to this service drops. A closed mesh has cleared its command queues, released the
    // service cores this would free, and unmapped the host FIFO window barrier() polls (untimed), so
    // non-null is not enough to touch it -- gate on the mesh actually being open.
    const bool device_live = mesh_device_ != nullptr && mesh_device_->is_initialized();
    try {
        stop_host_read_workers();
        if (!is_owner_) {
            sockets_.clear();
            return;
        }

        if (device_live) {
            // Unread data must not hang teardown, and the kernels must stop before anything below is freed.
            try {
                barrier(kTeardownBarrierMs);
            } catch (const std::exception& e) {
                log_warning(tt::LogOp, "D2HStreamService: abandoning data the host never read: {}", e.what());
                signal_abandon();
            }
            signal_termination();
            distributed::Finish(ttnn::core::current_mesh_command_queue(*mesh_device_));
        }

        if (device_live) {
            auto& svc = tt::tt_metal::internal::service_core_manager(*mesh_device_);
            for (const auto& [coord, core] : service_cores_) {
                auto* d = tt::tt_metal::internal::get_device(*mesh_device_, coord);
                svc.wait_done(d, core);
            }

            for (const auto& [coord, addr] : termination_addrs_) {
                auto* d = tt::tt_metal::internal::get_device(*mesh_device_, coord);
                svc.deallocate_l1(d, service_cores_.at(coord), addr);
            }
            termination_addrs_.clear();

            for (const auto& [coord, addr] : write_ack_addrs_) {
                auto* d = tt::tt_metal::internal::get_device(*mesh_device_, coord);
                svc.deallocate_l1(d, service_cores_.at(coord), addr);
            }
            write_ack_addrs_.clear();

            metadata_worker_buffer_.reset();
            metadata_worker_l1_addr_ = 0;

            for (const auto& [coord, addr] : metadata_input_addrs_) {
                auto* d = tt::tt_metal::internal::get_device(*mesh_device_, coord);
                svc.deallocate_l1(d, service_cores_.at(coord), addr);
            }
            metadata_input_addrs_.clear();

            sockets_.clear();

            for (const auto& [coord, core] : service_cores_) {
                auto* d = tt::tt_metal::internal::get_device(*mesh_device_, coord);
                svc.release(d, {core});
            }

            if (!mesh_id_claimed_cores_.empty()) {
                svc.release(mesh_device_.get(), mesh_id_claimed_cores_);
                mesh_id_claimed_cores_.clear();
            }
        }
    } catch (const std::exception& e) {
        log_warning(tt::LogOp, "D2HStreamService: shutdown failed: {}", e.what());
    } catch (...) {
        log_warning(tt::LogOp, "D2HStreamService: shutdown failed with unknown exception");
    }

    // Outside the block above, and only reached by an owner: the descriptor is host state that needs
    // no open mesh, and a leftover file makes the next service on this host read a stale manifest.
    // It has to go even when the device-side release was skipped or threw part-way.
    try {
        if (!descriptor_path_.empty()) {
            if (std::remove(descriptor_path_.c_str()) == 0 || errno == ENOENT) {
                distributed::ShmResourceTracker::instance().untrack_file(descriptor_path_);
            }
            descriptor_path_.clear();
        }
    } catch (const std::exception& e) {
        log_warning(tt::LogOp, "D2HStreamService: descriptor cleanup failed: {}", e.what());
    } catch (...) {
        log_warning(tt::LogOp, "D2HStreamService: descriptor cleanup failed with unknown exception");
    }
}

size_t D2HStreamService::effective_host_read_worker_count() const {
    if (sockets_.size() <= 1 || !cfg_.parallel_host_read) {
        return 0;
    }
    if (cfg_.host_read_thread_count == 0) {
        return std::min<size_t>(kAutoHostReadThreadCount, sockets_.size());
    }
    if (cfg_.host_read_thread_count <= 1) {
        return 0;
    }
    return std::min<size_t>(cfg_.host_read_thread_count, sockets_.size());
}

void D2HStreamService::start_host_read_workers() {
    const size_t worker_count = effective_host_read_worker_count();
    if (worker_count == 0 || !host_read_workers_.empty()) {
        return;
    }

    host_read_worker_states_.reserve(worker_count);
    host_read_workers_.reserve(worker_count);
    for (size_t worker_index = 0; worker_index < worker_count; ++worker_index) {
        auto state = std::make_unique<HostReadWorkerState>();
        state->socket_begin = (worker_index * sockets_.size()) / worker_count;
        state->socket_end = ((worker_index + 1) * sockets_.size()) / worker_count;
        TT_FATAL(
            state->socket_begin < state->socket_end,
            "D2HStreamService: host read worker {} got an empty socket range [{}, {})",
            worker_index,
            state->socket_begin,
            state->socket_end);
        host_read_worker_states_.push_back(std::move(state));
        host_read_workers_.emplace_back([this, worker_index]() { host_read_worker_loop(worker_index); });
    }
}

void D2HStreamService::stop_host_read_workers() {
    for (auto& state_ptr : host_read_worker_states_) {
        auto& state = *state_ptr;
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            state.job = HostReadJobKind::Stop;
            state.done = false;
        }
        state.cv.notify_one();
    }

    for (auto& worker : host_read_workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    host_read_workers_.clear();
    host_read_worker_states_.clear();
}

void D2HStreamService::read_payload_with_host_read_workers(const std::vector<std::byte*>& bases) {
    TT_FATAL(
        bases.size() == sockets_.size(),
        "D2HStreamService::read_payload_with_host_read_workers: bases size {} does not match sockets size {}",
        bases.size(),
        sockets_.size());

    for (size_t worker_index = 0; worker_index < host_read_worker_states_.size(); ++worker_index) {
        submit_host_read_job(worker_index, HostReadJobKind::Payload, &bases);
    }
    wait_host_read_jobs();
}

void D2HStreamService::submit_host_read_job(
    size_t worker_index, HostReadJobKind job, const std::vector<std::byte*>* payload_bases) {
    TT_FATAL(
        worker_index < host_read_worker_states_.size(),
        "D2HStreamService::submit_host_read_job: worker index {} out of range",
        worker_index);
    TT_FATAL(
        job == HostReadJobKind::Payload || job == HostReadJobKind::Stop,
        "D2HStreamService::submit_host_read_job: invalid job {}",
        static_cast<int>(job));
    TT_FATAL(
        job != HostReadJobKind::Payload || payload_bases != nullptr,
        "D2HStreamService::submit_host_read_job: payload job requires payload bases");

    auto& state = *host_read_worker_states_[worker_index];
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        TT_FATAL(
            state.done && state.job == HostReadJobKind::None,
            "D2HStreamService::submit_host_read_job: worker {} is still busy",
            worker_index);
        state.payload_bases = payload_bases;
        state.error = nullptr;
        state.done = false;
        state.job = job;
    }
    state.cv.notify_one();
}

void D2HStreamService::wait_host_read_jobs() {
    std::exception_ptr first_error;
    for (auto& state_ptr : host_read_worker_states_) {
        auto& state = *state_ptr;
        std::unique_lock<std::mutex> lock(state.mutex);
        state.cv.wait(lock, [&state]() { return state.done; });
        if (state.error != nullptr && first_error == nullptr) {
            first_error = state.error;
        }
    }
    if (first_error != nullptr) {
        std::rethrow_exception(first_error);
    }
}

void D2HStreamService::host_read_worker_loop(size_t worker_index) {
    auto& state = *host_read_worker_states_[worker_index];

    while (true) {
        HostReadJobKind job = HostReadJobKind::None;
        const std::vector<std::byte*>* payload_bases = nullptr;
        {
            std::unique_lock<std::mutex> lock(state.mutex);
            state.cv.wait(lock, [&state]() { return state.job != HostReadJobKind::None; });
            job = state.job;
            payload_bases = state.payload_bases;
            state.job = HostReadJobKind::None;
        }

        if (job == HostReadJobKind::Stop) {
            break;
        }

        std::exception_ptr error;
        try {
            TT_FATAL(payload_bases != nullptr, "D2HStreamService::host_read_worker_loop: payload job missing bases");
            for (size_t socket_index = state.socket_begin; socket_index < state.socket_end; ++socket_index) {
                for (uint32_t i = 0; i < num_socket_pages_; ++i) {
                    const size_t offset = static_cast<size_t>(i) * socket_page_size_;
                    sockets_[socket_index]->read((*payload_bases)[socket_index] + offset, /*num_pages=*/1);
                }
            }
        } catch (...) {
            error = std::current_exception();
        }

        {
            std::lock_guard<std::mutex> lock(state.mutex);
            state.payload_bases = nullptr;
            state.error = error;
            state.done = true;
        }
        state.cv.notify_one();
    }
}

void D2HStreamService::notify_backing_ready() {
    require_d2h_owner(is_owner_, "D2HStreamService::notify_backing_ready");
    TT_FATAL(
        !cfg_.worker_cores.has_value(),
        "D2HStreamService::notify_backing_ready: workers ack write_ack directly when "
        "Config::worker_cores is set");
    TT_FATAL(mesh_device_ != nullptr, "D2HStreamService::notify_backing_ready: mesh device unavailable");
    for (const auto& [coord, addr] : write_ack_addrs_) {
        auto* d = tt::tt_metal::internal::get_device(*mesh_device_, coord);
        const CoreCoord chosen = service_cores_.at(coord);
        std::vector<uint32_t> cur(1);
        tt::tt_metal::detail::ReadFromDeviceL1(d, chosen, static_cast<uint32_t>(addr), sizeof(uint32_t), cur);
        std::vector<uint32_t> next{cur[0] + 1};
        tt::tt_metal::detail::WriteToDeviceL1(d, chosen, static_cast<uint32_t>(addr), next);
    }
}

void D2HStreamService::barrier() { barrier(std::nullopt); }

void D2HStreamService::barrier(std::optional<uint32_t> timeout_ms) {
    for (auto& s : sockets_) {
        s->barrier(timeout_ms);
    }
}

void D2HStreamService::signal_termination() { write_termination_word(0); }

void D2HStreamService::signal_abandon() { write_termination_word(1); }

void D2HStreamService::write_termination_word(uint32_t word) {
    if (mesh_device_ == nullptr) {
        return;
    }
    std::vector<uint32_t> one_word{1};
    for (const auto& [coord, addr] : termination_addrs_) {
        auto* d = tt::tt_metal::internal::get_device(*mesh_device_, coord);
        const CoreCoord chosen = service_cores_.at(coord);
        tt::tt_metal::detail::WriteToDeviceL1(
            d, chosen, static_cast<uint32_t>(addr + word * hal::get_l1_alignment()), one_word);
    }
}

DeviceAddr D2HStreamService::get_termination_addr(const distributed::MeshCoordinate& coord) const {
    require_d2h_owner(is_owner_, "D2HStreamService::get_termination_addr");
    return termination_addrs_.at(coord);
}

std::vector<distributed::D2HSocket*> D2HStreamService::get_sockets() const {
    std::vector<distributed::D2HSocket*> out;
    out.reserve(sockets_.size());
    for (const auto& s : sockets_) {
        out.push_back(s.get());
    }
    return out;
}

DeviceAddr D2HStreamService::get_data_ready_counter_addr(const distributed::MeshCoordinate& coord) const {
    return get_write_ack_counter_addr(coord);
}

CoreRange D2HStreamService::get_worker_cores() const {
    TT_FATAL(
        cfg_.worker_cores.has_value(),
        "D2HStreamService::get_worker_cores: worker-sync was not configured (Config::worker_cores unset).");
    return *cfg_.worker_cores;
}

CoreCoord D2HStreamService::get_metadata_master_core() const {
    TT_FATAL(
        cfg_.metadata_size_bytes > 0 && cfg_.metadata_master_core.has_value(),
        "D2HStreamService::get_metadata_master_core: metadata master is only configured when metadata is enabled.");
    return *cfg_.metadata_master_core;
}

DeviceAddr D2HStreamService::get_write_ack_counter_addr(const distributed::MeshCoordinate& coord) const {
    require_d2h_owner(is_owner_, "D2HStreamService::get_write_ack_counter_addr");
    auto it = write_ack_addrs_.find(coord);
    TT_FATAL(
        it != write_ack_addrs_.end(),
        "D2HStreamService::get_write_ack_counter_addr: no write-ack counter at coord {}",
        coord);
    return it->second;
}

StreamCounter D2HStreamService::get_write_ack_counter(const distributed::MeshCoordinate& coord) const {
    return {get_service_core(coord), get_write_ack_counter_addr(coord), num_workers_};
}

DeviceAddr D2HStreamService::get_worker_metadata_addr() const {
    require_d2h_owner(is_owner_, "D2HStreamService::get_worker_metadata_addr");
    TT_FATAL(metadata_worker_l1_addr_ != 0, "D2HStreamService::get_worker_metadata_addr: metadata was not configured.");
    return metadata_worker_l1_addr_;
}

DeviceAddr D2HStreamService::get_metadata_input_addr(const distributed::MeshCoordinate& coord) const {
    require_d2h_owner(is_owner_, "D2HStreamService::get_metadata_input_addr");
    TT_FATAL(cfg_.metadata_size_bytes > 0, "D2HStreamService::get_metadata_input_addr: metadata was not configured.");
    auto it = metadata_input_addrs_.find(coord);
    TT_FATAL(
        it != metadata_input_addrs_.end(),
        "D2HStreamService::get_metadata_input_addr: no metadata input region at coord {}",
        coord);
    return it->second;
}

std::shared_ptr<const StreamSenderCoordTable> D2HStreamService::get_sender_coord_table() const {
    require_d2h_owner(is_owner_, "D2HStreamService::get_sender_coord_table");
    TT_FATAL(mesh_device_ != nullptr, "D2HStreamService::get_sender_coord_table: mesh device unavailable");
    const auto& shape = mesh_device_->shape();
    TT_FATAL(shape.dims() == 2, "D2HStreamService::get_sender_coord_table: expects a 2D mesh");
    return sender_coord_table_cache_.get(shape[0], shape[1], [this](uint32_t row, uint32_t col, auto& table) {
        const distributed::MeshCoordinate coord(row, col);
        // A service on part of the mesh (a seam host's own chips) holds zeros elsewhere; the op skips those.
        const bool covered = service_cores_.contains(coord);
        table.participates.push_back(covered ? 1 : 0);
        table.data_ready_addrs.push_back(covered ? static_cast<uint32_t>(get_data_ready_counter_addr(coord)) : 0u);
        table.service_cores.push_back(covered ? get_service_core(coord) : CoreCoord{0, 0});
        if (!metadata_input_addrs_.empty()) {
            table.metadata_addrs.push_back(covered ? static_cast<uint32_t>(get_metadata_addr(coord)) : 0u);
        }
        if (!termination_addrs_.empty()) {
            table.termination_addrs.push_back(covered ? static_cast<uint32_t>(get_termination_addr(coord)) : 0u);
        }
    });
}

DeviceAddr D2HStreamService::get_transfer_done_sem_addr() const {
    require_d2h_owner(is_owner_, "D2HStreamService::get_transfer_done_sem_addr");
    TT_FATAL(
        transfer_done_sem_.has_value(),
        "D2HStreamService::get_transfer_done_sem_addr: worker-sync was not configured.");
    return transfer_done_sem_->address();
}

CoreCoord D2HStreamService::get_service_core(const distributed::MeshCoordinate& coord) const {
    require_d2h_owner(is_owner_, "D2HStreamService::get_service_core");
    auto it = service_cores_.find(coord);
    TT_FATAL(it != service_cores_.end(), "D2HStreamService::get_service_core: no service core at coord {}", coord);
    return it->second;
}

DeviceAddr D2HStreamService::get_metadata_addr(const distributed::MeshCoordinate& coord) const {
    return get_metadata_input_addr(coord);
}

const TensorSpec& D2HStreamService::get_per_shard_spec() const {
    TT_FATAL(per_shard_spec_.has_value(), "D2HStreamService::get_per_shard_spec: per-shard spec not derived");
    return *per_shard_spec_;
}

const ttnn::Tensor& D2HStreamService::get_backing_tensor() const {
    require_d2h_owner(is_owner_, "D2HStreamService::get_backing_tensor");
    return device_tensor_;
}

std::size_t D2HStreamService::payload_size_bytes() const {
    return cfg_.global_spec.has_value() ? cfg_.global_spec->compute_packed_buffer_size_bytes() : 0;
}

std::size_t D2HStreamService::metadata_size_bytes() const { return cfg_.metadata_size_bytes; }

uint32_t D2HStreamService::get_slot_count() const { return slot_count_; }

uint32_t D2HStreamService::get_metadata_ring_slots() const {
    require_d2h_owner(is_owner_, "D2HStreamService::get_metadata_ring_slots");
    TT_FATAL(metadata_ring_slots_ > 0, "D2HStreamService::get_metadata_ring_slots: metadata was not configured.");
    return metadata_ring_slots_;
}

uint32_t D2HStreamService::get_metadata_slot_stride() const {
    require_d2h_owner(is_owner_, "D2HStreamService::get_metadata_slot_stride");
    TT_FATAL(metadata_ring_slots_ > 0, "D2HStreamService::get_metadata_slot_stride: metadata was not configured.");
    return metadata_slot_stride_;
}

uint32_t D2HStreamService::get_metadata_data_offset() const {
    require_d2h_owner(is_owner_, "D2HStreamService::get_metadata_data_offset");
    TT_FATAL(metadata_ring_slots_ > 0, "D2HStreamService::get_metadata_data_offset: metadata was not configured.");
    return metadata_data_offset_;
}

std::string D2HStreamService::export_descriptor(const std::string& service_id) {
    TT_FATAL(is_owner_, "D2HStreamService::export_descriptor: only owner-side services can be exported");
    TT_FATAL(mesh_device_ != nullptr, "D2HStreamService::export_descriptor: mesh device unavailable");

    distributed::D2HStreamServiceDescriptor desc;
    if (tensor_enabled()) {
        TT_FATAL(mapper_ != nullptr, "D2HStreamService::export_descriptor: mapper unavailable");
        desc.global_shape = cfg_.global_spec->logical_shape();
        desc.global_dtype = cfg_.global_spec->data_type();
        desc.mapper_config = mapper_->config();
        if (cfg_.composer_config.has_value()) {
            desc.composer_config = cfg_.composer_config.value();
        } else {
            // Mirror ctor: omit composer_config when auto-derived dims are malformed.
            auto comp_cfg = derive_composer_config(mapper_->config());
            const auto effective_mesh = mapper_->config().mesh_shape_override.value_or(mesh_device_->shape());
            if (comp_cfg.dims.size() == effective_mesh.dims()) {
                desc.composer_config = std::move(comp_cfg);
            }
        }
    } else {
        // Metadata-only: no tensor spec / mapper. Empty shape + benign dtype; num_socket_pages == 0 is the marker.
        desc.global_shape = tt::tt_metal::Shape{};
        desc.global_dtype = DataType::UINT8;
    }
    desc.mesh_shape = mesh_device_->shape();
    desc.socket_page_size = socket_page_size_;
    desc.num_socket_pages = num_socket_pages_;
    desc.metadata_size_bytes = cfg_.metadata_size_bytes;

    desc.per_coord_entries.reserve(sockets_.size());
    for (auto& s : sockets_) {
        const auto coord = s->get_active_cores()[0].device_coord;
        desc.per_coord_entries.emplace_back(coord, s->populate_descriptor());
    }

    auto path = distributed::descriptor_path_for_d2h_service(service_id);
    desc.write_to_file(path);
    distributed::ShmResourceTracker::instance().track_file(path);
    descriptor_path_ = path;
    return path;
}

std::unique_ptr<D2HStreamService> D2HStreamService::connect(
    const std::string& service_id,
    std::optional<uint32_t> timeout_ms,
    bool parallel_host_read,
    uint32_t host_read_thread_count) {
    auto desc = distributed::D2HStreamServiceDescriptor::wait_and_read(
        distributed::descriptor_path_for_d2h_service(service_id), timeout_ms.value_or(10000));

    const bool metadata_only = (desc.num_socket_pages == 0);

    std::optional<TensorSpec> global_spec;
    std::unique_ptr<ttnn::distributed::TensorToMesh> mapper;
    if (!metadata_only) {
        const TensorLayout tensor_layout(
            desc.global_dtype,
            PageConfig(Layout::ROW_MAJOR),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM, std::nullopt});
        global_spec = TensorSpec(desc.global_shape, tensor_layout);
        mapper = ttnn::distributed::create_mesh_mapper(desc.mesh_shape, desc.mapper_config);
    }

    std::vector<std::unique_ptr<distributed::D2HSocket>> sockets;
    sockets.reserve(desc.per_coord_entries.size());
    for (const auto& [coord, socket_desc] : desc.per_coord_entries) {
        (void)coord;
        sockets.push_back(distributed::D2HSocket::connect_from_descriptor(socket_desc));
    }

    Config cfg{
        .global_spec = std::move(global_spec),
        .mapper = std::move(mapper),
        .composer_config = desc.composer_config,
        .fifo_size_bytes = 0,
        .max_socket_page_size_bytes = 0,
        .worker_cores = std::nullopt,
        .metadata_master_core = std::nullopt,
        .metadata_size_bytes = desc.metadata_size_bytes,
        .parallel_host_read = parallel_host_read,
        .host_read_thread_count = host_read_thread_count,
    };

    auto service = std::unique_ptr<D2HStreamService>(
        new D2HStreamService(std::move(cfg), std::move(sockets), desc.socket_page_size, desc.num_socket_pages));
    return service;
}

void D2HStreamService::read_from_tensor(ttsl::Span<std::byte> bytes, ttsl::Span<std::byte> metadata) {
    TT_FATAL(
        tensor_enabled(),
        "D2HStreamService::read_from_tensor: no tensor configured; use read_metadata() in metadata-only mode");
    const size_t expected = cfg_.global_spec->compute_packed_buffer_size_bytes();
    TT_FATAL(
        bytes.size() == expected,
        "D2HStreamService::read_from_tensor: span size {} B does not match global_spec packed size {} B",
        bytes.size(),
        expected);
    TT_FATAL(
        metadata.size() == cfg_.metadata_size_bytes,
        "D2HStreamService::read_from_tensor: metadata span size {} B does not match Config::metadata_size_bytes={}",
        metadata.size(),
        cfg_.metadata_size_bytes);
    TT_FATAL(
        cfg_.global_spec->layout() == Layout::ROW_MAJOR,
        "D2HStreamService::read_from_tensor(span): global_spec must be ROW_MAJOR");

    if (!span_host_tensor_.has_value()) {
        span_host_tensor_ = (*mapper_)(make_zero_host_tensor(*cfg_.global_spec));
    }
    ttnn::Tensor& host_tensor = *span_host_tensor_;
    read_from_tensor(host_tensor, metadata);

    const size_t per_shard_bytes = per_shard_spec_->compute_packed_buffer_size_bytes();
    if (per_shard_bytes == expected) {
        const auto coord = sockets_[0]->get_active_cores()[0].device_coord;
        auto shard_opt = host_tensor.host_storage().host_tensor().buffer().get_shard(coord);
        TT_FATAL(shard_opt.has_value(), "D2HStreamService::read_from_tensor: shard missing after read");
        std::memcpy(bytes.data(), shard_opt->view_bytes().data(), expected);
        return;
    }

    if (composer_ == nullptr) {
        // Connector side (connect(): no MeshDevice, so no composer). Scatter each unique device shard straight into
        // its slot of the row-major global span, from the mapper's placements: Shard(dim) on a mesh axis offsets that
        // tensor dim by coord * shard extent; duplicate offsets (from Replicate axes) are skipped so concurrent
        // threads never race on identical destination bytes.
        const auto& placements = mapper_->config().placements;
        const auto& gshape = cfg_.global_spec->logical_shape();
        const auto& sshape = per_shard_spec_->logical_shape();
        const size_t rank = gshape.rank();
        TT_FATAL(rank > 0, "D2HStreamService::read_from_tensor: global rank must be positive");
        TT_FATAL(
            sshape.rank() == rank,
            "D2HStreamService::read_from_tensor: shard rank {} != global rank {}",
            sshape.rank(),
            rank);
        TT_FATAL(
            sshape[rank - 1] > 0 && gshape.volume() > 0 && expected % gshape.volume() == 0,
            "D2HStreamService::read_from_tensor: bad element size");
        const size_t elem = expected / gshape.volume();
        const size_t row_bytes = static_cast<size_t>(sshape[rank - 1]) * elem;
        const size_t rows = sshape.volume() / sshape[rank - 1];
        const auto& dhb = host_tensor.host_storage().host_tensor().buffer();

        const auto& topo = host_tensor.tensor_topology();
        const auto& dist_shape = topo.distribution_shape();
        const auto& topo_coords = topo.mesh_coords();
        TT_FATAL(
            topo_coords.size() == dist_shape.mesh_size(),
            "D2HStreamService::read_from_tensor: topology coord count {} != distribution size {}",
            topo_coords.size(),
            dist_shape.mesh_size());

        // Validate shards and compute destination offsets before spawning worker threads (avoid uncaught throws).
        // Walk distribution-space coordinates so mappers with mesh_shape_override (e.g. flattened 1D sharding over
        // a 2D physical mesh) apply placements in distribution space while fetching each shard by its physical coord.
        struct ShardWork {
            std::vector<size_t> off;
            ttsl::Span<const std::byte> src;
        };
        std::vector<ShardWork> work;
        work.reserve(topo_coords.size());
        std::set<std::vector<size_t>> seen_offsets;
        size_t topo_idx = 0;
        for (const auto& dist_coord : distributed::MeshCoordinateRange(dist_shape)) {
            const auto& phys_coord = topo_coords[topo_idx++];
            std::vector<size_t> off(rank, 0);
            for (size_t m = 0; m < placements.size() && m < dist_coord.dims(); ++m) {
                std::visit(
                    [&](auto&& arg) {
                        using T = std::decay_t<decltype(arg)>;
                        if constexpr (std::is_same_v<T, distributed::MeshMapperConfig::Shard>) {
                            const int d = arg.dim < 0 ? arg.dim + static_cast<int>(rank) : arg.dim;
                            TT_FATAL(
                                d >= 0 && static_cast<size_t>(d) < rank,
                                "D2HStreamService::read_from_tensor: shard dim {} out of range for rank {}",
                                arg.dim,
                                rank);
                            off[static_cast<size_t>(d)] = static_cast<size_t>(dist_coord[m]) * sshape[d];
                        }
                    },
                    placements[m]);
            }
            if (!seen_offsets.insert(off).second) {
                continue;
            }
            for (size_t d = 0; d < rank; ++d) {
                TT_FATAL(
                    off[d] + sshape[d] <= gshape[d],
                    "D2HStreamService::read_from_tensor: shard at dim {} (offset {} + extent {}) exceeds global {}",
                    d,
                    off[d],
                    sshape[d],
                    gshape[d]);
            }
            auto shard = dhb.get_shard(phys_coord);
            TT_FATAL(shard.has_value(), "D2HStreamService::read_from_tensor: shard missing after read");
            const auto src = shard->view_bytes();
            TT_FATAL(
                src.size() >= rows * row_bytes,
                "D2HStreamService::read_from_tensor: shard buffer {} bytes smaller than expected {} bytes",
                src.size(),
                rows * row_bytes);
            work.push_back(ShardWork{std::move(off), src});
        }

        auto scatter = [&](const ShardWork& item) {
            std::vector<size_t> idx(rank, 0);  // index over the shard's leading dims
            for (size_t r = 0; r < rows; ++r) {
                size_t rem = r;
                for (size_t d = rank - 1; d-- > 0;) {
                    idx[d] = rem % sshape[d];
                    rem /= sshape[d];
                }
                // global row-major offset of (idx + off) with the last dim at off[rank-1]
                size_t goff = item.off[rank - 1];
                size_t stride = gshape[rank - 1];
                for (size_t d = rank - 1; d-- > 0;) {
                    goff += (idx[d] + item.off[d]) * stride;
                    stride *= gshape[d];
                }
                std::memcpy(bytes.data() + goff * elem, item.src.data() + r * row_bytes, row_bytes);
            }
        };
        if (work.size() <= 1) {
            for (const auto& item : work) {
                scatter(item);
            }
            return;
        }
        const size_t nthreads = std::min<size_t>(work.size(), 8);
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (size_t t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t] {
                for (size_t i = t; i < work.size(); i += nthreads) {
                    scatter(work[i]);
                }
            });
        }
        for (auto& th : pool) {
            th.join();
        }
        return;
    }
    ttnn::Tensor composed = composer_->compose(host_tensor);

    // View composed bytes directly; to_vector<uint8_t>() rejects non-UINT8 dtypes.
    const auto& composed_host = composed.host_storage().host_tensor();
    const auto& composed_dhb = composed_host.buffer();
    const auto& composed_coords = composed_dhb.shard_coords();
    TT_FATAL(
        composed_coords.size() == 1,
        "D2HStreamService::read_from_tensor: composed tensor has {} shards, expected a single aggregated shard",
        composed_coords.size());
    auto composed_shard = composed_dhb.get_shard(*composed_coords.begin());
    TT_FATAL(composed_shard.has_value(), "D2HStreamService::read_from_tensor: composed shard not populated");
    const auto composed_bytes = composed_shard->view_bytes();
    TT_FATAL(
        composed_bytes.size() == bytes.size(),
        "D2HStreamService::read_from_tensor: composed size {} != expected {}",
        composed_bytes.size(),
        bytes.size());
    std::memcpy(bytes.data(), composed_bytes.data(), bytes.size());
}

void D2HStreamService::read_from_tensor(ttnn::Tensor& host_tensor, ttsl::Span<std::byte> metadata) {
    TT_FATAL(
        tensor_enabled(),
        "D2HStreamService::read_from_tensor: no tensor configured; use read_metadata() in metadata-only mode");
    TT_FATAL(
        metadata.size() == cfg_.metadata_size_bytes,
        "D2HStreamService::read_from_tensor: metadata span size {} B does not match Config::metadata_size_bytes={}",
        metadata.size(),
        cfg_.metadata_size_bytes);
    TT_FATAL(per_shard_spec_.has_value(), "D2HStreamService::read_from_tensor: per-shard spec not derived");

    if (is_owner_ && mesh_device_ && !cfg_.worker_cores.has_value()) {
        notify_backing_ready();
    }

    TT_FATAL(
        host_tensor.storage_type() == ttnn::StorageType::HOST,
        "D2HStreamService::read_from_tensor: expected a preallocated host tensor");

    const auto& host_mesh_tensor = host_tensor.host_storage().host_tensor();
    const auto& dhb = host_mesh_tensor.buffer();
    TT_FATAL(
        host_mesh_tensor.tensor_spec() == *per_shard_spec_,
        "D2HStreamService::read_from_tensor: host tensor per-shard spec mismatch");

    const uint64_t expected_shard_bytes =
        static_cast<uint64_t>(num_socket_pages_) * static_cast<uint64_t>(socket_page_size_);

    std::vector<std::byte*> bases;
    bases.reserve(sockets_.size());
    for (auto& s : sockets_) {
        const auto coord = s->get_active_cores()[0].device_coord;
        TT_FATAL(dhb.is_local(coord), "D2HStreamService::read_from_tensor: no local shard for coord {}", coord);
        auto shard_opt = dhb.get_shard(coord);
        TT_FATAL(shard_opt.has_value(), "D2HStreamService::read_from_tensor: shard not populated at coord {}", coord);
        auto shard_span = shard_opt->view_bytes();
        TT_FATAL(
            shard_span.size() == expected_shard_bytes,
            "D2HStreamService::read_from_tensor: shard at coord {} has {} B, expected {}",
            coord,
            shard_span.size(),
            expected_shard_bytes);
        bases.push_back(shard_span.data());
    }

    if (!host_read_worker_states_.empty()) {
        read_payload_with_host_read_workers(bases);
    } else {
        for (size_t s = 0; s < sockets_.size(); ++s) {
            for (uint32_t i = 0; i < num_socket_pages_; ++i) {
                const size_t offset = static_cast<size_t>(i) * socket_page_size_;
                sockets_[s]->read(bases[s] + offset, /*num_pages=*/1);
            }
        }
    }

    if (cfg_.metadata_size_bytes > 0) {
        read_metadata_from_sockets(metadata);
    }
}

void D2HStreamService::read_metadata(ttsl::Span<std::byte> metadata) {
    TT_FATAL(
        !tensor_enabled(),
        "D2HStreamService::read_metadata: only valid in metadata-only mode; use read_from_tensor otherwise");
    TT_FATAL(
        cfg_.metadata_size_bytes > 0,
        "D2HStreamService::read_metadata: metadata not configured (metadata_size_bytes == 0)");
    TT_FATAL(
        metadata.size() == cfg_.metadata_size_bytes,
        "D2HStreamService::read_metadata: span size {} B does not match Config::metadata_size_bytes={}",
        metadata.size(),
        cfg_.metadata_size_bytes);
    read_metadata_from_sockets(metadata);
}

void D2HStreamService::read_metadata_from_sockets(ttsl::Span<std::byte> metadata) {
    TT_FATAL(
        !sockets_.empty(), "D2HStreamService::read_metadata_from_sockets: expected at least one socket for metadata");
    sockets_.front()->read(metadata_scratch_.data(), /*num_pages=*/1);
    std::memcpy(metadata.data(), metadata_scratch_.data(), metadata.size());
    for (size_t s = 1; s < sockets_.size(); ++s) {
        sockets_[s]->read(metadata_scratch_.data(), /*num_pages=*/1);
        TT_FATAL(
            std::memcmp(metadata.data(), metadata_scratch_.data(), metadata.size()) == 0,
            "D2HStreamService::read_metadata_from_sockets: metadata mismatch across sockets (socket index {})",
            s);
    }
}

bool D2HStreamService::tensor_enabled() const { return cfg_.global_spec.has_value(); }

}  // namespace tt::tt_metal
