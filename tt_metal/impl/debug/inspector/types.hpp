// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "impl/program/program_impl.hpp"
#include "impl/dispatch/dispatch_core_common.hpp"
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>

namespace tt::tt_metal {
    class Inspector;
    class MetalContext;

    namespace distributed {
    class MeshDeviceImpl;
    class MeshBuffer;
    }
}

namespace tt::tt_metal::inspector {

using time_point = std::chrono::time_point<std::chrono::high_resolution_clock>;

struct KernelData {
    std::weak_ptr<Kernel> kernel;
    std::string name;
    std::string path;
    std::string source;
    int watcher_kernel_id{};
    // ELF paths indexed by processor index (risc_id), resolved at compile time. Processor indices not used by this
    // kernel are left empty. Served to tt-triage over RPC so it doesn't have to reconstruct paths from per-processor
    // naming conventions.
    std::vector<std::string> processor_elf_paths;
};

struct ProgramData {
    std::weak_ptr<const detail::ProgramImpl> program;
    uint64_t program_id{};
    time_point compile_started_timestamp;
    time_point compile_finished_timestamp;
    std::unordered_map<int, KernelData> kernels;
    std::unordered_map<std::size_t, ProgramBinaryStatus> binary_status_per_device;
    std::vector<Semaphore> semaphores;
};

struct GlobalSemaphoreData {
    uint64_t address{};
    CoreRangeSet cores;
    std::vector<uint32_t> chip_ids;
    std::optional<uint32_t> reset_value;
};

// Pages of a tracked tensor that are contiguous on one core.
// Page i is at address + i * aligned_page_size and is tensor page host_page_start + i * host_page_stride.
struct TrackedTensorRegion {
    uint32_t core_x{};  // logical for L1; DRAM: the bank's endpoint for NOC0, in NOC0 coordinates
    uint32_t core_y{};
    bool is_dram{};
    uint64_t address{};  // of the first page, bank offset included
    uint32_t host_page_start{};
    uint32_t num_pages{};
    uint32_t host_page_stride = 1;
    std::optional<CoreCoord> shard_core;  // core that owns the shard
    uint32_t noc1_core_x{};               // DRAM: the bank's endpoint for NOC1, in NOC0 coordinates
    uint32_t noc1_core_y{};
    uint32_t device_page{};  // sharded: position of the first page among its core's pages

    bool operator==(const TrackedTensorRegion&) const = default;
};

struct TrackedTensorChipData {
    uint32_t chip_id{};
    std::vector<TrackedTensorRegion> regions;
};

// Which tracked tensor an entry is. It follows the allocation that holds the tensor's memory, so it survives a moved
// MeshBuffer and covers views. Without a known allocation it follows the MeshBuffer object instead.
struct TrackedTensorKey {
    std::optional<uint64_t> allocation_id;
    const distributed::MeshBuffer* mesh_buffer = nullptr;  // only without allocation_id
    uint64_t address{};
    std::vector<uint32_t> logical_shape;
    std::string data_type;
    std::string layout;
    // Per-device tensors of one mesh tensor (ttnn.get_device_tensors) share its buffer and differ only in these.
    std::vector<distributed::MeshCoordinate> device_coords;

    bool operator==(const TrackedTensorKey&) const = default;
};

struct TrackedTensorData {
    TrackedTensorKey key;
    // The MeshDevice its MeshBuffer is on. Closing it frees that memory without deallocating the MeshBuffer, so
    // Inspector::mesh_device_closed drops the entry.
    int mesh_id = -1;
    std::string name;
    uint64_t address{};
    std::string data_type;
    std::string layout;
    std::string buffer_type;
    std::string memory_layout;
    std::vector<uint32_t> logical_shape;
    std::vector<uint32_t> padded_shape;
    std::array<uint32_t, 2> physical_shape{};  // [height, width] the pages cover
    std::array<uint32_t, 2> tile_shape{};
    std::array<uint32_t, 2> face_shape{};
    bool transpose_within_face{};  // tile flags; false for ROW_MAJOR
    bool transpose_of_faces{};
    uint64_t page_size{};
    uint64_t aligned_page_size{};
    uint32_t num_pages{};                        // per device
    std::vector<uint32_t> shard_shape_in_pages;  // N-D, not squeezed; empty if not sharded or not known
    std::vector<uint32_t> chip_ids;
    std::vector<TrackedTensorRegion> regions;         // when the same on every device
    std::vector<TrackedTensorChipData> chip_regions;  // otherwise, one entry per device
};

struct MeshDeviceData {
    const distributed::MeshDeviceImpl* mesh_device = nullptr;
    int mesh_id{};
    std::optional<int> parent_mesh_id;
    bool initialized = false;
};

struct MeshSocketCore {
    uint32_t fabric_chip_id{};
    uint32_t core_x{};
    uint32_t core_y{};
};

struct MeshSocketLocalCoreData {
    MeshSocketCore core;
    uint32_t chip_id{};
    std::vector<MeshSocketCore> peers;
};

struct MeshSocketData {
    bool is_sender{};
    bool peer_is_host{};
    uint64_t config_buffer_address{};
    uint64_t data_buffer_address{};
    uint64_t fifo_size{};
    uint32_t bytes_acked_offset_bytes{};
    uint32_t bytes_acked_stride_bytes{};
    uint32_t local_mesh_id{};
    uint32_t peer_mesh_id{};
    std::vector<MeshSocketLocalCoreData> local_cores;
};

// A tensor of an operation, and where its memory is.
struct OperationTensorData {
    TensorSpec spec;
    bool is_output = false;
    std::optional<uint64_t> address;  // none without device memory, or when each core has its own (per-core)
    bool per_core = false;
    uint64_t size = 0;  // bytes on each device
};

struct MeshWorkloadRuntimeEntry {
    uint64_t workload_id = 0;
    uint64_t runtime_id = 0;
    std::string_view operation_name;
    std::vector<OperationTensorData> tensors;  // inputs, then outputs
    std::optional<distributed::MeshTraceId> trace_id;
};

std::string stringify_operation_tensors(const std::vector<OperationTensorData>& tensors);

struct CoreInfo {
    tt::tt_metal::DispatchWorkerType worker_type;
    ChipId device_id;
    ChipId servicing_device_id;
    uint8_t cq_id;
};

}  // namespace tt::tt_metal::inspector
