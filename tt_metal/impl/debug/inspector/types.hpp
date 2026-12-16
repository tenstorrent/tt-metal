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
    // Set at each launch by ttnn: an id above every tensor recorded by then, the operation, and its MeshDevice.
    std::optional<uint64_t> last_tensor_id_counter;
    uint64_t last_runtime_id{};
    int last_mesh_id = -1;
};

struct GlobalSemaphoreData {
    uint64_t address{};
    CoreRangeSet cores;
    std::vector<uint32_t> chip_ids;
    std::optional<uint32_t> reset_value;
};

// Pages of a tensor that are contiguous on one core.
// Page i is at address + i * aligned_page_size and is tensor page host_page_start + i * host_page_stride.
struct TensorRegion {
    uint32_t core_x{};  // logical for L1; DRAM: the bank's endpoint for NOC0, in NOC0 coordinates
    uint32_t core_y{};
    bool is_dram{};
    uint64_t address{};  // of the first page, bank offset included
    uint32_t host_page_start{};
    uint32_t num_pages{};
    uint32_t host_page_stride = 1;
    std::optional<CoreCoord> shard_core;
    uint32_t noc1_core_x{};               // DRAM: the bank's endpoint for NOC1, in NOC0 coordinates
    uint32_t noc1_core_y{};
    uint32_t device_page{};  // sharded: position of the first page among its core's pages

    bool operator==(const TensorRegion&) const = default;
};

struct TensorChipRegions {
    uint32_t chip_id{};
    std::vector<TensorRegion> regions;
};

// Where the pages of a tensor are on each device, built when tt-triage asks.
struct TensorPagesData {
    uint64_t tensor_id{};
    int mesh_id = -1;
    std::optional<uint64_t> view_of;  // as in LiveTensorData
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
    std::vector<TensorRegion> regions;            // when the same on every device
    std::vector<TensorChipRegions> chip_regions;  // otherwise, one entry per device
};

// A device tensor that ttnn created and that still exists. What it holds is looked up through ttnn when tt-triage
// asks (experimental::inspector::TensorLookup).
struct LiveTensorData {
    uint64_t tensor_id{};  // the id it was made with
    int mesh_id = -1;      // the MeshDevice it was made on
    // The first tensor recorded in the memory it was made in, if that is another one: it is a view of that tensor.
    std::optional<uint64_t> view_of;
};

// What the Inspector recorded of an operation's tensors when ttnn launches it: the id each was made with (none if not
// recorded), the MeshDevice of the first recorded one, and an id above every tensor recorded by then.
struct RecordedOperationTensors {
    std::vector<std::optional<uint64_t>> tensor_ids;
    int mesh_id = -1;
    uint64_t tensor_id_counter{};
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
    uint64_t tensor_id{};
    TensorSpec spec;
    bool is_output = false;
    // Its place among the operation's inputs, or outputs, counting an input that is also an output and so is left out.
    uint32_t position{};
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
    std::optional<uint64_t> tensor_id_counter;  // at the launch: an id above every tensor recorded by then
};

std::string stringify_operation_tensors(const std::vector<OperationTensorData>& tensors);

struct CoreInfo {
    tt::tt_metal::DispatchWorkerType worker_type;
    ChipId device_id;
    ChipId servicing_device_id;
    uint8_t cq_id;
};

}  // namespace tt::tt_metal::inspector
