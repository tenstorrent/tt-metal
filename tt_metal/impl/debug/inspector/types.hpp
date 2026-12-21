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
    // Set at each launch by ttnn: how many tensors were recorded by then, the operation, and its MeshDevice.
    std::optional<uint64_t> last_tensors_recorded;
    uint64_t last_runtime_id{};
    int last_mesh_id = -1;
};

struct GlobalSemaphoreData {
    uint64_t address{};
    CoreRangeSet cores;
    std::vector<uint32_t> chip_ids;
    std::optional<uint32_t> reset_value;
};

// As TensorRegion in rpc.capnp.
struct TensorRegion {
    uint32_t core_x{};
    uint32_t core_y{};
    bool is_dram{};
    uint64_t address{};
    uint32_t host_page_start{};
    uint32_t num_pages{};
    uint32_t host_page_stride = 1;
    std::optional<CoreCoord> shard_core;
    uint32_t noc1_core_x{};
    uint32_t noc1_core_y{};
    uint32_t device_page{};

    bool operator==(const TensorRegion&) const = default;
};

struct TensorChipRegions {
    uint32_t chip_id{};
    std::vector<TensorRegion> regions;
};

// A device tensor that ttnn created and that still exists. What it holds is looked up through ttnn when tt-triage
// asks (experimental::inspector::TensorLookup).
struct LiveTensorData {
    uint64_t tensor_id{};             // the id it was made with
    uint64_t record_number{};         // 0 for the first tensor recorded, then 1, 2, ...
    int mesh_id = -1;                 // the MeshDevice it was made on
    std::optional<uint64_t> view_of;  // as TensorRecord.viewOf
};

// As TensorRecord in rpc.capnp, built when tt-triage asks.
struct TensorPagesData {
    LiveTensorData recorded;
    uint64_t address{};
    std::string data_type;
    std::string layout;
    std::string buffer_type;
    std::string memory_layout;
    std::vector<uint32_t> logical_shape;
    std::vector<uint32_t> padded_shape;
    std::array<uint32_t, 2> physical_shape{};
    std::array<uint32_t, 2> tile_shape{};
    std::array<uint32_t, 2> face_shape{};
    bool transpose_within_face{};
    bool transpose_of_faces{};
    uint64_t page_size{};
    uint64_t aligned_page_size{};
    uint32_t num_pages{};
    std::vector<uint32_t> shard_shape_in_pages;
    std::vector<uint32_t> chip_ids;
    std::vector<TensorRegion> regions;
    std::vector<TensorChipRegions> chip_regions;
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

struct OperationTensorData {
    uint64_t tensor_id{};
    TensorSpec spec;
    bool is_output = false;
    uint32_t position{};              // as OperationTensorRecord.position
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
    std::optional<uint64_t> tensors_recorded;  // at the launch: how many tensors were recorded by then
};

std::string stringify_operation_tensors(const std::vector<OperationTensorData>& tensors);

struct CoreInfo {
    tt::tt_metal::DispatchWorkerType worker_type;
    ChipId device_id;
    ChipId servicing_device_id;
    uint8_t cq_id;
};

}  // namespace tt::tt_metal::inspector
