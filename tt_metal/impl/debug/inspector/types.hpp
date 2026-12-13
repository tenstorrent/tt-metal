// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "impl/program/program_impl.hpp"
#include "impl/dispatch/dispatch_core_common.hpp"
#include <tt-metalium/tensor/spec/tensor_spec.hpp>
#include <tt-metalium/mesh_trace_id.hpp>
#include <tt_stl/small_vector.hpp>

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
    uint64_t config_buffer_address{};
    uint64_t data_buffer_address{};
    uint64_t fifo_size{};
    uint32_t bytes_acked_offset_bytes{};
    uint32_t bytes_acked_stride_bytes{};
    uint32_t local_mesh_id{};
    uint32_t peer_mesh_id{};
    std::vector<MeshSocketLocalCoreData> local_cores;
};

// A tensor spec held by runtime entries, interned: each distinct spec is stored once in inspector::Data and counted
// by the entries that hold it, so an entry keeps a pointer per tensor rather than a TensorSpec copy (copying the specs
// into the 8192-entry ring and destroying the ones it overwrote cost most of an operation's entry).
struct InternedTensorSpec {
    TensorSpec spec;
    uint64_t hash = 0;
    uint64_t refs = 0;  // entries holding it; guarded by Data::interned_specs_mutex
};
using RuntimeEntryTensorSpecs = ttsl::SmallVector<InternedTensorSpec*, 4>;

struct MeshWorkloadRuntimeEntry {
    uint64_t workload_id = 0;
    uint64_t runtime_id = 0;
    std::string_view operation_name;
    RuntimeEntryTensorSpecs tensor_specs;
    std::optional<distributed::MeshTraceId> trace_id;
};

std::string stringify_tensor_specs(const std::vector<TensorSpec>& tensor_specs);
std::string stringify_tensor_specs(const RuntimeEntryTensorSpecs& tensor_specs);

struct CoreInfo {
    tt::tt_metal::DispatchWorkerType worker_type;
    ChipId device_id;
    ChipId servicing_device_id;
    uint8_t cq_id;
};

}  // namespace tt::tt_metal::inspector
