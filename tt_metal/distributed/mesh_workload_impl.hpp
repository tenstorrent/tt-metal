// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include "program/program_impl.hpp"

namespace tt::tt_metal {
namespace distributed {
class MeshWorkloadImpl;
class MeshDevice;
}  // namespace distributed

namespace program_dispatch {
// NOLINTNEXTLINE(readability-redundant-declaration)
uint32_t program_base_addr_on_core(distributed::MeshWorkloadImpl&, distributed::MeshDevice*, HalProgrammableCoreType);
}  // namespace program_dispatch
}  // namespace tt::tt_metal

namespace tt::tt_metal::distributed {
using RuntimeArgsPerCore = std::vector<std::vector<RuntimeArgsData>>;

class MeshCommandQueue;
class FDMeshCommandQueue;

class MeshWorkloadImpl {
    // A MeshWorkload can be fully described using a set of programs mapped to different Logical Device Regions
    // in a Mesh + configurable runtime Args
    // The current iteration supports the following compute paradigms:
    //  - Single Program Multi Device (Completely Homogeneous MeshWorkload)
    //  - Multi Program Multi Device (Completely Heterogeneous MeshWorkload)
    // Support for configurable runtime arguments will be added in future versions.
private:
    uint64_t id;

    void load_binaries(MeshCommandQueue& mesh_cq);
    void generate_dispatch_commands(MeshCommandQueue& mesh_cq);
    std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>& get_kernels(uint32_t programmable_core_type_index);
    std::vector<std::shared_ptr<KernelGroup>>& get_kernel_groups(uint32_t programmable_core_type_index);
    std::vector<Semaphore>& semaphores();
    const std::vector<uint32_t>& get_program_config_sizes();
    bool is_finalized() const { return finalized_metadata_.has_value(); }
    void set_finalized(uint32_t max_program_kernels_sizeB, int mesh_device_id);
    ProgramBinaryStatus get_program_binary_status(std::size_t mesh_id) const;
    void set_program_binary_status(std::size_t mesh_id, ProgramBinaryStatus status);
    ProgramConfig& get_program_config(uint32_t index, bool using_fast_dispatch);
    ProgramCommandSequence& get_dispatch_cmds_for_program(Program& program, uint64_t command_hash);
    const std::vector<uint64_t>& get_cross_node_program_ids();
    void compile_program(const MeshCoordinateRange& device_range, MeshDevice* mesh_device);
    void finalize_offsets(MeshDevice* mesh_device);

    struct FinalizedMetadata {
        std::vector<uint32_t> program_config_sizes;
        std::vector<uint64_t> cross_node_program_ids;
        // Total devices covered by all program ranges. Fixed once programs_ is frozen, so enqueue
        // can compare it against the mesh size instead of re-walking every range.
        size_t num_program_devices = 0;
        uint32_t max_program_kernels_sizeB = 0;
        // Offsets and binary sizes are computed for this MeshDevice and are not recomputed for another.
        int mesh_device_id = 0;
        bool runs_on_noc_multicast_only_cores = false;
    };
    FinalizedMetadata& get_finalized_metadata();
    uint32_t get_max_program_kernels_sizeB() { return get_finalized_metadata().max_program_kernels_sizeB; }
    size_t get_num_program_devices() { return get_finalized_metadata().num_program_devices; }

    std::unordered_map<std::size_t, ProgramBinaryStatus> program_binary_status_;
    std::unordered_map<std::size_t, std::unordered_map<uint64_t, std::unordered_set<SubDeviceId>>>
        sub_device_ids_by_mesh_and_manager_;
    std::shared_ptr<MeshBuffer> kernel_bin_buf_;
    std::vector<std::unordered_map<KernelHandle, std::shared_ptr<Kernel>>> kernels_;
    std::vector<std::vector<std::shared_ptr<KernelGroup>>> kernel_groups_;
    std::vector<Semaphore> semaphores_;
    std::unordered_map<MeshCoordinateRange, Program> programs_;
    // Presence marks the workload finalized and makes all derived enqueue metadata available together.
    std::optional<FinalizedMetadata> finalized_metadata_;
    std::unordered_map<MeshCoordinateRange, std::unordered_map<KernelHandle, RuntimeArgsPerCore>> runtime_args_;
    MeshCommandQueue* last_used_command_queue_ = nullptr;

    // Cached service-vs-normal classification (see EnqueueMeshWorkload), computed before normal finalization.
    // Service workloads bypass finalization, so this state cannot live in finalized_metadata_. nullopt = not yet
    // classified. Re-enqueues skip the O(programs*coords*cores) no-mixing scan.
    // Classify-once holds because the classification depends only on core placement (fixed at build) and
    // the claimed-core set (worker cores never become service cores, and service workloads are only
    // re-enqueued onto still-claimed cores - which the dispatch path re-checks).
    std::optional<bool> is_service_workload_;

    friend uint32_t program_dispatch::program_base_addr_on_core(
        MeshWorkloadImpl&, ::tt::tt_metal::distributed::MeshDevice*, HalProgrammableCoreType);
    friend void EnqueueMeshWorkload(MeshCommandQueue& mesh_cq, MeshWorkload& mesh_workload, bool blocking);
    friend FDMeshCommandQueue;
    friend class tt::tt_metal::Program;

    bool use_prefetcher_cache_ = false;
    // (mesh device id, sub-device manager id) whose dispatch commands every program already has: re-enqueues skip
    // generate_dispatch_commands' per-program build-key, cache and map checks (the cached sequences are never erased).
    std::optional<std::pair<int, uint64_t>> dispatch_commands_generated_for_;

public:
    // Main User-Facing API building blocks
    MeshWorkloadImpl();
    ~MeshWorkloadImpl();

    uint64_t get_id() const { return id; }

    void add_program(const MeshCoordinateRange& device_range, Program&& program);
    std::unordered_map<MeshCoordinateRange, Program>& get_programs() { return programs_; }
    const std::unordered_map<MeshCoordinateRange, Program>& get_programs() const { return programs_; }
    void compile(MeshDevice* mesh_device);
    // Compile/finalize the workload and commit its kernel binaries to DRAM without executing it.
    // The returned owner must remain alive while commands referencing the binary addresses may execute.
    std::shared_ptr<MeshBuffer> prepare_for_command_list(MeshCommandQueue& mesh_cq);
    const std::unordered_set<SubDeviceId>& determine_sub_device_ids(MeshDevice* mesh_device);
    bool runs_on_noc_multicast_only_cores();
    uint32_t max_program_kernels_size() const {
        return finalized_metadata_.has_value() ? finalized_metadata_->max_program_kernels_sizeB : 0;
    }

    // For testing purposes only
    void set_last_used_command_queue_for_testing(MeshCommandQueue* mesh_cq);
    MeshCommandQueue* get_last_used_command_queue() const;
    uint32_t get_sem_base_addr(std::shared_ptr<MeshDevice>& mesh_device, CoreCoord logical_core, CoreType core_type);
    uint32_t get_sem_size(std::shared_ptr<MeshDevice>& mesh_device, CoreCoord logical_core, CoreType core_type);
    uint32_t get_cb_base_addr(std::shared_ptr<MeshDevice>& mesh_device, CoreCoord logical_core, CoreType core_type);
    uint32_t get_cb_size(std::shared_ptr<MeshDevice>& mesh_device, CoreCoord logical_core, CoreType core_type);
};
}  // namespace tt::tt_metal::distributed
