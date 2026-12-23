// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "impl/context/context_types.hpp"
#include "impl/debug/inspector/logger.hpp"
#include "impl/debug/inspector/rpc_server_controller.hpp"
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include <atomic>
#include <cstddef>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tt::tt_metal {
class MetalContext;
class MetalEnvImpl;
}  // namespace tt::tt_metal

namespace tt::tt_metal::inspector {

// An inspector session: the inspector state of one MetalContext (and the MetalEnv it uses), owned by that context.
class Data {
public:
    ~Data();

private:
    // `context` must outlive this object.
    Data(MetalContext& context, std::optional<int> rank, uint64_t fw_hash);

    const llrt::RunTimeOptions& rtoptions() const;

    void serialize_rpc();
    RpcServer& get_rpc_server();
    void rpc_get_programs(rpc::Inspector::GetProgramsResults::Builder& results);
    void rpc_get_mesh_devices(rpc::Inspector::GetMeshDevicesResults::Builder& results);
    void rpc_get_sockets(rpc::Inspector::GetSocketsResults::Builder& results);
    void rpc_get_global_semaphores(rpc::Inspector::GetGlobalSemaphoresResults::Builder& results);
    void rpc_get_tensors(rpc::Inspector::GetTensorsResults::Builder& results);
    void rpc_get_program_named_args(rpc::Inspector::GetProgramNamedArgsResults::Builder& results);
    void rpc_get_mesh_workload_runtime_entries(rpc::Inspector::GetMeshWorkloadRuntimeEntriesResults::Builder& results);
    void rpc_get_devices_in_use(rpc::Inspector::GetDevicesInUseResults::Builder& results);
    void rpc_get_kernel(
        rpc::Inspector::GetKernelParams::Reader params, rpc::Inspector::GetKernelResults::Builder results);
    void rpc_get_all_build_envs(rpc::Inspector::GetAllBuildEnvsResults::Builder results);
    void rpc_get_all_dispatch_core_infos(rpc::Inspector::GetAllDispatchCoreInfosResults::Builder results);
    void rpc_get_blocks_by_type(rpc::Inspector::GetBlocksByTypeResults::Builder results);
    void rpc_get_metal_device_id_mappings(rpc::Inspector::GetMetalDeviceIdMappingsResults::Builder results);
    void rpc_get_configuration(rpc::Inspector::GetConfigurationResults::Builder& results);
    void rpc_get_system_mesh(rpc::Inspector::GetSystemMeshResults::Builder& results);

    static rpc::BinaryStatus convert_binary_status(ProgramBinaryStatus status);
    static void populate_kernel(rpc::KernelData::Builder out, const KernelData& kernel_data, uint64_t program_id);
    static void populate_core_ranges(
        ::capnp::List<rpc::LogicalCoreRange>::Builder list, const CoreRangeSet& core_range_set);
    static void populate_core_info(rpc::CoreInfo::Builder& out, const CoreInfo& info, uint32_t event_id);
    static void populate_core_entry(
        rpc::CoreEntry::Builder& entry, const tt_cxy_pair& k, const CoreInfo& info, uint32_t event_id);
    static uint32_t get_event_id_for_core(
        const CoreInfo& info, const std::unordered_map<ChipId, std::vector<uint32_t>>& cq_to_event_by_device);
    static void populate_core_entries_by_category(
        rpc::CoreEntriesByCategory::Builder& category_builder,
        rpc::CoreCategory category_type,
        const std::unordered_map<tt_cxy_pair, CoreInfo>& core_info,
        const std::unordered_map<ChipId, std::vector<uint32_t>>& cq_to_event_by_device);

    // The owning MetalContext, for runtime state (device manager, build envs).
    MetalContext& context_;
    // The MetalEnv used by the owning context, for low level queries (HAL, cluster, rtoptions, control plane,
    // system mesh). Do not cache the control plane or system mesh: the env rebuilds them when fabric is
    // reconfigured. Inspector settings are read through the env's rtoptions on demand.
    MetalEnvImpl& env_;

    inspector::Logger logger;
    RpcServerController rpc_server_controller;
    std::mutex programs_mutex;
    std::mutex mesh_buffers_mutex;
    std::mutex mesh_devices_mutex;
    std::mutex runtime_entries_mutex;
    // mutex to protect dispatch core info
    std::mutex dispatch_core_info_mutex;
    // mutex to protect dispatch_s core info
    std::mutex dispatch_s_core_info_mutex;
    // mutex to protect prefetcher core info
    std::mutex prefetcher_core_info_mutex;
    std::unordered_map<uint64_t, inspector::ProgramData> programs_data;
    std::unordered_map<int, uint64_t> kernel_id_to_program_id;
    std::unordered_set<const distributed::MeshBuffer*> mesh_buffers_data;
    bool mesh_buffer_logging_enabled{false};
    bool mesh_socket_logging_enabled{false};
    std::unordered_map<int, inspector::MeshDeviceData> mesh_devices_data;
    std::unordered_map<const distributed::MeshBuffer*, inspector::MeshSocketData> mesh_sockets_data;
    std::unordered_map<const distributed::MeshBuffer*, inspector::GlobalSemaphoreData> global_semaphores_data;
    // Live device tensors, by the key ttnn gives them (the address of their TensorAttributes). Held while the pages of
    // one of them are found for tt-triage, so ttnn's TensorDestroyed waits at most that long.
    std::mutex tensors_mutex;
    // ttnn's threads waiting for tensors_mutex: tt-triage's read lets them have it first, since it takes the lock again
    // right after letting go, once per tensor.
    std::atomic<int> tensors_mutex_waiters{0};
    std::unique_lock<std::mutex> lock_tensors_for_ttnn();
    std::unordered_map<const void*, inspector::LiveTensorData> live_tensors_data;
    // The id of the first tensor recorded in each MeshBuffer's memory, until the MeshBuffer is freed: a tensor made in
    // it later is a view of that one. Under its own mutex, never held with tensors_mutex: a MeshBuffer can be freed on
    // a thread that holds tensors_mutex (a MeshDevice released while getTensors reads it).
    std::mutex first_tensor_in_memory_mutex;
    std::unordered_map<const distributed::MeshBuffer*, uint64_t> first_tensor_in_memory;
    // Whether anything can read the tensors: the RPC server, which also answers for the data saved on a timeout.
    bool tensors_readable{false};
    // How many tensors were recorded so far; also the record number of the next one. Held under tensors_mutex.
    uint64_t tensors_recorded{0};
    static constexpr size_t kRuntimeEntriesCapacity = 8192;
    std::array<inspector::MeshWorkloadRuntimeEntry, kRuntimeEntriesCapacity> runtime_entries{};
    size_t runtime_entries_write_pos{0};
    bool runtime_entries_logging_enabled{false};
    std::mutex trace_runtime_entries_mutex;
    std::unordered_map<tt::tt_metal::distributed::MeshTraceId, std::vector<inspector::MeshWorkloadRuntimeEntry>>
        trace_runtime_entries;
    // store dispatch core info by virtual core
    std::unordered_map<tt_cxy_pair, inspector::CoreInfo> dispatch_core_info;
    // store dispatch_s core info by virtual core
    std::unordered_map<tt_cxy_pair, inspector::CoreInfo> dispatch_s_core_info;
    // store prefetcher core info by virtual core
    std::unordered_map<tt_cxy_pair, inspector::CoreInfo> prefetcher_core_info;

    std::atomic<bool> kernel_path_collection_enabled{false};
    std::mutex kernel_path_mutex;
    std::unordered_map<int, std::vector<std::string>> kernel_id_to_processor_elf_paths;

    const uint64_t fw_compile_hash;
    friend class tt::tt_metal::Inspector;
};

// Track active inspector sessions and prune per-buffer routing entries when a session ends.
void on_session_created();
void on_session_destroyed(ContextId context_id);

}  // namespace tt::tt_metal::inspector
