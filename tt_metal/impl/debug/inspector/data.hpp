// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "impl/context/context_types.hpp"
#include "impl/debug/inspector/logger.hpp"
#include "impl/debug/inspector/rpc_server_controller.hpp"
#include <tt-metalium/experimental/inspector.hpp>
#include <tt-metalium/vocabulary/mesh_trace_id.hpp>
#include <tt-umd/types/xy_pair.hpp>
#include <atomic>
#include <cstddef>
#include <optional>
#include <unordered_set>
#include <vector>

namespace tt::tt_metal::inspector {

class Data {
public:
    ~Data();

private:
    Data(
        std::optional<int> rank,
        ContextId context_id);  // NOLINT - False alarm, tt::tt_metal::Inspector is calling this constructor.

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

    ContextId context_id;  // Owning MetalContext's id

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
    // The highest id of a tensor recorded so far: a tensor made later has a higher one. Held under tensors_mutex.
    std::optional<uint64_t> max_recorded_tensor_id;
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

    // fw_compile_hash needs to be atomic because it is set in MetalContext::initialize()
    std::atomic<uint64_t> fw_compile_hash;
    friend class tt::tt_metal::Inspector;
};

}  // namespace tt::tt_metal::inspector
