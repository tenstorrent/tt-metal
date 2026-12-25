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
#include <map>
#include <optional>
#include <string>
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

    // Fills in one page of getPrograms: the programs from first_program_id on, until they take page_words or more. The
    // message can be larger than that: by its last program, and by about ten words per program, which are not counted.
    static void populate_programs_page(
        rpc::Inspector::GetProgramsResults::Builder results,
        const std::map<uint64_t, ProgramData>& programs_data,
        uint64_t first_program_id,
        uint64_t page_words);

private:
    // `context` must outlive this object.
    Data(MetalContext& context, std::optional<int> rank, uint64_t fw_hash);

    const llrt::RunTimeOptions& rtoptions() const;

    void serialize_rpc();
    RpcServer& get_rpc_server();
    void rpc_get_programs(
        rpc::Inspector::GetProgramsParams::Reader params, rpc::Inspector::GetProgramsResults::Builder results);
    void rpc_get_mesh_devices(rpc::Inspector::GetMeshDevicesResults::Builder& results);
    void rpc_get_sockets(rpc::Inspector::GetSocketsResults::Builder& results);
    void rpc_get_global_semaphores(rpc::Inspector::GetGlobalSemaphoresResults::Builder& results);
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

    // Writes what rpc::KernelArgs holds about `kernel` to a file in kernel_dir, the directory of its build. Does
    // nothing if the file is already there.
    void write_kernel_args(const Kernel& kernel, const std::string& kernel_dir) noexcept;

    static rpc::BinaryStatus convert_binary_status(ProgramBinaryStatus status);
    static void populate_program(rpc::ProgramData::Builder out, const ProgramData& program_data, uint64_t program_id);
    static void populate_kernel(rpc::KernelData::Builder out, const KernelData& kernel_data, uint64_t program_id);
    static void populate_kernel_args(rpc::KernelArgs::Builder out, const Kernel& kernel);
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
    std::map<uint64_t, inspector::ProgramData> programs_data;  // ordered, for getPrograms to page through
    std::unordered_map<int, uint64_t> kernel_id_to_program_id;
    std::unordered_set<const distributed::MeshBuffer*> mesh_buffers_data;
    bool mesh_buffer_logging_enabled{false};
    bool mesh_socket_logging_enabled{false};
    std::unordered_map<int, inspector::MeshDeviceData> mesh_devices_data;
    std::unordered_map<const distributed::MeshBuffer*, inspector::MeshSocketData> mesh_sockets_data;
    std::unordered_map<const distributed::MeshBuffer*, inspector::GlobalSemaphoreData> global_semaphores_data;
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
