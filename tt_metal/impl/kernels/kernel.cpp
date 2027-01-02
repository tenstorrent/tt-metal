// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <internal/kernel_build_options.hpp>
#include <enchantum/enchantum.hpp>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <ranges>
#include <set>
#include <string_view>
#include <type_traits>
#include <utility>

#include <tt_stl/assert.hpp>
#include "tt-metalium/workload/specification/compute_modes.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "jit_build/build.hpp"
#include "jit_build/jit_build_options.hpp"
#include "llrt.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/span.hpp>
#include <tt_stl/fmt.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_accessor.hpp"
#include "impl/program/program_impl.hpp"
#include "tt_memory.h"
#include "tt_metal/jit_build/build_env_manager.hpp"
#include "tt_metal/jit_build/genfiles.hpp"
#include <tt-umd/types/core_coordinates.hpp>
#include "common/stable_hash.hpp"
#include "kernel.hpp"
#include <impl/debug/watcher_server.hpp>

namespace tt::tt_metal {

namespace fs = std::filesystem;

namespace {
// Kernel path resolve:
//
// If the path is not an absolute path, then it must be resolved relative to:
// 1. CWD
// 2. TT_METAL_KERNEL_PATH
// 3. System Kernel Directory
// 4. TT_METAL_HOME / SetRootDir (API)
fs::path resolve_path(const fs::path& given_file_name, ContextId context_id) {
    // Priority 0: Absolute path
    if (given_file_name.is_absolute()) {
        return given_file_name;
    }

    // Priority 1: Current working directory
    {
        auto current_working_dir_search_path = fs::current_path() / given_file_name;
        if (fs::exists(current_working_dir_search_path)) {
            return current_working_dir_search_path;
        }
    }

    const auto& rtoptions = MetalContext::instance(context_id).rtoptions();

    // Priority 2: Kernel directory
    if (rtoptions.is_kernel_dir_specified()) {
        auto kernel_dir_search_path = fs::absolute(fs::path(rtoptions.get_kernel_dir()) / given_file_name);
        if (fs::exists(kernel_dir_search_path)) {
            return kernel_dir_search_path;
        }
    }

    // Priority 3: System kernel directory
    auto system_kernel_dir_search_path = fs::absolute(fs::path(rtoptions.get_system_kernel_dir()) / given_file_name);
    if (fs::exists(system_kernel_dir_search_path)) {
        return system_kernel_dir_search_path;
    }

    // Priority 4: Root directory
    {
        auto root_dir_search_path = fs::absolute(fs::path(rtoptions.get_root_dir()) / given_file_name);
        if (fs::exists(root_dir_search_path)) {
            return root_dir_search_path;
        }
    }

    // Not found
    TT_THROW("Kernel file {} doesn't exist in any of the searched paths!", given_file_name);
}

// Resolve a user-supplied compiler include path (-I):
//  - Absolute paths pass through unchanged
//  - Relative paths are resolved against the current working directory
//
// If the user-supplied path doesn't exist:
//  - Absolute path will go straight to gcc, which will warn about the missing dir
//  - Unresolved relative path will throw here
//
fs::path resolve_compiler_include_dir(const fs::path& given) {
    if (given.is_absolute()) {
        return given;
    }
    auto resolved = fs::current_path() / given;
    if (!fs::is_directory(resolved)) {
        TT_THROW(
            "Compiler include directory '{}' not found relative to current working directory '{}'.",
            given.string(),
            fs::current_path().string());
    }
    return resolved;
}

// The HAL decides which compute processors get RVV flags (Hal::get_supports_rvv). A kernel that opts
// in where none do (e.g. Wormhole) would otherwise silently build scalar code.
void validate_rvv_opt_in(const JitBuildSettings& kernel, bool any_processor_supports_rvv) {
    TT_FATAL(
        !kernel.get_rvv_enabled() || any_processor_supports_rvv,
        "Kernel {} enables RVV code generation, but no compute processor on this architecture supports it",
        kernel.get_full_kernel_name());
}

BuildEnvManager& build_env_manager_for(const IDevice& device) {
    return MetalContext::instance(extract_context_id(&device)).build_env_manager();
}

// The kernel build states of one processor class in `env`, the device's own build environment or a copy of it.
JitBuildStateSubset kernel_build_states_in(
    BuildEnvManager& build_env_manager,
    const DeviceBuildEnv& env,
    uint32_t programmable_core,
    uint32_t processor_class) {
    const auto [first, count] =
        build_env_manager.get_build_index_and_state_count(programmable_core, processor_class, false);
    return {env.kernel_build_states.begin() + first, static_cast<size_t>(count)};
}

const DeviceBuildEnv& device_build_env_for(const IDevice& device) {
    return build_env_manager_for(device).get_device_build_env(device.build_id());
}
}  // namespace

KernelSource::KernelSource(std::string source, SourceType source_type, fs::path path) :
    source_(std::move(source)), source_type_(source_type), path_(std::move(path)) {}

KernelSource KernelSource::from_path(ContextId context_id, const fs::path& path) {
    auto resolved = resolve_path(path, context_id);
    // Keep source_ as the caller-supplied path (metadata/watcher/hash); path_ is the resolved file.
    return KernelSource(path.string(), FILE_PATH, std::move(resolved));
}

KernelSource KernelSource::from_source(const std::string& source_code) {
    return KernelSource(source_code, SOURCE_CODE, fs::path{});
}

Kernel::Kernel(
    ContextId context_id,
    HalProgrammableCoreType programmable_core_type,
    HalProcessorClassType processor_class,
    const KernelSource& kernel_src,
    const CoreRangeSet& core_range_set,
    const std::vector<uint32_t>& compile_args,
    const std::map<std::string, std::string>& defines,
    const std::unordered_map<std::string, uint32_t>& named_compile_args,
    bool is_metal2_kernel,
    const DataflowBufferBindingHandleMap& dataflow_buffer_binding_handles,
    const SemaphoreBindingHandleMap& semaphore_binding_handles,
    const std::vector<std::string>& runtime_arg_names,
    const std::vector<std::string>& common_runtime_arg_names,
    const std::vector<TensorBindingHandle>& tensor_binding_handles,
    const KernelCrtaLayout& crta_layout,
    const KernelRtaLayout& rta_layout) :
    context_id_(context_id),
    programmable_core_type_(programmable_core_type),
    processor_class_(processor_class),
    kernel_src_(kernel_src),
    core_range_set_(core_range_set),
    compile_time_args_(compile_args),
    named_compile_time_args_(named_compile_args),
    is_metal2_kernel_(is_metal2_kernel),
    dataflow_buffer_binding_handles_(dataflow_buffer_binding_handles),
    semaphore_binding_handles_(semaphore_binding_handles),
    runtime_arg_names_(runtime_arg_names),
    common_runtime_arg_names_(common_runtime_arg_names),
    tensor_binding_handles_(tensor_binding_handles),
    crta_layout_(crta_layout),
    rta_layout_(rta_layout),

    core_with_max_runtime_args_({0, 0}),
    defines_(defines),
    watcher_assert_enabled_(
        tt::tt_metal::MetalContext::instance(context_id).rtoptions().get_watcher_enabled() &&
        !tt::tt_metal::MetalContext::instance(context_id).rtoptions().watcher_assert_disabled()),
    watcher_count_word_offset_(watcher_assert_enabled_ ? 1 : 0) {
    this->register_kernel_with_watcher();

    size_t max_x = 0, max_y = 0;
    for (auto core_range : this->core_range_set_.ranges()) {
        auto start = core_range.start_coord;
        auto end = core_range.end_coord;
        for (auto x = start.x; x <= end.x; x++) {
            for (auto y = start.y; y <= end.y; y++) {
                CoreCoord logical_core({x, y});
                this->logical_cores_.insert(logical_core);
                max_x = std::max(max_x, x);
                max_y = std::max(max_y, y);
            }
        }
    }
    this->core_to_runtime_args_ = {max_x + 1, std::vector<std::vector<uint32_t>>(max_y + 1, std::vector<uint32_t>())};
    this->core_to_runtime_args_data_ = {max_x + 1, std::vector<RuntimeArgsData>(max_y + 1, RuntimeArgsData{})};
}

void Kernel::register_kernel_with_watcher() {
    auto& watcher = MetalContext::instance(context_id_).watcher_server();
    if (!watcher) {
        // The watcher exists on every target while the context is initialized. Outside that (only a mock or
        // emulated program is built without an initialized device) there is nothing to register.
        TT_FATAL(
            MetalContext::instance(context_id_).get_cluster().is_mock_or_emulated(),
            "Watcher server is unavailable, and the target is not a mock or emulated device");
        this->watcher_kernel_id_ = -1;
        return;
    }
    if (this->kernel_src_.source_type_ == KernelSource::FILE_PATH) {
        this->watcher_kernel_id_ = watcher->register_kernel(this->kernel_src_.source_);
    } else {
        TT_FATAL(this->kernel_src_.source_type_ == KernelSource::SOURCE_CODE, "Unsupported kernel source type!");
        this->watcher_kernel_id_ = watcher->register_kernel(this->name());
    }
}

void Kernel::register_kernel_elf_paths_with_watcher(IDevice& device, const std::string& binary_root) const {
    // Skip if watcher server not available (e.g. mock or emulated targets)
    auto& watcher = MetalContext::instance(this->get_context_id()).watcher_server();
    if (!watcher) {
        return;
    }
    TT_ASSERT(!this->kernel_full_name_.empty(), "Kernel full name not set!");
    auto paths = this->file_paths(device, binary_root);
    watcher->register_kernel_elf_paths(this->watcher_kernel_id_, paths);
}

std::string Kernel::name() const { return this->kernel_src_.name(); }

const std::set<CoreCoord>& Kernel::logical_cores() const { return this->logical_cores_; }

std::vector<CoreRange> Kernel::logical_coreranges() const {
    auto crs = this->core_range_set_.ranges();
    return {crs.begin(), crs.end()};
}

bool Kernel::is_on_logical_core(const CoreCoord& logical_core) const {
    return this->core_range_set_.contains(logical_core);
}

CoreType Kernel::get_kernel_core_type() const {
    switch (programmable_core_type_) {
        case HalProgrammableCoreType::TENSIX: return CoreType::WORKER;
        case HalProgrammableCoreType::ACTIVE_ETH:
        case HalProgrammableCoreType::IDLE_ETH: return CoreType::ETH;
        case HalProgrammableCoreType::DRAM: return CoreType::DRAM;
        case HalProgrammableCoreType::DISPATCH: return CoreType::DISPATCH;
        case HalProgrammableCoreType::COUNT: TT_THROW("Bad programmable core type!");
    }
    TT_THROW("Unreachable");
}

const std::string& Kernel::get_full_kernel_name() const { return this->kernel_full_name_; }

void Kernel::add_defines(const std::map<std::string, std::string>& defines) {
    this->defines_.insert(defines.begin(), defines.end());
}

void Kernel::process_defines(
    const std::function<void(const std::string& define, const std::string& value)> callback) const {
    for (const auto& [define, value] : this->defines_) {
        callback(define, value);
    }
}

void DataMovementKernel::process_defines(
    const std::function<void(const std::string& define, const std::string& value)> callback) const {
    Kernel::process_defines(callback);
    callback("NOC_INDEX", std::to_string(this->config_.noc));
    callback("NOC_MODE", std::to_string(this->config_.noc_mode));
}

void ComputeKernel::process_defines(
    const std::function<void(const std::string& define, const std::string& value)> callback) const {
    for (const auto& [define, value] : this->defines_) {
        callback(define, value);
    }
    // pass default noc mode as compute does not need it, just for compile to pass
    callback("NOC_MODE", std::to_string(NOC_MODE::DM_DEDICATED_NOC));
}

bool ComputeKernel::get_sfpu_replay_optimization_disabled() const {
    return this->defines_.contains(internal::DISABLE_SFPU_REPLAY_OPTIMIZATION_DEFINE);
}

void EthernetKernel::process_defines(
    const std::function<void(const std::string& define, const std::string& value)> callback) const {
    Kernel::process_defines(callback);
    callback("NOC_INDEX", std::to_string(this->config_.noc));
    callback("NOC_MODE", std::to_string(this->config_.noc_mode));
}

void DramKernel::process_defines(
    const std::function<void(const std::string& define, const std::string& value)> callback) const {
    Kernel::process_defines(callback);
    callback("NOC_INDEX", std::to_string(this->config_.noc));
    // DRAM kernels always use dedicated NOC.
    callback("NOC_MODE", std::to_string(NOC_MODE::DM_DEDICATED_NOC));
}

std::string_view DataMovementKernel::get_compiler_opt_level() const {
    return enchantum::to_string(this->config_.opt_level);
}

std::string_view DataMovementKernel::get_linker_opt_level() const { return this->get_compiler_opt_level(); }

std::string_view ComputeKernel::get_compiler_opt_level() const { return enchantum::to_string(this->config_.opt_level); }

std::string_view ComputeKernel::get_linker_opt_level() const { return this->get_compiler_opt_level(); }

std::string_view EthernetKernel::get_compiler_opt_level() const {
    return enchantum::to_string(this->config_.opt_level);
}

std::string_view EthernetKernel::get_linker_opt_level() const { return this->get_compiler_opt_level(); }

std::string_view DramKernel::get_compiler_opt_level() const { return enchantum::to_string(this->config_.opt_level); }

std::string_view DramKernel::get_linker_opt_level() const { return this->get_compiler_opt_level(); }

void Kernel::process_compile_time_args(const std::function<void(const std::vector<uint32_t>& values)> callback) const {
    callback(this->compile_time_args());
}

void Kernel::process_named_compile_time_args(
    const std::function<void(const std::unordered_map<std::string, uint32_t>& named_args)> callback) const {
    callback(this->named_compile_time_args());
}

void Kernel::process_dataflow_buffer_binding_handles(const std::function<void(
                                                         const std::string& accessor_name,
                                                         uint16_t logical_dfb_id,
                                                         bool is_relay,
                                                         uint8_t prefetcher_pipe_id,
                                                         const std::optional<LLKMetadata>&,
                                                         uint8_t pap,
                                                         uint8_t cap,
                                                         uint8_t trisc_roles)>& callback) const {
    for (const auto& [accessor_name, handle] : this->dataflow_buffer_binding_handles_) {
        callback(
            accessor_name,
            handle.logical_dfb_id,
            handle.is_relay,
            handle.prefetcher_pipe_id,
            handle.llk_metadata,
            handle.pap,
            handle.cap,
            handle.trisc_roles);
    }
}

void Kernel::process_semaphore_binding_handles(
    std::function<void(
        const std::string& accessor_name, uint16_t semaphore_id, SemScope scope, uint32_t total_binder_harts)> callback)
    const {
    for (const auto& [accessor_name, handle] : this->semaphore_binding_handles_) {
        callback(accessor_name, handle.id, handle.scope, handle.total_binder_harts);
    }
}

void Kernel::process_watcher_node_ranges(
    const std::function<void(const std::string& accessor_name, const std::vector<NodeRange>& node_ranges)>&
        dfb_callback,
    const std::function<void(const std::string& accessor_name, const std::vector<NodeRange>& node_ranges)>&
        semaphore_callback) const {
    for (const auto& [accessor_name, handle] : this->dataflow_buffer_binding_handles_) {
        dfb_callback(accessor_name, handle.watcher_node_ranges);
    }
    for (const auto& [accessor_name, handle] : this->semaphore_binding_handles_) {
        semaphore_callback(accessor_name, handle.watcher_node_ranges);
    }
}

void Kernel::process_tensor_binding_handles(const std::function<void(
                                                const std::string& accessor_name,
                                                uint32_t cta_offset,
                                                bool is_per_node,
                                                uint32_t addr_offset,
                                                uint32_t num_runtime_field_crta_words,
                                                const LLKMetadata&)>& callback) const {
    for (const auto& handle : this->tensor_binding_handles_) {
        callback(
            handle.accessor_name,
            handle.cta_offset,
            handle.is_per_node,
            handle.is_per_node ? handle.addr_rta_offset : handle.addr_crta_offset,
            handle.num_runtime_field_crta_words,
            handle.llk_metadata);
    }
}

void Kernel::process_scratchpad_binding_handles(const std::function<void(
                                                    const std::string& accessor_name,
                                                    uint32_t size_bytes,
                                                    uint32_t addr_crta_word,
                                                    const std::optional<LLKMetadata>&)>& callback) const {
    for (const auto& handle : this->scratchpad_binding_handles_) {
        callback(handle.accessor_name, handle.size_bytes, handle.addr_crta_word, handle.llk_metadata);
    }
}

void Kernel::process_global_semaphore_binding_handles(
    std::function<void(const std::string& accessor_name, uint32_t addr_crta_word)> callback) const {
    for (const auto& handle : this->global_semaphore_binding_handles_) {
        callback(handle.accessor_name, handle.addr_crta_word);
    }
}

void Kernel::process_mesh_socket_binding_handles(
    std::function<void(const std::string& accessor_name, uint32_t addr_crta_word)> callback) const {
    for (const auto& handle : this->socket_binding_handles_) {
        if (handle.token_type == SocketTokenType::MESH_SOCKET) {
            callback(handle.accessor_name, handle.addr_crta_word);
        }
    }
}

void Kernel::process_host_device_socket_binding_handles(
    std::function<void(const std::string& accessor_name, uint32_t addr_crta_word, bool is_h2d)> callback) const {
    for (const auto& handle : this->socket_binding_handles_) {
        if (handle.token_type != SocketTokenType::MESH_SOCKET) {
            callback(handle.accessor_name, handle.addr_crta_word, handle.token_type == SocketTokenType::H2D_SOCKET);
        }
    }
}

void Kernel::process_fabric_connection_binding_handles(
    std::function<void(const std::string& accessor_name, uint32_t rta_word, uint32_t num_targets)> callback) const {
    for (const auto& handle : this->fabric_connection_binding_handles_) {
        callback(handle.accessor_name, handle.rta_word, handle.num_targets);
    }
}

void Kernel::write_fabric_connection_runtime_args() {
    for (const auto& handle : this->fabric_connection_binding_handles_) {
        for (const CoreCoord& node : this->logical_cores()) {
            std::ranges::copy(
                handle.words_by_device.front().second.at(node), this->runtime_args_data(node).data() + handle.rta_word);
        }
    }
}

void Kernel::process_fabric_mux_binding_handles(
    std::function<
        void(const std::string& accessor_name, uint32_t version, uint32_t rta_word, uint32_t num_buffers_per_client)>
        callback) const {
    for (const auto& handle : this->fabric_mux_binding_handles_) {
        callback(handle.accessor_name, handle.version, handle.rta_word, handle.num_buffers_per_client);
    }
}

void Kernel::write_fabric_mux_runtime_args() {
    for (const auto& handle : this->fabric_mux_binding_handles_) {
        for (const CoreCoord& node : this->logical_cores()) {
            std::ranges::copy(handle.words_by_node.at(node), this->runtime_args_data(node).data() + handle.rta_word);
        }
    }
}

void Kernel::process_prefetcher_pipe_binding_handles(
    std::function<void(const std::string& accessor_name, uint8_t prefetcher_pipe_id)> callback) const {
    for (const auto& handle : this->prefetcher_pipe_binding_handles_) {
        callback(handle.accessor_name, handle.prefetcher_pipe_id);
    }
}

void Kernel::process_tensor_binding_sequences(
    const std::function<void(const std::string& sequence_name, const std::vector<std::string>& members)> callback)
    const {
    for (const auto& sequence : this->tensor_binding_sequences_) {
        callback(sequence.sequence_name, sequence.members);
    }
}

////////////////////////////////////////////////////////////
// Blaze-only experimental named args
// Removal is tracked by issue #50953
const NamedRuntimeArgNamespaces& Kernel::named_runtime_arg_namespaces() const {
    static const NamedRuntimeArgNamespaces none;
    return named_runtime_arg_namespaces_ ? *named_runtime_arg_namespaces_ : none;
}

const NamedCTArgNamespaces& Kernel::named_ct_arg_namespaces() const {
    static const NamedCTArgNamespaces none;
    return named_ct_arg_namespaces_ ? *named_ct_arg_namespaces_ : none;
}

void Kernel::process_named_runtime_args(const std::function<void(const NamedRuntimeArgNamespaces&)> callback) const {
    callback(this->named_runtime_arg_namespaces());
}

void Kernel::process_named_ct_arg_namespaces(const std::function<void(const NamedCTArgNamespaces&)> callback) const {
    callback(this->named_ct_arg_namespaces());
}
////////////////////////////////////////////////////////////

void Kernel::process_include_paths(const std::function<void(const std::string& path)>& callback) const {
    // For FILE_PATH kernels, add the kernel source directory to the include path.
    // This enables relative includes (e.g., #include "foo.inc") to work when the kernel
    // source is transformed and inlined (as with simplified compute kernel syntax).
    if (kernel_src_.source_type_ == KernelSource::FILE_PATH) {
        callback(kernel_src_.path_.parent_path().string());
    }
    for (const auto& path : this->resolved_compiler_include_paths_) {
        callback(path);
    }
}

void Kernel::set_compiler_include_paths(const std::vector<std::filesystem::path>& paths) {
    this->resolved_compiler_include_paths_.clear();
    this->resolved_compiler_include_paths_.reserve(paths.size());
    for (const auto& p : paths) {
        this->resolved_compiler_include_paths_.push_back(resolve_compiler_include_dir(p).string());
    }
}

bool Kernel::binaries_exist_on_disk(const IDevice* device, const std::string& binary_root) const {
    TT_ASSERT(this->expected_num_binaries() > 0, "Kernel {} expected at least one binary", this->name());
    const uint32_t core_type = MetalContext::instance(this->get_context_id())
                                   .hal()
                                   .get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    const uint32_t processor_class = enchantum::to_underlying(this->get_kernel_processor_class());
    BuildEnvManager& build_env_manager = build_env_manager_for(*device);
    for (int i = 0; i < this->expected_num_binaries(); ++i) {
        auto elf_path = build_env_manager.get_kernel_binary_path(
            device->build_id(),
            core_type,
            processor_class,
            this->get_kernel_processor_type(i),
            binary_root,
            this->kernel_full_name_);

        if (!std::filesystem::exists(elf_path)) {
            return false;
        }
    }
    return true;
}

std::vector<std::string> Kernel::file_paths(const IDevice& device, const std::string& binary_root) const {
    std::vector<std::string> file_paths;
    file_paths.reserve(this->expected_num_binaries());
    const auto& hal = MetalContext::instance(this->get_context_id()).hal();
    uint32_t core_type = hal.get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    uint32_t processor_class = enchantum::to_underlying(this->get_kernel_processor_class());
    BuildEnvManager& build_env_manager = build_env_manager_for(device);
    for (int i = 0; i < this->expected_num_binaries(); i++) {
        file_paths.push_back(build_env_manager.get_kernel_binary_path(
            device.build_id(),
            core_type,
            processor_class,
            this->get_kernel_processor_type(i),
            binary_root,
            this->kernel_full_name_));
    }
    return file_paths;
}

void Kernel::set_precompiled_config(experimental::PrecompiledKernelConfig config) {
    precompiled_config_ = std::move(config);
}

ll_api::BufRwInfo Kernel::query_buf_rw(const IDevice& device) const {
    ll_api::BufRwInfo info;
    auto& context = MetalContext::instance(extract_context_id(&device));
    const auto& hal = context.hal();
    BuildEnvManager& build_env_manager = context.build_env_manager();
    const uint32_t core_type = hal.get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    const uint32_t processor_class = enchantum::to_underlying(this->get_kernel_processor_class());
    const std::string binary_root =
        build_env_manager.get_device_build_env(device.build_id()).build_env.get_out_kernel_root_path();
    // Resolve each binary's (path, load_type) exactly as read_binaries did when the loader loaded it, so
    // llrt::get_binary_metadata is a cache read against the same entry -- no ELF handling here. Records come
    // mostly from data-movement binaries; a compute kernel's TRISC binaries carry them only where it holds a
    // LocalTensorAccessor. Every binary of a kernel accesses on the kernel's behalf, so the kernel's R/W set is
    // the union over its binaries.
    for (int i = 0; i < this->expected_num_binaries(); ++i) {
        const uint32_t processor_type = this->get_kernel_processor_type(i);
        const auto load_type = hal.get_jit_build_config(core_type, processor_class, processor_type).memory_load;
        const std::string path = build_env_manager.get_kernel_binary_path(
            device.build_id(), core_type, processor_class, processor_type, binary_root, this->kernel_full_name_);
        const ll_api::BinaryMetadata& md = llrt::get_binary_metadata(path, load_type);
        info.reads.insert(md.buf_rw.reads.begin(), md.buf_rw.reads.end());
        info.writes.insert(md.buf_rw.writes.begin(), md.buf_rw.writes.end());
        info.opaque = info.opaque || md.buf_rw.opaque;
    }
    return info;
}

ResolvedBufRw Kernel::resolve_buf_rw(const IDevice& device, const detail::ProgramImpl& program) {
    const ll_api::BufRwInfo raw = this->query_buf_rw(device);
    ResolvedBufRw out;
    out.opaque = raw.opaque;
    out.reads.reserve(raw.reads.size());
    out.writes.reserve(raw.writes.size());
    // The slot is a binding's base-address CRTA byte offset: it names the binding (its
    // tensor_parameter_name) and points at the CRTA word the runtime filled with the bound buffer address.
    // A slot that doesn't name one of this kernel's bindings, or points outside its CRTA, can't be attributed (stale
    // or foreign metadata): mark the kernel opaque and drop it, rather than report an access at a made-up address.
    const RuntimeArgsData& crta = this->common_runtime_args_data();
    auto resolve = [&](uint32_t slot) -> std::optional<ResolvedBufRw::Access> {
        const std::size_t word = slot / sizeof(uint32_t);
        if (slot % sizeof(uint32_t) != 0 || word >= crta.size()) {
            return std::nullopt;
        }
        for (const auto& handle : this->tensor_binding_handles_) {
            // A per-node binding has no CRTA slot (and its device side notes OPAQUE instead of a slot).
            if (!handle.is_per_node && handle.addr_crta_offset == slot) {
                // param_name is a string_view into the handle -- no copy
                return ResolvedBufRw::Access{.param_name = handle.tensor_parameter_name, .address = crta.data()[word]};
            }
        }
        return std::nullopt;
    };
    auto resolve_all = [&](const auto& slots, auto& accesses) {
        for (uint32_t slot : slots) {
            if (auto access = resolve(slot)) {
                accesses.push_back(*access);
            } else {
                out.opaque = true;
            }
        }
    };
    resolve_all(raw.reads, out.reads);
    resolve_all(raw.writes, out.writes);
    // A borrowed-memory DFB is the tensor's memory, but the kernel reaches it only as a DFB, so its device code can't
    // note the tensor. The program says which tensor each DFB borrows and the binding says which side(s) this kernel
    // is on: producing fills the entries (writes the tensor), consuming drains them (reads it).
    for (const auto& [accessor_name, handle] : this->dataflow_buffer_binding_handles_) {
        if (!handle.borrowed_dfb_id.has_value()) {
            continue;
        }
        const auto dfb = program.get_dataflow_buffer(*handle.borrowed_dfb_id);
        TT_FATAL(
            dfb != nullptr, "Borrowed-memory DFB {} bound as '{}' not found", *handle.borrowed_dfb_id, accessor_name);
        ResolvedBufRw::Access access{
            .param_name = handle.borrowed_tensor_parameter_name, .address = dfb->borrowed_addr_};
        if (handle.produces) {
            out.writes.push_back(access);
        }
        if (handle.consumes) {
            out.reads.push_back(access);
        }
    }
    return out;
}

std::vector<std::string> Kernel::elf_paths_by_processor_index(
    const IDevice& device, const std::string& binary_root) const {
    const auto paths = this->file_paths(device, binary_root);
    std::vector<std::string> elf_paths;
    for (int binary_index = 0; binary_index < this->expected_num_binaries(); ++binary_index) {
        for (uint32_t processor_index : this->get_processor_indices_for_binary(binary_index)) {
            if (processor_index >= elf_paths.size()) {
                elf_paths.resize(processor_index + 1);
            }
            elf_paths[processor_index] = paths[binary_index];
        }
    }
    return elf_paths;
}

std::vector<uint32_t> Kernel::get_processor_indices_for_binary(int binary_index) const {
    TT_ASSERT(0 <= binary_index && binary_index < expected_num_binaries(), "binary_index out of bounds");
    const auto& hal = MetalContext::instance(this->get_context_id()).hal();
    uint32_t idx = hal.get_processor_index(
        this->get_kernel_programmable_core_type(),
        this->get_kernel_processor_class(),
        this->get_kernel_processor_type(binary_index));
    return {idx};
}

uint8_t DataMovementKernel::expected_num_binaries() const { return 1; }

uint8_t EthernetKernel::expected_num_binaries() const { return 1; }

uint8_t DramKernel::expected_num_binaries() const { return 1; }

uint8_t ComputeKernel::expected_num_binaries() const {
    // Compute kernels generate binaries for all three TRISC processors
    return 3;
}

const std::vector<const ll_api::memory*>& Kernel::binaries(uint64_t build_key) const {
    auto iter = binaries_.find(build_key);
    TT_FATAL(iter != binaries_.end(), "binary not found");
    if (iter->second.size() != expected_num_binaries()) {
        TT_THROW(
            "Expected {} binaries but have {} for kernel {}",
            expected_num_binaries(),
            iter->second.size(),
            this->name());
    }
    return iter->second;
}

uint32_t DataMovementKernel::get_kernel_processor_type(int index) const {
    TT_ASSERT(0 <= index && index < expected_num_binaries(), "index out of bounds");
    return enchantum::to_underlying(this->config_.processor);
}

uint32_t EthernetKernel::get_kernel_processor_type(int index) const {
    TT_ASSERT(0 <= index && index < expected_num_binaries(), "index out of bounds");
    return enchantum::to_underlying(this->config_.processor);
}

uint32_t DramKernel::get_kernel_processor_type(int index) const {
    TT_ASSERT(index == 0, "index out of bounds");
    // DRAM cores have a single DM0 processor.
    return 0;
}

uint32_t ComputeKernel::get_kernel_processor_type(int index) const {
    TT_ASSERT(0 <= index && index < expected_num_binaries(), "index out of bounds");
    return index;
}

std::string DataMovementKernel::config_hash() const {
    return fmt::format(
        "{}_{}_{}",
        enchantum::to_string(this->config_.processor),
        enchantum::to_string(this->config_.noc),
        enchantum::to_string(this->config_.noc_mode));
}

std::string DramKernel::config_hash() const { return fmt::format("dram_{}", enchantum::to_string(this->config_.noc)); }

// Add "eth_" to the hash to differentiate between erisc and brisc.
std::string EthernetKernel::config_hash() const {
    return fmt::format(
        "eth_{}_{}_{}_{}",
        enchantum::to_string(this->config_.processor),
        enchantum::to_string(this->config_.noc),
        enchantum::to_string(this->config_.noc_mode),
        enchantum::to_string(this->config_.eth_mode));
}

std::string ComputeKernel::config_hash() const {
    // This handles config hashing for unpack_to_dest_mode which can be:
    // 1. Having specific configuration (e.g. some CBs are set to UnpackToDestFp32)
    // 2. Having explicit default configuration (vector full of Default)
    // 3. Having implicit default configuration (vector empty)
    std::string unpack_mode_descriptor = "default";
    const auto& unpack_modes = this->config_.unpack_to_dest_mode;
    if (std::ranges::any_of(this->config_.unpack_to_dest_mode, [](auto v) { return v != UnpackToDestMode::Default; })) {
        unpack_mode_descriptor = fmt::format("{}", fmt::join(unpack_modes, "."));
    }

    std::string hash = fmt::format(
        "{}_{}_{}_{}_{}",
        enchantum::to_string(this->config_.math_fidelity),
        this->config_.fp32_dest_acc_en,
        this->config_.math_approx_mode,
        this->config_.dst_full_sync_en,
        unpack_mode_descriptor);
    // Appended only when opted in, so hashes (and cached binaries) of kernels that don't use
    // the RVV knob are unchanged.
    if (this->config_.enable_trisc2_rvv) {
        hash += "_rvv";
    }
    return hash;
}

uint64_t Kernel::compute_hash() const {
    tt::StableHasher hasher;
    hasher.update(static_cast<uint64_t>(this->defines_.size()));
    for (const auto& [define, value] : this->defines_) {
        hasher.update(static_cast<uint64_t>(define.size()));
        hasher.update(define);
        hasher.update(static_cast<uint64_t>(value.size()));
        hasher.update(value);
    }

    // named_compile_time_args_ is unordered_map; sort by key for consistent hash.
    auto sorted_iters = []<typename T>(const T& umap) {
        std::vector<typename T::const_iterator> iters;
        iters.reserve(umap.size());
        for (auto it = umap.begin(); it != umap.end(); ++it) {
            iters.push_back(it);
        }
        std::ranges::sort(iters, [](const auto& a, const auto& b) { return a->first < b->first; });
        return iters;
    };
    for (const auto& it : sorted_iters(this->named_compile_time_args_)) {
        hasher.update(it->first);
        hasher.update(static_cast<uint64_t>(it->second));
    }
    auto hash_llk_fields = [&hasher](const LLKMetadata& metadata) {
        hasher.update(static_cast<uint64_t>(metadata.format));
        hasher.update(static_cast<uint64_t>(metadata.tile.get_height()));
        hasher.update(static_cast<uint64_t>(metadata.tile.get_width()));
        hasher.update(static_cast<uint64_t>(metadata.tile.get_face_shape()[0]));
        hasher.update(static_cast<uint64_t>(metadata.tile.get_num_faces()));
    };
    auto hash_llk_metadata = [&hasher, &hash_llk_fields](const std::optional<LLKMetadata>& metadata) {
        hasher.update(static_cast<uint64_t>(metadata.has_value()));
        if (metadata.has_value()) {
            hash_llk_fields(*metadata);
        }
    };
    // Baked into the generated header with Watcher NoC sanitizing. Empty otherwise, and then not hashed, so kernel
    // hashes without Watcher are unchanged.
    auto hash_watcher_node_ranges = [&](const std::vector<NodeRange>& node_ranges) {
        if (node_ranges.empty()) {
            return;
        }
        hasher.update(static_cast<uint64_t>(node_ranges.size()));
        for (const NodeRange& range : node_ranges) {
            hasher.update(static_cast<uint64_t>(range.start_coord.x));
            hasher.update(static_cast<uint64_t>(range.start_coord.y));
            hasher.update(static_cast<uint64_t>(range.end_coord.x));
            hasher.update(static_cast<uint64_t>(range.end_coord.y));
        }
    };
    for (const auto& it : sorted_iters(this->dataflow_buffer_binding_handles_)) {
        hasher.update(it->first);
        hasher.update(static_cast<uint64_t>(it->second.logical_dfb_id));
        hasher.update(static_cast<uint64_t>(it->second.is_relay ? 1 : 0));
        hasher.update(static_cast<uint64_t>(it->second.prefetcher_pipe_id));
        if (!it->second.is_relay) {
            hash_llk_metadata(it->second.llk_metadata);
        }
        hasher.update(static_cast<uint64_t>(it->second.pap));
        hasher.update(static_cast<uint64_t>(it->second.cap));
        hasher.update(static_cast<uint64_t>(it->second.trisc_roles));
        hash_watcher_node_ranges(it->second.watcher_node_ranges);
    }
    for (const auto& it : sorted_iters(this->semaphore_binding_handles_)) {
        hasher.update(it->first);
        hasher.update(static_cast<uint64_t>(it->second.id));
        hasher.update(static_cast<uint64_t>(it->second.scope));
        hasher.update(static_cast<uint64_t>(it->second.total_binder_harts));
        hash_watcher_node_ranges(it->second.watcher_node_ranges);
    }
    // Tensor binding handles:
    //  - stored as a std::vector (user-specified order), so no sort step needed
    //  - genfiles.cpp emits the `tensor::` namespace in the same order
    //  - hash the size first to avoid the [a, b] vs [ab] collision noted below.
    //  - tensor_parameter_name is intentionally omitted, as it doesn't appear in
    //    the generated headers
    hasher.update(static_cast<uint64_t>(this->tensor_binding_handles_.size()));
    for (const auto& handle : this->tensor_binding_handles_) {
        hasher.update(handle.accessor_name);
        hasher.update(static_cast<uint64_t>(handle.cta_offset));
        hasher.update(static_cast<uint64_t>(handle.addr_crta_offset));
        hasher.update(static_cast<uint64_t>(handle.num_runtime_field_crta_words));
        hasher.update(static_cast<uint64_t>(handle.is_per_node));
        hasher.update(static_cast<uint64_t>(handle.addr_rta_offset));
        hash_llk_fields(handle.llk_metadata);
    }
    // Scratchpad binding handles: like tensor bindings, stored in order and emitted by genfiles in
    // the same order. Hash accessor_name + size_bytes + addr_crta_word — the accessor's compile-time
    // inputs (size_bytes is baked into the generated header, so it MUST be in the cache key).
    // Details regarding the allocation (allocated_address and shared_allocation_identifier) is omitted,
    // as it does not affect the generated build artifact.
    hasher.update(static_cast<uint64_t>(this->scratchpad_binding_handles_.size()));
    for (const auto& handle : this->scratchpad_binding_handles_) {
        hasher.update(handle.accessor_name);
        hasher.update(static_cast<uint64_t>(handle.size_bytes));
        hasher.update(static_cast<uint64_t>(handle.addr_crta_word));
        hash_llk_metadata(handle.llk_metadata);
    }
    // GlobalSemaphore binding handles: the address word index is baked into the generated `global_sem::`
    // token. The parameter name is omitted, as it does not appear in the generated headers.
    hasher.update(static_cast<uint64_t>(this->global_semaphore_binding_handles_.size()));
    for (const auto& handle : this->global_semaphore_binding_handles_) {
        hasher.update(handle.accessor_name);
        hasher.update(static_cast<uint64_t>(handle.addr_crta_word));
    }
    // Socket binding handles: the address word index is baked into the generated `mesh_socket::` or
    // `host_device_socket::` token, and the token type selects the namespace and the C++ type of the token. The
    // parameter name and the H2DMode are omitted, as they do not appear in the generated headers.
    hasher.update(static_cast<uint64_t>(this->socket_binding_handles_.size()));
    for (const auto& handle : this->socket_binding_handles_) {
        hasher.update(static_cast<uint64_t>(handle.token_type));
        hasher.update(handle.accessor_name);
        hasher.update(static_cast<uint64_t>(handle.addr_crta_word));
    }
    // Fabric connection binding handles: the first RTA word and the number of targets are baked into the generated
    // `fabric::` token. The connection words are runtime args, so they are not part of the cache key.
    hasher.update(static_cast<uint64_t>(this->fabric_connection_binding_handles_.size()));
    for (const auto& handle : this->fabric_connection_binding_handles_) {
        hasher.update(handle.accessor_name);
        hasher.update(static_cast<uint64_t>(handle.rta_word));
        hasher.update(static_cast<uint64_t>(handle.num_targets));
    }
    // Fabric mux binding handles: the accessor name, the version, the first RTA word and the buffers per client are
    // baked into the generated `fabric_mux::` token. The client words are runtime args, so they are not part of the
    // cache key.
    hasher.update(static_cast<uint64_t>(this->fabric_mux_binding_handles_.size()));
    for (const auto& handle : this->fabric_mux_binding_handles_) {
        hasher.update(handle.accessor_name);
        hasher.update(static_cast<uint64_t>(handle.version));
        hasher.update(static_cast<uint64_t>(handle.rta_word));
        hasher.update(static_cast<uint64_t>(handle.num_buffers_per_client));
    }
    // PrefetcherPipe binding handles: the slot id is baked into the generated `pipe::` token.
    hasher.update(static_cast<uint64_t>(this->prefetcher_pipe_binding_handles_.size()));
    for (const auto& handle : this->prefetcher_pipe_binding_handles_) {
        hasher.update(handle.accessor_name);
        hasher.update(static_cast<uint64_t>(handle.prefetcher_pipe_id));
    }
    // Tensor Binding Sequence: the ordering of the tensor binding matters here, 2 tensor bindings of
    // the same set of members but with different orderings are different tensor binding sequences.
    // Do not sort this sequence.
    // Per-member size is hashed before the bytes so {"a","bc"} and {"ab","c"} do not collide.
    hasher.update(static_cast<uint64_t>(this->tensor_binding_sequences_.size()));
    for (const auto& sequence : this->tensor_binding_sequences_) {
        hasher.update(sequence.sequence_name);
        hasher.update(static_cast<uint64_t>(sequence.members.size()));
        for (const auto& member : sequence.members) {
            hasher.update(static_cast<uint64_t>(member.size()));
            hasher.update(member);
        }
    }
    // Named RTA/CRTA schema: order matters (determines byte offsets), so hash the sequence.
    // Named RTA and CRTA counts also need to be hashed!
    // Otherwise, RTAs ["a", "b"] could hash the same as ["ab"].
    hasher.update(static_cast<uint64_t>(this->runtime_arg_names_.size()));
    for (const auto& name : this->runtime_arg_names_) {
        hasher.update(static_cast<uint64_t>(name.size()));
        hasher.update(name);
    }
    hasher.update(static_cast<uint64_t>(this->common_runtime_arg_names_.size()));
    for (const auto& name : this->common_runtime_arg_names_) {
        hasher.update(static_cast<uint64_t>(name.size()));
        hasher.update(name);
    }
    // Array args: RTA/CRTA arrays by name and placement (their values are runtime data, not part of the
    // build); CTA arrays by name and value (the values are baked into the generated header).
    auto hash_array_layouts = [&hasher](const std::vector<ArrayArgLayout>& arrays) {
        hasher.update(static_cast<uint64_t>(arrays.size()));
        for (const auto& array : arrays) {
            hasher.update(static_cast<uint64_t>(array.name.size()));
            hasher.update(array.name);
            hasher.update(static_cast<uint64_t>(array.word_offset));
            hasher.update(static_cast<uint64_t>(array.size));
        }
    };
    hash_array_layouts(this->array_args_.runtime);
    hash_array_layouts(this->array_args_.common_runtime);
    hasher.update(static_cast<uint64_t>(this->array_args_.compile_time.size()));
    for (const auto& [name, values] : this->array_args_.compile_time) {
        hasher.update(static_cast<uint64_t>(name.size()));
        hasher.update(name);
        hasher.update(static_cast<uint64_t>(values.size()));
        hasher.update(values.begin(), values.end());
    }
    ////////////////////////////////////////////////////////////
    // Blaze-only experimental named args
    // Removal is tracked by issue #50953
    // Hash the Blaze named-arg SCHEMA baked into named_args_generated.h. Without this, two
    // kernels sharing source but differing only in their named args would collide in the cache.
    //  - RT namespaces: ns/field/index/length/dispatch (the emitted Arg/ArrayArg descriptors).
    //    RT VALUES are runtime data (written per enqueue) and are NOT part of the build.
    //  - CT namespaces: ns/field/value (emitted as `constexpr uint32_t field = value`).
    // std::map iterates in sorted key order; sizes are hashed first to avoid ["a","b"] vs ["ab"].
    hasher.update(static_cast<uint64_t>(this->named_runtime_arg_namespaces().size()));
    for (const auto& [ns, entries] : this->named_runtime_arg_namespaces()) {
        hasher.update(ns);
        hasher.update(static_cast<uint64_t>(entries.size()));
        for (const auto& entry : entries) {
            hasher.update(entry.field);
            hasher.update(static_cast<uint64_t>(entry.index));
            hasher.update(static_cast<uint64_t>(entry.length));
            hasher.update(static_cast<uint64_t>(entry.dispatch));
        }
    }
    hasher.update(static_cast<uint64_t>(this->named_ct_arg_namespaces().size()));
    for (const auto& [ns, entries] : this->named_ct_arg_namespaces()) {
        hasher.update(ns);
        hasher.update(static_cast<uint64_t>(entries.size()));
        for (const auto& [field, value] : entries) {
            hasher.update(field);
            hasher.update(static_cast<uint64_t>(value));
        }
    }
    ////////////////////////////////////////////////////////////
    hasher.update(this->kernel_src_.source_);
    hasher.update(this->compile_time_args_.begin(), this->compile_time_args_.end());
    // Prefix length baked into kernel_args_generated.h (array size / accessor bounds).
    // Independent of compile_time_args_ values: same words with a different split must not collide.
    hasher.update(static_cast<uint64_t>(this->compile_time_vararg_count_));
    hasher.update(this->config_hash());
    // The -O level passed to the compiler and the linker: the same source built at another level is a different
    // binary. Hashed here rather than in each config_hash() so that every kernel type picks it up.
    for (std::string_view opt_level : {this->get_compiler_opt_level(), this->get_linker_opt_level()}) {
        hasher.update(static_cast<uint64_t>(opt_level.size()));
        hasher.update(opt_level);
    }

    // Include paths affect compilation: the gcc -I order is significant (left-to-right
    // header resolution), so different lists or orderings must produce different binaries.
    // Header contents are tracked separately via the per-object .dephash mechanism.
    size_t num_include_paths = 0;
    this->process_include_paths([&](const std::string& path) {
        hasher.update(path);
        ++num_include_paths;
    });
    hasher.update(static_cast<uint64_t>(num_include_paths));
    return hasher.digest();
}

std::size_t Kernel::logical_runtime_arg_count(const CoreCoord& logical_core) const {
    TT_FATAL(
        logical_core.x < this->core_to_runtime_args_.size() &&
            logical_core.y < this->core_to_runtime_args_[logical_core.x].size(),
        "Cannot get runtime args for kernel {} that is not placed on core {}",
        this->name(),
        logical_core.str());
    const auto& stored = this->core_to_runtime_args_[logical_core.x][logical_core.y];
    // Absent storage and a watcher count word with no user args are both a logical zero.
    if (stored.size() <= this->watcher_count_word_offset_) {
        return 0;
    }
    return stored.size() - this->watcher_count_word_offset_;
}

std::vector<uint32_t>& Kernel::runtime_args(const CoreCoord& logical_core) {
    // TODO (abhullar): Should this check only be enabled in debug mode?
    TT_FATAL(
        logical_core.x < this->core_to_runtime_args_.size() &&
            logical_core.y < this->core_to_runtime_args_[logical_core.x].size(),
        "Cannot get runtime args for kernel {} that is not placed on core {}",
        this->name(),
        logical_core.str());
    return this->core_to_runtime_args_[logical_core.x][logical_core.y];
}

RuntimeArgsData& Kernel::runtime_args_data(const CoreCoord& logical_core) {
    // TODO (abhullar): Should this check only be enabled in debug mode?
    TT_FATAL(
        logical_core.x < this->core_to_runtime_args_.size() &&
            logical_core.y < this->core_to_runtime_args_[logical_core.x].size(),
        "Cannot get runtime args for kernel {} that is not placed on core {}",
        this->name(),
        logical_core.str());
    return this->core_to_runtime_args_data_[logical_core.x][logical_core.y];
}

std::vector<std::vector<std::vector<uint32_t>>>& Kernel::runtime_args() { return this->core_to_runtime_args_; }

std::vector<std::vector<RuntimeArgsData>>& Kernel::runtime_args_data() { return this->core_to_runtime_args_data_; }

std::vector<uint32_t>& Kernel::common_runtime_args() { return this->common_runtime_args_; }

std::size_t Kernel::logical_common_runtime_arg_count() const {
    if (this->common_runtime_args_.size() <= this->watcher_count_word_offset_) {
        return 0;
    }
    return this->common_runtime_args_.size() - this->watcher_count_word_offset_;
}

RuntimeArgsData& Kernel::common_runtime_args_data() { return this->common_runtime_args_data_; }

void SetScratchpadBindingAddress(Kernel& kernel, ScratchpadBindingHandle& binding, DeviceAddr address) {
    TT_FATAL(
        address != 0,
        "Internal error: scratchpad '{}' on kernel '{}' "
        "has a 0 allocated address (allocation failed or was skipped).",
        binding.accessor_name,
        kernel.name());

    binding.allocated_address = static_cast<uint32_t>(address);

    // Patch the allocated address into the kernel's CRTA buffer if it exists.
    // On the Metal 2.0 factory path, reserve_runtime_arg_buffers pre-sizes the CRTA
    // buffer before this runs, so the address is updated here. If CRTA is not yet allocated
    // (legacy order: Program::set_program_run_args first), Program::set_program_run_args copies
    // handle.allocated_address into the scratchpad section when it builds the buffer.
    // This allows for allocation of scratchpad and the CRTA buffer to be order agnostic.
    //
    // Usage of the CRTA buffer:
    //  - FD: the fast/mesh path snapshots the CRTA buffer into the command stream
    //  - SD: the slow-dispatch path writes it via WriteRuntimeArgsToDevice
    if (!kernel.common_runtime_args().empty()) {
        RuntimeArgsData& crta = kernel.common_runtime_args_data();
        crta[binding.addr_crta_word] = binding.allocated_address;
    }
}

// Ensure that unique and common runtime args do not overflow reserved region in L1.
// num_unique_rt_args and num_common_rt_args are user-visible arg counts (excluding any watcher count words).
void Kernel::validate_runtime_args_size(
    size_t num_unique_rt_args, size_t num_common_rt_args, const CoreCoord& logical_core) const {
    uint32_t total_rt_args = (num_unique_rt_args + num_common_rt_args);
    uint32_t expected_max_rt_args = 0;

    // The enforced ceiling is no longer the conservative public floor (kernel_types.hpp:max_runtime_args).
    // Large unique RTAs are dispatched via CQ_DISPATCH_CMD_WRITE_PACKED_LARGE_UNICAST, so they are no longer
    // bounded by a single dispatch page.
    switch (this->get_kernel_programmable_core_type()) {
        case HalProgrammableCoreType::TENSIX:
            // The TENSIX kernel-config L1 size is device-dependent (derived from the allocator at program
            // finalize, not available from the HAL here), so bound by the dispatch-core-independent
            // large-unicast cap (see max_runtime_args_tensix in kernel.hpp). The actual L1 fit is enforced later
            // against the kernel-config ring buffer.
            expected_max_rt_args = max_runtime_args_tensix;
            break;
        case HalProgrammableCoreType::ACTIVE_ETH:
        case HalProgrammableCoreType::IDLE_ETH:
        case HalProgrammableCoreType::DRAM:
        case HalProgrammableCoreType::DISPATCH:
            expected_max_rt_args =
                MetalContext::instance(this->get_context_id())
                    .hal()
                    .get_dev_size(this->get_kernel_programmable_core_type(), HalL1MemAddrType::KERNEL_CONFIG) /
                sizeof(uint32_t);
            break;
        default: TT_THROW("Invalid programmable core type: {}", this->get_kernel_programmable_core_type());
    }

    // Reserve the watcher count words unconditionally so the usable limit does not depend on whether watcher
    // asserts are enabled. When enabled the device prepends one count word to the unique RTA region and one to
    // the common RTA region ([count | args]); reserving them even when disabled keeps the user-visible limit stable.
    constexpr uint32_t watcher_reserved_count_words = 2;
    expected_max_rt_args =
        expected_max_rt_args > watcher_reserved_count_words ? expected_max_rt_args - watcher_reserved_count_words : 0;

    if (total_rt_args > expected_max_rt_args) {
        TT_THROW(
            "{} unique+common runtime args targeting kernel {} on {} are too large. Max allowable is {}",
            total_rt_args,
            this->name(),
            logical_core.str(),
            expected_max_rt_args);
    }
}

void Kernel::set_runtime_args(const CoreCoord& logical_core, ttsl::Span<const uint32_t> runtime_args) {
    // TODO (abhullar): If we don't include this check then user can write runtime args to a core that the kernel is not
    // placed on.
    //                  Should this check only be enabled in debug mode?
    TT_ASSERT(
        this->is_on_logical_core(logical_core),
        "Cannot set runtime args for core {} since kernel {} is not placed on it. core range set: {}!",
        logical_core.str(),
        this->name(),
        core_range_set_.str());

    // Keep state for validation, to be able to check from both set_runtime_args() and set_common_runtime_args() APIs.

    auto& set_rt_args = this->core_to_runtime_args_[logical_core.x][logical_core.y];
    // TODO: Only allow setting once
    if (set_rt_args.empty()) {
        // When watcher assert is enabled, we store [arg count | args]
        size_t effective_limit = runtime_args.size() + watcher_count_word_offset_;

        // Validate user-visible arg counts; the watcher count-word reservation is applied inside
        // validate_runtime_args_size so the limit is identical whether or not watcher asserts are enabled.
        size_t common_user_args =
            this->common_runtime_args_.empty() ? 0 : this->common_runtime_args_.size() - watcher_count_word_offset_;
        this->validate_runtime_args_size(runtime_args.size(), common_user_args, logical_core);

        // Track the max user-visible unique arg count for the later combined CRTA validation.
        if (runtime_args.size() > max_runtime_args_per_core_) {
            max_runtime_args_per_core_ = runtime_args.size();
            core_with_max_runtime_args_ = logical_core;
        }

        // Prepend count when watcher enabled for device-side bounds checking
        if (watcher_assert_enabled_) {
            set_rt_args.reserve(effective_limit);
            set_rt_args.push_back(static_cast<uint32_t>(runtime_args.size()));
            set_rt_args.insert(set_rt_args.end(), runtime_args.begin(), runtime_args.end());
        } else {
            set_rt_args.assign(runtime_args.begin(), runtime_args.end());
        }
        // RuntimeArgsData always needs to point to args data with actual arg count due to
        // user-facing API (RuntimeArgsData& GetRuntimeArgs)
        this->core_to_runtime_args_data_[logical_core.x][logical_core.y] = RuntimeArgsData{
            set_rt_args.data() + watcher_count_word_offset_, set_rt_args.size() - watcher_count_word_offset_};
        this->core_with_runtime_args_.insert(logical_core);
    } else {
        // Updating existing args - extract user arg count and verify it matches
        size_t user_arg_count = set_rt_args.size() - watcher_count_word_offset_;
        TT_FATAL(
            user_arg_count == runtime_args.size(),
            "Illegal Runtime Args on {}: Number of runtime args cannot be modified from {} to {}!",
            logical_core.str(),
            user_arg_count,
            runtime_args.size());
        std::memcpy(
            this->core_to_runtime_args_data_[logical_core.x][logical_core.y].data(),
            runtime_args.data(),
            runtime_args.size() * sizeof(uint32_t));
    }
}

void Kernel::set_common_runtime_args(ttsl::Span<const uint32_t> common_runtime_args) {
    auto& set_rt_args = this->common_runtime_args_;
    TT_FATAL(
        set_rt_args.empty(),
        "Illegal Common Runtime Args: Can only set common runtime args once. Get and modify args in place instead.");

    size_t effective_crta_limit = common_runtime_args.size() + watcher_count_word_offset_;

    // Validate combined user-visible RTA + CRTA size. max_runtime_args_per_core_ holds the max user-visible
    // unique arg count; the watcher count-word reservation is applied inside validate_runtime_args_size so the
    // limit does not depend on whether watcher asserts are enabled.
    this->validate_runtime_args_size(
        max_runtime_args_per_core_, common_runtime_args.size(), core_with_max_runtime_args_);

    // Prepend count when watcher enabled for device-side bounds checking
    if (watcher_assert_enabled_) {
        set_rt_args.reserve(effective_crta_limit);
        set_rt_args.push_back(static_cast<uint32_t>(common_runtime_args.size()));
        set_rt_args.insert(set_rt_args.end(), common_runtime_args.begin(), common_runtime_args.end());
    } else {
        set_rt_args.assign(common_runtime_args.begin(), common_runtime_args.end());
    }
    this->common_runtime_args_data_ = RuntimeArgsData{
        set_rt_args.data() + watcher_count_word_offset_, set_rt_args.size() - watcher_count_word_offset_};
}

// Pads runtime args to count
void Kernel::set_runtime_args_count(CoreRangeSet& core_ranges, uint32_t count) {
    for (const CoreRange& core_range : core_ranges.ranges()) {
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                auto& set_rt_args = this->core_to_runtime_args_[x][y];
                if (set_rt_args.empty()) {
                    continue;
                }

                auto& rta = core_to_runtime_args_data_[x][y];
                TT_ASSERT(count >= rta.size());
                rta = RuntimeArgsData{rta.data(), count - watcher_count_word_offset_};
            }
        }
    }
}

void Kernel::reclaim_runtime_args_from_command_sequence() {
    for (size_t x = 0; x < this->core_to_runtime_args_.size(); x++) {
        for (size_t y = 0; y < this->core_to_runtime_args_[x].size(); y++) {
            auto& stored = this->core_to_runtime_args_[x][y];
            auto& view = this->core_to_runtime_args_data_[x][y];
            if (stored.empty()) {
                // No args here, but assembly may have pointed the (empty) view into the sequence.
                view = RuntimeArgsData{};
                continue;
            }
            uint32_t* own = stored.data() + this->watcher_count_word_offset_;
            if (view.data() != own) {
                // A core can hold only the watcher count word (no args) and still have a view into the sequence.
                const size_t num_args = stored.size() > this->watcher_count_word_offset_
                                            ? stored.size() - this->watcher_count_word_offset_
                                            : 0;
                if (num_args > 0) {
                    std::memcpy(own, view.data(), num_args * sizeof(uint32_t));
                }
                view = RuntimeArgsData{own, view.size()};
            }
        }
    }
    if (!this->common_runtime_args_.empty()) {
        uint32_t* own = this->common_runtime_args_.data() + this->watcher_count_word_offset_;
        auto& view = this->common_runtime_args_data_;
        if (view.data() != own) {
            const size_t num_args = this->common_runtime_args_.size() > this->watcher_count_word_offset_
                                        ? this->common_runtime_args_.size() - this->watcher_count_word_offset_
                                        : 0;
            if (num_args > 0) {
                std::memcpy(own, view.data(), num_args * sizeof(uint32_t));
            }
            view = RuntimeArgsData{own, view.size()};
        }
    }
}

void Kernel::set_common_runtime_args_count(uint32_t count) {
    TT_ASSERT(count >= this->common_runtime_args_.size());

    this->common_runtime_args_count_ = count;
    this->common_runtime_args_data_ =
        RuntimeArgsData{this->common_runtime_args_data_.data(), count - watcher_count_word_offset_};
}

bool Kernel::is_idle_eth() const { return this->programmable_core_type_ == HalProgrammableCoreType::IDLE_ETH; }

detail::KernelMeta Kernel::meta(IDevice* device) const {
    static constexpr std::string_view inline_source_string = "Inline source";
    detail::KernelMeta result{
        .name = this->kernel_full_name_,
        .source = this->kernel_src_.source_type_ == KernelSource::SourceType::SOURCE_CODE
                      ? inline_source_string
                      : std::string_view{this->kernel_src_.source_},
        .processor_class = get_kernel_processor_class(),
        .programmable_core_type = get_kernel_programmable_core_type(),
    };

    const auto& kernel_config = config();
    if (const auto* compute_config = std::get_if<ComputeConfig>(&kernel_config)) {
        result.math_fidelity = compute_config->math_fidelity;
    } else if (
        const auto* quasar_compute_config = std::get_if<experimental::quasar::QuasarComputeConfig>(&kernel_config)) {
        result.math_fidelity = quasar_compute_config->math_fidelity;
    }

    if (device != nullptr) {
        result.binary_meta.reserve(this->expected_num_binaries());
        for (int i = 0; i < this->expected_num_binaries(); i++) {
            result.binary_meta.push_back({
                .processor_type = this->get_kernel_processor_type(i),
                .packed_size = this->get_binary_packed_size(device, i),
            });
        }
    }

    return result;
}

uint32_t Kernel::get_binary_packed_size(IDevice* device, int index) const {
    // In testing situations we can query the size w/o a binary
    auto iter = binaries_.find(device_build_env_for(*device).build_key());
    return iter != this->binaries_.end() ? iter->second[index]->get_packed_size() : 0;
}

uint32_t Kernel::get_binary_text_size(IDevice* device, int index) const {
    // In testing situations we can query the size w/o a binary
    auto iter = binaries_.find(device_build_env_for(*device).build_key());
    return iter != this->binaries_.end() ? iter->second[index]->get_text_size() : 0;
}

void ComputeKernel::set_build_options(JitBuildOptions& build_options) const {
    build_options.set_hlk_math_fidelity_all_cores(this->config_.math_fidelity);
    build_options.set_hlk_math_approx_mode_all_cores(this->config_.math_approx_mode);
    build_options.fp32_dest_acc_en = this->config_.fp32_dest_acc_en;
    build_options.dst_full_sync_en = this->config_.dst_full_sync_en;
    build_options.unpack_to_dest_mode = this->config_.unpack_to_dest_mode;
    build_options.bfp8_pack_precise = this->config_.bfp8_pack_precise;
}

std::optional<KernelBuildPlan> DataMovementKernel::build_plan(
    BuildEnvManager& build_env_manager, const DeviceBuildEnv& device_env, const Hal& hal) const {
    uint32_t tensix_core_type = hal.get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
    int riscv_id = static_cast<std::underlying_type_t<DataMovementProcessor>>(this->config_.processor);
    const JitBuildState& build_state =
        kernel_build_states_in(build_env_manager, device_env, tensix_core_type, dm_class_idx)[riscv_id];
    return KernelBuildPlan{
        .genfiles = KernelGenfiles::KernelInclude,
        .grouping = KernelBuildGrouping::EachInTurn,
        .targets = {&build_state}};
}

std::optional<KernelBuildPlan> EthernetKernel::build_plan(
    BuildEnvManager& build_env_manager, const DeviceBuildEnv& device_env, const Hal& hal) const {
    uint32_t erisc_core_type = hal.get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
    int erisc_id = enchantum::to_underlying(this->config_.processor);
    const JitBuildState& build_state =
        kernel_build_states_in(build_env_manager, device_env, erisc_core_type, dm_class_idx)[erisc_id];
    return KernelBuildPlan{
        .genfiles = KernelGenfiles::KernelInclude,
        .grouping = KernelBuildGrouping::EachInTurn,
        .targets = {&build_state}};
}

std::optional<KernelBuildPlan> DramKernel::build_plan(
    BuildEnvManager& build_env_manager, const DeviceBuildEnv& device_env, const Hal& hal) const {
    uint32_t dram_core_type = hal.get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
    const JitBuildState& build_state =
        kernel_build_states_in(build_env_manager, device_env, dram_core_type, dm_class_idx)[0];
    return KernelBuildPlan{
        .genfiles = KernelGenfiles::KernelInclude,
        .grouping = KernelBuildGrouping::EachInTurn,
        .targets = {&build_state}};
}

std::optional<KernelBuildPlan> ComputeKernel::build_plan(
    BuildEnvManager& build_env_manager, const DeviceBuildEnv& device_env, const Hal& hal) const {
    const auto core_type = this->get_kernel_programmable_core_type();
    uint32_t tensix_core_type = hal.get_programmable_core_type_index(core_type);
    uint32_t compute_class_idx = enchantum::to_underlying(HalProcessorClassType::COMPUTE);
    auto build_states = kernel_build_states_in(build_env_manager, device_env, tensix_core_type, compute_class_idx);
    validate_rvv_opt_in(
        *this, std::ranges::any_of(std::views::iota(0u, static_cast<uint32_t>(build_states.size())), [&](uint32_t id) {
            return hal.get_supports_rvv(core_type, HalProcessorClassType::COMPUTE, id);
        }));
    KernelBuildPlan plan{.genfiles = KernelGenfiles::TriscsSrc, .grouping = KernelBuildGrouping::EachInParallel};
    for (const JitBuildState& build_state : build_states) {
        plan.targets.push_back(&build_state);
    }
    return plan;
}

std::optional<KernelBuildPlan> Kernel::build_plan(
    BuildEnvManager& /*build_env_manager*/, const DeviceBuildEnv& /*device_env*/, const Hal& /*hal*/) const {
    return std::nullopt;
}

void Kernel::generate_binaries(IDevice* device, JitBuildOptions& /*build_options*/) const {
    BuildEnvManager& build_env_manager = build_env_manager_for(*device);
    const DeviceBuildEnv& device_env = build_env_manager.get_device_build_env(device->build_id());
    const Hal& hal = MetalContext::instance(this->get_context_id()).hal();
    std::optional<KernelBuildPlan> plan = this->build_plan(build_env_manager, device_env, hal);
    TT_FATAL(plan.has_value(), "Kernel {} has no build plan and does not override generate_binaries", this->name());
    build_kernel(device_env.build_env, *this, this->kernel_src_, *plan);
}

// It is of the kernel's own class, so every JitBuildSettings answer is the one the kernel gives.
template <typename KernelClass>
std::shared_ptr<Kernel> Kernel::snapshot_of(const KernelClass& kernel) {
    std::shared_ptr<Kernel> copy = std::make_shared<KernelClass>(kernel);
    copy->forget_run_state();
    return copy;
}

void Kernel::forget_run_state() {
    this->core_to_runtime_args_.clear();
    this->core_to_runtime_args_data_.clear();
    this->common_runtime_args_.clear();
    this->common_runtime_args_data_ = {};
    this->binaries_.clear();
}

std::shared_ptr<Kernel> DataMovementKernel::build_snapshot() const { return snapshot_of(*this); }
std::shared_ptr<Kernel> EthernetKernel::build_snapshot() const { return snapshot_of(*this); }
std::shared_ptr<Kernel> DramKernel::build_snapshot() const { return snapshot_of(*this); }
std::shared_ptr<Kernel> ComputeKernel::build_snapshot() const { return snapshot_of(*this); }
std::shared_ptr<Kernel> experimental::quasar::DispatchEngineKernel::build_snapshot() const {
    return snapshot_of(*this);
}
std::shared_ptr<Kernel> experimental::quasar::QuasarDataMovementKernel::build_snapshot() const {
    return snapshot_of(*this);
}
std::shared_ptr<Kernel> experimental::quasar::QuasarComputeKernel::build_snapshot() const { return snapshot_of(*this); }

void Kernel::set_binaries(uint64_t build_key, std::vector<const ll_api::memory*>&& binaries) {
    // Try inserting an empty vector, as that is cheap to construct
    // and avoids an additional move.
    auto pair = binaries_.insert({build_key, {}});
    if (pair.second) {
        pair.first->second = std::move(binaries);
    } else {
        TT_ASSERT(pair.first->second == binaries);
    }
}

void DataMovementKernel::read_binaries(IDevice* device, const std::string& binary_root) {
    TT_ASSERT(this->binaries_exist_on_disk(device, binary_root));
    std::vector<const ll_api::memory*> binaries;

    // TODO(pgk): move the procssor types into the build system.  or just use integer indices
    // TODO(pgk): consolidate read_binaries where possible
    uint32_t tensix_core_type = MetalContext::instance(this->get_context_id())
                                    .hal()
                                    .get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
    int riscv_id = static_cast<std::underlying_type_t<DataMovementProcessor>>(this->config_.processor);
    auto load_type = MetalContext::instance(this->get_context_id())
                         .hal()
                         .get_jit_build_config(tensix_core_type, dm_class_idx, riscv_id)
                         .memory_load;
    const auto binary_path = build_env_manager_for(*device).get_kernel_binary_path(
        device->build_id(), tensix_core_type, dm_class_idx, riscv_id, binary_root, this->kernel_full_name_);
    const ll_api::memory& binary_mem = llrt::get_risc_binary(binary_path, load_type);
    binaries.push_back(&binary_mem);
    [[maybe_unused]] uint32_t binary_size = binary_mem.get_packed_size();
    log_debug(LogLoader, "RISC={}, name={}, size={} (bytes)", riscv_id, this->name(), binary_size);
    this->set_binaries(device_build_env_for(*device).build_key(), std::move(binaries));
}

void DramKernel::read_binaries(IDevice* device, const std::string& binary_root) {
    TT_ASSERT(this->binaries_exist_on_disk(device, binary_root));
    std::vector<const ll_api::memory*> binaries;
    uint32_t dram_core_type = MetalContext::instance(this->get_context_id())
                                  .hal()
                                  .get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    constexpr auto k_DmClassIndex = enchantum::to_underlying(HalProcessorClassType::DM);
    auto load_type = MetalContext::instance(this->get_context_id())
                         .hal()
                         .get_jit_build_config(dram_core_type, k_DmClassIndex, 0)
                         .memory_load;
    const auto binary_path = build_env_manager_for(*device).get_kernel_binary_path(
        device->build_id(), dram_core_type, k_DmClassIndex, 0, binary_root, this->kernel_full_name_);
    const ll_api::memory& binary_mem = llrt::get_risc_binary(binary_path, load_type);
    binaries.push_back(&binary_mem);
    log_debug(LogLoader, "DRISC=0, name={}, size={} (bytes)", this->name(), binary_mem.get_packed_size());
    this->set_binaries(device_build_env_for(*device).build_key(), std::move(binaries));
}

void EthernetKernel::read_binaries(IDevice* device, const std::string& binary_root) {
    // untested
    TT_ASSERT(this->binaries_exist_on_disk(device, binary_root));
    std::vector<const ll_api::memory*> binaries;
    uint32_t erisc_core_type = MetalContext::instance(this->get_context_id())
                                   .hal()
                                   .get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    constexpr auto k_EthDmClassIndex = enchantum::to_underlying(HalProcessorClassType::DM);
    int erisc_id = enchantum::to_underlying(this->config_.processor);
    // TODO: fix when active eth supports relo
    auto load_type = MetalContext::instance(this->get_context_id())
                         .hal()
                         .get_jit_build_config(erisc_core_type, k_EthDmClassIndex, erisc_id)
                         .memory_load;
    const auto binary_path = build_env_manager_for(*device).get_kernel_binary_path(
        device->build_id(), erisc_core_type, k_EthDmClassIndex, erisc_id, binary_root, this->kernel_full_name_);
    const ll_api::memory& binary_mem =
        llrt::get_risc_binary(binary_path, load_type, [this](ll_api::memory& binary_mem) {
            if (tt::tt_metal::MetalContext::instance(this->get_context_id()).rtoptions().get_erisc_iram_enabled() &&
                this->config_.eth_mode != Eth::IDLE) {
                // text_addr and some of span's addr point to IRAM base address.
                // However it need to be placed L1 kernel base address for FW to copy it to IRAM then kick off
                // The kernel can run with IRAM base address once it started.
                binary_mem.set_text_addr(tt::tt_metal::MetalContext::instance(this->get_context_id())
                                             .hal()
                                             .erisc_iram_relocate_dev_addr((uint64_t)binary_mem.get_text_addr()));
                std::function<void(uint64_t& addr)> update_callback = [this](uint64_t& addr) {
                    addr = tt::tt_metal::MetalContext::instance(this->get_context_id())
                               .hal()
                               .erisc_iram_relocate_dev_addr(addr);
                };
                binary_mem.update_spans(update_callback);
            }
        });
    binaries.push_back(&binary_mem);
    [[maybe_unused]] uint32_t binary_size = binary_mem.get_packed_size();
    log_debug(LogLoader, "ERISC={}, name={}, size={} (bytes)", erisc_id, this->name(), binary_size);
    this->set_binaries(device_build_env_for(*device).build_key(), std::move(binaries));
}

void ComputeKernel::read_binaries(IDevice* device, const std::string& binary_root) {
    TT_ASSERT(this->binaries_exist_on_disk(device, binary_root));
    constexpr int num_trisc_binaries = 3;
    std::vector<const ll_api::memory*> binaries;
    binaries.reserve(num_trisc_binaries);
    uint32_t tensix_core_type = MetalContext::instance(this->get_context_id())
                                    .hal()
                                    .get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    uint32_t compute_class_idx = enchantum::to_underlying(HalProcessorClassType::COMPUTE);
    BuildEnvManager& build_env_manager = build_env_manager_for(*device);
    for (int trisc_id = 0; trisc_id < num_trisc_binaries; trisc_id++) {
        auto load_type = MetalContext::instance(this->get_context_id())
                             .hal()
                             .get_jit_build_config(tensix_core_type, compute_class_idx, trisc_id)
                             .memory_load;
        const auto binary_path = build_env_manager.get_kernel_binary_path(
            device->build_id(), tensix_core_type, compute_class_idx, trisc_id, binary_root, this->kernel_full_name_);
        const ll_api::memory& binary_mem = llrt::get_risc_binary(binary_path, load_type);
        binaries.push_back(&binary_mem);
    }
    this->set_binaries(device_build_env_for(*device).build_key(), std::move(binaries));
}

bool DataMovementKernel::configure(
    IDevice* device, const CoreCoord& logical_core, uint32_t base_address, const uint32_t offsets[]) const {
    if (not is_on_logical_core(logical_core)) {
        TT_THROW("Cannot configure kernel because it is not on core {}", logical_core.str());
    }
    auto& env = MetalEnvAccessor(MetalContext::instance(extract_context_id(device)).get_env()).impl();
    auto device_id = device->id();
    auto worker_core = device->worker_core_from_logical_core(logical_core);
    const ll_api::memory& binary_mem = *this->binaries(device_build_env_for(*device).build_key())[0];
    int riscv_id = static_cast<std::underlying_type_t<DataMovementProcessor>>(this->config_.processor);
    llrt::write_binary_to_address(env, binary_mem, device_id, worker_core, base_address + offsets[riscv_id]);

    return true;
}

bool EthernetKernel::configure(
    IDevice* device, const CoreCoord& logical_core, uint32_t base_address, const uint32_t offsets[]) const {
    auto& context = MetalContext::instance(this->get_context_id());
    auto& env = MetalEnvAccessor(context.get_env()).impl();
    const auto& hal = context.hal();
    auto device_id = device->id();
    auto ethernet_core = device->ethernet_core_from_logical_core(logical_core);
    const ll_api::memory& binary_mem = *this->binaries(device_build_env_for(*device).build_key())[0];

    if (hal.get_core_kernel_stored_in_config_buffer(this->get_kernel_programmable_core_type())) {
        uint32_t offset_idx = hal.get_processor_index(
            this->get_kernel_programmable_core_type(),
            HalProcessorClassType::DM,
            enchantum::to_underlying(this->config_.processor));
        llrt::write_binary_to_address(env, binary_mem, device_id, ethernet_core, base_address + offsets[offset_idx]);
    } else {
        const auto erisc_core_index = hal.get_programmable_core_type_index(this->get_kernel_programmable_core_type());
        uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
        int erisc_id = enchantum::to_underlying(this->config_.processor);
        tt::llrt::test_load_write_read_risc_binary(
            env, binary_mem, device_id, ethernet_core, erisc_core_index, dm_class_idx, erisc_id);
    }

    return true;
}

bool DramKernel::configure(
    IDevice* device,
    const CoreCoord& logical_core,
    [[maybe_unused]] uint32_t base_address,
    [[maybe_unused]] const uint32_t offsets[]) const {
    auto& context = MetalContext::instance(this->get_context_id());
    auto& env = MetalEnvAccessor(context.get_env()).impl();
    const auto& hal = context.hal();
    auto device_id = device->id();
    auto dram_core = device->virtual_core_from_logical_core(logical_core, CoreType::DRAM);
    const ll_api::memory& binary_mem = *this->binaries(device_build_env_for(*device).build_key())[0];

    const auto dram_core_index = hal.get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
    tt::llrt::test_load_write_read_risc_binary(env, binary_mem, device_id, dram_core, dram_core_index, dm_class_idx, 0);

    return true;
}

uint32_t experimental::quasar::DispatchEngineKernel::get_kernel_processor_type(int index) const {
    TT_ASSERT(index == 0, "index out of bounds");
    return enchantum::to_underlying(this->dm_processors_[0]);
}

std::optional<KernelBuildPlan> experimental::quasar::DispatchEngineKernel::build_plan(
    BuildEnvManager& build_env_manager, const DeviceBuildEnv& device_env, const Hal& hal) const {
    const uint32_t dispatch_core_type = hal.get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    const uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
    const int riscv_id = static_cast<std::underlying_type_t<DataMovementProcessor>>(this->dm_processors_[0]);
    const JitBuildState& build_state =
        kernel_build_states_in(build_env_manager, device_env, dispatch_core_type, dm_class_idx)[riscv_id];
    return KernelBuildPlan{
        .genfiles = KernelGenfiles::KernelInclude,
        .grouping = KernelBuildGrouping::EachInTurn,
        .targets = {&build_state}};
}

void experimental::quasar::DispatchEngineKernel::read_binaries(IDevice* device, const std::string& binary_root) {
    TT_ASSERT(this->binaries_exist_on_disk(device, binary_root));
    const uint32_t dispatch_core_type =
        MetalContext::instance(this->get_context_id())
            .hal()
            .get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    const uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
    const int riscv_id = static_cast<std::underlying_type_t<DataMovementProcessor>>(this->dm_processors_[0]);
    auto load_type = MetalContext::instance(this->get_context_id())
                         .hal()
                         .get_jit_build_config(dispatch_core_type, dm_class_idx, riscv_id)
                         .memory_load;
    const auto binary_path = build_env_manager_for(*device).get_kernel_binary_path(
        device->build_id(), dispatch_core_type, dm_class_idx, riscv_id, binary_root, this->kernel_full_name_);
    const ll_api::memory& binary_mem = llrt::get_risc_binary(binary_path, load_type);
    std::vector<const ll_api::memory*> binaries = {&binary_mem};
    this->set_binaries(device_build_env_for(*device).build_key(), std::move(binaries));
}

void experimental::quasar::DispatchEngineKernel::process_defines(
    const std::function<void(const std::string& define, const std::string& value)> callback) const {
    Kernel::process_defines(callback);
    callback("NOC_INDEX", std::to_string(NOC::NOC_0));
    callback("NOC_MODE", std::to_string(NOC_MODE::DM_DEDICATED_NOC));
}

bool experimental::quasar::DispatchEngineKernel::configure(
    IDevice* device,
    const CoreCoord& logical_core,
    [[maybe_unused]] uint32_t base_address,
    [[maybe_unused]] const uint32_t offsets[]) const {
    TT_FATAL(is_on_logical_core(logical_core), "Cannot configure kernel because it is not on core {}", logical_core.str());
    auto& context = MetalContext::instance(this->get_context_id());
    auto& env = MetalEnvAccessor(context.get_env()).impl();
    const auto& hal = context.hal();
    const ChipId device_id = device->id();
    const CoreCoord dispatch_core = device->virtual_core_from_logical_core(logical_core, CoreType::DISPATCH);
    const ll_api::memory& binary_mem = *this->binaries(device_build_env_for(*device).build_key())[0];
    const uint32_t dispatch_core_type_index =
        hal.get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    const uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
    const int riscv_id = static_cast<std::underlying_type_t<DataMovementProcessor>>(this->dm_processors_[0]);
    tt::llrt::test_load_write_read_risc_binary(
        env, binary_mem, device_id, dispatch_core, dispatch_core_type_index, dm_class_idx, riscv_id);
    return true;
}

std::string_view experimental::quasar::DispatchEngineKernel::get_compiler_opt_level() const {
    return enchantum::to_string(this->config_.opt_level);
}

std::string_view experimental::quasar::DispatchEngineKernel::get_linker_opt_level() const {
    return this->get_compiler_opt_level();
}

std::string experimental::quasar::DispatchEngineKernel::config_hash() const {
    return fmt::format("dispatch_{}", enchantum::to_string(this->dm_processors_[0]));
}

uint8_t experimental::quasar::DispatchEngineKernel::expected_num_binaries() const { return 1; }

bool ComputeKernel::configure(
    IDevice* device, const CoreCoord& logical_core, uint32_t base_address, const uint32_t offsets[]) const {
    bool pass = true;
    if (not is_on_logical_core(logical_core)) {
        TT_THROW("Cannot configure kernel because it is not on core {}", logical_core.str());
    }
    auto& context = MetalContext::instance(extract_context_id(device));
    auto& env = MetalEnvAccessor(context.get_env()).impl();
    auto device_id = device->id();
    auto worker_core = device->worker_core_from_logical_core(logical_core);
    const std::vector<const ll_api::memory*>& binaries = this->binaries(device_build_env_for(*device).build_key());
    int32_t dm_count = context.hal().get_processor_types_count(HalProgrammableCoreType::TENSIX, 0);
    for (int trisc_id = 0; trisc_id <= 2; trisc_id++) {
        llrt::write_binary_to_address(
            env, *binaries[trisc_id], device_id, worker_core, base_address + offsets[dm_count + trisc_id]);
    }

    return pass;
}

std::ostream& operator<<(std::ostream& os, const DataMovementProcessor& processor) {
    switch (processor) {
        case DataMovementProcessor::RISCV_0: os << "RISCV_0"; break;
        case DataMovementProcessor::RISCV_1: os << "RISCV_1"; break;
        case DataMovementProcessor::RISCV_2: os << "RISCV_2"; break;
        case DataMovementProcessor::RISCV_3: os << "RISCV_3"; break;
        case DataMovementProcessor::RISCV_4: os << "RISCV_4"; break;
        case DataMovementProcessor::RISCV_5: os << "RISCV_5"; break;
        case DataMovementProcessor::RISCV_6: os << "RISCV_6"; break;
        case DataMovementProcessor::RISCV_7: os << "RISCV_7"; break;
        default: TT_THROW("Unknown data movement processor");
    }
    return os;
}

namespace experimental::quasar {

void QuasarComputeKernel::init_trisc_binary_groups() {
    trisc_binary_groups_.clear();
    std::vector<std::vector<QuasarComputeProcessor>> buckets(QUASAR_NUM_COMPUTE_PROCESSORS_PER_TENSIX_ENGINE);
    for (QuasarComputeProcessor p : compute_processors_) {
        const size_t trisc_slot =
            static_cast<size_t>(enchantum::to_underlying(p) % QUASAR_NUM_COMPUTE_PROCESSORS_PER_TENSIX_ENGINE);
        buckets[trisc_slot].push_back(p);
    }
    for (auto & bucket : buckets) {
        if (!bucket.empty()) {
            trisc_binary_groups_.push_back(std::move(bucket));
        }
    }
}

// Returns the DM processor type (DM0-DM7) for the binary at the given index.
uint32_t QuasarDataMovementKernel::get_kernel_processor_type(int index) const {
    TT_ASSERT(0 <= index && index < this->dm_processors_.size(), "index out of bounds");
    return enchantum::to_underlying(this->dm_processors_[index]);
}

std::vector<uint32_t> QuasarDataMovementKernel::get_processor_indices_for_binary(int binary_index) const {
    TT_ASSERT(0 <= binary_index && binary_index < expected_num_binaries(), "binary_index out of bounds");
    if (config_.is_legacy_kernel) {
        return Kernel::get_processor_indices_for_binary(binary_index);
    }
    const auto& hal = MetalContext::instance(this->get_context_id()).hal();
    auto core_type = this->get_kernel_programmable_core_type();
    auto proc_class = this->get_kernel_processor_class();
    std::vector<uint32_t> indices;
    indices.reserve(this->dm_processors_.size());
    for (const auto& proc : this->dm_processors_) {
        indices.push_back(hal.get_processor_index(core_type, proc_class, enchantum::to_underlying(proc)));
    }
    return indices;
}

std::optional<KernelBuildPlan> QuasarDataMovementKernel::build_plan(
    BuildEnvManager& build_env_manager, const DeviceBuildEnv& device_env, const Hal& hal) const {
    const uint32_t tensix_core_type = hal.get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    const uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
    const JitBuildStateSubset states =
        kernel_build_states_in(build_env_manager, device_env, tensix_core_type, dm_class_idx);

    // A legacy kernel is compiled once and linked for every DM it runs on; any other is built for its first DM only.
    std::vector<const JitBuildState*> targets;
    const size_t num_targets = config_.is_legacy_kernel ? this->dm_processors_.size() : 1;
    targets.reserve(num_targets);
    for (size_t i = 0; i < num_targets; i++) {
        targets.push_back(&states[static_cast<std::underlying_type_t<DataMovementProcessor>>(this->dm_processors_[i])]);
    }
    return KernelBuildPlan{
        .genfiles = KernelGenfiles::KernelInclude,
        .grouping =
            config_.is_legacy_kernel ? KernelBuildGrouping::CompileFirstLinkAll : KernelBuildGrouping::EachInTurn,
        .targets = std::move(targets)};
}

void QuasarDataMovementKernel::read_binaries(IDevice* device, const std::string& binary_root) {
    TT_ASSERT(this->binaries_exist_on_disk(device, binary_root));
    std::vector<const ll_api::memory*> binaries;
    binaries.reserve(this->dm_processors_.size());
    const uint32_t tensix_core_type = MetalContext::instance(this->get_context_id())
                                          .hal()
                                          .get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    const uint32_t dm_class_idx = enchantum::to_underlying(HalProcessorClassType::DM);
    BuildEnvManager& build_env_manager = build_env_manager_for(*device);
    if (config_.is_legacy_kernel) {
        for (const auto processor : this->dm_processors_) {
            const int riscv_id = static_cast<std::underlying_type_t<DataMovementProcessor>>(processor);
            auto load_type = MetalContext::instance(this->get_context_id())
                                 .hal()
                                 .get_jit_build_config(tensix_core_type, dm_class_idx, riscv_id)
                                 .memory_load;
            const auto binary_path = build_env_manager.get_kernel_binary_path(
                device->build_id(), tensix_core_type, dm_class_idx, riscv_id, binary_root, this->kernel_full_name_);
            const ll_api::memory& binary_mem = llrt::get_risc_binary(binary_path, load_type);
            binaries.push_back(&binary_mem);
        }
    } else {
        const int canonical_id = static_cast<std::underlying_type_t<DataMovementProcessor>>(this->dm_processors_[0]);
        auto load_type = MetalContext::instance(this->get_context_id())
                             .hal()
                             .get_jit_build_config(tensix_core_type, dm_class_idx, canonical_id)
                             .memory_load;
        const auto binary_path = build_env_manager.get_kernel_binary_path(
            device->build_id(), tensix_core_type, dm_class_idx, canonical_id, binary_root, this->kernel_full_name_);
        const ll_api::memory& binary_mem = llrt::get_risc_binary(binary_path, load_type);
        binaries.push_back(&binary_mem);
    }
    this->set_binaries(build_env_manager.get_device_build_env(device->build_id()).build_key(), std::move(binaries));
}

void QuasarDataMovementKernel::process_defines(
    const std::function<void(const std::string& define, const std::string& value)> callback) const {
    Kernel::process_defines(callback);
    // TODO: Need to add these defines because kernels don't build on Quasar otherwise.
    // Since Quasar will only have one NOC, should we keep these defines or update the kernel to not need these defines?
    // If we keep these defines here, are they hardcoded to NOC_0 and DM_DEDICATED_NOC?
    callback("NOC_INDEX", std::to_string(NOC::NOC_0));
    callback("NOC_MODE", std::to_string(NOC_MODE::DM_DEDICATED_NOC));
}

bool QuasarDataMovementKernel::configure(
    IDevice* device, const CoreCoord& logical_core, uint32_t base_address, const uint32_t offsets[]) const {
    TT_FATAL(
        is_on_logical_core(logical_core), "Cannot configure kernel because it is not on core {}", logical_core.str());
    auto& env = MetalEnvAccessor(MetalContext::instance(extract_context_id(device)).get_env()).impl();
    const ChipId device_id = device->id();
    const CoreCoord worker_core = device->worker_core_from_logical_core(logical_core);
    const std::vector<const ll_api::memory*>& binaries = this->binaries(device_build_env_for(*device).build_key());
    if (config_.is_legacy_kernel) {
        for (int i = 0; i < this->expected_num_binaries(); i++) {
            llrt::write_binary_to_address(
                env,
                *binaries[i],
                device_id,
                worker_core,
                base_address +
                    offsets[static_cast<std::underlying_type_t<DataMovementProcessor>>(this->dm_processors_[i])]);
        }
    } else {
        const uint32_t canonical_offset =
            offsets[static_cast<std::underlying_type_t<DataMovementProcessor>>(this->dm_processors_[0])];
        llrt::write_binary_to_address(env, *binaries[0], device_id, worker_core, base_address + canonical_offset);
    }

    return true;
}

std::string_view QuasarDataMovementKernel::get_compiler_opt_level() const {
    return enchantum::to_string(this->config_.opt_level);
}

std::string_view QuasarDataMovementKernel::get_linker_opt_level() const { return this->get_compiler_opt_level(); }

std::string QuasarDataMovementKernel::config_hash() const {
    // DataMovementProcessor values must be sorted to ensure consistent ordering for hash generation
    TT_ASSERT(std::is_sorted(this->dm_processors_.begin(), this->dm_processors_.end()));
    const char* suffix = config_.is_legacy_kernel ? "_legacy" : "_shared";
    return fmt::format("{}{}", fmt::join(this->dm_processors_, "_"), suffix);
}

uint8_t QuasarDataMovementKernel::expected_num_binaries() const {
    return config_.is_legacy_kernel ? static_cast<uint8_t>(this->dm_processors_.size()) : 1;
}

uint32_t QuasarComputeKernel::get_kernel_processor_type(int index) const {
    TT_ASSERT(0 <= index && index < static_cast<int>(this->trisc_binary_groups_.size()), "index out of bounds");
    return enchantum::to_underlying(this->trisc_binary_groups_[static_cast<size_t>(index)][0]);
}

std::vector<uint32_t> QuasarComputeKernel::get_processor_indices_for_binary(int binary_index) const {
    TT_ASSERT(
        0 <= binary_index && binary_index < static_cast<int>(this->trisc_binary_groups_.size()),
        "binary_index out of bounds");
    const auto& hal = MetalContext::instance(this->get_context_id()).hal();
    auto core_type = this->get_kernel_programmable_core_type();
    auto proc_class = this->get_kernel_processor_class();
    const auto& group = this->trisc_binary_groups_[static_cast<size_t>(binary_index)];
    std::vector<uint32_t> indices;
    indices.reserve(group.size());
    for (QuasarComputeProcessor p : group) {
        indices.push_back(hal.get_processor_index(core_type, proc_class, enchantum::to_underlying(p)));
    }
    return indices;
}

std::optional<KernelBuildPlan> QuasarComputeKernel::build_plan(
    BuildEnvManager& build_env_manager, const DeviceBuildEnv& device_env, const Hal& hal) const {
    const auto core_type = this->get_kernel_programmable_core_type();
    const uint32_t tensix_core_type = hal.get_programmable_core_type_index(core_type);
    const uint32_t compute_class_idx = enchantum::to_underlying(HalProcessorClassType::COMPUTE);
    const JitBuildStateSubset states =
        kernel_build_states_in(build_env_manager, device_env, tensix_core_type, compute_class_idx);

    // One compile/link per TRISC slot (UNPACK/MATH/PACK/ISOLATE_SFPU), shared across all NEOs using that slot.
    std::vector<const JitBuildState*> build_states;
    build_states.reserve(this->trisc_binary_groups_.size());
    for (const auto& group : this->trisc_binary_groups_) {
        build_states.push_back(&states[enchantum::to_underlying(group[0])]);
    }
    validate_rvv_opt_in(*this, std::ranges::any_of(this->trisc_binary_groups_, [&](const auto& group) {
        return hal.get_supports_rvv(core_type, HalProcessorClassType::COMPUTE, enchantum::to_underlying(group[0]));
    }));
    return KernelBuildPlan{
        .genfiles = KernelGenfiles::TriscsSrc,
        .grouping = KernelBuildGrouping::EachInTurn,
        .targets = std::move(build_states)};
}

void QuasarComputeKernel::read_binaries(IDevice* device, const std::string& binary_root) {
    TT_ASSERT(this->binaries_exist_on_disk(device, binary_root));
    std::vector<const ll_api::memory*> binaries;
    binaries.reserve(this->trisc_binary_groups_.size());
    const uint32_t tensix_core_type = MetalContext::instance(this->get_context_id())
                                          .hal()
                                          .get_programmable_core_type_index(this->get_kernel_programmable_core_type());
    const uint32_t compute_class_idx = enchantum::to_underlying(HalProcessorClassType::COMPUTE);
    BuildEnvManager& build_env_manager = build_env_manager_for(*device);
    // One loaded image per TRISC slot; link used is the canonical (first) processor in the slot's group.
    for (const auto& group : this->trisc_binary_groups_) {
        const int processor_id = static_cast<std::underlying_type_t<QuasarComputeProcessor>>(group[0]);
        auto load_type = MetalContext::instance(this->get_context_id())
                             .hal()
                             .get_jit_build_config(tensix_core_type, compute_class_idx, processor_id)
                             .memory_load;
        const auto binary_path = build_env_manager.get_kernel_binary_path(
            device->build_id(),
            tensix_core_type,
            compute_class_idx,
            processor_id,
            binary_root,
            this->kernel_full_name_);
        const ll_api::memory& binary_mem = llrt::get_risc_binary(binary_path, load_type);
        binaries.push_back(&binary_mem);
    }
    this->set_binaries(build_env_manager.get_device_build_env(device->build_id()).build_key(), std::move(binaries));
}

void QuasarComputeKernel::process_defines(
    const std::function<void(const std::string& define, const std::string& value)> callback) const {
    Kernel::process_defines(callback);
    // TODO: Need to add this define because kernels don't build on Quasar otherwise.
    // Since Quasar will only have one NOC, should we keep this define or update the kernel to not need this define?
    // If we keep this define here, is it hardcoded to DM_DEDICATED_NOC?
    callback("NOC_MODE", std::to_string(NOC_MODE::DM_DEDICATED_NOC));
    // Opts TRISC3 into the DFB producer and consumer code (dataflow_buffer_config.h); every other
    // kernel's TRISC3 image then carries no DFB ops, like math. Issue #69923.
    if (this->config_.uses_sfpu_pipeline_dfbs) {
        callback("DFB_SFPU_PIPELINE", "1");
    }
}

bool QuasarComputeKernel::configure(
    IDevice* device, const CoreCoord& logical_core, uint32_t base_address, const uint32_t offsets[]) const {
    TT_FATAL(
        is_on_logical_core(logical_core), "Cannot configure kernel because it is not on core {}", logical_core.str());
    auto& context = MetalContext::instance(extract_context_id(device));
    auto& env = MetalEnvAccessor(context.get_env()).impl();
    const ChipId device_id = device->id();
    const CoreCoord worker_core = device->worker_core_from_logical_core(logical_core);
    const std::vector<const ll_api::memory*>& binaries = this->binaries(device_build_env_for(*device).build_key());
    const uint32_t dm_count = context.hal().get_processor_types_count(
        HalProgrammableCoreType::TENSIX, enchantum::to_underlying(HalProcessorClassType::DM));
    for (size_t i = 0; i < this->trisc_binary_groups_.size(); ++i) {
        const QuasarComputeProcessor canonical = this->trisc_binary_groups_[i][0];
        llrt::write_binary_to_address(
            env,
            *binaries[i],
            device_id,
            worker_core,
            base_address + offsets[dm_count + static_cast<std::underlying_type_t<QuasarComputeProcessor>>(canonical)]);
    }

    return true;
}

std::string_view QuasarComputeKernel::get_compiler_opt_level() const {
    return enchantum::to_string(this->config_.opt_level);
}

std::string_view QuasarComputeKernel::get_linker_opt_level() const { return this->get_compiler_opt_level(); }

std::string QuasarComputeKernel::config_hash() const {
    // QuasarComputeProcessor values must be sorted to ensure consistent ordering for hash generation
    TT_ASSERT(std::is_sorted(compute_processors_.begin(), compute_processors_.end()));

    std::string unpack_mode_descriptor = "default";
    const auto& unpack_modes = config_.unpack_to_dest_mode;
    if (std::ranges::any_of(unpack_modes, [](auto v) { return v != UnpackToDestMode::Default; })) {
        unpack_mode_descriptor = fmt::format("{}", fmt::join(unpack_modes, "."));
    }

    std::string hash = fmt::format(
        "{}_{}_{}_{}_{}_{}_{}",
        fmt::join(compute_processors_, "_"),
        enchantum::to_string(config_.math_fidelity),
        config_.fp32_dest_acc_en,
        config_.math_approx_mode,
        config_.dst_full_sync_en,
        config_.bfp8_pack_precise,
        unpack_mode_descriptor);
    // Appended only when opted in, so hashes of kernels that don't use
    // the RVV knob are unchanged.
    if (config_.enable_trisc0_rvv) {
        hash += "_rvv";
    }
    // Changes what the TRISC3 image compiles, so the two shapes must not share a cached binary.
    if (config_.uses_sfpu_pipeline_dfbs) {
        hash += "_sfpupipe";
    }
    return hash;
}

uint8_t QuasarComputeKernel::expected_num_binaries() const {
    return static_cast<uint8_t>(this->trisc_binary_groups_.size());
}

void QuasarComputeKernel::set_build_options(JitBuildOptions& build_options) const {
    build_options.set_hlk_math_fidelity_all_cores(this->config_.math_fidelity);
    build_options.set_hlk_math_approx_mode_all_cores(this->config_.math_approx_mode);
    build_options.fp32_dest_acc_en = this->config_.fp32_dest_acc_en;
    build_options.dst_full_sync_en = this->config_.dst_full_sync_en;
    build_options.unpack_to_dest_mode = this->config_.unpack_to_dest_mode;
    build_options.bfp8_pack_precise = this->config_.bfp8_pack_precise;
}

}  // namespace experimental::quasar

}  // namespace tt::tt_metal
