// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/fmt.hpp>
#include "inspector.hpp"
#include "context/context_types.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/debug/inspector/data.hpp"
#include "impl/debug/inspector/rpc_server_generated.hpp"
#include "impl/program/program_impl.hpp"
#include <tt-metalium/observability/capture_hooks.hpp>
#include "jit_build/jit_build_options.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "distributed/mesh_workload_impl.hpp"
#include <tt-metalium/experimental/sockets/mesh_socket.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include "distributed/mesh_socket_utils.hpp"
#include "tt-metalium/workload/program.hpp"
#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <tt-metalium/experimental/inspector.hpp>
#include <internal/mesh_device.hpp>
#include "impl/kernels/kernel.hpp"

namespace tt::tt_metal {

namespace {
inspector::Data* get_inspector_data() {
    // TODO: we assume inspector only works on the silicon context
    // https://github.com/tenstorrent/tt-metal/issues/39745
    if (tt::tt_metal::MetalContext::instance_exists(DEFAULT_CONTEXT_ID)) {
        return tt::tt_metal::MetalContext::instance(DEFAULT_CONTEXT_ID).get_inspector_data();
    }
    return nullptr;
}
}  // namespace

// Inspector is not used on mock devices
bool Inspector::is_enabled() {
    if (tt::tt_metal::MetalContext::instance_exists(DEFAULT_CONTEXT_ID)) {
        auto& ctx = tt::tt_metal::MetalContext::instance(DEFAULT_CONTEXT_ID);
        if (ctx.get_cluster().get_target_device_type() == tt::TargetDevice::Mock) {
            return false;
        }
        return ctx.rtoptions().get_inspector_enabled();
    }
    return false;
}

std::unique_ptr<inspector::Data> Inspector::initialize(std::optional<int> rank, ContextId context_id) {
    if (!is_enabled()) {
        // Inspector is not enabled, skipping initialization.
        return nullptr;
    }
    try {
        auto* data = new inspector::Data(rank, context_id);

        return std::unique_ptr<inspector::Data>(data);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to initialize Inspector: {}", e.what());
        throw;
    }
}

void Inspector::serialize_rpc() {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        data->serialize_rpc();
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to serialize RPC: {}", e.what());
    }
}

void Inspector::program_created(const detail::ProgramImpl* program) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->programs_mutex);
        auto& program_data = data->programs_data[program->get_id()];
        program_data.program = program->weak_from_this();
        program_data.program_id = program->get_id();
        data->logger.log_program_created(program_data);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log program created: {}", e.what());
    }
}

void Inspector::program_destroyed(const detail::ProgramImpl* program) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->programs_mutex);
        auto& program_data = data->programs_data[program->get_id()];
        data->logger.log_program_destroyed(program_data);
        for (const auto& [kernel_id, _] : program_data.kernels) {
            data->kernel_id_to_program_id.erase(kernel_id);
        }
        data->programs_data.erase(program->get_id());
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log program destroyed: {}", e.what());
    }
}

void Inspector::program_compile_started(
    const detail::ProgramImpl* program, const IDevice* /*device*/, uint64_t /*build_key*/) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->programs_mutex);
        auto& program_data = data->programs_data[program->get_id()];
        program_data.compile_started_timestamp = std::chrono::high_resolution_clock::now();
        data->logger.log_program_compile_started(program_data);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log program destroyed: {}", e.what());
    }
}

void Inspector::program_compile_already_exists(
    const detail::ProgramImpl* program, const IDevice* /*device*/, uint64_t /*build_key*/) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->programs_mutex);
        auto& program_data = data->programs_data[program->get_id()];
        data->logger.log_program_compile_already_exists(program_data);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log program compile already exists: {}", e.what());
    }
}

void Inspector::program_kernel_compile_finished(
    const detail::ProgramImpl* program,
    const IDevice* device,
    const std::shared_ptr<Kernel>& kernel,
    const tt::tt_metal::JitBuildOptions& build_options,
    const std::string& binary_root) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::vector<std::string> processor_elf_paths;
        if (device != nullptr) {
            processor_elf_paths = kernel->elf_paths_by_processor_index(*device, binary_root);
        }
        std::lock_guard<std::mutex> lock(data->programs_mutex);
        auto& program_data = data->programs_data[program->get_id()];
        auto& kernel_data = program_data.kernels[kernel->get_watcher_kernel_id()];
        kernel_data.kernel = kernel;
        kernel_data.watcher_kernel_id = kernel->get_watcher_kernel_id();
        kernel_data.name = kernel->name();
        kernel_data.path = build_options.path;
        if (!processor_elf_paths.empty()) {
            if (data->kernel_path_collection_enabled) {
                std::lock_guard<std::mutex> path_lock(data->kernel_path_mutex);
                data->kernel_id_to_processor_elf_paths[kernel->get_watcher_kernel_id()] = processor_elf_paths;
            }
            kernel_data.processor_elf_paths = std::move(processor_elf_paths);
        }
        kernel_data.source = kernel->kernel_source().source_;
        data->kernel_id_to_program_id[kernel->get_watcher_kernel_id()] = program->get_id();
        data->logger.log_program_kernel_compile_finished(program_data, kernel_data);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log program kernel compile finished: {}", e.what());
    }
}

void Inspector::program_compile_finished(
    const detail::ProgramImpl* program, const IDevice* /*device*/, uint64_t /*build_key*/) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->programs_mutex);
        auto& program_data = data->programs_data[program->get_id()];
        program_data.compile_finished_timestamp = std::chrono::high_resolution_clock::now();
        program_data.semaphores = program->semaphores();
        data->logger.log_program_compile_finished(program_data);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log program compile finished: {}", e.what());
    }
}

void Inspector::program_set_binary_status(
    const detail::ProgramImpl* program, std::size_t device_id, ProgramBinaryStatus status) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->programs_mutex);
        auto& program_data = data->programs_data[program->get_id()];
        program_data.binary_status_per_device[device_id] = status;
        data->logger.log_program_binary_status_change(program_data, device_id, status);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log program binary status change: {}", e.what());
    }
}

void Inspector::mesh_device_created(
    const distributed::MeshDeviceImpl* mesh_device, std::optional<int> parent_mesh_id) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->mesh_devices_mutex);
        auto& mesh_device_data = data->mesh_devices_data[mesh_device->id()];
        mesh_device_data.mesh_device = mesh_device;
        mesh_device_data.mesh_id = mesh_device->id();
        mesh_device_data.parent_mesh_id = parent_mesh_id;
        data->logger.log_mesh_device_created(mesh_device_data);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log mesh device created: {}", e.what());
    }
}

void Inspector::mesh_device_destroyed(const distributed::MeshDeviceImpl* mesh_device) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->mesh_devices_mutex);
        auto& mesh_device_data = data->mesh_devices_data[mesh_device->id()];
        data->logger.log_mesh_device_destroyed(mesh_device_data);
        data->mesh_devices_data.erase(mesh_device->id());
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log mesh device destroyed: {}", e.what());
    }
}

void Inspector::mesh_device_initialized(const distributed::MeshDeviceImpl* mesh_device) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->mesh_devices_mutex);
        auto& mesh_device_data = data->mesh_devices_data[mesh_device->id()];
        mesh_device_data.initialized = true;
        data->logger.log_mesh_device_initialized(mesh_device_data);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log mesh device initialized: {}", e.what());
    }
}

void Inspector::mesh_buffer_allocated(const distributed::MeshBuffer* mesh_buffer) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        if (data->mesh_buffer_logging_enabled) {
            data->logger.log_mesh_buffer_allocated(mesh_buffer);
        }
        std::lock_guard<std::mutex> lock(data->mesh_buffers_mutex);
        data->mesh_buffers_data.insert(mesh_buffer);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log mesh buffer allocated: {}", e.what());
    }
}

void Inspector::mesh_buffer_deallocated(const distributed::MeshBuffer* mesh_buffer) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        return;
    }
    try {
        if (data->mesh_buffer_logging_enabled) {
            data->logger.log_mesh_buffer_deallocated(mesh_buffer);
        }
        std::optional<inspector::MeshSocketData> destroyed_socket;
        {
            std::lock_guard<std::mutex> lock(data->mesh_buffers_mutex);
            data->mesh_buffers_data.erase(mesh_buffer);
            data->global_semaphores_data.erase(mesh_buffer);
            if (auto it = data->mesh_sockets_data.find(mesh_buffer); it != data->mesh_sockets_data.end()) {
                destroyed_socket = std::move(it->second);
                data->mesh_sockets_data.erase(it);
            }
        }
        if (destroyed_socket.has_value() && data->mesh_socket_logging_enabled) {
            data->logger.log_mesh_socket_destroyed(mesh_buffer, *destroyed_socket);
        }
        if (data->tensors_readable) {
            // A tensor made in a new MeshBuffer here later is not a view of the tensors made in this one.
            std::lock_guard<std::mutex> lock(data->first_tensor_in_memory_mutex);
            data->first_tensor_in_memory.erase(mesh_buffer);
        }
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log mesh buffer deallocated: {}", e.what());
    }
}

void Inspector::mesh_socket_created(const distributed::MeshSocket* socket) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        return;
    }
    try {
        auto* mesh_device = socket->get_mesh_device();
        const distributed::SocketSenderSize sender_size(
            mesh_device->impl().metal_env().get_hal().get_alignment(HalMemType::L1));
        auto config_buffer = socket->get_config_buffer();
        const bool is_sender = socket->get_socket_endpoint_type() == distributed::SocketEndpoint::SENDER;

        inspector::MeshSocketData socket_data;
        socket_data.is_sender = is_sender;
        socket_data.fifo_size = socket->get_config().socket_mem_config.fifo_size;
        socket_data.bytes_acked_offset_bytes = sender_size.md_size_bytes;
        socket_data.bytes_acked_stride_bytes = sender_size.ack_size_bytes;

        const auto local_ep = socket->get_socket_endpoint_type();
        const auto peer_ep = is_sender ? distributed::SocketEndpoint::RECEIVER : distributed::SocketEndpoint::SENDER;
        // One entry per local core; a sender core feeding several downstreams collects several peers.
        std::map<std::tuple<uint32_t, uint32_t, uint32_t>, inspector::MeshSocketLocalCoreData> by_core;
        for (const auto& conn : socket->get_config().socket_connection_config) {
            const auto& local_core = is_sender ? conn.sender_core : conn.receiver_core;
            if (!mesh_device->is_local(local_core.device_coord)) {
                continue;  // Another rank owns this core and reports it itself.
            }
            auto* local_device = internal::get_device(*mesh_device, local_core.device_coord);
            if (local_device == nullptr) {
                continue;
            }
            const auto& peer_core = is_sender ? conn.receiver_core : conn.sender_core;
            auto local_node = socket->get_fabric_node_id(local_ep, local_core.device_coord);
            auto peer_node = socket->get_fabric_node_id(peer_ep, peer_core.device_coord);

            // One mesh id per side, so every connection agrees.
            socket_data.local_mesh_id = *local_node.mesh_id;
            socket_data.peer_mesh_id = *peer_node.mesh_id;

            const auto core_key = std::tuple(
                static_cast<uint32_t>(local_device->id()),
                static_cast<uint32_t>(local_core.core_coord.x),
                static_cast<uint32_t>(local_core.core_coord.y));
            // Every connection on this core agrees on these.
            auto& core_data = by_core[core_key];
            core_data.chip_id = local_device->id();
            core_data.core.core_x = local_core.core_coord.x;
            core_data.core.core_y = local_core.core_coord.y;
            core_data.core.fabric_chip_id = local_node.chip_id;
            auto& peer = core_data.peers.emplace_back();
            peer.fabric_chip_id = peer_node.chip_id;
            peer.core_x = peer_core.core_coord.x;
            peer.core_y = peer_core.core_coord.y;
        }
        if (by_core.empty()) {
            return;  // this rank owns no core of this socket
        }
        // address() is 0 for per-core buffers, so resolve the per-core addresses here, on the rank that owns the core.
        socket_data.config_buffer_address = socket->get_config_buffer_address();
        if (!is_sender) {
            const auto& data_buffer = *socket->get_data_buffer();
            const auto& receiver_core = socket->get_config().socket_connection_config.front().receiver_core;
            socket_data.data_buffer_address =
                socket->get_config().socket_mem_config.per_core_allocation
                    ? experimental::per_core_allocation::get_per_core_address(
                          data_buffer, receiver_core.device_coord, receiver_core.core_coord)
                    : data_buffer.address();
        }
        socket_data.local_cores.reserve(by_core.size());
        for (auto& [key, core_data] : by_core) {
            socket_data.local_cores.push_back(std::move(core_data));
        }
        if (data->mesh_socket_logging_enabled) {
            data->logger.log_mesh_socket_created(config_buffer.get(), socket_data);
        }
        std::lock_guard<std::mutex> lock(data->mesh_buffers_mutex);
        data->mesh_sockets_data.insert_or_assign(config_buffer.get(), std::move(socket_data));
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log mesh socket created: {}", e.what());
    }
}

void Inspector::host_socket_created(
    const distributed::MeshBuffer* config_buffer,
    const distributed::MeshCoreCoord& core,
    bool is_sender,
    uint32_t fifo_size,
    uint64_t data_buffer_address) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        return;
    }
    try {
        auto* mesh_device = config_buffer->device();
        auto* device = internal::get_device(*mesh_device, core.device_coord);
        if (device == nullptr) {
            return;
        }
        const distributed::SocketSenderSize sender_size(
            mesh_device->impl().metal_env().get_hal().get_alignment(HalMemType::L1));
        const auto node = mesh_device->get_fabric_node_id(core.device_coord);

        // The peer is the host, so there are no peer cores and no peer mesh id.
        inspector::MeshSocketData socket_data;
        socket_data.is_sender = is_sender;
        socket_data.peer_is_host = true;
        socket_data.config_buffer_address = config_buffer->address();
        socket_data.data_buffer_address = data_buffer_address;
        socket_data.fifo_size = fifo_size;
        socket_data.bytes_acked_offset_bytes = sender_size.md_size_bytes;
        socket_data.bytes_acked_stride_bytes = sender_size.ack_size_bytes;
        socket_data.local_mesh_id = *node.mesh_id;
        auto& core_data = socket_data.local_cores.emplace_back();
        core_data.chip_id = device->id();
        core_data.core.core_x = core.core_coord.x;
        core_data.core.core_y = core.core_coord.y;
        core_data.core.fabric_chip_id = node.chip_id;

        if (data->mesh_socket_logging_enabled) {
            data->logger.log_mesh_socket_created(config_buffer, socket_data);
        }
        std::lock_guard<std::mutex> lock(data->mesh_buffers_mutex);
        data->mesh_sockets_data.insert_or_assign(config_buffer, std::move(socket_data));
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log host socket created: {}", e.what());
    }
}

void Inspector::global_semaphore_created(const distributed::MeshBuffer* buffer, const CoreRangeSet& cores) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        return;
    }
    try {
        inspector::GlobalSemaphoreData semaphore_data;
        semaphore_data.address = buffer->address();
        semaphore_data.cores = cores;
        for (const auto* device : buffer->device()->impl().get_devices()) {
            semaphore_data.chip_ids.push_back(device->id());
        }
        std::lock_guard<std::mutex> lock(data->mesh_buffers_mutex);
        data->global_semaphores_data.insert_or_assign(buffer, std::move(semaphore_data));
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log global semaphore created: {}", e.what());
    }
}

void Inspector::global_semaphore_reset(const distributed::MeshBuffer* buffer, uint32_t value) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->mesh_buffers_mutex);
        if (auto it = data->global_semaphores_data.find(buffer); it != data->global_semaphores_data.end()) {
            it->second.reset_value = value;
        }
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log global semaphore reset: {}", e.what());
    }
}

namespace {
std::atomic<experimental::inspector::TensorLookup> tensor_lookup{nullptr};
}  // namespace

void Inspector::set_tensor_lookup(experimental::inspector::TensorLookup lookup) noexcept { tensor_lookup = lookup; }

experimental::inspector::TensorLookup Inspector::get_tensor_lookup() noexcept { return tensor_lookup.load(); }

bool Inspector::tensor_created(
    const void* key, uint64_t tensor_id, int mesh_id, const distributed::MeshBuffer* memory) noexcept {
    if (!is_enabled()) {
        return false;
    }
    auto* data = get_inspector_data();
    if (!data || !data->tensors_readable) {
        return false;
    }
    try {
        std::optional<uint64_t> view_of;
        if (memory != nullptr) {
            // E.g. 13 = an op's result, 14 = 13 reshaped: 14 is a view of 13.
            std::lock_guard<std::mutex> memory_lock(data->first_tensor_in_memory_mutex);
            const auto [first, inserted] = data->first_tensor_in_memory.try_emplace(memory, tensor_id);
            if (!inserted && first->second != tensor_id) {
                view_of = first->second;
            }
        }
        const auto lock = data->lock_tensors_for_ttnn();
        data->live_tensors_data.insert_or_assign(
            key, inspector::LiveTensorData{.tensor_id = tensor_id, .mesh_id = mesh_id, .view_of = view_of});
        data->max_recorded_tensor_id = std::max(data->max_recorded_tensor_id.value_or(0), tensor_id);
        return true;
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to record tensor {}: {}", tensor_id, e.what());
        return false;
    }
}

void Inspector::tensor_destroyed(const void* key) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data || !data->tensors_readable) {
        return;
    }
    try {
        const auto lock = data->lock_tensors_for_ttnn();
        data->live_tensors_data.erase(key);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to drop tensor: {}", e.what());
    }
}

std::optional<inspector::RecordedOperationTensors> Inspector::recorded_operation_tensors(
    const std::vector<const void*>& keys) noexcept {
    if (!is_enabled()) {
        return std::nullopt;
    }
    auto* data = get_inspector_data();
    if (!data || !data->tensors_readable) {
        return std::nullopt;
    }
    try {
        const auto lock = data->lock_tensors_for_ttnn();
        if (!data->max_recorded_tensor_id.has_value()) {
            return std::nullopt;
        }
        inspector::RecordedOperationTensors recorded{.tensor_id_counter = *data->max_recorded_tensor_id + 1};
        for (const void* key : keys) {
            const auto it = key != nullptr ? data->live_tensors_data.find(key) : data->live_tensors_data.end();
            if (it == data->live_tensors_data.end()) {
                recorded.tensor_ids.emplace_back();
                continue;
            }
            recorded.tensor_ids.emplace_back(it->second.tensor_id);
            if (recorded.mesh_id < 0) {
                recorded.mesh_id = it->second.mesh_id;
            }
        }
        return recorded;
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to find an operation's tensors: {}", e.what());
        return std::nullopt;
    }
}

void Inspector::programs_launched(
    const std::vector<uint64_t>& program_ids, uint64_t runtime_id, uint64_t tensor_id_counter, int mesh_id) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data || !data->tensors_readable) {
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->programs_mutex);
        for (const uint64_t program_id : program_ids) {
            auto it = data->programs_data.find(program_id);
            if (it == data->programs_data.end()) {
                continue;
            }
            auto& program_data = it->second;
            program_data.last_tensor_id_counter = tensor_id_counter;
            program_data.last_runtime_id = runtime_id;
            program_data.last_mesh_id = mesh_id;
        }
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to record the launch of operation {}: {}", runtime_id, e.what());
    }
}

void Inspector::emit_debug_entry(
    const distributed::MeshWorkloadImpl* mesh_workload,
    uint64_t runtime_id,
    std::string_view operation_name,
    std::vector<inspector::OperationTensorData> tensors,
    std::optional<distributed::MeshTraceId> trace_id,
    std::optional<uint64_t> tensor_id_counter) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        if (trace_id.has_value()) {
            // Trace-capture path: route into the per-trace bucket so the entry survives until release_trace.
            std::lock_guard<std::mutex> lock(data->trace_runtime_entries_mutex);
            auto& bucket = data->trace_runtime_entries[*trace_id];
            auto& slot = bucket.emplace_back();
            slot.workload_id = mesh_workload->get_id();
            slot.runtime_id = runtime_id;
            slot.operation_name = operation_name;
            slot.tensors = std::move(tensors);
            slot.trace_id = trace_id;
            slot.tensor_id_counter = tensor_id_counter;
            if (data->runtime_entries_logging_enabled) {
                data->logger.log_runtime_entry(slot);
            }
        } else {
            std::lock_guard<std::mutex> lock(data->runtime_entries_mutex);
            auto pos = data->runtime_entries_write_pos;
            auto& slot = data->runtime_entries[pos % inspector::Data::kRuntimeEntriesCapacity];
            slot.workload_id = mesh_workload->get_id();
            slot.runtime_id = runtime_id;
            slot.operation_name = operation_name;
            slot.tensors = std::move(tensors);
            slot.trace_id.reset();
            slot.tensor_id_counter = tensor_id_counter;
            if (pos == 2 * inspector::Data::kRuntimeEntriesCapacity) {
                data->runtime_entries_write_pos = inspector::Data::kRuntimeEntriesCapacity + 1;
            } else {
                data->runtime_entries_write_pos++;
            }
            if (data->runtime_entries_logging_enabled) {
                data->logger.log_runtime_entry(slot);
            }
        }
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to emit debug entry: {}", e.what());
    }
}

void Inspector::release_trace(distributed::MeshTraceId trace_id) noexcept {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->trace_runtime_entries_mutex);
        data->trace_runtime_entries.erase(trace_id);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to release trace runtime entries: {}", e.what());
    }
}

// Set dispatch core info
void Inspector::set_dispatch_core_info(
    const tt_cxy_pair& virtual_core,
    const tt::tt_metal::DispatchWorkerType& type,
    const uint8_t cq_id,
    const ChipId device_id,
    const ChipId servicing_device_id) {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->dispatch_core_info_mutex);
        data->dispatch_core_info[virtual_core] = {type, device_id, servicing_device_id, cq_id};
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log dispatch core info: {}", e.what());
    }
}

// Set dispatch_s core info
void Inspector::set_dispatch_s_core_info(
    const tt_cxy_pair& virtual_core,
    const tt::tt_metal::DispatchWorkerType& type,
    const uint8_t cq_id,
    const ChipId device_id,
    const ChipId servicing_device_id) {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->dispatch_s_core_info_mutex);
        data->dispatch_s_core_info[virtual_core] = {type, device_id, servicing_device_id, cq_id};
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log dispatch_s core info: {}", e.what());
    }
}

// Set prefetcher core info
void Inspector::set_prefetcher_core_info(
    const tt_cxy_pair& virtual_core,
    const tt::tt_metal::DispatchWorkerType& type,
    const uint8_t cq_id,
    const ChipId device_id,
    const ChipId servicing_device_id) {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::lock_guard<std::mutex> lock(data->prefetcher_core_info_mutex);
        data->prefetcher_core_info[virtual_core] = {type, device_id, servicing_device_id, cq_id};
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to log prefetcher core info: {}", e.what());
    }
}

// Clear dispatch core info to clear stale entries
// Used in MetalContext::teardown() to clear stale entries
void Inspector::clear_all_core_info() {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        std::scoped_lock locks(
            data->dispatch_core_info_mutex, data->dispatch_s_core_info_mutex, data->prefetcher_core_info_mutex);
        data->dispatch_core_info.clear();
        data->dispatch_s_core_info.clear();
        data->prefetcher_core_info.clear();
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to clear all core infos: {}", e.what());
    }
}

inspector::RpcServer& Inspector::get_rpc_server() {
    if (is_enabled()) {
        try {
            auto* data = get_inspector_data();
            if (data) {
                return data->get_rpc_server();
            }
        } catch (const std::exception& e) {
            TT_INSPECTOR_LOG("Failed to get RPC server: {}", e.what());
        }
    }
    static inspector::RpcServer empty_rpc_server;
    return empty_rpc_server;
}

void Inspector::set_build_env_fw_compile_hash(const uint64_t fw_compile_hash) {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        data->fw_compile_hash.store(fw_compile_hash, std::memory_order_release);
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to set FW compile hash: {}", e.what());
    }
}

void Inspector::enable_kernel_path_collection() {
    if (!is_enabled()) {
        return;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize, no need to print failure message again.
        return;
    }
    try {
        data->kernel_path_collection_enabled = true;
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG("Failed to enable kernel path collection: {}", e.what());
    }
}

std::string Inspector::get_kernel_elf_path(int watcher_kernel_id, uint32_t processor_index) {
    std::string elf_path;

    if (!is_enabled()) {
        return elf_path;
    }
    auto* data = get_inspector_data();
    if (!data) {
        // Inspector failed to initialize.
        return elf_path;
    }
    try {
        std::lock_guard<std::mutex> lock(data->kernel_path_mutex);
        auto kernel_it = data->kernel_id_to_processor_elf_paths.find(watcher_kernel_id);
        if (kernel_it != data->kernel_id_to_processor_elf_paths.end() && processor_index < kernel_it->second.size()) {
            elf_path = kernel_it->second[processor_index];
        }
    } catch (const std::exception& e) {
        TT_INSPECTOR_LOG(
            "Failed to get ELF path for watcher kernel ID {} processor index {}: {}",
            watcher_kernel_id,
            processor_index,
            e.what());
    }
    return elf_path;
}

namespace experimental::inspector {

bool IsEnabled() { return Inspector::is_enabled(); }

bool ShouldCaptureTensorSpecs() {
    return tt::tt_metal::MetalContext::instance().rtoptions().get_inspector_capture_tensor_specs();
}

std::optional<tt::tt_metal::distributed::MeshTraceId> GetCurrentMeshTraceId(
    tt::tt_metal::distributed::MeshCommandQueue& mesh_cq) {
    // MeshCommandQueue::trace_id() is only supported in fast dispatch and would throw otherwise.
    if (!mesh_cq.device()->impl().metal_env().get_rtoptions().get_fast_dispatch()) {
        return std::nullopt;
    }
    return mesh_cq.trace_id();
}

std::optional<tt::tt_metal::distributed::MeshTraceId> GetCurrentMeshTraceId(
    tt::tt_metal::distributed::MeshDevice* mesh_device, uint8_t cq_id) {
    // The queue is only looked up with fast dispatch (trace_id() is not supported otherwise).
    if (!tt::tt_metal::MetalContext::instance().rtoptions().get_fast_dispatch()) {
        return std::nullopt;
    }
    return GetCurrentMeshTraceId(mesh_device->mesh_command_queue(cq_id));
}

void EmitMeshWorkloadDebugEntry(
    tt::tt_metal::distributed::MeshWorkload& workload,
    uint64_t runtime_id,
    std::string_view operation_name,
    std::vector<OperationTensor> tensors,
    std::optional<tt::tt_metal::distributed::MeshTraceId> trace_id) {
    // The ids the tensors were made with, as recorded: a new id ttnn gives one later is not used.
    std::vector<const void*> keys;
    keys.reserve(tensors.size());
    for (const auto& tensor : tensors) {
        keys.push_back(tensor.key);
    }
    const auto recorded = tt::tt_metal::Inspector::recorded_operation_tensors(keys);
    if (recorded.has_value()) {
        for (size_t i = 0; i < tensors.size(); i++) {
            tensors[i].tensor_id = recorded->tensor_ids[i].value_or(tensors[i].tensor_id);
        }
    }
    // Not when nothing is dispatched, as under a NO_DISPATCH graph capture, which ttnn asks the same way: the kernels'
    // args are not set then. Nor when no tensor tells the MeshDevice.
    bool dispatched = true;
    std::vector<uint64_t> program_ids;
    for (auto& [range, program] : workload.impl().get_programs()) {
        dispatched = dispatched && !tt::tt_metal::GraphTracker::instance().hook_program(&program);
        program_ids.push_back(program.impl().get_id());
    }
    std::optional<uint64_t> tensor_id_counter;
    if (recorded.has_value() && recorded->mesh_id >= 0 && dispatched) {
        tensor_id_counter = recorded->tensor_id_counter;
        tt::tt_metal::Inspector::programs_launched(program_ids, runtime_id, *tensor_id_counter, recorded->mesh_id);
    }
    // An op's arguments can hold the output it returns (a preallocated output, or generic_op's io_tensors).
    // That buffer is listed once, as an output.
    std::vector<const tt::tt_metal::distributed::MeshBuffer*> output_buffers;
    for (const auto& tensor : tensors) {
        if (tensor.is_output && tensor.mesh_buffer != nullptr) {
            output_buffers.push_back(tensor.mesh_buffer);
        }
    }
    std::vector<tt::tt_metal::inspector::OperationTensorData> tensor_data;
    tensor_data.reserve(tensors.size());
    uint32_t inputs = 0;
    uint32_t outputs = 0;
    for (auto& tensor : tensors) {
        // Counted even when left out, so the others keep their place among the op's arguments.
        const uint32_t position = tensor.is_output ? outputs++ : inputs++;
        if (!tensor.is_output && tensor.mesh_buffer != nullptr &&
            std::ranges::find(output_buffers, tensor.mesh_buffer) != output_buffers.end()) {
            continue;
        }
        auto& data = tensor_data.emplace_back(tt::tt_metal::inspector::OperationTensorData{
            .tensor_id = tensor.tensor_id,
            .spec = std::move(tensor.spec),
            .is_output = tensor.is_output,
            .position = position});
        if (tensor.mesh_buffer != nullptr && tensor.mesh_buffer->is_allocated()) {
            data.per_core = tt::tt_metal::experimental::per_core_allocation::is_per_core_allocation(
                tensor.mesh_buffer->device_local_config().sharding_args);
            // Address 0: no device memory, as under graph capture.
            if (!data.per_core && tensor.mesh_buffer->address() != 0) {
                data.address = tensor.mesh_buffer->address();
            }
            data.size = tensor.mesh_buffer->device_local_size();
        }
    }
    tt::tt_metal::Inspector::emit_debug_entry(
        &workload.impl(), runtime_id, operation_name, std::move(tensor_data), trace_id, tensor_id_counter);
}

void ReleaseTraceDebugEntries(tt::tt_metal::distributed::MeshTraceId trace_id) {
    tt::tt_metal::Inspector::release_trace(trace_id);
}

void SetTensorLookup(TensorLookup lookup) { tt::tt_metal::Inspector::set_tensor_lookup(lookup); }

bool TensorCreated(
    const void* key, std::uint64_t tensor_id, int mesh_id, const tt::tt_metal::distributed::MeshBuffer* memory) {
    return tt::tt_metal::Inspector::tensor_created(key, tensor_id, mesh_id, memory);
}

void TensorDestroyed(const void* key) { tt::tt_metal::Inspector::tensor_destroyed(key); }

}  // namespace experimental::inspector

}  // namespace tt::tt_metal
