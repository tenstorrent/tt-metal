// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "auto_context.hpp"

#include <yaml-cpp/yaml.h>

#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "core/distributed/distributed.hpp"
#include "core/tt_profiler.hpp"
#include "ttnn_fixed/distributed/tt_metal.hpp"

namespace ttml::autograd {

std::mt19937& AutoContext::get_generator() {
    return m_generator;
}

void AutoContext::set_generator(const std::mt19937& generator) {
    m_generator = generator;
}

std::string AutoContext::get_generator_state() const {
    std::ostringstream oss;
    oss << m_generator;  // mt19937's stream operator emits its full internal state (624 words + position)
    return oss.str();
}

void AutoContext::set_generator_state(const std::string& state) {
    std::istringstream iss(state);
    iss >> m_generator;
    if (iss.fail()) {
        throw std::runtime_error("Failed to deserialize RNG generator state.");
    }
}

void AutoContext::set_seed(uint32_t seed) {
    m_seed = seed;
    m_generator = std::mt19937(m_seed);
}

uint32_t AutoContext::get_seed() const {
    return m_seed;
}

AutoContext& AutoContext::get_instance() {
    static ttsl::Indestructible<AutoContext> instance{};
    return instance.get();
}
std::optional<NodeId> AutoContext::add_backward_node(GradFunction&& grad_function, std::span<NodeId> links) {
    if (m_grads_mode == GradMode::DISABLED) {
        return std::nullopt;
    }
    return m_graph.add_node(std::move(grad_function), links);
}
void AutoContext::set_gradient_mode(GradMode mode) {
    m_grads_mode = mode;
}
GradMode AutoContext::get_gradient_mode() const {
    return m_grads_mode;
}

void AutoContext::enter_backward() {
    ++m_backward_depth;
}

void AutoContext::exit_backward() {
    TT_FATAL(m_backward_depth > 0U, "AutoContext::exit_backward called without a matching enter_backward");
    --m_backward_depth;
}

bool AutoContext::is_backward_in_progress() const {
    return m_backward_depth > 0U;
}

void AutoContext::reset_graph() {
    m_graph.reset();
}

void AutoContext::open_device(
    const tt::tt_metal::distributed::MeshShape& mesh_shape,
    const std::vector<int>& device_ids,
    std::size_t num_command_queues) {
    if (m_device) {
        throw std::runtime_error("open_device was called after the device was created.");
    }
    m_mesh_shape = mesh_shape;
    m_device = std::make_unique<core::MeshDevice>(m_mesh_shape, device_ids, num_command_queues);
}

void AutoContext::close_profiler() {
    m_profiler = nullptr;
}

void AutoContext::close_device() {
    // The CCL semaphores are L1 buffers of the mesh being closed; the next mesh allocates its own, and a set kept
    // from this one would point at addresses the next mesh hands out to other buffers.
    m_ccl_resources.clear();
    // The intra-mesh sockets hold buffers of the mesh being closed too.
    if (m_socket_manager) {
        m_socket_manager->clear_intra_mesh_sockets();
    }
    m_device_constants.clear();
    // Its axes and sizes were derived from the mesh being closed.
    m_parallelism_context.reset();
    m_gradient_reduce_dtype = std::nullopt;
    // Destroying the split unloads it. The destructor doesn't throw, so closing always finishes.
    m_sub_device_split = nullptr;
    m_device = nullptr;
    // Drop the process-global fabric config that open_device_mesh may have
    // installed via enable_fabric(). Without this, fabric stays armed for
    // the remainder of the process and any subsequent default 1x1 open on a
    // host where mmio_chip_ids().size() != all_chip_ids().size() trips the
    // "Fabric is being used but Device i is not active" check in
    // tt_metal/impl/device/device_manager.cpp. Going TO DISABLED while no
    // devices are open is explicitly supported (see metal_env.cpp).
    ttnn_fixed::distributed::disable_fabric();
}

ttnn::distributed::MeshDevice& AutoContext::get_device() {
    if (!m_device) {
        open_device();
    }

    return m_device->get_device();
}

[[nodiscard]] std::shared_ptr<ttnn::distributed::MeshDevice> AutoContext::get_device_ptr() {
    if (!m_device) {
        open_device();
    }

    return m_device->get_device_ptr();
}

AutoContext::AutoContext() : m_generator(m_seed) {
}

tt::tt_metal::distributed::MeshShape AutoContext::get_mesh_shape() const {
    return m_mesh_shape;
}

std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext> AutoContext::get_distributed_context() const {
    // The current world, whether this AutoContext or ttnn.init_distributed_context() initialized it.
    using tt::tt_metal::distributed::multihost::DistributedContext;
    if (!DistributedContext::is_initialized()) {
        throw std::runtime_error(
            "the distributed context is not initialized: call ttnn.init_distributed_context() or "
            "AutoContext.get_instance().initialize_distributed_context() first");
    }
    return DistributedContext::get_current_world();
}

void AutoContext::initialize_distributed_context(int argc, char** argv) {
    if (m_initialized_distributed_context) {
        throw std::runtime_error("MPIContext is already initialized.");
    }

    tt::tt_metal::distributed::multihost::DistributedContext::create(argc, argv);
    m_initialized_distributed_context = true;
}

bool AutoContext::is_distributed_context_initialized() const {
    return tt::tt_metal::distributed::multihost::DistributedContext::is_initialized();
}

core::TTProfiler& AutoContext::get_profiler() {
    if (!m_profiler) {
        m_profiler = std::make_unique<core::TTProfiler>();
    }
    return *m_profiler;
}

void AutoContext::load_sub_devices(
    std::vector<tt::tt_metal::CoreRangeSet> cores, core::SubDeviceOrdering ordering, core::SubDeviceQueues queues) {
    if (!m_device) {
        throw std::runtime_error("load_sub_devices needs an open device.");
    }
    if (m_sub_device_split) {
        throw std::runtime_error("A sub-device split is already loaded. Unload it first.");
    }
    // The split's constructor is private to AutoContext, so make_unique can't reach it.
    m_sub_device_split.reset(new core::SubDeviceSplit(m_device->get_device(), std::move(cores), ordering, queues));
}

void AutoContext::unload_sub_devices() {
    if (!m_sub_device_split) {
        return;
    }
    m_sub_device_split->check_unloadable();
    // A split that fails to unload stays loaded in Metal, so AutoContext keeps it, and the call can be retried.
    m_sub_device_split->unload();
    m_sub_device_split = nullptr;
}

core::SubDeviceSplit* AutoContext::get_sub_device_split() {
    return m_sub_device_split.get();
}

[[nodiscard]] core::distributed::CCLResources& AutoContext::get_ccl_resources(std::optional<uint32_t> cluster_axis) {
    return m_ccl_resources.try_emplace(cluster_axis).first->second;
}

[[nodiscard]] const ttnn::Tensor& AutoContext::get_device_constant(
    const std::string& key, const std::function<ttnn::Tensor()>& make) {
    auto it = m_device_constants.find(key);
    if (it == m_device_constants.end()) {
        it = m_device_constants.emplace(key, make()).first;
    }
    return it->second;
}

void AutoContext::initialize_socket_manager(ttnn::distributed::SocketType socket_type) {
    m_socket_manager = std::make_unique<core::distributed::SocketManager>(socket_type);
}

[[nodiscard]] core::distributed::SocketManager& AutoContext::get_socket_manager() {
    if (!m_socket_manager) {
        throw std::runtime_error("SocketManager is not initialized. Do not forget to call initialize_socket_manager.");
    }
    return *m_socket_manager;
}

ParallelismContext::ParallelismContext(
    const ttnn::distributed::MeshDevice& mesh_device, const DistributedConfig& config) :
    m_cp_config(config.cp.value_or(ContextParallelConfig{})) {
    const bool enable_ddp = config.enable_ddp;
    const bool enable_tp = config.enable_tp;
    const bool enable_cp = config.cp.has_value();
    const uint32_t num_enabled_parallelisms =
        (uint32_t)enable_ddp + (uint32_t)enable_cp + (uint32_t)enable_tp;
    const auto& mesh_shape = mesh_device.shape();

    // Check if this is a line topology (one dimension is 1, e.g., [1, 32] or [32, 1])
    // For line topologies, only one parallelism type can be enabled
    const bool is_line_topology = mesh_shape.is_line_topology();

    if (is_line_topology) {
        TT_FATAL(
            num_enabled_parallelisms == 1,
            "For line mesh topology (shape {}), exactly one parallelism type must be enabled. "
            "Got: ddp={}, tp={}, cp={}",
            mesh_shape,
            enable_ddp,
            enable_tp,
            enable_cp);

        // Find the non-trivial axis (the one with size > 1)
        uint32_t active_axis = 0;
        for (uint32_t i = 0; i < mesh_shape.dims(); ++i) {
            if (mesh_shape[i] > 1) {
                active_axis = i;
                break;
            }
        }

        // Assign the single enabled parallelism to the active axis
        if (enable_ddp) {
            m_ddp_axis = active_axis;
            m_num_ddp_devices = mesh_shape[active_axis];
        } else if (enable_cp) {
            m_cp_axis = active_axis;
            m_num_cp_devices = mesh_shape[active_axis];
        } else if (enable_tp) {
            m_tp_axis = active_axis;
            m_num_tp_devices = mesh_shape[active_axis];
        }
    } else {
        // For 2D meshes (both dimensions > 1), number of parallelisms must match mesh dimensions
        TT_FATAL(
            num_enabled_parallelisms == mesh_shape.dims(),
            "For 2D mesh (shape {}), number of enabled parallelization axes ({}) must equal mesh dimensions ({}).",
            mesh_shape,
            num_enabled_parallelisms,
            mesh_shape.dims());

        // Axis assignment order: DP -> CP -> TP
        uint32_t axis = 0;
        if (enable_ddp && mesh_shape[axis] > 1U) {
            m_ddp_axis = axis++;
            m_num_ddp_devices = mesh_shape[m_ddp_axis.value()];
        }
        if (enable_cp && mesh_shape[axis] > 1U) {
            m_cp_axis = axis++;
            m_num_cp_devices = mesh_shape[m_cp_axis.value()];
        }
        if (enable_tp && mesh_shape[axis] > 1U) {
            m_tp_axis = axis++;
            m_num_tp_devices = mesh_shape[m_tp_axis.value()];
        }
    }

    // ring_shift pairs even and odd devices, so CP needs an even ring of at least 2. Check it at setup rather than
    // at the first ring step.
    if (m_cp_axis.has_value()) {
        TT_FATAL(
            m_num_cp_devices >= 2U && m_num_cp_devices % 2U == 0U,
            "Context parallelism needs an even CP axis of at least 2 devices (mesh shape {}, CP axis {} has {})",
            mesh_shape,
            m_cp_axis.value(),
            m_num_cp_devices);
    }
}

namespace {

bool read_bool(const YAML::Node& device_config, const char* key) {
    const YAML::Node node = device_config[key];
    bool value = false;
    TT_FATAL(!node || YAML::convert<bool>::decode(node, value), "device_config.{} must be true or false", key);
    return value;
}

}  // namespace

std::optional<ContextParallelConfig> read_cp_config(const YAML::Node& device_config) {
    const YAML::Node sharding = device_config["cp_sharding"];
    const bool reuse_forward_kv = read_bool(device_config, "cp_reuse_forward_kv");
    if (!read_bool(device_config, "enable_cp")) {
        TT_FATAL(
            !sharding && !device_config["cp_reuse_forward_kv"],
            "cp_sharding and cp_reuse_forward_kv need enable_cp: true");
        return std::nullopt;
    }
    return ContextParallelConfig{
        .reuse_forward_kv = reuse_forward_kv,
        .sharding = core::distributed::read_cp_sharding(sharding ? sharding.as<std::string>() : "contiguous")};
}

std::vector<uint32_t> ParallelismContext::cp_token_order(uint32_t seq_len) const {
    return core::distributed::cp_token_order(m_cp_config.sharding, seq_len, get_cp_size());
}

std::unique_ptr<ttnn::distributed::TensorToMesh> ParallelismContext::sequence_mapper(
    ttnn::distributed::MeshDevice& mesh_device, uint32_t seq_dim) const {
    TT_FATAL(!m_ddp_axis.has_value(), "The CP batch layout does not support data parallelism yet");
    if (m_cp_axis.has_value()) {
        return ttnn::distributed::shard_tensor_to_mesh_mapper(
            mesh_device, static_cast<int>(seq_dim), static_cast<int>(m_cp_axis.value()));
    }
    using Config = ttnn::distributed::MeshMapperConfig;
    return ttnn::distributed::create_mesh_mapper(
        mesh_device,
        Config{.placements = ttsl::SmallVector<Config::Placement>(mesh_device.shape().dims(), Config::Replicate{})});
}

[[nodiscard]] const ParallelismContext& AutoContext::get_parallelism_context() const {
    if (!m_parallelism_context) {
        throw std::runtime_error("ParallelismContext is not initialized.");
    }
    return *m_parallelism_context;
}

bool AutoContext::is_parallelism_context_initialized() const {
    return m_parallelism_context != nullptr;
}

void AutoContext::initialize_parallelism_context(const DistributedConfig& config) {
    if (m_parallelism_context) {
        throw std::runtime_error("ParallelismContext is already initialized.");
    }
    m_parallelism_context = std::make_unique<ParallelismContext>(get_device(), config);
    if (!config.cp.has_value()) {
        return;
    }
    if (!is_distributed_context_initialized()) {
        initialize_distributed_context(0, nullptr);
    }
    if (!m_socket_manager) {
        initialize_socket_manager(ttnn::distributed::SocketType::FABRIC);
    }
}

void AutoContext::set_gradient_reduce_dtype(std::optional<ttnn::DataType> dtype) {
    core::distributed::check_reduce_dtype(dtype);
    m_gradient_reduce_dtype = dtype;
}

std::optional<ttnn::DataType> AutoContext::get_gradient_reduce_dtype() const {
    return m_gradient_reduce_dtype;
}

const uint32_t ParallelismContext::get_ddp_size() const {
    if (!m_ddp_axis.has_value()) {
        return 1U;
    }
    return m_num_ddp_devices;
}

const uint32_t ParallelismContext::get_cp_size() const {
    if (!m_cp_axis.has_value()) {
        return 1U;
    }
    return m_num_cp_devices;
}

const uint32_t ParallelismContext::get_tp_size() const {
    if (!m_tp_axis.has_value()) {
        return 1U;
    }
    return m_num_tp_devices;
}

}  // namespace ttml::autograd
