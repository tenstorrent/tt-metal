// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <core/ttnn_all_includes.hpp>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/distributed/ccl_resources.hpp"
#include "core/distributed/cp_sharding.hpp"
#include "core/distributed/socket_manager.hpp"
#include "core/mesh_device.hpp"
#include "core/sub_devices.hpp"
#include "core/tt_profiler.hpp"
#include "graph.hpp"

namespace YAML {
class Node;
}  // namespace YAML

namespace ttml::autograd {

enum class GradMode { ENABLED, DISABLED };

// Context-parallel options; every CP rank must use the same values.
struct ContextParallelConfig {
    // Ring attention keeps the forward's K/V for backward instead of shifting them again, at the cost of
    // 2 * (cp_size - 2) K-sized tensors per device (see ops::distributed::ring_attention_sdpa).
    bool reuse_forward_kv = false;
    core::distributed::CpSharding sharding = core::distributed::CpSharding::Contiguous;
};

// Reads enable_cp, cp_sharding and cp_reuse_forward_kv from a device_config node; nullopt when CP is off. The CP keys
// without enable_cp are an error.
[[nodiscard]] std::optional<ContextParallelConfig> read_cp_config(const YAML::Node& device_config);

struct DistributedConfig {
    bool enable_ddp = false;
    bool enable_tp = false;
    // Set: context parallelism is on, with these options.
    std::optional<ContextParallelConfig> cp = std::nullopt;
};

class ParallelismContext {
public:
    // Configure from device config flags
    // For TP+DP: dp_axis=0, tp_axis=1
    // For TP only: tp_axis=0
    // For DP only: dp_axis=0
    ParallelismContext(const ttnn::distributed::MeshDevice& mesh_device, const DistributedConfig& config);

    // Axis queries
    [[nodiscard]] std::optional<uint32_t> get_ddp_axis() const {
        return m_ddp_axis;
    }
    [[nodiscard]] std::optional<uint32_t> get_tp_axis() const {
        return m_tp_axis;
    }
    [[nodiscard]] std::optional<uint32_t> get_cp_axis() const {
        return m_cp_axis;
    }

    // Size queries (computed from mesh_device->shape())
    [[nodiscard]] const uint32_t get_ddp_size() const;
    [[nodiscard]] const uint32_t get_tp_size() const;
    [[nodiscard]] const uint32_t get_cp_size() const;

    [[nodiscard]] const bool is_tp_enabled() const {
        return m_tp_axis.has_value();
    }
    [[nodiscard]] const bool is_ddp_enabled() const {
        return m_ddp_axis.has_value();
    }
    [[nodiscard]] const bool is_cp_enabled() const {
        return m_cp_axis.has_value();
    }
    [[nodiscard]] const ContextParallelConfig& get_cp_config() const {
        return m_cp_config;
    }
    // Global position of each token in device order under the CP sharding; identity without CP.
    [[nodiscard]] std::vector<uint32_t> cp_token_order(uint32_t seq_len) const;

    // Mapper for a batch tensor in cp_token_order: seq_dim sharded over the CP axis, replicated on the other axes.
    [[nodiscard]] std::unique_ptr<ttnn::distributed::TensorToMesh> sequence_mapper(
        ttnn::distributed::MeshDevice& mesh_device, uint32_t seq_dim) const;

private:
    std::optional<uint32_t> m_ddp_axis = std::nullopt;
    std::optional<uint32_t> m_tp_axis = std::nullopt;
    std::optional<uint32_t> m_cp_axis = std::nullopt;
    uint32_t m_num_cp_devices = 1U;
    ContextParallelConfig m_cp_config;
    uint32_t m_num_ddp_devices = 1U;
    uint32_t m_num_tp_devices = 1U;
};

class AutoContext {
public:
    // Delete copy constructor and assignment operator to prevent copying
    AutoContext(const AutoContext&) = delete;
    AutoContext& operator=(const AutoContext&) = delete;
    AutoContext(AutoContext&&) = delete;
    AutoContext& operator=(AutoContext&&) = delete;
    // Static method to access the singleton instance
    static AutoContext& get_instance();

    std::mt19937& get_generator();
    void set_generator(const std::mt19937& generator);

    [[nodiscard]] std::string get_generator_state() const;
    void set_generator_state(const std::string& state);

    void set_seed(uint32_t seed);

    [[nodiscard]] uint32_t get_seed() const;

    std::optional<NodeId> add_backward_node(GradFunction&& grad_function, std::span<NodeId> links);

    void reset_graph();

    void set_gradient_mode(GradMode mode);

    [[nodiscard]] GradMode get_gradient_mode() const;

    // Tensor::backward() calls enter_backward() before its node loop and exit_backward() after it. They count rather
    // than set a flag because a grad function can run a backward of its own: the memory-efficient runner recomputes a
    // block's forward inside the backward and backpropagates through it. A forward that runs with gradients enabled
    // while a backward is in progress is such a recompute, and ttml.fsdp keeps the weights it gathered for it.
    void enter_backward();
    void exit_backward();
    [[nodiscard]] bool is_backward_in_progress() const;

    ~AutoContext() = default;  // to make it work with unique_ptr.

    [[nodiscard]] ttnn::distributed::MeshDevice& get_device();
    [[nodiscard]] std::shared_ptr<ttnn::distributed::MeshDevice> get_device_ptr();

    [[nodiscard]] tt::tt_metal::distributed::MeshShape get_mesh_shape() const;

    void open_device(
        const tt::tt_metal::distributed::MeshShape& mesh_shape = tt::tt_metal::distributed::MeshShape(1, 1),
        const std::vector<int>& device_ids = std::vector<int>{},
        std::size_t num_command_queues = 1);

    void close_device();

    void initialize_distributed_context(int argc, char** argv);

    [[nodiscard]] bool is_distributed_context_initialized() const;

    [[nodiscard]] std::shared_ptr<tt::tt_metal::distributed::multihost::DistributedContext> get_distributed_context()
        const;

    core::TTProfiler& get_profiler();
    void close_profiler();

    // One CCLResources per cluster axis; see CCLResources for why they must not be shared.
    [[nodiscard]] core::distributed::CCLResources& get_ccl_resources(std::optional<uint32_t> cluster_axis);

    // A device tensor an op needs on every call but never changes (e.g. a constant index), made on first use with
    // `make` and kept until close_device, so forwards do no host writes for it.
    [[nodiscard]] const ttnn::Tensor& get_device_constant(
        const std::string& key, const std::function<ttnn::Tensor()>& make);

    void initialize_socket_manager(ttnn::distributed::SocketType socket_type);
    [[nodiscard]] core::distributed::SocketManager& get_socket_manager();

    [[nodiscard]] const ParallelismContext& get_parallelism_context() const;

    [[nodiscard]] bool is_parallelism_context_initialized() const;

    // Describes the open mesh's axes; close_device drops it, so each mesh initializes its own. With CP it also sets up
    // the distributed context and a FABRIC socket manager when missing, since ring attention ships K/V through sockets.
    void initialize_parallelism_context(const DistributedConfig& config);

    // The dtype the gradient syncs (core::distributed::synchronize_gradients, ttml.sync_gradients, and FSDP's
    // backward_post) sum in when a call passes none: BFLOAT16 or FLOAT32, or unset to sum in each gradient's own dtype.
    // core::apply_precision_config stores it from every config it applies, an unset or null
    // training_config.precision.reduce_dtype clearing it; close_device clears it with the rest of the run's state.
    void set_gradient_reduce_dtype(std::optional<ttnn::DataType> dtype);
    [[nodiscard]] std::optional<ttnn::DataType> get_gradient_reduce_dtype() const;

    // Splits the open device into one sub-device per set of Tensix cores, ordered as `ordering` says, on the command
    // queues `queues` says; see core::SubDeviceSplit. The split serves the calling thread, on its current command queue
    // or a queue per sub-device, and lasts until unload_sub_devices or close_device.
    void load_sub_devices(
        std::vector<tt::tt_metal::CoreRangeSet> cores,
        core::SubDeviceOrdering ordering = core::SubDeviceOrdering::InOrder,
        core::SubDeviceQueues queues = core::SubDeviceQueues::Shared);
    // Gives the device back its whole grid. Throws if sub-device scopes are still open, unless the split failed. If
    // Metal refuses to unload the split, it stays loaded and the call can be retried. Does nothing without a split.
    void unload_sub_devices();
    // The loaded split, or nullptr.
    [[nodiscard]] core::SubDeviceSplit* get_sub_device_split();

private:
    AutoContext();
    uint32_t m_seed = 5489U;
    std::mt19937 m_generator;

    GradMode m_grads_mode = GradMode::ENABLED;
    uint32_t m_backward_depth = 0U;

    Graph m_graph;
    tt::tt_metal::distributed::MeshShape m_mesh_shape = tt::tt_metal::distributed::MeshShape(1, 1);
    std::unique_ptr<core::MeshDevice> m_device;

    // Whether initialize_distributed_context ran: the context itself is DistributedContext's current world.
    bool m_initialized_distributed_context = false;
    std::unique_ptr<core::TTProfiler> m_profiler;

    std::map<std::optional<uint32_t>, core::distributed::CCLResources> m_ccl_resources;
    std::unordered_map<std::string, ttnn::Tensor> m_device_constants;

    std::unique_ptr<core::distributed::SocketManager> m_socket_manager;

    std::unique_ptr<ParallelismContext> m_parallelism_context;

    std::unique_ptr<core::SubDeviceSplit> m_sub_device_split;

    std::optional<ttnn::DataType> m_gradient_reduce_dtype;

    friend class ttsl::Indestructible<AutoContext>;
};

inline auto& ctx() {
    return AutoContext::get_instance();
}
}  // namespace ttml::autograd
