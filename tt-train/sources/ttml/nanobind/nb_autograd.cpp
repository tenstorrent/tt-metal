// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "nanobind/nb_autograd.hpp"

#include <fmt/core.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <ttnn/tensor/layout/layout.hpp>
#include <ttnn/tensor/types.hpp>

#include "autograd/auto_context.hpp"
#include "autograd/autocast_tensor.hpp"
#include "autograd/callback.hpp"
#include "autograd/graph.hpp"
#include "autograd/tensor.hpp"
#include "nanobind/nb_export_enum.hpp"
#include "nanobind/nb_util.hpp"
#include "ops/binary_ops.hpp"
#include "tt-metalium/mesh/multihost/distributed_context.hpp"
#include "ttnn/distributed/distributed_tensor.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttml::nanobind::autograd {
using namespace ttml::autograd;

void py_module_types(nb::module_& m) {
    ttml::nanobind::util::export_enum<GradMode>(m);
    ttml::nanobind::util::export_enum<PreferredPrecision>(m);

    nb::class_<AutoContext>(m, "AutoContext");
    nb::class_<AutocastTensor>(m, "AutocastTensor");
    nb::class_<Graph>(m, "Graph");
    nb::class_<GraphNode>(m, "GraphNode");
    nb::class_<NodeId>(m, "NodeId");
    // dynamic_attr() lets Python code attach arbitrary markers (e.g.
    // `_fsdp_managed`, `_fsdp_shard_dim`, `_fsdp_axis`) to a Tensor.
    nb::class_<Tensor>(m, "Tensor", nb::dynamic_attr());
    nb::class_<ParallelismContext>(m, "ParallelismContext");
    nb::class_<ContextParallelConfig>(m, "ContextParallelConfig");
    nb::class_<DistributedConfig>(m, "DistributedConfig");
    ttml::nanobind::util::export_enum<core::distributed::CpSharding>(m);
}

void py_module(nb::module_& m) {
    {
        auto py_graph_node = static_cast<nb::class_<GraphNode>>(m.attr("GraphNode"));
        py_graph_node.def(nb::init<>());
        py_graph_node.def_rw("grad_function", &GraphNode::grad_function, "Get/set gradient function");
    }

    {
        auto py_graph = static_cast<nb::class_<Graph>>(m.attr("Graph"));
        py_graph.def(nb::init<>());
        py_graph.def("get_edges", &Graph::get_edges, "Get graph edges");
        py_graph.def("get_graph_nodes", &Graph::get_graph_nodes, "Get graph nodes");
        py_graph.def("add_node", &Graph::add_node, "Add graph node");
    }

    {
        auto py_tensor = static_cast<nb::class_<Tensor>>(m.attr("Tensor"));
        py_tensor.def(nb::init<>());
        py_tensor.def(nb::init<const Tensor&>());
        py_tensor.def(nb::init<Tensor&&>());
        py_tensor.def(nb::init<const ttnn::Tensor&, bool>());
        py_tensor.def_prop_ro(
            "tensor",
            [](const TensorPtr& self) -> TensorPtr { return self; },
            "Returns self (enables uniform access with Parameter)");
        py_tensor.def("set_value", &Tensor::set_value, nb::arg("value"), "Set underlying tensor");
        py_tensor.def("set_grad", &Tensor::set_grad, nb::arg("grad"), "Set gradient");
        py_tensor.def(
            "reset_grad",
            [](Tensor& self) { self.set_grad(ttnn::Tensor{}); },
            "Drop the gradient: is_grad_initialized() is False until the next add_grad stores one");
        py_tensor.def(
            "set_grad_from_tensor",
            [](Tensor& self, const TensorPtr& grad_tensor) { self.set_grad(grad_tensor->get_value()); },
            nb::arg("grad_tensor"),
            "Set gradient from tensor");
        py_tensor.def("set_node", &Tensor::set_node, nb::arg("node"), "Set node");
        py_tensor.def("clean_node", &Tensor::clean_node, "Clean(unset) node");
        py_tensor.def("add_grad", &Tensor::add_grad, nb::arg("grad"), "Add to gradient");
        py_tensor.def(
            "set_requires_grad", &Tensor::set_requires_grad, nb::arg("requires_grad"), "Set gradient requirement flag");
        py_tensor.def(
            "get_value",
            &Tensor::get_value,
            nb::arg("precision") = PreferredPrecision::HALF,
            "Get underlying tensor value");
        py_tensor.def("get_grad", nb::overload_cast<>(&Tensor::get_grad, nb::const_), "Get gradient");
        py_tensor.def("get_grad_rw", nb::overload_cast<>(&Tensor::get_grad), "Get/set gradient");
        // Return gradient wrapped as TensorPtr for Python use (e.g., gradient clipping)
        py_tensor.def(
            "get_grad_tensor",
            [](const Tensor& self) -> TensorPtr {
                if (!self.is_grad_initialized()) {
                    return nullptr;
                }
                return create_tensor(self.get_grad());
            },
            "Get gradient as a Tensor object (for Python operations like gradient clipping)");
        py_tensor.def("get_requires_grad", &Tensor::get_requires_grad, "Get gradient requirement flag");
        py_tensor.def("get_node", &Tensor::get_node, "Get node");
        py_tensor.def("get_shape", &Tensor::get_shape, "Get shape");
        py_tensor.def("get_rank", &Tensor::get_rank, "Get rank");
        py_tensor.def(
            "backward",
            &Tensor::backward,
            nb::arg("retain_graph") = false,
            "Call gradient function on graph nodes in reverse");

        py_tensor.def("is_grad_initialized", &Tensor::is_grad_initialized, "Check if gradient is initialized");
        py_tensor.def(
            "is_parameter",
            &Tensor::is_parameter,
            "Whether this tensor is a module parameter, the tensors whose gradients add up in fp32 under "
            "precision.reduce_dtype: float32.");
        py_tensor.def(
            "assign",
            [](const TensorPtr& self, const TensorPtr& other) {
                self->assign(other->get_value(PreferredPrecision::NATIVE));
            },
            nb::arg("other"));
        py_tensor.def_static(
            "from_numpy",
            [](nb::ndarray<nb::numpy, nb::ro> numpy_tensor,
               tt::tt_metal::Layout layout,
               std::optional<tt::tt_metal::DataType> new_type,
               ttnn::distributed::TensorToMesh* mapper) {
                return create_tensor(ttml::nanobind::util::make_metal_tensor(numpy_tensor, layout, new_type, mapper));
            },
            nb::arg("numpy_tensor"),
            nb::arg("layout") = tt::tt_metal::Layout::TILE,
            nb::arg("new_type") = std::nullopt,
            nb::arg("mapper") = nullptr,
            "Construct a Tensor from a numpy tensor");

        // Fallback: custom dtypes (like ml_dtypes.bfloat16)
        py_tensor.def_static(
            "from_numpy",
            [](nb::object numpy_tensor_obj,
               tt::tt_metal::Layout layout,
               std::optional<tt::tt_metal::DataType> new_type,
               ttnn::distributed::TensorToMesh* mapper) {
                return create_tensor(
                    ttml::nanobind::util::make_metal_tensor(numpy_tensor_obj, layout, new_type, mapper));
            },
            nb::arg("numpy_tensor"),
            nb::arg("layout") = tt::tt_metal::Layout::TILE,
            nb::arg("new_type") = std::nullopt,
            nb::arg("mapper") = nullptr,
            "Construct a Tensor from a numpy tensor with custom dtype");
        py_tensor.def(
            "to_numpy",
            [](const Tensor& tensor,
               std::optional<tt::tt_metal::DataType> new_type,
               ttnn::distributed::MeshToTensor* composer,
               std::optional<PreferredPrecision> precision) {
                // By default, read the tensor as stored and convert a bf16 tensor to a float32 array on the host:
                // the same array a FULL read gives, without creating an fp32 copy on the device.
                const auto& value = tensor.get_value(precision.value_or(PreferredPrecision::NATIVE));
                if (!precision && !new_type && value.dtype() == ttnn::DataType::BFLOAT16) {
                    new_type = ttnn::DataType::FLOAT32;
                }
                return ttml::nanobind::util::make_numpy_tensor(value, new_type, composer);
            },
            nb::arg("new_type") = std::nullopt,
            nb::arg("composer") = nullptr,
            nb::arg("precision") = std::nullopt,
            "Construct a numpy tensor from a Tensor. By default a bf16 tensor gives a float32 array, converted on the "
            "host; precision= reads that view (HALF, FULL or NATIVE) without the conversion.");
        py_tensor.def(
            "to_string",
            [](const Tensor& tensor) { return tensor.get_value(PreferredPrecision::NATIVE).write_to_string(); },
            "Return string representation of the Tensor");
        py_tensor.def(
            "shape",
            [](const Tensor& tensor) {
                const tt::tt_metal::Shape& shape = tensor.get_shape();
                nb::list ret;
                for (auto it = shape.cbegin(); it != shape.cend(); ++it) {
                    ret.append(*it);
                }
                return ret;
            },
            "Get Tensor shape as list");
        py_tensor.def(
            "dtype",
            [](const Tensor& tensor) { return tensor.get_value(PreferredPrecision::NATIVE).dtype(); },
            "Get the dtype the Tensor is stored in");
        py_tensor.def(
            "__add__",
            [](const TensorPtr& self, const AutocastTensor& other) { return ttml::ops::operator+(self, other); },
            nb::arg("other"),
            nb::is_operator());
        py_tensor.def(
            "__add__",
            [](const TensorPtr& self, const TensorPtr& other) { return ttml::ops::operator+(self, other); },
            nb::arg("other"),
            nb::is_operator());
        py_tensor.def(
            "__mul__",
            [](const TensorPtr& self, const TensorPtr& other) { return ttml::ops::operator*(self, other); },
            nb::arg("other"),
            nb::is_operator());
        py_tensor.def(
            "__mul__",
            [](const TensorPtr& self, float other) { return ttml::ops::operator*(self, other); },
            nb::arg("other"),
            nb::is_operator());
        py_tensor.def(
            "__sub__",
            [](const TensorPtr& self, const TensorPtr& other) { return ttml::ops::operator-(self, other); },
            nb::arg("other"),
            nb::is_operator());
        py_tensor.def(
            "__div__",
            [](const TensorPtr& self, const TensorPtr& other) { return ttml::ops::operator/(self, other); },
            nb::arg("other"),
            nb::is_operator());
    }

    {
        auto py_autocast_tensor = static_cast<nb::class_<AutocastTensor>>(m.attr("AutocastTensor"));
        py_autocast_tensor.def(nb::init<>());
        py_autocast_tensor.def(nb::init<const AutocastTensor&>());
        py_autocast_tensor.def(nb::init<AutocastTensor&&>());
        py_autocast_tensor.def("set_tensor", &AutocastTensor::set_tensor, nb::arg("tensor"), "Set underlying Tensor");
        py_autocast_tensor.def("get_tensor", &AutocastTensor::get_tensor, "Get underlying Tensor");
    }

    {
        auto py_auto_context = static_cast<nb::class_<AutoContext>>(m.attr("AutoContext"));
        py_auto_context.def_static(
            "get_instance", &AutoContext::get_instance, nb::rv_policy::reference, "Get singleton AutoContext instance");
        py_auto_context.def("set_seed", &AutoContext::set_seed, nb::arg("seed"), "Set seed");
        py_auto_context.def("get_seed", &AutoContext::get_seed, "Get seed");
        py_auto_context.def(
            "get_generator_state", &AutoContext::get_generator_state, "Serialize the RNG generator state");
        py_auto_context.def(
            "set_generator_state",
            &AutoContext::set_generator_state,
            nb::arg("state"),
            "Restore the RNG generator state");
        py_auto_context.def(
            "add_backward_node",
            [](AutoContext& self, GradFunction grad_function, std::optional<nb::list> links_obj) {
                // Handle empty list case where nanobind can't infer element type
                std::vector<NodeId> links;
                if (links_obj.has_value() && nb::len(*links_obj) > 0) {
                    links = nb::cast<std::vector<NodeId>>(*links_obj);
                }
                return self.add_backward_node(std::move(grad_function), links);
            },
            nb::arg("grad_function"),
            nb::arg("links"),
            "Add backward graph node");
        py_auto_context.def("reset_graph", &AutoContext::reset_graph, "Reset graph");
        py_auto_context.def("set_gradient_mode", &AutoContext::set_gradient_mode, nb::arg("mode"), "Set gradient mode");
        py_auto_context.def("get_gradient_mode", &AutoContext::get_gradient_mode, "Get gradient mode");
        py_auto_context.def(
            "is_backward_in_progress",
            &AutoContext::is_backward_in_progress,
            "True while Tensor.backward() runs its graph, including a backward a grad function starts, such as the "
            "memory-efficient runner's recompute");
        py_auto_context.def(
            "open_device",
            [](AutoContext& self,
               nb::object mesh_shape_obj,
               nb::object device_ids_obj,
               std::size_t num_command_queues) {
                tt::tt_metal::distributed::MeshShape mesh_shape(1, 1);

                if (!mesh_shape_obj.is_none()) {
                    if (nb::isinstance<nb::list>(mesh_shape_obj) || nb::isinstance<nb::tuple>(mesh_shape_obj)) {
                        const auto dims = nb::cast<std::vector<uint32_t>>(mesh_shape_obj);
                        if (dims.empty()) {
                            throw std::runtime_error("mesh_shape must be a non-empty list/tuple of integers");
                        }
                        mesh_shape = tt::tt_metal::distributed::MeshShape(dims);
                    } else {
                        mesh_shape = nb::cast<tt::tt_metal::distributed::MeshShape>(mesh_shape_obj);
                    }
                }

                std::vector<int> device_ids;
                if (!device_ids_obj.is_none()) {
                    device_ids = nb::cast<std::vector<int>>(device_ids_obj);
                }

                self.open_device(mesh_shape, device_ids, num_command_queues);
            },
            nb::arg("mesh_shape") = nb::none(),
            nb::arg("device_ids") = nb::none(),
            nb::arg("num_command_queues") = 1,
            "Open a mesh device");
        py_auto_context.def("close_device", &AutoContext::close_device, "Close mesh device");
        py_auto_context.def("get_device", &AutoContext::get_device, nb::rv_policy::reference, "Get mesh device");
        // TODO: argv's char** not supported
        py_auto_context.def(
            "initialize_distributed_context",
            [](AutoContext& auto_context, nb::args args) {
                const auto argc = args.size();

                std::vector<std::string> storage;
                storage.reserve(argc);
                for (const auto& arg : args) {
                    storage.emplace_back(nb::str(arg).c_str());
                }

                std::vector<char*> argv;
                argv.reserve(argc);
                for (auto& s : storage) {
                    argv.push_back(s.data());
                }
                argv.push_back(nullptr);

                auto_context.initialize_distributed_context(static_cast<int>(argc), argv.data());
            },
            nb::arg("args"),
            "Initialize distributed context");
        py_auto_context.def(
            "get_distributed_context",
            &AutoContext::get_distributed_context,
            "Get the current distributed context (raises if not initialized)");
        py_auto_context.def("get_profiler", &AutoContext::get_profiler, nb::rv_policy::reference, "Get profiler");
        py_auto_context.def("close_profiler", &AutoContext::close_profiler, "Close profiler");
        py_auto_context.def(
            "load_sub_devices",
            &AutoContext::load_sub_devices,
            nb::arg("cores"),
            nb::arg("ordering") = ttml::core::SubDeviceOrdering::InOrder,
            nb::arg("queues") = ttml::core::SubDeviceQueues::Shared,
            "Split the open device into one sub-device per set of Tensix cores, until unload_sub_devices or "
            "close_device. With more than one, the sets must cover every Tensix core. The device must hold no traces "
            "or command lists. This thread's work runs on sub-device 0, or on the one the innermost "
            "ttml.core.sub_device names. With ordering IN_ORDER, every switch of sub-device waits for the other "
            "sub-devices, so nothing overlaps. With EXPLICIT, ttml.core.wait_for_sub_device orders the work, and "
            "work left unordered may overlap. With queues SHARED, the work runs on this thread's command queue; with "
            "ONE_PER_SUB_DEVICE, sub-device i's runs on queue i.");
        py_auto_context.def(
            "unload_sub_devices",
            &AutoContext::unload_sub_devices,
            "Give the device back its whole grid. Raises if sub-device scopes are still open, unless the split failed. "
            "If Metal refuses to unload the split, it stays loaded and the call can be retried. Does nothing without "
            "a split.");

        // Socket manager controls
        py_auto_context.def(
            "initialize_socket_manager",
            &AutoContext::initialize_socket_manager,
            nb::arg("socket_type"),
            "Initialize socket manager");
        py_auto_context.def(
            "get_socket_manager", &AutoContext::get_socket_manager, nb::rv_policy::reference, "Get socket manager");

        // Parallelism context controls
        py_auto_context.def(
            "initialize_parallelism_context",
            &AutoContext::initialize_parallelism_context,
            nb::arg("config"),
            "Initialize parallelism context with DistributedConfig");
        py_auto_context.def(
            "get_parallelism_context",
            [](AutoContext& self) -> const ParallelismContext& { return self.get_parallelism_context(); },
            nb::rv_policy::copy,
            "Get a snapshot of the parallelism context");
        py_auto_context.def(
            "is_parallelism_context_initialized",
            &AutoContext::is_parallelism_context_initialized,
            "Check if parallelism context has been initialized");

        // Gradient sync default (training_config.precision.reduce_dtype)
        py_auto_context.def(
            "set_gradient_reduce_dtype",
            &AutoContext::set_gradient_reduce_dtype,
            nb::arg("dtype").none(),
            "Set the dtype the gradient syncs (ttml.sync_gradients, synchronize_gradients and FSDP's backward hook) "
            "sum in when a call passes none: BFLOAT16, FLOAT32, or None for each gradient's own dtype. "
            "apply_precision_config sets it from the config.");
        py_auto_context.def(
            "get_gradient_reduce_dtype",
            &AutoContext::get_gradient_reduce_dtype,
            "The dtype the gradient syncs sum in when a call passes none, or None.");
    }

    {
        auto py_parallelism_context = static_cast<nb::class_<ParallelismContext>>(m.attr("ParallelismContext"));
        py_parallelism_context.def(
            "get_ddp_axis",
            [](const ParallelismContext& self) -> std::optional<uint32_t> { return self.get_ddp_axis(); },
            "Get DDP axis (mesh dimension for data parallelism)");
        py_parallelism_context.def(
            "get_tp_axis",
            [](const ParallelismContext& self) -> std::optional<uint32_t> { return self.get_tp_axis(); },
            "Get TP axis (mesh dimension for tensor parallelism)");
        py_parallelism_context.def("get_ddp_size", &ParallelismContext::get_ddp_size, "Get number of DDP devices");
        py_parallelism_context.def("get_tp_size", &ParallelismContext::get_tp_size, "Get number of TP devices");
        py_parallelism_context.def("is_ddp_enabled", &ParallelismContext::is_ddp_enabled, "Check if DDP is enabled");
        py_parallelism_context.def("is_tp_enabled", &ParallelismContext::is_tp_enabled, "Check if TP is enabled");
        py_parallelism_context.def(
            "get_cp_axis",
            [](const ParallelismContext& self) -> std::optional<uint32_t> { return self.get_cp_axis(); },
            "Get CP axis (mesh dimension for context parallelism)");
        py_parallelism_context.def("get_cp_size", &ParallelismContext::get_cp_size, "Get number of CP devices");
        py_parallelism_context.def("is_cp_enabled", &ParallelismContext::is_cp_enabled, "Check if CP is enabled");
        py_parallelism_context.def(
            "get_cp_config",
            [](const ParallelismContext& self) -> ContextParallelConfig { return self.get_cp_config(); },
            "Get the context-parallel options");
        py_parallelism_context.def(
            "cp_token_order",
            &ParallelismContext::cp_token_order,
            nb::arg("seq_len"),
            "Global position of each token in device order under the CP sharding; identity without CP. "
            "x[..., order, :] lays a sequence out for sharding over the CP axis.");
    }

    {
        auto py_distributed_config = static_cast<nb::class_<DistributedConfig>>(m.attr("DistributedConfig"));
        py_distributed_config.def(
            "__init__",
            [](DistributedConfig* self, bool enable_ddp, bool enable_tp, std::optional<ContextParallelConfig> cp) {
                new (self) DistributedConfig{.enable_ddp = enable_ddp, .enable_tp = enable_tp, .cp = cp};
            },
            nb::arg("enable_ddp") = false,
            nb::arg("enable_tp") = false,
            nb::arg("cp") = nb::none());
        py_distributed_config.def_rw("enable_ddp", &DistributedConfig::enable_ddp, "Enable data parallelism");
        py_distributed_config.def_rw("enable_tp", &DistributedConfig::enable_tp, "Enable tensor parallelism");
        py_distributed_config.def_rw(
            "cp", &DistributedConfig::cp, nb::arg("cp").none(), "Context-parallel options; None disables CP");
    }

    {
        auto py_cp_config = static_cast<nb::class_<ContextParallelConfig>>(m.attr("ContextParallelConfig"));
        py_cp_config.def(
            "__init__",
            [](ContextParallelConfig* self, bool reuse_forward_kv, core::distributed::CpSharding sharding) {
                new (self) ContextParallelConfig{.reuse_forward_kv = reuse_forward_kv, .sharding = sharding};
            },
            nb::arg("reuse_forward_kv") = false,
            nb::arg("sharding") = core::distributed::CpSharding::Contiguous);
        py_cp_config.def_rw(
            "reuse_forward_kv",
            &ContextParallelConfig::reuse_forward_kv,
            "Ring attention backward reads the forward's K/V instead of shifting them again");
        py_cp_config.def_rw("sharding", &ContextParallelConfig::sharding, "How the sequence is split over the CP axis");
        m.def(
            "read_cp_config",
            [](nb::dict device_config) { return read_cp_config(ttml::nanobind::util::obj_to_yaml(device_config)); },
            nb::arg("device_config"),
            "Context-parallel options from a device_config dict (enable_cp, cp_sharding, cp_reuse_forward_kv); "
            "None when CP is off");
    }

    // Module-level create_tensor functions for creating autograd tensors
    m.def(
        "create_tensor",
        [](const ttnn::Tensor& value, bool requires_grad) -> TensorPtr { return create_tensor(value, requires_grad); },
        nb::arg("value"),
        nb::arg("requires_grad") = true,
        "Create an autograd Tensor from a ttnn::Tensor");

    m.def("create_tensor", []() -> TensorPtr { return create_tensor(); }, "Create an empty autograd Tensor");

    // Identity-forward autograd node that fires a Python callback during backward.
    m.def(
        "callback",
        [](const TensorPtr& input, std::function<void()> fn) -> TensorPtr {
            return autograd_callback(input, std::move(fn));
        },
        nb::arg("tensor"),
        nb::arg("fn"),
        "Identity autograd op that invokes `fn()` during backward before calling backward of the input's node. "
        "This is used to implement module-level backward-pre / backward-post hooks (e.g. FSDP).");

    // Close the AutoContext device at Python shutdown so MeshDevice (and its
    // D2HSocket / NamedShm resources) are torn down before ShmResourceTracker's
    // atexit handler runs. AutoContext is held in ttsl::Indestructible so its
    // destructor never runs on its own.
    nb::module_::import_("atexit").attr("register")(nb::cpp_function([]() {
        // Best-effort: log and swallow so later atexit handlers still run.
        try {
            AutoContext::get_instance().close_device();
        } catch (const std::exception& e) {
            fmt::println(stderr, "[tt-train] AutoContext close_device() failed during Python atexit: {}", e.what());
        } catch (...) {
            fmt::println(
                stderr, "[tt-train] AutoContext close_device() failed during Python atexit: unknown exception");
        }
    }));
}

}  // namespace ttml::nanobind::autograd
