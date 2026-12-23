// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "nb_core.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <iomanip>
#include <sstream>
#include <ttnn/distributed/distributed_tensor.hpp>

#include "nanobind/nb_export_enum.hpp"
#include "nanobind/nb_util.hpp"
#include "serialization/serializable.hpp"
#include "tt-metalium/experimental/distributed_context.hpp"
#include "tt-metalium/mesh/multihost/distributed_context.hpp"
#include "ttnn/distributed/create_socket.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/tensor/tensor.hpp"

// Make NamedParameters opaque - must be before unordered_map include
NB_MAKE_OPAQUE(ttml::serialization::NamedParameters)

#include <nanobind/stl/unordered_map.h>

#include "autograd/auto_context.hpp"
#include "autograd/tensor.hpp"
#include "core/clip_grad_norm.hpp"
#include "core/distributed/distributed.hpp"
#include "core/distributed/socket_manager.hpp"
#include "core/parameter_dtype.hpp"
#include "core/sub_devices.hpp"
#include "core/tt_profiler.hpp"
#include "core/tt_tensor_utils.hpp"
#include "ttnn_fixed/distributed/tt_metal.hpp"
#include "ttnn_fixed/distributed/ttnn_ops.hpp"
#include "utils/memory_utils.hpp"

namespace ttml::nanobind::core {

namespace {

// Backs `with ttml.core.sub_device(i):`. An open scope can't be entered again.
class SubDeviceScopeContext {
public:
    explicit SubDeviceScopeContext(tt::tt_metal::SubDeviceId sub_device) : m_sub_device(sub_device) {
    }

    void enter() {
        if (m_scope) {
            throw std::runtime_error("This sub-device scope is already open. Call ttml.core.sub_device for another.");
        }
        m_scope = std::make_unique<ttml::core::SubDeviceScope>(m_sub_device);
    }

    // Closes the scope. If it wasn't the innermost one, raises, unless an exception is already on its way out: the
    // split fails either way, and says why at its next op.
    void exit(bool exception_in_flight) {
        auto scope = std::move(m_scope);
        if (scope && !exception_in_flight) {
            scope->close();
        }
    }

private:
    tt::tt_metal::SubDeviceId m_sub_device;
    std::unique_ptr<ttml::core::SubDeviceScope> m_scope;
};

// `placements` as a list of ttnn's Python placement objects (ttnn.PlacementShard / ttnn.PlacementReplicate).
nb::list placements_list(const ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement>& placements) {
    nb::list result;
    for (const auto& placement : placements) {
        std::visit([&result](const auto& p) { result.append(nb::cast(p, nb::rv_policy::copy)); }, placement);
    }
    return result;
}

}  // namespace

void py_module_types(nb::module_& m) {
    m.def_submodule("distributed");
    auto py_distributed = static_cast<nb::module_>(m.attr("distributed"));
    // Note: TensorToMesh, MeshToTensor, MeshComposerConfig are already registered by ttnn
    // They are imported and re-exported in the Python __init__.py
    // Expose SocketManager (ttml-specific type)
    nb::class_<ttml::core::distributed::SocketManager>(py_distributed, "SocketManager");
    // Expose SocketType enum (not exposed by ttnn)
    ttml::nanobind::util::export_enum<ttnn::distributed::SocketType>(py_distributed);
    // Expose multihost DistributedContext under core.distributed (ttnn binds free functions only, not the class)
    nb::class_<tt::tt_metal::distributed::multihost::DistributedContext>(
        py_distributed,
        "DistributedContext",
        "A communicator: the ranks of an MPI job or of a sub-context of it (one rank outside MPI). barrier, "
        "all_gather_int, create_sub_context, duplicate and recv block until the ranks they involve join (send until "
        "its message is on its way, at once for a small one), and they release the GIL while they wait, so other "
        "Python threads of this process keep running. A context is still not safe to share between threads: two "
        "threads must not run collectives on one context at the same time, making sub-contexts or duplicates of it "
        "included (a second thread needs a duplicate() of its own, made beforehand).");

    // TTProfiler binding
    nb::class_<ttml::core::TTProfiler>(m, "TTProfiler");

    nb::enum_<ttml::core::SubDeviceOrdering>(
        m, "SubDeviceOrdering", "How a sub-device split orders work on different sub-devices.")
        .value(
            "IN_ORDER",
            ttml::core::SubDeviceOrdering::InOrder,
            "Every switch of sub-device waits for the work issued on the others, so nothing overlaps.")
        .value(
            "EXPLICIT",
            ttml::core::SubDeviceOrdering::Explicit,
            "The split adds no waits: wait_for_sub_device orders the work, and work left unordered may overlap.");

    nb::enum_<ttml::core::SubDeviceQueues>(
        m, "SubDeviceQueues", "Which command queues a sub-device split's work runs on.")
        .value(
            "SHARED",
            ttml::core::SubDeviceQueues::Shared,
            "Every sub-device's work runs on the queue the split was loaded on, so a program waiting to launch holds "
            "back every sub-device's work behind it. Host transfers wait for every sub-device.")
        .value(
            "ONE_PER_SUB_DEVICE",
            ttml::core::SubDeviceQueues::OnePerSubDevice,
            "Sub-device i's work runs on command queue i, which its scopes select, so a program waiting to launch "
            "holds back only its own sub-device's work. wait_for_sub_device still holds back all later work. Host "
            "transfers wait only for the work on their own queue. Needs EXPLICIT ordering, a command queue for each "
            "sub-device, and the loading thread on queue 0.");

    nb::class_<SubDeviceScopeContext>(m, "SubDeviceScope")
        .def(
            "__enter__",
            [](SubDeviceScopeContext& self) -> SubDeviceScopeContext& {
                self.enter();
                return self;
            },
            nb::rv_policy::reference)
        .def("__exit__", [](SubDeviceScopeContext& self, const nb::args& exc_info) {
            self.exit(exc_info.size() > 0U && !exc_info[0].is_none());
            return false;
        });

    // Utils submodule for memory tracking
    m.def_submodule("utils");
    auto py_utils = static_cast<nb::module_>(m.attr("utils"));

    // Bind DRAMUsage struct
    nb::class_<ttml::utils::DRAMUsage>(py_utils, "DRAMUsage")
        .def_ro("peak", &ttml::utils::DRAMUsage::peak, "Peak memory usage in bytes")
        .def_ro("total_allocations", &ttml::utils::DRAMUsage::total_allocations, "Total memory allocated in bytes")
        .def_ro(
            "total_deallocations", &ttml::utils::DRAMUsage::total_deallocations, "Total memory deallocated in bytes")
        .def(
            "__repr__",
            [](const ttml::utils::DRAMUsage& usage) {
                std::stringstream ss;
                ss << "DRAMUsage(peak=" << usage.peak << ", total_allocations=" << usage.total_allocations
                   << ", total_deallocations=" << usage.total_deallocations << ")";
                return ss.str();
            })
        .def("__str__", [](const ttml::utils::DRAMUsage& usage) {
            constexpr double MB = 1024.0 * 1024.0;
            std::stringstream ss;
            ss << "DRAM Usage:\n"
               << "  Peak:          " << std::fixed << std::setprecision(2) << usage.peak / MB << " MB\n"
               << "  Allocations:   " << usage.total_allocations / MB << " MB\n"
               << "  Deallocations: " << usage.total_deallocations / MB << " MB";
            return ss.str();
        });

    // Note: L1UsagePerCore (alias for ttnn::graph::PeakMemoryUsagePerCore) is already
    // registered by ttnn. Use ttnn.graph.PeakMemoryUsagePerCore in Python.
}

void py_module(nb::module_& m) {
    // Core utility functions
    m.def(
        "empty_like",
        [](const ttml::autograd::TensorPtr& tensor) -> ttml::autograd::TensorPtr {
            auto empty = ttnn::empty_like(tensor->get_value());
            return ttml::autograd::create_tensor(empty);
        },
        nb::arg("tensor"),
        "Create an empty tensor with the same shape and properties as the input tensor");

    m.def(
        "zeros_like",
        [](const ttnn::Tensor& tensor) -> ttnn::Tensor { return ttml::core::zeros_like(tensor); },
        nb::arg("tensor"),
        "Create a zero tensor with the same shape and properties as the input tensor");

    m.def(
        "ones_like",
        [](const ttnn::Tensor& tensor) -> ttnn::Tensor { return ttml::core::ones_like(tensor); },
        nb::arg("tensor"),
        "Create a ones tensor with the same shape and properties as the input tensor");

    // Gradient clipping
    m.def(
        "clip_grad_norm",
        [](const ttml::serialization::NamedParameters& parameters,
           float max_norm,
           float p_norm_type,
           bool error_if_nonfinite) -> ttml::autograd::TensorPtr {
            return ttml::core::clip_grad_norm(parameters, max_norm, p_norm_type, error_if_nonfinite);
        },
        nb::arg("parameters"),
        nb::arg("max_norm"),
        nb::arg("p_norm_type") = 2.0f,
        nb::arg("error_if_nonfinite") = false,
        "Clip gradients of parameters to a maximum norm in place. Returns the total norm before clipping. On a mesh, "
        "each gradient is reduced over the mesh axes its parameter is sharded on, so replicated gradients, which must "
        "be identical on every device (all-reduce partial-sum grads first), are counted once.");

    // Parameter precision (training_config.precision.master_dtype)
    m.def(
        "store_trainable_parameters_as",
        [](const ttml::serialization::NamedParameters& parameters, ttnn::DataType dtype) {
            ttml::core::store_trainable_parameters_as(parameters, dtype);
        },
        nb::arg("parameters"),
        nb::arg("dtype"),
        "Store every trainable bf16 or fp32 parameter in dtype (BFLOAT16 or FLOAT32). Call before creating the "
        "optimizer.");

    m.def(
        "apply_precision_config",
        [](nb::dict training_config, const ttml::serialization::NamedParameters& parameters) {
            return ttml::core::apply_precision_config(ttml::nanobind::util::obj_to_yaml(training_config), parameters);
        },
        nb::arg("training_config"),
        nb::arg("parameters"),
        "Apply training_config.precision before creating the optimizer: precision.master_dtype to the parameters, "
        "and precision.reduce_dtype (None when unset) as the dtype the gradient syncs sum in by default. Returns the "
        "master dtype applied, or None.");

    m.def(
        "validate_precision_config",
        [](nb::dict training_config) {
            ttml::core::validate_precision_config(ttml::nanobind::util::obj_to_yaml(training_config));
        },
        nb::arg("training_config"),
        "Check training_config.precision without applying it, with the error apply_precision_config would raise: a map "
        "of known keys (master_dtype, reduce_dtype), each \"bfloat16\" or \"float32\".");

    m.def(
        "cast_fp32_gradients_to_bf16",
        &ttml::core::cast_fp32_gradients_to_bf16,
        nb::arg("parameters"),
        "Replace every fp32 gradient of parameters with its bf16 cast; bf16 and missing gradients stay as they are. "
        "With reduce_dtype float32 a gradient can be fp32 when the step starts: an optimizer whose math takes bf16 "
        "gradients, such as one registered from Python, calls this first.");

    // Sub-device scopes, and where work runs under them; see core/sub_devices.hpp.
    m.def(
        "sub_device",
        [](tt::tt_metal::SubDeviceId sub_device) { return SubDeviceScopeContext(sub_device); },
        nb::arg("sub_device"),
        "A context manager that runs this thread's work on a sub-device of the loaded split, given as a "
        "ttnn.SubDeviceId (as current_sub_device returns it) or a number. Scopes nest, the innermost one wins, and "
        "they close innermost first, on the loading thread: closing one while a scope opened after it is still open, "
        "or on another thread, raises and fails the split, which then refuses work until it is unloaded.");
    m.def(
        "sub_device",
        [](uint8_t sub_device) { return SubDeviceScopeContext(tt::tt_metal::SubDeviceId{sub_device}); },
        nb::arg("sub_device"));
    m.def(
        "wait_for_sub_device",
        &ttml::core::wait_for_sub_device,
        nb::arg("device"),
        nb::arg("sub_device"),
        "Make all later work on `device`, host transfers included, wait until the work issued so far on "
        "`sub_device` is done; the host doesn't wait. Takes a ttnn.SubDeviceId or a number. Needed only with "
        "SubDeviceOrdering.EXPLICIT, between ops on "
        "different sub-devices when one writes memory the other reads or writes; when one frees memory the other is "
        "given, including temporaries an op frees as it returns; when one uses an L1 tensor on the other's cores; and "
        "when both use the fabric, as collectives do. See tt-train/docs/SUB_DEVICES.md. Does nothing if `device` "
        "isn't split.");
    m.def(
        "wait_for_sub_device",
        [](const tt::tt_metal::distributed::MeshDevice& device, uint8_t sub_device) {
            ttml::core::wait_for_sub_device(device, tt::tt_metal::SubDeviceId{sub_device});
        },
        nb::arg("device"),
        nb::arg("sub_device"));
    m.def(
        "current_cores",
        &ttml::core::current_cores,
        nb::arg("device"),
        "The cores this thread's work runs on, or None if `device` isn't split. Pass them as sub_core_grids to ttnn "
        "ops.");
    m.def(
        "current_sub_device",
        &ttml::core::current_sub_device,
        nb::arg("device"),
        "The sub-device this thread's work runs on, or None if `device` isn't split. Pass it as subdevice_id to "
        "ttnn collectives.");
    m.def(
        "current_grid_size",
        &ttml::core::current_grid_size,
        nb::arg("device"),
        "The grid size for ops that take one: the current sub-device's if `device` is split, or else the device's "
        "compute grid. Raises unless the sub-device is a rectangle starting at core (0, 0).");

    {
        auto py_distributed = static_cast<nb::module_>(m.attr("distributed"));
        py_distributed.def("enable_fabric", &ttnn_fixed::distributed::enable_fabric);
        py_distributed.def(
            "disable_fabric",
            &ttnn_fixed::distributed::disable_fabric,
            "Tear down the process-global fabric config (SetFabricConfig(DISABLED)). "
            "Safe to call only when no devices are open; close the mesh device first.");
        py_distributed.def(
            "release_metal_env",
            &ttnn_fixed::distributed::release_metal_env,
            "Destroy the process-global MetalContext and the MetalEnv it owns, so the next "
            "device access rebuilds both from the current environment. Raises if any device "
            "is still open.");
        py_distributed.def(
            "shard_sequence",
            [](nb::object array,
               uint32_t seq_dim,
               tt::tt_metal::Layout layout,
               std::optional<tt::tt_metal::DataType> new_type) {
                auto& context = ttml::autograd::ctx();
                const auto& pctx = context.get_parallelism_context();
                const auto shape = nb::cast<nb::tuple>(array.attr("shape"));
                TT_FATAL(seq_dim < shape.size(), "seq_dim {} is out of range for a {}-d array", seq_dim, shape.size());
                const auto seq_len = nb::cast<uint32_t>(shape[seq_dim]);
                const auto reordered = nb::cast<nb::ndarray<nb::numpy, nb::ro>>(
                    array.attr("take")(nb::cast(pctx.cp_token_order(seq_len)), nb::arg("axis") = seq_dim));
                const auto mapper = pctx.sequence_mapper(context.get_device(), seq_dim);
                return ttml::autograd::create_tensor(
                    ttml::nanobind::util::make_metal_tensor(reordered, layout, new_type, mapper.get()));
            },
            nb::arg("array"),
            nb::arg("seq_dim"),
            nb::arg("layout"),
            nb::arg("new_type") = nb::none(),
            "A natural-order numpy batch (uint32, int32 or float32) as a mesh tensor in the parallelism context's "
            "layout: seq_dim reordered into cp_token_order and sharded over the CP axis.");

        // Returns std::unique_ptr<TensorToMesh>
        py_distributed.def(
            "shard_tensor_to_mesh_mapper",
            static_cast<std::unique_ptr<ttnn::distributed::TensorToMesh> (*)(
                ttnn::distributed::MeshDevice&, int, std::optional<int>)>(
                &ttnn::distributed::shard_tensor_to_mesh_mapper),
            nb::arg("device"),
            nb::arg("dim"),
            nb::arg("cluster_axis") = nb::none());

        py_distributed.def(
            "replicate_tensor_to_mesh_mapper",
            static_cast<std::unique_ptr<ttnn::distributed::TensorToMesh> (*)(ttnn::distributed::MeshDevice&)>(
                &ttnn::distributed::replicate_tensor_to_mesh_mapper),
            nb::arg("device"));

        py_distributed.def(
            "replicate_to_mesh_mapper",
            &ttml::core::replicate_to_mesh_mapper,
            nb::arg("device"),
            "Mapper replicating a tensor on every mesh axis, with one placement per axis (ttnn's "
            "replicate_tensor_to_mesh_mapper writes the collapsed `{N}, [Replicate]`).");

        // Returns std::unique_ptr<MeshToTensor> - composer for combining distributed tensors
        py_distributed.def(
            "concat_mesh_to_tensor_composer",
            &ttnn::distributed::concat_mesh_to_tensor_composer,
            nb::arg("mesh_device"),
            nb::arg("dim"));

        py_distributed.def(
            "create_mesh_composer",
            &ttnn::distributed::create_mesh_composer,
            nb::arg("mesh_device"),
            nb::arg("config"));
        py_distributed.def(
            "create_mesh_composer_config",
            [](nb::list dims, nb::list override) -> ttnn::distributed::MeshComposerConfig {
                ttsl::SmallVector<int> sdims;
                ttsl::SmallVector<uint32_t> soverride;
                for (nb::handle h : dims) sdims.push_back(nb::cast<int>(h));
                for (nb::handle h : override) soverride.push_back(nb::cast<int>(h));
                return ttnn::distributed::MeshComposerConfig(sdims, tt::tt_metal::distributed::MeshShape{soverride});
            },
            nb::arg("dims"),
            nb::arg("mesh_shape_override"));
        // Synchronize gradients across devices for DDP
        py_distributed.def(
            "synchronize_gradients",
            static_cast<void (*)(const ttml::serialization::NamedParameters&, std::optional<ttnn::DataType>)>(
                &ttml::core::distributed::synchronize_gradients),
            nb::arg("parameters"),
            nb::kw_only(),
            nb::arg("reduce_dtype") = nb::none());
        py_distributed.def(
            "synchronize_gradients",
            static_cast<void (*)(
                const ttml::serialization::NamedParameters&,
                const std::vector<uint32_t>&,
                std::optional<ttnn::DataType>)>(&ttml::core::distributed::synchronize_gradients),
            nb::arg("parameters"),
            nb::arg("cluster_axes"),
            nb::kw_only(),
            nb::arg("reduce_dtype") = nb::none());
        py_distributed.def(
            "check_reduce_dtype",
            &ttml::core::distributed::check_reduce_dtype,
            nb::arg("reduce_dtype").none(),
            "Raise ValueError unless reduce_dtype is None, BFLOAT16 or FLOAT32, the dtypes a gradient sum runs in.");
        py_distributed.def(
            "resolve_reduce_dtype",
            &ttml::core::distributed::resolve_reduce_dtype,
            nb::arg("reduce_dtype").none(),
            "The dtype a gradient sum runs in: reduce_dtype once check_reduce_dtype accepts it, else the stored "
            "training_config.precision.reduce_dtype (AutoContext.get_gradient_reduce_dtype), which may be None.");
        py_distributed.def(
            "reduce_scatter_route_dim",
            [](const ttnn::Tensor& tensor,
               const std::vector<uint32_t>& cluster_axes,
               std::optional<ttnn::DataType> reduce_dtype) {
                return ttml::core::distributed::reduce_scatter_route_dim(
                    tensor, ttsl::SmallVector<uint32_t>(cluster_axes.begin(), cluster_axes.end()), reduce_dtype);
            },
            nb::arg("tensor"),
            nb::arg("cluster_axes"),
            nb::kw_only(),
            nb::arg("reduce_dtype") = nb::none(),
            "The tensor dim synchronize_tensor's fp32 reduce-scatter route scatters along for these arguments, or None "
            "when the sum takes the all-reduce.");
        py_distributed.def(
            "synchronize_tensor",
            [](const ttnn::Tensor& tensor,
               const std::vector<uint32_t>& cluster_axes,
               std::optional<ttnn::DataType> reduce_dtype) {
                return ttml::core::distributed::synchronize_tensor(
                    tensor, ttsl::SmallVector<uint32_t>(cluster_axes.begin(), cluster_axes.end()), reduce_dtype);
            },
            nb::arg("tensor"),
            nb::arg("cluster_axes"),
            nb::kw_only(),
            nb::arg("reduce_dtype") = nb::none(),
            "Average a tensor over the devices of cluster_axes. reduce_dtype=FLOAT32 sums in fp32 and casts the mean "
            "back to the tensor's dtype; None or BFLOAT16 sums in the tensor's own dtype.");

        // Raw (non-autograd) CCL collectives on ttnn tensors.
        // Unlike ttml.ops.distributed.* these do NOT register graph nodes, so they can be
        // freely invoked from FSDP pre/post hooks without polluting the autograd graph.
        py_distributed.def(
            "all_gather",
            &ttml::ttnn_fixed::distributed::all_gather,
            nb::arg("tensor"),
            nb::arg("dim"),
            nb::arg("cluster_axis") = nb::none(),
            "Raw all_gather without autograd tracking. Returns a new ttnn::Tensor.");
        py_distributed.def(
            "reduce_scatter",
            &ttml::ttnn_fixed::distributed::reduce_scatter,
            nb::arg("tensor"),
            nb::arg("dim"),
            nb::arg("cluster_axis") = nb::none(),
            "Raw reduce_scatter without autograd tracking. Returns a new ttnn::Tensor.");
        py_distributed.def(
            "all_reduce",
            &ttml::ttnn_fixed::distributed::all_reduce,
            nb::arg("tensor"),
            nb::arg("cluster_axis") = nb::none(),
            "Raw all_reduce without autograd tracking. Returns a new ttnn::Tensor.");

        py_distributed.def(
            "placements_per_axis",
            [](const ttnn::Tensor& tensor) {
                return placements_list(ttml::core::distributed::placements_per_axis(tensor));
            },
            nb::arg("tensor"),
            "`tensor`'s placement on each mesh axis.");
        py_distributed.def(
            "set_placements_per_axis",
            [](ttnn::Tensor& tensor,
               const std::vector<tt::tt_metal::distributed::MeshMapperConfig::Placement>& placements) {
                ttml::core::distributed::set_placements_per_axis(
                    tensor,
                    ttsl::SmallVector<tt::tt_metal::distributed::MeshMapperConfig::Placement>(
                        placements.begin(), placements.end()));
            },
            nb::arg("tensor"),
            nb::arg("placements"),
            "Relabels `tensor` with `placements`, one per axis of its device mesh.");
        py_distributed.def(
            "is_sharded_on_axis",
            &ttml::core::distributed::is_sharded_on_axis,
            nb::arg("tensor"),
            nb::arg("axis"),
            "True when `tensor`'s TensorTopology is Shard on mesh axis `axis` of the mesh `tensor` is on; a collapsed "
            "1-D label counts as its placement on every axis of size > 1. Raises for a host tensor, or for a label "
            "that is neither per-axis nor a collapsed label covering the mesh.");

        // Bind DistributedContext methods
        using DistributedContext = tt::tt_metal::distributed::multihost::DistributedContext;
        using DistRank = tt::tt_metal::distributed::multihost::Rank;
        using DistTag = tt::tt_metal::distributed::multihost::Tag;
        auto py_dist_ctx = static_cast<nb::class_<DistributedContext>>(py_distributed.attr("DistributedContext"));
        py_dist_ctx.def_static(
            "get_current_world",
            // AutoContext's getter refuses a process that never initialized the distributed context, which
            // get_current_world() would otherwise create (starting MPI under an MPI launcher).
            []() { return ttml::autograd::ctx().get_distributed_context(); },
            "This process's current world: the whole MPI job, or its own sub-context when tt-run split the job. "
            "Raises when the distributed context is not initialized.");
        py_dist_ctx.def("size", [](DistributedContext& self) { return *self.size(); });
        py_dist_ctx.def("rank", [](DistributedContext& self) { return *self.rank(); });
        // The collectives below release the GIL while they wait, like send and recv; the class docstring states what
        // that does and does not allow.
        py_dist_ctx.def("barrier", [](DistributedContext& self) {
            nb::gil_scoped_release release;
            self.barrier();
        });
        py_dist_ctx.def(
            "all_gather_int",
            [](DistributedContext& self, std::int64_t value) -> std::vector<std::int64_t> {
                std::vector<std::int64_t> values(static_cast<std::size_t>(*self.size()));
                {
                    nb::gil_scoped_release release;
                    self.all_gather(
                        ttsl::Span<std::int64_t>(&value, 1), ttsl::Span<std::int64_t>(values.data(), values.size()));
                }
                return values;
            },
            nb::arg("value"),
            "Collective: every rank's `value`, a signed 64-bit integer, in rank order. A value outside that range "
            "raises TypeError on its own rank only, before the gather, and leaves the other ranks waiting in it.");
        py_dist_ctx.def(
            "create_sub_context",
            [](DistributedContext& self,
               const std::vector<int>& ranks,
               const std::optional<std::string>& tag) -> std::shared_ptr<DistributedContext> {
                // tt-metal refuses a bad list or tag (std::invalid_argument, so ValueError) before any message.
                const ttsl::Span<int> members(const_cast<int*>(ranks.data()), ranks.size());
                nb::gil_scoped_release release;
                if (tag.has_value()) {
                    return tt::tt_metal::experimental::DistributedContext::create_sub_context(self, members, *tag);
                }
                return self.create_sub_context(members);
            },
            nb::arg("ranks"),
            nb::arg("tag") = nb::none(),
            "Collective over the listed ranks only: a new context of `ranks` (distinct ranks of this context, this "
            "one included), numbered in list order. Every listed rank must pass the same list and tag, or they wait "
            "for each other forever; a bad list raises ValueError.\n\n"
            "Without `tag`, the group is made under MPI tag 0, so no tag-0 send or recv may be outstanding between the "
            "listed ranks. With `tag` (1 to 255 bytes of UTF-8), the launcher's runtime matches the members instead; "
            "a list of several ranks then needs supports_tagged_sub_context(), two threads making tagged contexts at "
            "the same time need distinct tags, and the call takes milliseconds, so make such a context once and keep "
            "it.");
        py_dist_ctx.def(
            "supports_tagged_sub_context",
            [](DistributedContext& self) {
                return tt::tt_metal::experimental::DistributedContext::supports_tagged_sub_context(self);
            },
            "Whether create_sub_context(ranks, tag=...) can make a context of several ranks here: under MPI, a job "
            "launched by mpirun, prterun or tt-run (srun --mpi=pmix is not enough), with an MPI library that has "
            "MPI_Comm_create_from_group. True for a single-host context without MPI, whose only list is this rank.");
        // Byte-level point-to-point primitives — pure host-MPI, no device or
        // mesh-socket dependency. These are the operations the C++ training
        // stack uses underneath SocketManager (e.g. for the multi-host socket
        // descriptor handshake in mesh_socket_utils.cpp). Exposed here so
        // tests can validate them directly without going through MeshSocket,
        // which requires sender_mesh_id != receiver_mesh_id (not satisfied
        // on Galaxy single-mesh layouts).
        py_dist_ctx.def(
            "send",
            [](DistributedContext& self, nb::bytes data, int dest, int tag) {
                // DistributedContext::send takes Span<std::byte> (non-const),
                // but underlying MPI_Send treats it as readonly.
                auto* ptr = reinterpret_cast<std::byte*>(const_cast<char*>(data.c_str()));
                nb::gil_scoped_release release;
                self.send(ttsl::Span<std::byte>(ptr, data.size()), DistRank{dest}, DistTag{tag});
            },
            nb::arg("data"),
            nb::arg("dest"),
            nb::arg("tag") = 0);
        py_dist_ctx.def(
            "recv",
            [](DistributedContext& self, std::size_t nbytes, int source, int tag) -> nb::bytes {
                auto result = nb::steal<nb::bytes>(PyBytes_FromStringAndSize(nullptr, static_cast<Py_ssize_t>(nbytes)));
                if (!result.is_valid()) {
                    throw nb::python_error();
                }
                auto* ptr = reinterpret_cast<std::byte*>(PyBytes_AsString(result.ptr()));
                {
                    nb::gil_scoped_release release;
                    self.recv(ttsl::Span<std::byte>(ptr, nbytes), DistRank{source}, DistTag{tag});
                }
                return result;
            },
            nb::arg("nbytes"),
            nb::arg("source"),
            nb::arg("tag") = 0);
        py_dist_ctx.def("duplicate", [](DistributedContext& self) -> std::shared_ptr<DistributedContext> {
            nb::gil_scoped_release release;
            return self.duplicate();
        });

        // Bind SocketManager methods
        auto py_socket_manager =
            static_cast<nb::class_<ttml::core::distributed::SocketManager>>(py_distributed.attr("SocketManager"));
        using SocketManager = ttml::core::distributed::SocketManager;
        using Rank = ttml::core::distributed::Rank;
        using SocketType = ttnn::distributed::SocketType;
        py_socket_manager.def(nb::init<SocketType>());
        py_socket_manager.def(
            "send",
            [](SocketManager& self,
               const ttml::autograd::Tensor& tensor,
               DistributedContext* distributed_ctx,
               int rank,
               bool use_grad) {
                // TODO: Refactor binding of DistributedContext so we don't need this hack
                std::shared_ptr<DistributedContext> ctx(distributed_ctx, [](DistributedContext*) {});
                if (use_grad) {
                    self.send(tensor.get_grad(), ctx, Rank{rank});
                } else {
                    self.send(tensor.get_value(), ctx, Rank{rank});
                }
            },
            nb::arg("tensor"),
            nb::arg("distributed_ctx"),
            nb::arg("rank"),
            nb::arg("use_grad") = false);
        py_socket_manager.def(
            "recv",
            [](SocketManager& self,
               ttml::autograd::Tensor& tensor,
               DistributedContext* distributed_ctx,
               int rank,
               bool use_grad) -> ttml::autograd::Tensor& {
                // TODO: Refactor binding of DistributedContext so we don't need this hack
                std::shared_ptr<DistributedContext> ctx(distributed_ctx, [](DistributedContext*) {});
                if (use_grad) {
                    if (!tensor.is_grad_initialized()) {
                        tensor.set_grad(ttnn::empty_like(tensor.get_value()));
                    }
                    auto filled = self.recv(tensor.get_grad(), ctx, Rank{rank});
                    tensor.set_grad(filled);
                } else {
                    self.recv_value(tensor, ctx, Rank{rank});
                }
                return tensor;
            },
            nb::arg("tensor"),
            nb::arg("distributed_ctx"),
            nb::arg("rank"),
            nb::arg("use_grad") = false,
            nb::rv_policy::reference);
    }

    // TTProfiler method bindings
    {
        auto py_profiler = static_cast<nb::class_<ttml::core::TTProfiler>>(m.attr("TTProfiler"));
        py_profiler.def("is_enabled", &ttml::core::TTProfiler::is_enabled, "Check if profiler is enabled");
        py_profiler.def("enable", &ttml::core::TTProfiler::enable, "Enable profiler");
        py_profiler.def("disable", &ttml::core::TTProfiler::disable, "Disable profiler");
        py_profiler.def(
            "get_naive_profiling",
            &ttml::core::TTProfiler::get_naive_profiling,
            "Check if TTML_NAIVE_PROFILER env var is set");
        py_profiler.def(
            "read_results",
            [](const ttml::core::TTProfiler& self,
               ttnn::distributed::MeshDevice& device,
               const std::string& noop_identifier,
               bool dump_results) {
                self.read_results(&device, noop_identifier, dump_results, 5U, tt::tt_metal::ProfilerReadState::NORMAL);
            },
            nb::arg("device"),
            nb::arg("noop_identifier") = "noop_identifier",
            nb::arg("dump_results") = false,
            "Insert a profiler marker. Synchronizes device and emits a timestamp (naive mode) "
            "or inserts noop markers for Tracy profiling. "
            "When dump_results is True, also flushes device profiling data to disk.");
    }

    // MemoryUsageTracker bindings under core.utils
    {
        auto py_utils = static_cast<nb::module_>(m.attr("utils"));

        // Create a MemoryUsageTracker submodule
        py_utils.def_submodule("MemoryUsageTracker", "Memory usage tracking utilities");
        auto py_tracker = static_cast<nb::module_>(py_utils.attr("MemoryUsageTracker"));

        // Note: RunMode enum is already registered by ttnn as ttnn.graph.RunMode
        // Users should use ttnn.graph.RunMode.NORMAL or ttnn.graph.RunMode.NO_DISPATCH

        // Internal holder for the non-movable ScopeGuard - allocated on heap
        struct ScopeGuardHolder {
            ttnn::ScopeGuard guard;

            explicit ScopeGuardHolder(tt::tt_metal::IGraphProcessor::RunMode mode) :
                guard(ttml::utils::MemoryUsageTracker::begin_capture(mode)) {
            }

            void release() {
                guard.release();
            }
        };

        // MemoryUsageGuard - Python-friendly wrapper using shared_ptr to heap-allocated holder
        struct MemoryUsageGuard {
            std::shared_ptr<ScopeGuardHolder> holder;

            explicit MemoryUsageGuard(tt::tt_metal::IGraphProcessor::RunMode mode) :
                holder(std::make_shared<ScopeGuardHolder>(mode)) {
            }

            MemoryUsageGuard() = default;

            void release() {
                if (holder) {
                    holder->release();
                }
            }
        };

        nb::class_<MemoryUsageGuard>(py_tracker, "MemoryUsageGuard")
            .def(
                nb::init<tt::tt_metal::IGraphProcessor::RunMode>(),
                nb::arg("mode") = tt::tt_metal::IGraphProcessor::RunMode::NORMAL)
            .def("release", &MemoryUsageGuard::release, "Release the guard without calling cleanup (end_capture/clear)")
            .def("__enter__", [](MemoryUsageGuard& self) -> MemoryUsageGuard& { return self; })
            .def("__exit__", [](MemoryUsageGuard& self, nb::object, nb::object, nb::object) {
                // On context exit, release the guard to prevent automatic cleanup
                // User is expected to call end_capture/print_memory_usage/clear manually
                self.release();
                return false;
            });

        py_tracker.def(
            "begin_capture",
            [](tt::tt_metal::IGraphProcessor::RunMode mode) { return MemoryUsageGuard(mode); },
            nb::arg("mode") = tt::tt_metal::IGraphProcessor::RunMode::NORMAL,
            R"doc(
            Begin capturing memory usage.

            Args:
                mode: Run mode for the graph processor (NORMAL or NO_DISPATCH).
                      Use NO_DISPATCH to measure memory usage of models that don't fit in device memory.

            Returns:
                A MemoryUsageGuard object. The guard will automatically call end_capture()
                and clear() when destroyed, unless release() is called first.

            Example:
                # Manual control (recommended for matching C++ behavior)
                guard = MemoryUsageTracker.begin_capture()
                # ... operations ...
                MemoryUsageTracker.snapshot("CHECKPOINT")
                # ... more operations ...
                MemoryUsageTracker.end_capture("FINAL")
                MemoryUsageTracker.print_memory_usage()
                MemoryUsageTracker.clear()
                guard.release()  # Prevent double cleanup

            Warning:
                Not thread safe.
            )doc");

        py_tracker.def(
            "end_capture",
            &ttml::utils::MemoryUsageTracker::end_capture,
            nb::arg("name") = ttml::utils::MemoryUsageTracker::kDefaultTraceName,
            R"doc(
            End capturing memory usage and store the trace with the given name.

            Args:
                name: The name to store the trace under (default: "END_TRACE")

            Note:
                If capture is not active, this function does nothing.
                Not thread safe.
            )doc");

        py_tracker.def(
            "snapshot",
            &ttml::utils::MemoryUsageTracker::snapshot,
            nb::arg("name"),
            R"doc(
            Create a checkpoint: save current trace with given name and start a new capture.

            This function:
            1. Ends the current capture and saves the trace with the given name
            2. Starts a new capture session

            Args:
                name: The name for this checkpoint

            Raises:
                RuntimeError: If capture is not active

            Note:
                Not thread safe.
            )doc");

        py_tracker.def(
            "get_dram_usage",
            &ttml::utils::MemoryUsageTracker::get_dram_usage,
            nb::arg("name") = ttml::utils::MemoryUsageTracker::kDefaultTraceName,
            R"doc(
            Get DRAM usage of captured trace by name.

            Args:
                name: The name of the trace (default: "END_TRACE")

            Returns:
                DRAMUsage object with peak, total_allocations, and total_deallocations fields

            Raises:
                RuntimeError: If the named trace doesn't exist, or if more than one
                    segment shares the name (use get_dram_usage_all() for duplicates)

            Note:
                Not thread safe.
            )doc");

        py_tracker.def(
            "get_dram_usage_all",
            &ttml::utils::MemoryUsageTracker::get_dram_usage_all,
            R"doc(
            Get DRAM usage of all captured traces.

            Returns:
                List of tuples (trace_name, DRAMUsage) in capture order

            Note:
                Not thread safe.
            )doc");

        py_tracker.def(
            "get_l1_usage",
            &ttml::utils::MemoryUsageTracker::get_l1_usage,
            nb::arg("name") = ttml::utils::MemoryUsageTracker::kDefaultTraceName,
            R"doc(
            Get L1 usage of captured trace by name.

            Args:
                name: The name of the trace (default: "END_TRACE")

            Returns:
                L1UsagePerCore object with peak_cb, peak_l1, and peak_total fields

            Raises:
                RuntimeError: If the named trace doesn't exist, or if more than one
                    segment shares the name (use get_l1_usage_all() for duplicates)

            Note:
                Not thread safe.
            )doc");

        py_tracker.def(
            "get_l1_usage_all",
            &ttml::utils::MemoryUsageTracker::get_l1_usage_all,
            R"doc(
            Get L1 usage of all captured traces.

            Returns:
                List of tuples (trace_name, L1UsagePerCore) in capture order

            Note:
                Not thread safe.
            )doc");

        py_tracker.def(
            "get_trace_names",
            &ttml::utils::MemoryUsageTracker::get_trace_names,
            R"doc(
            Get all trace names in order they were captured.

            Returns:
                List of trace names

            Note:
                Not thread safe.
            )doc");

        py_tracker.def(
            "print_memory_usage",
            &ttml::utils::MemoryUsageTracker::print_memory_usage,
            R"doc(
            Print memory usage summary for all captured traces.

            Prints detailed information including:
            - Per-segment DRAM usage (peak, allocations, deallocations)
            - Cumulative DRAM usage (peak, current)
            - L1 usage per core (CB, buffer, total)

            Note:
                Not thread safe.
            )doc");

        py_tracker.def(
            "clear",
            &ttml::utils::MemoryUsageTracker::clear,
            R"doc(
            Clear all stored traces.

            Note:
                Not thread safe.
            )doc");
    }
}

}  // namespace ttml::nanobind::core
