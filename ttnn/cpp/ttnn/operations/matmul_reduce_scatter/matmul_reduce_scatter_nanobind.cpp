// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "matmul_reduce_scatter_nanobind.hpp"

#include <array>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>
#include <tt_stl/assert.hpp>

#include "device/matmul_reduce_scatter_device_operation_types.hpp"
#include "matmul_reduce_scatter.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

namespace {

// A support refusal reaches Python as the ttnn.operations._op_contract exception of the same name, the
// NotImplementedError subclasses the eval harness recognizes as a deliberate refusal. Any other exception
// falls through to the next translator.
void translate_support_refusal(const std::exception_ptr& exception, void* /*payload*/) {
    try {
        std::rethrow_exception(exception);
    } catch (const UnsupportedAxisValue& refusal) {
        const nb::object type = nb::module_::import_("ttnn.operations._op_contract").attr("UnsupportedAxisValue");
        PyErr_SetString(type.ptr(), refusal.what());
    } catch (...) {
        throw;  // not a refusal: the next translator takes it
    }
}

using IntField = std::optional<int32_t> PlanOverrides::*;
using StrField = std::optional<std::string> PlanOverrides::*;

constexpr std::array<std::pair<const char*, IntField>, 41> kIntKeys{{
    {"fold", &PlanOverrides::fold},
    {"fold_rule", &PlanOverrides::fold_rule},
    {"reread", &PlanOverrides::reread},
    {"kb_rule", &PlanOverrides::kb_rule},
    {"col_sb", &PlanOverrides::col_sb},
    {"kb_res0", &PlanOverrides::kb_res0},
    {"ro", &PlanOverrides::ro},
    {"bal", &PlanOverrides::bal},
    {"vw", &PlanOverrides::vw},
    {"narrow", &PlanOverrides::narrow},
    {"chunks", &PlanOverrides::chunks},
    {"ncol", &PlanOverrides::ncol},
    {"res_kt", &PlanOverrides::res_kt},
    {"kb", &PlanOverrides::kb},
    {"port_batch", &PlanOverrides::port_batch},
    {"feed_ahead", &PlanOverrides::feed_ahead},
    {"d_stream", &PlanOverrides::d_stream},
    {"stagger", &PlanOverrides::stagger},
    {"finish_lag", &PlanOverrides::finish_lag},
    {"half_sync", &PlanOverrides::half_sync},
    {"push_depth", &PlanOverrides::push_depth},
    {"push_order", &PlanOverrides::push_order},
    {"push_async", &PlanOverrides::push_async},
    {"res_spread", &PlanOverrides::res_spread},
    {"sh_ahead", &PlanOverrides::sh_ahead},
    {"st_ahead", &PlanOverrides::st_ahead},
    {"d_shared", &PlanOverrides::d_shared},
    {"d_land", &PlanOverrides::d_land},
    {"d_fin", &PlanOverrides::d_fin},
    {"sh_last", &PlanOverrides::sh_last},
    {"p4f", &PlanOverrides::p4f},
    {"sh_stagger", &PlanOverrides::sh_stagger},
    {"ms", &PlanOverrides::ms},
    {"dest_res", &PlanOverrides::dest_res},
    {"dr_half", &PlanOverrides::dr_half},
    {"row_mop", &PlanOverrides::row_mop},
    {"dr_spill", &PlanOverrides::dr_spill},
    {"fs", &PlanOverrides::fs},
    {"ff", &PlanOverrides::ff},
    {"ff_ahead", &PlanOverrides::ff_ahead},
    {"fpm", &PlanOverrides::fpm},
}};

constexpr std::array<std::pair<const char*, StrField>, 5> kStrKeys{{
    {"landing", &PlanOverrides::landing},
    {"strip", &PlanOverrides::strip},
    {"sd2_stack", &PlanOverrides::sd2_stack},
    {"sb_split", &PlanOverrides::sb_split},
    {"fs_r", &PlanOverrides::fs_r},
}};

// The package's PLAN_OVERRIDES, read at call time (a test mutates it in place, never rebinds it, so the dict object is
// looked up once). Keys outside the planner's PLAN_KEYS
// and None values are ignored, as the Python entry did. Called with the GIL held.
PlanOverrides read_plan_overrides() {
    static const nb::dict* package_overrides = new nb::dict(nb::cast<nb::dict>(
        nb::module_::import_("ttnn.operations.matmul_reduce_scatter.matmul_reduce_scatter").attr("PLAN_OVERRIDES")));
    const nb::dict& overrides = *package_overrides;
    PlanOverrides result;
    if (overrides.empty()) {
        return result;
    }
    for (const auto& [key, field] : kIntKeys) {
        if (overrides.contains(key)) {
            const nb::object value = overrides[key];
            if (!value.is_none()) {
                result.*field = nb::cast<int32_t>(nb::int_(value));
            }
        }
    }
    for (const auto& [key, field] : kStrKeys) {
        if (overrides.contains(key)) {
            const nb::object value = overrides[key];
            if (!value.is_none()) {
                result.*field = nb::cast<std::string>(nb::str(value));
            }
        }
    }
    return result;
}

std::variant<Tensor, std::tuple<Tensor, Tensor>> call_matmul_reduce_scatter(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t scatter_dim,
    tt::tt_fabric::Topology topology,
    std::optional<int32_t> num_links,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    std::optional<int32_t> split_width,
    const std::optional<tt::tt_metal::MemoryConfig>& split_memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::vector<std::optional<Tensor>>& output_tensors) {
    TT_FATAL(
        !output_tensor.has_value() || output_tensors.empty(),
        "matmul_reduce_scatter: pass output_tensor (one output) or output_tensors (one per output), not both");
    // output_tensor is the single-output spelling of output_tensors=[output_tensor]
    const std::vector<std::optional<Tensor>> outputs =
        output_tensor.has_value() ? std::vector<std::optional<Tensor>>{output_tensor} : output_tensors;
    PlanOverrides overrides = read_plan_overrides();
    const nb::gil_scoped_release release;
    return ttnn::matmul_reduce_scatter(
        input_tensor,
        weight,
        cluster_axis,
        scatter_dim,
        topology,
        num_links,
        compute_kernel_config,
        memory_config,
        split_width,
        split_memory_config,
        overrides,
        outputs);
}

}  // namespace

void bind_matmul_reduce_scatter_operation(nb::module_& mod) {
    nb::register_exception_translator(&translate_support_refusal);

    ttnn::bind_function<"matmul_reduce_scatter">(
        mod,
        R"doc(
        Fused row-parallel linear over a mesh axis: every chip multiplies its K-slice (input_tensor @ weight), the
        group along cluster_axis sums the G partials (fp32 adds, bf16 on the wire) and each chip keeps its 1/G block
        of rows (scatter_dim -2) or columns (scatter_dim -1). Plan overrides are read from the package's
        PLAN_OVERRIDES dict on every call.

        Args:
            input_tensor (ttnn.Tensor): A, (..., M, K), every leading dim 1, DRAM interleaved, tiled.
            weight (ttnn.Tensor): W, (K, N), bfloat8_b, DRAM interleaved, tiled.

        Keyword Args:
            cluster_axis (int): the mesh axis of the reduce-scatter group.
            scatter_dim (int): -2 (rows) or -1 (columns). Defaults to -2.
            topology (ttnn.Topology): Linear or Ring. Defaults to Linear.
            num_links (int, optional): links per hop; defaults to every usable link.
            compute_kernel_config (ttnn.ComputeConfigDescriptor, optional): math fidelity (default HiFi2), approx
                mode and dst_full_sync_en; fp32 DEST is always on.
            memory_config (ttnn.MemoryConfig, optional): the output's placement (DRAM or L1 interleaved); default DRAM.
            split_width (int, optional): split each device's output at this column (multiple of 32) into two outputs.
            split_memory_config (ttnn.MemoryConfig, optional): the second output's placement; default memory_config.
            output_tensor (ttnn.Tensor, optional): the preallocated output of a call without split_width.
            output_tensors (list[ttnn.Tensor | None], optional): preallocated outputs, one per output in return order.

        Returns:
            ttnn.Tensor, or (lo, hi) with split_width.

        Raises:
            UnsupportedAxisValue: an input outside the support contract.
            ValueError: a group, Ring or link count the cluster cannot carry, or mismatched shapes.
        )doc",
        ttnn::gil_held_overload_t(
            &call_matmul_reduce_scatter,
            nb::arg("input_tensor"),
            nb::arg("weight"),
            nb::kw_only(),
            nb::arg("cluster_axis"),
            nb::arg("scatter_dim") = -2,
            nb::arg("topology") = tt::tt_fabric::Topology::Linear,
            nb::arg("num_links") = nb::none(),
            nb::arg("compute_kernel_config") = nb::none(),
            nb::arg("memory_config") = nb::none(),
            nb::arg("split_width") = nb::none(),
            nb::arg("split_memory_config") = nb::none(),
            nb::arg("output_tensor") = nb::none(),
            nb::arg("output_tensors") = std::vector<std::optional<Tensor>>{}));
}

}  // namespace ttnn::operations::matmul_reduce_scatter
