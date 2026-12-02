// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_nanobind.hpp"

#include <exception>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

#include <tuple>
#include <cstdint>

#include "ttnn/device.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include "device/groupnorm_device_operation.hpp"
#include "device/groupnorm_planner.hpp"
#include "device/groupnorm_program_factory.hpp"
#include "groupnorm.hpp"
#include "groupnorm_grid_utils.hpp"
#include "groupnorm_input_mask.hpp"

namespace ttnn::operations::normalization::detail {

namespace {

namespace gn = ttnn::operations::normalization::group_norm;

// Every support refusal reaches Python as the builtin NotImplementedError; structural errors stay ValueError
// (std::invalid_argument). Any other exception falls through to the next translator.
void translate_group_norm_refusal(const std::exception_ptr& exception, void* /*payload*/) {
    try {
        std::rethrow_exception(exception);
    } catch (const gn::SupportRefusal& refusal) {
        PyErr_SetString(PyExc_NotImplementedError, refusal.what());
    } catch (const gn::PlanNotImplemented& refusal) {
        PyErr_SetString(PyExc_NotImplementedError, refusal.what());
    } catch (...) {
        throw;
    }
}

// The planner group_norm runs, without a launch: raises the op's refusals, returns the solved plan's scalars. Tests
// use it to check which residency regime a shape lands in.
nb::dict plan_group_norm(
    const Tensor& input_tensor,
    int num_groups,
    float epsilon,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    bool inplace,
    const std::optional<MemoryConfig>& memory_config) {
    gn::GroupNormParams params =
        gn::check_support(input_tensor, num_groups, weight, bias, epsilon, inplace, memory_config);
    const std::optional<Tensor> no_output;
    params.l1_budget = gn::l1_budget_before_output(input_tensor, no_output);
    const gn::GroupNormInputs tensors{.input = input_tensor, .gamma = weight, .beta = bias, .output = no_output};
    const gn::planner::Plan& plan = gn::planner::solve_plan(gn::plan_inputs(params, tensors));

    nb::dict out;
    out["N"] = plan.N;
    out["HW"] = plan.HW;
    out["C"] = plan.C;
    out["G"] = plan.G;
    out["Ht"] = plan.Ht;
    out["Wt"] = plan.Wt;
    out["Cg"] = plan.Cg;
    out["span_tiles"] = plan.span_tiles;
    out["gps"] = plan.gps;
    out["S"] = plan.S;
    out["gx"] = plan.gx;
    out["W"] = plan.W;
    out["G_core"] = plan.G_core;
    out["U"] = plan.U;
    out["P"] = plan.P;
    out["cpi"] = plan.cpi;
    out["h"] = plan.h;
    out["T"] = plan.T;
    out["R"] = plan.R;
    out["rows_core_max"] = plan.rows_core_max;
    out["B_max"] = plan.B_max;
    out["K_max"] = plan.K_max;
    out["K_alloc"] = plan.K_alloc;
    out["stream"] = plan.stream;
    out["is_rm"] = plan.is_rm;
    out["has_gamma"] = plan.has_gamma;
    out["has_beta"] = plan.has_beta;
    out["grid_x"] = plan.grid_x;
    out["grid_y"] = plan.grid_y;
    out["l1_budget"] = plan.l1_budget;
    out["footprint"] = plan.footprint;
    out["out_writer_chunks"] = plan.out_writer_chunks;
    out["out_l1"] = plan.out_l1;
    out["sharded"] = plan.sharded;
    out["in_place"] = plan.in_place;
    out["map_period"] = plan.map_period;
    out["vc_last"] = plan.vc_last;
    out["NU"] = plan.NU;
    out["NSEG"] = plan.NSEG;
    out["ops_path"] = plan.ops_path;
    out["stage_pages"] = plan.stage_pages;
    out["col_mask"] = plan.col_mask;
    out["mcast_row_major"] = plan.mcast_row_major;
    out["ring_pages"] = plan.ring_pages;
    out["pilot_cols"] = plan.pilot_cols;
    out["gather_rows"] = plan.gather_rows;
    out["exact_moments"] = plan.exact_moments;
    out["in_depth"] = plan.in_depth;
    return out;
}

void bind_group_norm(nb::module_& mod) {
    nb::register_exception_translator(&translate_group_norm_refusal);

    ttnn::bind_function<"group_norm">(
        mod,
        R"doc(
        GroupNorm over an (N, 1, HW, C) channels-last activation.

        Two-pass shifted-moment statistics on a row-split multi-core grid; per-core partials are gathered to a
        per-unit root, finalized to [rstd, mean], multicast back, expanded per channel and applied as
        y = x * a - b' (a = rstd * weight, b' = mean * a - bias).

        Args:
            input_tensor (ttnn.Tensor): (N, 1, HW, C); bfloat16 / float32 / bfloat8_b, TILE or ROW_MAJOR;
                DRAM / L1 interleaved, or L1 BLOCK_SHARDED / HEIGHT_SHARDED.
            num_groups (int): groups; must divide C.

        Keyword Args:
            epsilon (float): > 0. Defaults to 1e-12.
            weight (ttnn.Tensor, optional): (1, 1, 1, C) scale.
            bias (ttnn.Tensor, optional): (1, 1, 1, C) shift; same dtype and layout as weight.
            inplace (bool): sharded input only: write the result over the input shard and return the input.
                Defaults to False.
            memory_config (ttnn.MemoryConfig, optional): interleaved input: DRAM (default) or L1 interleaved
                output; sharded input: None or the input's own config.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): accepted and ignored; the kernels
                need fp32 Dest accumulation and pick their own math fidelity.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.

        Returns:
            ttnn.Tensor: the normalized tensor, the input's dtype; TILE interleaved for an interleaved input,
            the input's layout and shard spec for a sharded one.

        Raises:
            ValueError: structural errors (rank, shape[1], num_groups, weight / bias shape, epsilon, inplace,
                memory_config).
            NotImplementedError: inputs outside the support contract, or no plan that fits (L1, shard grid).
        )doc",
        &ttnn::group_norm,
        nb::arg("input_tensor"),
        nb::arg("num_groups"),
        nb::kw_only(),
        nb::arg("epsilon") = 1e-12,
        nb::arg("weight") = nb::none(),
        nb::arg("bias") = nb::none(),
        nb::arg("inplace") = false,
        nb::arg("memory_config") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("output_tensor") = nb::none());

    mod.def(
        "group_norm_plan",
        &plan_group_norm,
        "The plan group_norm would run for these inputs, without a launch. Raises the op's refusals; returns the "
        "plan's scalars as a dict.",
        nb::arg("input_tensor"),
        nb::arg("num_groups"),
        nb::kw_only(),
        nb::arg("epsilon") = 1e-12,
        nb::arg("weight") = nb::none(),
        nb::arg("bias") = nb::none(),
        nb::arg("inplace") = false,
        nb::arg("memory_config") = nb::none());
}

void bind_normalization_group_norm_helpers(nb::module_& mod) {
    // Kept for surviving callers of the native op's helpers:
    //   create_group_norm_input_mask -> ttnn.experimental.dit_fused_distributed_groupnorm callers (tt_dit)
    //   determine_expected_group_norm_sharded_config_and_grid_size -> sharded input layout helper
    mod.def(
        "create_group_norm_input_mask",
        [](std::int64_t num_channel,
           std::int64_t num_groups,
           std::int64_t num_cores_across_channel,
           DataType data_type,
           std::int64_t tile_height,
           std::int64_t tile_width,
           std::int64_t rows_in_last_tile) {
            return create_group_norm_input_mask(
                num_channel,
                num_groups,
                num_cores_across_channel,
                data_type,
                tile_height,
                tile_width,
                rows_in_last_tile);
        },
        nb::arg("num_channel"),
        nb::arg("num_groups"),
        nb::arg("num_cores_across_channel"),
        nb::arg("data_type") = DataType::BFLOAT16,
        nb::arg("tile_height") = 32,
        nb::arg("tile_width") = 32,
        nb::arg("rows_in_last_tile") = 0,
        R"doc(
            C++ implementation of create_group_norm_input_mask.
            Returns a ttnn.Tensor of shape [1, num_groups, 32, 32*block_wt], dtype=ttnn.DataType.BFLOAT16.

            rows_in_last_tile (= ``logical_hw % 32``) is for non-tile-aligned H*W. It appends a
            second set of groups -- shape becomes [1, 2*num_groups, 32, 32*block_wt] -- identical
            to the first but with rows >= rows_in_last_tile zeroed, which group_norm selects on
            each batch's final row-tile. Leave at 0 for tile-aligned H*W; without it, group_norm
            derives the second set with a device-side multiply+concat on every call.
        )doc");
    mod.def(
        "determine_expected_group_norm_sharded_config_and_grid_size",
        [](ttnn::MeshDevice* device,
           std::uint32_t num_channels,
           int num_groups,
           std::uint32_t input_nhw,
           bool is_height_sharded,
           bool is_row_major) {
            TT_FATAL(
                device != nullptr,
                "determine_expected_group_norm_sharded_config_and_grid_size: device must not be null.");
            const auto grid = device->compute_with_storage_grid_size();
            auto result = ttnn::operations::normalization::determine_expected_group_norm_sharded_config_and_grid_size(
                grid, num_channels, num_groups, input_nhw, is_height_sharded, is_row_major);
            return std::make_tuple(result.memory_config, result.core_grid);
        },
        nb::kw_only(),
        nb::arg("device"),
        nb::arg("num_channels"),
        nb::arg("num_groups"),
        nb::arg("input_nhw"),
        nb::arg("is_height_sharded"),
        nb::arg("is_row_major") = false,
        R"doc(
    Derive sharded memory config and grid for group norm.

    - num_channels must be divisible by num_groups and 32 (tile width).
    - input_nhw is N*H*W in logical units; padded to core multiples.
    - If is_height_sharded: shard along NHW only; channels per core is all C.
      Otherwise: shard across channels and NHW (BLOCK_SHARDED).
    - is_row_major toggles shard shape orientation.

    Keyword-only arguments. Uses ``device.compute_with_storage_grid_size()``.

    Returns: ``(MemoryConfig, CoreGrid)`` for L1 height- or block-sharded group norm.
        )doc");
}
}  // namespace

void bind_normalization_group_norm(nb::module_& mod) {
    bind_group_norm(mod);
    bind_normalization_group_norm_helpers(mod);
}

}  // namespace ttnn::operations::normalization::detail
