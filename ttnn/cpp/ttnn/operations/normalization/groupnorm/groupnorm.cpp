// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm.hpp"

#include <mutex>
#include <stdexcept>
#include <string_view>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>

#include "device/groupnorm_device_operation.hpp"
#include "ttnn/operations/core/core.hpp"

namespace ttnn {

namespace {

constexpr std::string_view kRemovalIssue = "TODO(#<removal issue>)";

// group_norm runs inside per-step model loops, so each argument warns once per process, not per call.
void warn_once(std::once_flag& flag, std::string_view arg, std::string_view effect) {
    std::call_once(flag, [&] {
        log_warning(
            tt::LogOp,
            "ttnn.group_norm: '{}' is deprecated and {}. It will be removed after the deprecation period; see {}.",
            arg,
            effect,
            kRemovalIssue);
    });
}

// The native op took weight / bias packed per channel-splitting core by create_group_norm_weight_bias_rm, as
// (1, 1, K, 32). The core count that packing used is not recoverable from the tensor, so it is refused rather than
// unpacked.
void refuse_packed_affine(const std::optional<Tensor>& t, std::string_view name, uint32_t C) {
    if (!t.has_value()) {
        return;
    }
    const auto& s = t->logical_shape();
    if (s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] != 1 && s[3] == tt::constants::TILE_WIDTH) {
        throw std::invalid_argument(fmt::format(
            "group_norm: {} has the native op's packed shape {}; pass the plain (1, 1, 1, {}) tensor instead of the "
            "output of create_group_norm_weight_bias_rm",
            name,
            s,
            C));
    }
}

}  // namespace

Tensor group_norm(
    const Tensor& input_tensor,
    int num_groups,
    float epsilon,
    const std::optional<Tensor>& input_mask,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<DataType> dtype,
    std::optional<CoreGrid> core_grid,
    std::optional<bool> inplace,
    std::optional<Layout> output_layout,
    std::optional<int> num_out_blocks,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<Tensor>& negative_mask,
    bool use_welford,
    const std::optional<Tensor>& output_tensor) {
    namespace gn = operations::normalization::group_norm;
    TT_FATAL(num_groups > 0, "num_groups must be greater than 0");

    static std::once_flag input_mask_warned, negative_mask_warned, core_grid_warned, num_out_blocks_warned,
        use_welford_warned, dtype_warned, output_layout_warned, compute_kernel_config_warned;
    if (input_mask.has_value()) {
        warn_once(input_mask_warned, "input_mask", "ignored: the op builds its own group masks");
    }
    if (negative_mask.has_value()) {
        warn_once(negative_mask_warned, "negative_mask", "ignored: the op builds its own group masks");
    }
    if (core_grid.has_value()) {
        warn_once(core_grid_warned, "core_grid", "ignored: the op picks its own core grid");
    }
    if (num_out_blocks.has_value()) {
        warn_once(num_out_blocks_warned, "num_out_blocks", "ignored: the op sizes its own L1 blocking");
    }
    if (use_welford) {
        warn_once(
            use_welford_warned,
            "use_welford",
            "ignored: the op always computes two-pass statistics with fp32 accumulation, which is what it requested");
    }
    if (dtype.has_value()) {
        warn_once(dtype_warned, "dtype", "only checked: the output always has the input's dtype");
        TT_FATAL(
            *dtype == input_tensor.dtype(),
            "group_norm output dtype must match input dtype ({}), got dtype={}",
            input_tensor.dtype(),
            *dtype);
    }
    if (output_layout.has_value()) {
        warn_once(
            output_layout_warned,
            "output_layout",
            "applied with a ttnn.to_layout on the result; call ttnn.to_layout on the output instead");
    }
    if (compute_kernel_config.has_value()) {
        // Not on the removal list: the argument stays for caller compatibility, only its value is unused.
        std::call_once(compute_kernel_config_warned, [] {
            log_warning(
                tt::LogOp,
                "ttnn.group_norm: 'compute_kernel_config' is ignored: the op needs fp32 Dest accumulation and picks "
                "its own math fidelity.");
        });
    }

    // Unset inplace runs in place exactly where native's default (true) succeeded: a sharded input with no
    // preallocated output and no layout change. Native's default threw everywhere else, so those calls now run out
    // of place.
    const bool in_place = inplace.value_or(
        input_tensor.is_sharded() && input_tensor.memory_config().shard_spec().has_value() &&
        !output_tensor.has_value() && !(output_layout.has_value() && *output_layout != input_tensor.layout()));
    if (output_layout.has_value()) {
        TT_FATAL(
            !(in_place && *output_layout != input_tensor.layout()),
            "In-place operation not allowed: Input and output tensor layouts differ. (input_layout={}, "
            "output_layout={})",
            input_tensor.layout(),
            *output_layout);
        TT_FATAL(
            !(output_tensor.has_value() && output_tensor->layout() != *output_layout),
            "group_norm: output_layout ({}) differs from output_tensor's layout ({})",
            *output_layout,
            output_tensor->layout());
    }
    const auto& shape = input_tensor.logical_shape();
    if (shape.rank() == 4) {
        refuse_packed_affine(weight, "weight", shape[3]);
        refuse_packed_affine(bias, "bias", shape[3]);
    }

    // The support contract is checked before the output is allocated; the plan is solved in the program key.
    auto params = gn::check_support(input_tensor, num_groups, weight, bias, epsilon, in_place, memory_config);
    TT_FATAL(
        !(in_place && output_tensor.has_value()),
        "group_norm: output_tensor cannot be combined with inplace=True (the output is the input)");
    // The planner takes the output's own bytes off the budget itself, so the budget is measured before the prim
    // allocates the output.
    params.l1_budget = gn::l1_budget_before_output(input_tensor, output_tensor);
    Tensor output = ttnn::prim::group_norm(input_tensor, weight, bias, output_tensor, params);
    if (output_layout.has_value() && output.layout() != *output_layout) {
        output = ttnn::to_layout(output, *output_layout);
    }
    return output;
}

}  // namespace ttnn
