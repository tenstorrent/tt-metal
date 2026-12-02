// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm.hpp"

#include <array>
#include <mutex>
#include <unordered_set>
#include <stdexcept>
#include <string_view>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>

#include "device/groupnorm_device_operation.hpp"
#include "device/groupnorm_program_factory.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"

namespace ttnn {

namespace {

constexpr std::string_view kRemovalIssue = "TODO(#<removal issue>)";

// group_norm runs inside per-step model loops, so each warning fires once per process, not per call. A set rather
// than std::once_flag so tests can start from a clean state (reset_deprecation_warnings).
std::mutex warned_mutex;
std::unordered_set<std::string_view> warned;

bool first_warning(std::string_view key) {
    const std::lock_guard lock(warned_mutex);
    return warned.insert(key).second;
}

void warn_once(std::string_view arg, std::string_view effect) {
    if (first_warning(arg)) {
        log_warning(
            tt::LogOp,
            "ttnn.group_norm: '{}' is deprecated and {}. It will be removed after the deprecation period; see {}.",
            arg,
            effect,
            kRemovalIssue);
    }
}

// The native op read a ROW_MAJOR weight / bias as rows of 32 (create_group_norm_weight_bias_rm's (1, 1, K, 32)): the
// core holding the j-th channel shard read the per_core_Nt rows from row j * per_core_Nt, where per_core_N is the
// input's shard width (all of C for an interleaved or height-sharded input). Returns the plain (1, 1, 1, C) tensor
// that reproduces those values; nullopt when the tensor is not in that layout. A (1, 1, 1, C) tensor is always taken
// as plain, which only differs from native when C == 32 and the channels span more than one core.
std::optional<Tensor> unpack_native_affine(const std::optional<Tensor>& t, const Tensor& input) {
    constexpr uint32_t kRow = tt::constants::TILE_WIDTH;
    if (!t.has_value() || t->layout() != Layout::ROW_MAJOR) {
        return std::nullopt;
    }
    const auto& in_shape = input.logical_shape();
    const auto& s = t->logical_shape();
    if (in_shape.rank() != 4 || s.rank() < 2 || s.rank() > 4 || s[-1] != kRow) {
        return std::nullopt;
    }
    for (size_t d = 0; d + 2 < s.rank(); ++d) {
        if (s[d] != 1) {
            return std::nullopt;
        }
    }
    const uint32_t C = in_shape[3];
    const uint32_t K = s[-2];
    if (K == 1 && C == kRow) {
        return std::nullopt;
    }

    const auto& shard_spec = input.memory_config().shard_spec();
    const uint32_t chunk = input.is_sharded() && shard_spec.has_value() ? shard_spec->shape[1] : C;
    if (chunk == 0 || C % chunk != 0) {
        return std::nullopt;
    }
    const uint32_t stride = tt::round_up(chunk, kRow);
    const uint32_t count = C / chunk;
    // Packed only if create_group_norm_weight_bias_rm can produce K rows for C (n chunks of C / n padded to 32) and
    // they cover what native read for this input; anything else is a plain tensor of the wrong shape, left to the
    // op's own shape check.
    const uint64_t packed_values = static_cast<uint64_t>(K) * kRow;
    bool helper_size = false;
    for (uint32_t n = 1; n <= C && !helper_size; ++n) {
        helper_size = C % n == 0 && static_cast<uint64_t>(n) * tt::round_up(C / n, kRow) == packed_values;
    }
    if (!helper_size || packed_values < static_cast<uint64_t>(count) * stride) {
        return std::nullopt;
    }

    if (first_warning("packed affine")) {
        log_warning(
            tt::LogOp,
            "ttnn.group_norm: weight / bias in the native packed layout (create_group_norm_weight_bias_rm, "
            "dram_group_norm_params_from_torch) are deprecated: they are unpacked with extra device ops on every "
            "call. Pass plain (1, 1, 1, C) tensors. The packed layout will no longer be accepted after the "
            "deprecation period; see {}.",
            kRemovalIssue);
    }

    const std::array<uint32_t, 4> step{1, 1, 1, 1};
    Tensor flat = ttnn::reshape(*t, ttnn::Shape({1, 1, 1, K * kRow}));
    if (stride == chunk) {
        return ttnn::slice(flat, std::array<uint32_t, 4>{0, 0, 0, 0}, std::array<uint32_t, 4>{1, 1, 1, C}, step);
    }
    Tensor rows =
        ttnn::slice(flat, std::array<uint32_t, 4>{0, 0, 0, 0}, std::array<uint32_t, 4>{1, 1, 1, count * stride}, step);
    rows = ttnn::reshape(rows, ttnn::Shape({1, 1, count, stride}));
    rows = ttnn::slice(rows, std::array<uint32_t, 4>{0, 0, 0, 0}, std::array<uint32_t, 4>{1, 1, count, chunk}, step);
    return ttnn::reshape(rows, ttnn::Shape({1, 1, 1, C}));
}

// Native took weight / bias of any rank up to 4 (unsqueezed to 4D) and in its packed layout; the op takes plain
// (1, 1, 1, C).
std::optional<Tensor> native_affine(const std::optional<Tensor>& t, const Tensor& input) {
    if (!t.has_value()) {
        return t;
    }
    if (auto plain = unpack_native_affine(t, input)) {
        return plain;
    }
    return t->logical_shape().rank() < 4 ? std::optional(ttnn::unsqueeze_to_4D(*t)) : t;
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
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<Tensor>& negative_mask,
    bool use_welford,
    const std::optional<Tensor>& output_tensor) {
    namespace gn = operations::normalization::group_norm;
    TT_FATAL(num_groups > 0, "num_groups must be greater than 0");

    if (input_mask.has_value()) {
        warn_once("input_mask", "ignored: the op builds its own group masks");
    }
    if (negative_mask.has_value()) {
        warn_once("negative_mask", "ignored: the op builds its own group masks");
    }
    if (core_grid.has_value()) {
        warn_once("core_grid", "ignored: the op picks its own core grid");
    }
    if (num_out_blocks.has_value()) {
        warn_once("num_out_blocks", "ignored: the op sizes its own L1 blocking");
    }
    if (use_welford) {
        warn_once(
            "use_welford",
            "ignored: the op always computes two-pass statistics with fp32 accumulation, which is what it requested");
    }
    if (dtype.has_value()) {
        warn_once("dtype", "only checked: the output always has the input's dtype");
        TT_FATAL(
            *dtype == input_tensor.dtype(),
            "group_norm output dtype must match input dtype ({}), got dtype={}",
            input_tensor.dtype(),
            *dtype);
    }
    if (output_layout.has_value()) {
        warn_once(
            "output_layout", "applied with a ttnn.to_layout on the result; call ttnn.to_layout on the output instead");
    }
    if (compute_kernel_config.has_value()) {
        // Not on the removal list: the argument stays for caller compatibility, only its value is unused.
        if (first_warning("compute_kernel_config")) {
            log_warning(
                tt::LogOp,
                "ttnn.group_norm: 'compute_kernel_config' is ignored: the op needs fp32 Dest accumulation and picks "
                "its own math fidelity.");
        }
    }

    const bool in_place =
        inplace.value_or(gn::default_in_place(input_tensor, output_tensor.has_value(), output_layout));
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
    const std::optional<Tensor> gamma = native_affine(weight, input_tensor);
    const std::optional<Tensor> beta = native_affine(bias, input_tensor);

    const gn::ResolvedCall call =
        gn::resolve_call(input_tensor, num_groups, epsilon, gamma, beta, in_place, memory_config, output_tensor);
    Tensor output = ttnn::prim::group_norm(input_tensor, gamma, beta, output_tensor, call.params);
    if (call.move_output_to.has_value()) {
        output = ttnn::to_memory_config(output, *call.move_output_to);
    }
    // Native returned the requested layout, else the input's; a preallocated output keeps its own.
    const Layout layout = output_layout.value_or(input_tensor.layout());
    if (!output_tensor.has_value() && output.layout() != layout) {
        output = ttnn::to_layout(output, layout);
    }
    return output;
}

}  // namespace ttnn

namespace ttnn::operations::normalization::group_norm {

void reset_deprecation_warnings() {
    const std::lock_guard lock(warned_mutex);
    warned.clear();
}

bool default_in_place(const Tensor& input, bool has_output_tensor, std::optional<Layout> output_layout) {
    return input.is_sharded() && input.memory_config().shard_spec().has_value() && !has_output_tensor &&
           !(output_layout.has_value() && *output_layout != input.layout());
}

ResolvedCall resolve_call(
    const Tensor& input,
    int num_groups,
    float epsilon,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    bool in_place,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor) {
    TT_FATAL(num_groups > 0, "num_groups must be greater than 0");
    // Native's default output memory config is the input's; the op's own default for an interleaved input is DRAM.
    const bool native_default = !memory_config.has_value() && !output_tensor.has_value() && !input.is_sharded();
    const std::optional<MemoryConfig> requested = native_default ? std::optional(input.memory_config()) : memory_config;
    // The support contract is checked before the output is allocated; the plan is solved in the program key.
    ResolvedCall call{.params = check_support(input, num_groups, weight, bias, epsilon, in_place, requested)};
    TT_FATAL(
        !(in_place && output_tensor.has_value()),
        "group_norm: output_tensor cannot be combined with inplace=True (the output is the input)");
    // The planner takes the output's own bytes off the budget itself, so the budget is measured before the prim
    // allocates the output.
    call.params.l1_budget = l1_budget_before_output(input, output_tensor);
    if (native_default && call.params.out_l1) {
        // The L1 interleaved output is only the native default, not a request: when no plan fits it in L1, the op
        // writes DRAM and the result is moved, rather than refusing a call native ran.
        try {
            planner::solve_plan(plan_inputs(
                call.params, GroupNormInputs{.input = input, .gamma = weight, .beta = bias, .output = output_tensor}));
        } catch (const PlanNotImplemented&) {
            call.params = check_support(input, num_groups, weight, bias, epsilon, in_place, std::nullopt);
            call.params.l1_budget = l1_budget_before_output(input, output_tensor);
            call.move_output_to = input.memory_config();
        }
    }
    return call;
}

}  // namespace ttnn::operations::normalization::group_norm
