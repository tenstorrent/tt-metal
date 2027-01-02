// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm.hpp"

#include <array>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <unordered_set>
#include <stdexcept>
#include <string>
#include <string_view>

#include <fmt/format.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>

#include "device/groupnorm_v2_device_operation.hpp"
#include "device/groupnorm_program_factory.hpp"
#include "groupnorm_native.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/clone/clone.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"

namespace ttnn {

namespace {

constexpr std::string_view kRemovalIssue = "#69654";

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

void warn_sharded_fallback(operations::normalization::group_norm::ShardedFallback reason) {
    using operations::normalization::group_norm::ShardedFallback;
    const char* key = "sharded fallback: group lanes";
    const char* why = "a shard holds more than 32 groups in one statistic unit, more than the sharded kernels support";
    if (reason == ShardedFallback::PaddedSticks) {
        key = "sharded fallback: padded sticks";
        why =
            "the input's ROW_MAJOR shard sticks are padded to the L1 alignment, which the sharded kernels cannot read";
    } else if (reason == ShardedFallback::SubTileShard) {
        key = "sharded fallback: sub-tile shard";
        why = "the input's ROW_MAJOR shards hold less than one 32x32 tile, and the sharded kernels read whole tiles";
    } else if (reason == ShardedFallback::Stats) {
        key = "sharded fallback: mean / rstd";
        why = "mean / rstd are requested, which only the interleaved kernels write";
    }
    if (first_warning(key)) {
        log_warning(
            tt::LogOp,
            "ttnn.group_norm: {}, so the op runs on a DRAM interleaved copy of the input and moves the result back "
            "(slower: a DRAM round trip and two reshards, with intermediate allocations on every call).",
            why);
    }
}

// The native op read a ROW_MAJOR weight / bias as rows of 32 (create_group_norm_weight_bias_rm's (1, 1, K, 32)): the
// core holding the j-th channel shard read the per_core_Nt rows from row j * per_core_Nt, where per_core_N is the
// input's shard width (all of C for an interleaved or height-sharded input). Returns the plain (1, 1, 1, C) tensor
// that reproduces those values; nullopt when the tensor is not in that layout. A (1, 1, 1, C) tensor is always taken
// as plain, which only differs from native when C == 32 and the channels span more than one core.
std::optional<Tensor> unpack_native_affine(std::string_view name, const std::optional<Tensor>& t, const Tensor& input) {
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
    // Any other row count is packed for a different channel count or shard width, so there are no values to
    // reproduce; native refuses it too.
    const uint64_t needed = static_cast<uint64_t>(count) * stride;
    if (static_cast<uint64_t>(K) * kRow != needed) {
        throw std::invalid_argument(fmt::format(
            "group_norm: {} ({}) of shape {} is read in the packed (1, 1, K, 32) layout, which for C={}{} needs K = "
            "{}; pass a plain (1, 1, 1, {}) tensor",
            name,
            name == "weight" ? "gamma" : "beta",
            s,
            C,
            count > 1 ? fmt::format(" in {} shard columns of {}", count, chunk) : std::string(),
            needed / kRow,
            C));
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
std::optional<Tensor> native_affine(std::string_view name, const std::optional<Tensor>& t, const Tensor& input) {
    if (!t.has_value()) {
        return t;
    }
    if (auto plain = unpack_native_affine(name, t, input)) {
        return plain;
    }
    return t->logical_shape().rank() < 4 ? std::optional(ttnn::unsqueeze_to_4D(*t)) : t;
}

// Which op ttnn::group_norm runs while the native one still exists: TTNN_GROUP_NORM_IMPL=new or native, unset or empty
// for the default. Internal and temporary: it lets tests pin either op. Read on every call rather than once, so a
// test can pin an op with monkeypatch.setenv in a process that runs both suites. Quasar defaults to native: the planned
// op's kernels do not support it.
constexpr bool kNewGroupNormIsDefault = true;

bool use_new_group_norm(const Tensor& input) {
    const char* impl = std::getenv("TTNN_GROUP_NORM_IMPL");
    if (impl == nullptr || *impl == '\0') {
        // A deallocated tensor has no device; the planned op's input check refuses it.
        const bool on_quasar =
            is_device_tensor(input) && input.is_allocated() && input.device()->arch() == tt::ARCH::QUASAR;
        return kNewGroupNormIsDefault && !on_quasar;
    }
    const std::string_view value(impl);
    TT_FATAL(value == "new" || value == "native", "TTNN_GROUP_NORM_IMPL must be 'new' or 'native', got '{}'", value);
    return value == "new";
}

// nullopt_in_place: what inplace=nullopt means where the op can run in place (default_in_place). Native's C++
// default ran out of place there and its Python default in place, so each entry keeps its own.
Tensor group_norm_impl(
    bool nullopt_in_place,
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
    const std::optional<Tensor>& mean,
    const std::optional<Tensor>& rstd,
    const std::optional<Tensor>& output_tensor) {
    if (!use_new_group_norm(input_tensor)) {
        TT_FATAL(!output_tensor.has_value(), "group_norm: output_tensor needs TTNN_GROUP_NORM_IMPL=new");
        // An unset inplace from Python is the native binding's default, true.
        return group_norm_native(
            input_tensor,
            num_groups,
            epsilon,
            input_mask,
            weight,
            bias,
            memory_config,
            dtype,
            core_grid,
            nullopt_in_place ? std::optional<bool>(inplace.value_or(true)) : inplace,
            output_layout,
            num_out_blocks,
            compute_kernel_config,
            negative_mask,
            use_welford,
            mean,
            rstd);
    }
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

    bool in_place = inplace.value_or(false);
    if (!inplace.has_value() && gn::default_in_place(input_tensor, output_tensor.has_value(), output_layout)) {
        in_place = nullopt_in_place;
        if (!in_place && first_warning("inplace default")) {
            log_warning(
                tt::LogOp,
                "ttnn.group_norm: inplace is unset (C++ std::nullopt, or None passed from Python) for a sharded "
                "input, so the op runs out of place, as it always has. This default will change to run in place "
                "here (the result overwrites the input's buffer and is returned as the output). Pass inplace "
                "explicitly: false keeps this behaviour, true opts in now (in Python, leaving inplace out also runs "
                "in place). See {}.",
                kRemovalIssue);
        }
    }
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
    // Native cloned a zero-volume input whatever inplace said, after checking only the arguments above, rank and
    // num_groups | C.
    if (input_tensor.logical_volume() == 0) [[unlikely]] {
        TT_FATAL(!mean.has_value() && !rstd.has_value(), "group_norm mean/rstd are not supported for an empty input");
        const auto& shape = input_tensor.logical_shape();
        if (shape.rank() != 4) {
            throw std::invalid_argument(
                fmt::format("group_norm: input rank must be 4 (N, 1, HW, C), got rank {}", shape.rank()));
        }
        if (shape[3] % static_cast<uint32_t>(num_groups) != 0) {
            throw std::invalid_argument(
                fmt::format("group_norm: num_groups={} must be >= 1 and divide C={}", num_groups, shape[3]));
        }
        if (output_tensor.has_value()) {
            TT_FATAL(
                !in_place, "group_norm: output_tensor cannot be combined with inplace=True (the output is the input)");
            TT_FATAL(
                output_tensor->storage_type() == StorageType::DEVICE &&
                    output_tensor->device() == input_tensor.device(),
                "group_norm: output_tensor must be a tensor on the input's device");
            TT_FATAL(
                output_tensor->logical_shape() == shape,
                "group_norm: output_tensor shape {} does not match {}",
                output_tensor->logical_shape(),
                shape);
            TT_FATAL(
                output_tensor->dtype() == input_tensor.dtype(),
                "group_norm: output_tensor dtype {} does not match {}",
                output_tensor->dtype(),
                input_tensor.dtype());
            return *output_tensor;
        }
        return ttnn::clone(input_tensor, std::nullopt, memory_config, std::nullopt);
    }
    if (dtype.has_value()) {
        TT_FATAL(
            *dtype == input_tensor.dtype(),
            "group_norm output dtype must match input dtype ({}), got dtype={}",
            input_tensor.dtype(),
            *dtype);
    }
    const std::optional<Tensor> gamma = native_affine("weight", weight, input_tensor);
    const std::optional<Tensor> beta = native_affine("bias", bias, input_tensor);

    const gn::ResolvedCall call = gn::resolve_call(
        input_tensor, num_groups, epsilon, gamma, beta, in_place, memory_config, output_tensor, mean, rstd);
    if (call.sharded_fallback.has_value()) {
        warn_sharded_fallback(*call.sharded_fallback);
        const Tensor interleaved = ttnn::to_memory_config(input_tensor, ttnn::DRAM_MEMORY_CONFIG);
        const std::optional<Tensor> no_output;
        const gn::GroupNormInputs copy_inputs{
            .input = interleaved, .gamma = gamma, .beta = beta, .output = no_output, .mean = mean, .rstd = rstd};
        TT_FATAL(
            !ttnn::core::current_mesh_command_queue(*input_tensor.device()).trace_id().has_value() ||
                (gn::program_cached(call.params, copy_inputs) && gn::plan_fits_free_l1(call.params, copy_inputs)),
            "group_norm: the sharded input's interleaved fallback has no program in the program cache that fits the "
            "free L1 of this trace capture; run the call once outside the capture under the L1 occupancy the capture "
            "will see");
        Tensor result = ttnn::prim::group_norm(interleaved, gamma, beta, std::nullopt, call.params, mean, rstd);
        const Layout layout =
            output_tensor.has_value() ? output_tensor->layout() : output_layout.value_or(input_tensor.layout());
        if (result.layout() != layout) {
            result = ttnn::to_layout(result, layout);
        }
        // In place keeps the API's promise that the output is the input: the result is copied into its shard.
        const Tensor* dst = in_place ? &input_tensor : (output_tensor.has_value() ? &*output_tensor : nullptr);
        // Out of place, memory_config has passed the support check: None, the input's own, or placed as the input.
        result = ttnn::to_memory_config(
            result, dst != nullptr ? dst->memory_config() : memory_config.value_or(input_tensor.memory_config()));
        if (dst == nullptr) {
            return result;
        }
        ttnn::copy(result, *dst);
        return *dst;
    }
    Tensor output = ttnn::prim::group_norm(input_tensor, gamma, beta, output_tensor, call.params, mean, rstd);
    // Native returned the requested layout, else the input's; a preallocated output keeps its own. The layout is
    // converted before the move: a requested shard spec may only be valid in the final layout.
    const Layout layout = output_layout.value_or(input_tensor.layout());
    if (!output_tensor.has_value() && output.layout() != layout) {
        output = ttnn::to_layout(output, layout);
    }
    if (call.move_output_to.has_value()) {
        output = ttnn::to_memory_config(output, *call.move_output_to);
    }
    return output;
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
    const std::optional<Tensor>& mean,
    const std::optional<Tensor>& rstd,
    const std::optional<Tensor>& output_tensor) {
    return group_norm_impl(
        /*nullopt_in_place=*/false,
        input_tensor,
        num_groups,
        epsilon,
        input_mask,
        weight,
        bias,
        memory_config,
        dtype,
        core_grid,
        inplace,
        output_layout,
        num_out_blocks,
        compute_kernel_config,
        negative_mask,
        use_welford,
        mean,
        rstd,
        output_tensor);
}

}  // namespace ttnn

namespace ttnn::operations::normalization::group_norm {

void reset_deprecation_warnings() {
    const std::lock_guard lock(warned_mutex);
    warned.clear();
}

Tensor python_group_norm(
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
    const std::optional<Tensor>& mean,
    const std::optional<Tensor>& rstd,
    const std::optional<Tensor>& output_tensor) {
    return ttnn::group_norm_impl(
        /*nullopt_in_place=*/true,
        input_tensor,
        num_groups,
        epsilon,
        input_mask,
        weight,
        bias,
        memory_config,
        dtype,
        core_grid,
        inplace,
        output_layout,
        num_out_blocks,
        compute_kernel_config,
        negative_mask,
        use_welford,
        mean,
        rstd,
        output_tensor);
}

bool default_in_place(const Tensor& input, bool has_output_tensor, std::optional<Layout> output_layout) {
    return input.is_sharded() && input.memory_config().shard_spec().has_value() && !has_output_tensor &&
           !(output_layout.has_value() && *output_layout != input.layout());
}

namespace {

bool trace_capture_active(const Tensor& input) {
    return ttnn::core::current_mesh_command_queue(*input.device()).trace_id().has_value();
}

// The rank that skips the store and plans against the live free L1.
constexpr uint32_t kLiveBudget = std::numeric_limits<uint32_t>::max();

// Thrown by measure_budget when the store has samples for the call but none can serve the capture.
struct NoWarmedBudget {
    std::string refusal;
};

// Measures the free L1 for `params`' plan and sets params.l1_budget to it. Under trace capture the budget is held
// steady (planner::stable_budget, the rank-th choice); `warmed` is set when it came from a recorded warm-up.
void measure_budget(
    GroupNormParams& params, const GroupNormInputs& tensors, bool capturing, uint32_t rank, bool& warmed) {
    params.l1_budget = l1_budget_before_output(tensors.input);
    if (!capturing) {
        return;
    }
    if (rank == kLiveBudget) {
        return;
    }
    const planner::StableBudget stable =
        planner::stable_budget(plan_inputs(params, tensors), capturing, tensors.input.device()->id(), rank);
    if (stable.exhausted) {
        throw NoWarmedBudget{stable.refusal};
    }
    params.l1_budget = stable.budget;
    warmed = warmed || stable.warmed;
}

// One resolution of the call against the rank-th warmed budget (rank 0 outside capture). nullopt: under capture, the
// budget came from a warm-up whose program is no longer in the program cache, so the next rank should be tried.
std::optional<ResolvedCall> resolve_attempt(
    const Tensor& input,
    int num_groups,
    float epsilon,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    bool in_place,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<Tensor>& mean,
    const std::optional<Tensor>& rstd,
    bool capturing,
    uint32_t rank) {
    TT_FATAL(num_groups > 0, "num_groups must be greater than 0");
    // Native's default output memory config is the input's; the op's own default for an interleaved input is DRAM.
    const bool native_default = !memory_config.has_value() && !output_tensor.has_value() && !input.is_sharded();
    std::optional<MemoryConfig> requested = native_default ? std::optional(input.memory_config()) : memory_config;
    std::optional<MemoryConfig> move_to;
    if (in_place && input.is_sharded() && requested.has_value() && *requested != input.memory_config()) {
        // Native ignored memory_config in place: the output is the input.
        if (first_warning("memory_config in place")) {
            log_warning(
                tt::LogOp,
                "ttnn.group_norm: memory_config is ignored when the op runs in place on a sharded input (inplace=True, "
                "or Python's default): the output is the input. Pass inplace=False and convert the result with "
                "ttnn.to_memory_config to get another placement.");
        }
        requested = std::nullopt;
    } else if (!input.is_sharded() && requested.has_value() && requested->is_sharded()) {
        // The interleaved kernels write interleaved pages only: the result is written to DRAM and resharded.
        if (output_tensor.has_value()) {
            throw std::invalid_argument(
                "group_norm: a sharded memory_config on an interleaved input cannot be combined with output_tensor "
                "(the op writes an interleaved output); pass an interleaved output_tensor and no memory_config");
        }
        move_to = requested;
        requested = std::nullopt;
    }
    // The support contract is checked before the output is allocated; the plan is solved in the program key.
    const bool padded_sticks = rm_shard_sticks_padded(input);
    ResolvedCall call{
        .params = check_support(input, num_groups, weight, bias, epsilon, in_place, requested, padded_sticks),
        .move_output_to = move_to};
    TT_FATAL(
        !(in_place && output_tensor.has_value()),
        "group_norm: output_tensor cannot be combined with inplace=True (the output is the input)");
    call.params.output_supplied = output_tensor.has_value();
    const GroupNormInputs tensors{
        .input = input, .gamma = weight, .beta = bias, .output = output_tensor, .mean = mean, .rstd = rstd};
    bool warmed = false;
    // The planner takes the output's own bytes off the budget itself, so the budget is measured before the prim
    // allocates the output (a caller's output_tensor is already counted: PlanInputs::output_allocated).
    measure_budget(call.params, tensors, capturing, rank, warmed);
    if (padded_sticks) {
        call.sharded_fallback = ShardedFallback::PaddedSticks;
    } else if (rm_shard_under_one_tile(input)) {
        call.sharded_fallback = ShardedFallback::SubTileShard;
    } else if (input.is_sharded() && (mean.has_value() || rstd.has_value())) {
        call.sharded_fallback = ShardedFallback::Stats;
    } else if (input.is_sharded() && planner::sharded_lanes_exceed(plan_inputs(call.params, tensors))) {
        call.sharded_fallback = ShardedFallback::GroupLanes;
    }
    if (call.sharded_fallback.has_value()) {
        // The DRAM copy keeps the input's padded width, while the interleaved kernels assume their layout's own.
        const uint32_t C = input.logical_shape()[-1];
        const uint32_t own_width = input.layout() == Layout::TILE ? tt::round_up(C, tt::constants::TILE_WIDTH) : C;
        if (input.padded_shape()[-1] != own_width) {
            throw std::invalid_argument(fmt::format(
                "group_norm: this sharded input runs through a DRAM interleaved copy, which needs the width padding of "
                "its layout only (logical C {}, padded width {}, expected {})",
                C,
                input.padded_shape()[-1],
                own_width));
        }
        // The prim below never sees a caller's output_tensor (the result is copied into it), so it is checked here
        // against the sharded call's own output spec. mean/rstd are validated on the interleaved DRAM copy inside the
        // prim; only their placement and non-aliasing with output_tensor are checked here.
        if (output_tensor.has_value()) {
            const GroupNormInputs out_only{.input = input, .gamma = weight, .beta = bias, .output = output_tensor};
            GroupNormDeviceOperation::validate_on_program_cache_miss(call.params, out_only);
            if (mean.has_value() || rstd.has_value()) {
                GroupNormDeviceOperation::validate_on_program_cache_hit(call.params, tensors);
            }
        }
        // The interleaved run on the input's DRAM copy: with the width padding checked above, check_support on that
        // copy passes whatever the sharded input passed. A caller's output_tensor stays live while that run's CBs are
        // placed.
        call.params.in_place = false;
        call.params.output_memory_config = ttnn::DRAM_MEMORY_CONFIG;
        call.params.out_l1 = false;
        call.params.output_supplied = false;
        measure_budget(call.params, tensors, capturing, rank, warmed);
        // The prim runs on a DRAM copy of the input that does not exist yet, so its program cannot be looked up.
        return call;
    }
    std::optional<planner::Plan> l1_plan;
    if (call.params.out_l1 && !output_tensor.has_value()) {
        l1_plan = planner::try_solve_plan(plan_inputs(call.params, tensors));
    }
    // A Float32 plan without the SFPU shift (planner::Plan::sfpu_shift) loses accuracy at a large mean; a DRAM output
    // that keeps the shift is worth the extra copy.
    const bool l1_plan_unshifted = l1_plan.has_value() && l1_plan->exact_moments && !l1_plan->sfpu_shift;
    if (call.params.out_l1 && !output_tensor.has_value() && (!l1_plan.has_value() || l1_plan_unshifted)) {
        // No plan fits the CBs beside the L1 interleaved output. Native's default L1 output is only a default, so it
        // always moves; a requested one moves only when a DRAM output plans, else the L1 refusal stands.
        GroupNormParams dram = check_support(input, num_groups, weight, bias, epsilon, in_place, std::nullopt);
        dram.l1_budget = call.params.l1_budget;
        const std::optional<planner::Plan> dram_plan = planner::try_solve_plan(plan_inputs(dram, tensors));
        const bool move = l1_plan_unshifted ? (dram_plan.has_value() && dram_plan->sfpu_shift)
                                            : (native_default || dram_plan.has_value());
        if (move) {
            if (!native_default && first_warning("L1 output via DRAM")) {
                log_warning(
                    tt::LogOp,
                    "ttnn.group_norm: no plan fits the requested L1 interleaved output beside the op's circular "
                    "buffers (Float32: none with the SFPU shift, accurate at a large mean), so the result is "
                    "computed to DRAM and moved to L1 (one extra copy per call).");
            }
            call.params = dram;
            call.move_output_to = native_default ? input.memory_config() : *memory_config;
        }
    }
    if (warmed && !plan_fits_free_l1(call.params, tensors)) {
        return std::nullopt;
    }
    if ((warmed || rank == kLiveBudget) && !program_cached(call.params, tensors)) {
        return std::nullopt;
    }
    return call;
}

}  // namespace

ResolvedCall resolve_call(
    const Tensor& input,
    int num_groups,
    float epsilon,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    bool in_place,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<Tensor>& mean,
    const std::optional<Tensor>& rstd) {
    // Checked again by check_support; here because the capture query below reads the input's device.
    if (input.storage_type() != StorageType::DEVICE || !input.is_allocated()) {
        throw std::invalid_argument("group_norm: input must be an allocated device tensor");
    }
    const bool capturing = trace_capture_active(input);
    // Outside capture the first attempt is the answer. Under capture each rank is another warmed budget, until one
    // has its program cached. With none left the live budget is the last resort: a program cached for it is a hit, as
    // it is without the store. Only when that is not cached either does the capture refuse.
    std::string refusal;
    for (uint32_t rank = 0;; ++rank) {
        try {
            if (std::optional<ResolvedCall> call = resolve_attempt(
                    input,
                    num_groups,
                    epsilon,
                    weight,
                    bias,
                    in_place,
                    memory_config,
                    output_tensor,
                    mean,
                    rstd,
                    capturing,
                    rank);
                call.has_value()) {
                return *std::move(call);
            }
        } catch (const NoWarmedBudget& none) {
            refusal = none.refusal;
            break;
        }
    }
    if (std::optional<ResolvedCall> call = resolve_attempt(
            input,
            num_groups,
            epsilon,
            weight,
            bias,
            in_place,
            memory_config,
            output_tensor,
            mean,
            rstd,
            capturing,
            kLiveBudget);
        call.has_value()) {
        return *std::move(call);
    }
    TT_THROW("{}", refusal);
}

}  // namespace ttnn::operations::normalization::group_norm
