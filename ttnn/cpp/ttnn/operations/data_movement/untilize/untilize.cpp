// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "untilize.hpp"

#include "codegen/untilize_codegen_device_operation.hpp"
#include "codegen/untilize_codegen_supported.hpp"
#include "device/untilize_device_operation.hpp"
#include "untilize_force.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/data_movement/untilize_with_unpadding/untilize_with_unpadding.hpp"

using namespace tt::tt_metal;

namespace ttnn::operations::data_movement {
using OwnedUntilizeArgs = std::tuple<ttnn::Tensor>;
using BaseUntilizeType = std::function<ttnn::Tensor(const ttnn::Tensor&)>;

using MassagedUntilize = MassagedOperation<ttnn::Tensor, const ttnn::Tensor&>;
using MassagedUntilizeParams = MassagedOperationParams<ttnn::Tensor, const ttnn::Tensor&>;

MassagedUntilize build_ndiml_untilize(BaseUntilizeType base_untilize) {
    auto original_shape = std::make_shared<std::pair<ttnn::Shape, ttnn::Shape>>();
    return MassagedUntilize(MassagedUntilizeParams{
        .predicate = [](const ttnn::Tensor& input_tensor) -> bool { return input_tensor.logical_shape().rank() > 4; },
        .pre_transform = [=](const ttnn::Tensor& input_tensor) -> OwnedUntilizeArgs {
            *original_shape = std::make_pair(input_tensor.logical_shape(), input_tensor.padded_shape());
            ttnn::Tensor squeezed_tensor = squeeze_from_ND_to_4D(input_tensor);
            return std::make_tuple(squeezed_tensor);
        },
        .post_transform = [=](const ttnn::Tensor& output) -> ttnn::Tensor {
            // The unpadding path writes a compact output (padded == logical). Handing it the input's
            // tile-rounded padded shape back would declare more bytes than its buffer holds.
            if (output.padded_shape() == output.logical_shape()) {
                return ttnn::reshape(output, original_shape->first);
            }
            auto unsqueezed_tensor = ttnn::reshape(output, original_shape->first, original_shape->second);
            return unsqueezed_tensor;
        },
        .operation = std::move(base_untilize)});
}

// The existing native implementation, unconditionally. Calls the native prim directly rather than
// re-entering ttnn::untilize, so a call that has already been routed to native cannot be routed a
// second time and land on codegen partway through. `runtime_rows` reaches only the multi-core
// interleaved program: a padded input (unpadding), a sharded input and the single-core / L1 routes
// keep their own, height-keyed programs, and so does a rank-4 input whose upper dims change.
ttnn::Tensor untilize_native(
    const ttnn::Tensor& input_tensor,
    const std::optional<MemoryConfig>& memory_config,
    bool use_multicore,
    const std::optional<CoreRangeSet>& sub_core_grids,
    bool runtime_rows = false) {
    // If the input tensor is not sharded, and logical shape != padded shape, then unpad the input tensor.
    // conv op_slicing logic requires the padding information to be present in the input tensor.
    if (!input_tensor.is_sharded() && input_tensor.logical_shape() != input_tensor.padded_shape()) {
        ttnn::Shape output_tensor_end(ttsl::SmallVector<uint32_t>(input_tensor.logical_shape().rank(), 0));
        int logical_rank = input_tensor.logical_shape().rank();
        for (int index = -1; index >= -logical_rank; --index) {
            output_tensor_end[index] = input_tensor.logical_shape()[index] - 1;
        }
        return ttnn::untilize_with_unpadding(
            input_tensor, output_tensor_end, memory_config, use_multicore, sub_core_grids);
    }
    // UInt8 needs 32-bit Dest on WH/BH.
    bool fp32_dest_acc_en = operations::data_movement::requires_32bit_dest(input_tensor.dtype());
    // The native prim emits BFLOAT16 for a BFLOAT8_B input (UntilizeDeviceOperation::compute_output_specs),
    // so size the output CB estimate and the pending output buffer by the output dtype: sizing them by the
    // input's 1088 B tile under-reserves a 2048 B/tile output and can keep enough_space_height true for a row
    // whose input+output CBs no longer fit beside the freshly allocated L1 output.
    const DataType output_dtype = operations::data_movement::untilize_output_dtype(input_tensor.dtype());
    auto input_cb_data_format = tt::tt_metal::cb_dataformat_for(input_tensor.dtype());
    auto output_cb_data_format = tt::tt_metal::cb_dataformat_for(output_dtype);
    uint32_t input_single_tile_size = tt::tile_size(input_cb_data_format);
    uint32_t output_single_tile_size = tt::tile_size(output_cb_data_format);

    uint32_t num_tiles_per_row = input_tensor.padded_shape()[-1] / tt::constants::TILE_WIDTH;

    // Reserve the output buffer's per-core L1 up front: it is allocated after this check
    // but before the CBs are placed, so leaving it out overestimates the CB budget and can
    // pick a factory whose static CBs then clash with it (issue #21358).
    const uint32_t pending_l1_output_bytes = operations::data_movement::get_pending_l1_output_reservation(
        input_tensor,
        input_tensor.padded_shape(),
        memory_config.value_or(input_tensor.memory_config()),
        output_dtype,
        Layout::ROW_MAJOR);

    bool enough_space_height = operations::data_movement::is_enough_space(
        input_tensor,
        input_single_tile_size,
        output_single_tile_size,
        num_tiles_per_row,
        /*staging_bytes_per_tile=*/0,
        /*fixed_staging_bytes=*/0,
        pending_l1_output_bytes);

    auto base_untilize = [=](const ttnn::Tensor& input_tensor) {
        auto pf_type = ttnn::operations::data_movement::get_pf_type(
            memory_config.has_value() ? memory_config.value().is_sharded() : input_tensor.is_sharded(), input_tensor);

        return ttnn::prim::untilize(
            input_tensor,
            memory_config.value_or(input_tensor.memory_config()),
            use_multicore,
            fp32_dest_acc_en,
            sub_core_grids,
            enough_space_height,
            pf_type,
            runtime_rows);
    };

    return operations::data_movement::build_ndiml_untilize(base_untilize)(input_tensor);
}

namespace detail {

ttnn::Tensor untilize_force_native(
    const ttnn::Tensor& input_tensor,
    const std::optional<MemoryConfig>& memory_config,
    bool use_multicore,
    const std::optional<CoreRangeSet>& sub_core_grids,
    bool runtime_rows) {
    return untilize_native(input_tensor, memory_config, use_multicore, sub_core_grids, runtime_rows);
}

ttnn::Tensor untilize_force_codegen(
    const ttnn::Tensor& input_tensor, const std::optional<MemoryConfig>& memory_config) {
    using ttnn::operations::data_movement::untilize_codegen::supported_by_codegen;

    // Normalize exactly as the routed entry does, so a rank>4 input reaches supported_by_codegen and
    // the prim as the squeezed 4D tensor rather than the raw one.
    auto dispatch = [=](const ttnn::Tensor& normalized_input) -> ttnn::Tensor {
        const auto output_mem_config = memory_config.value_or(normalized_input.memory_config());
        TT_FATAL(
            supported_by_codegen(normalized_input, output_mem_config),
            "untilize_force_codegen invoked for a case the codegen prim does not support (requires "
            "TILE layout in the default 32x32 non-transposed tile, interleaved (non-sharded) input and "
            "output, dtype bfloat16, bfloat8_b, int32 or uint32 (bfloat8_b additionally requires a "
            "tile-aligned logical shape), a tile-row within the L1 chunking threshold, and for a single "
            "tile-row a column-parallel CB plan that fits L1; see supported_by_codegen). This entry never "
            "falls back to native, because a forced leg that "
            "quietly served native would make any comparison against native vacuous. Use ttnn::untilize "
            "if you want the case routed.");
        // Deliberately no codegen_cb_plan_fits_live_l1 gate here either: if no codegen CB plan fits
        // the L1 free right now, the prim's program factory fails loudly rather than serving native.
        return ttnn::prim::untilize_codegen(normalized_input, output_mem_config);
    };

    return build_ndiml_untilize(dispatch)(input_tensor);
}

}  // namespace detail

}  // namespace ttnn::operations::data_movement

namespace ttnn {

ttnn::Tensor untilize(
    const ttnn::Tensor& input_tensor,
    const std::optional<MemoryConfig>& memory_config,
    bool use_multicore,
    const std::optional<CoreRangeSet>& sub_core_grids,
    const std::optional<ttnn::Tensor>& gathered_prefix_tensor,
    uint32_t gathered_slab_global,
    uint32_t num_segments) {
    operations::data_movement::validate_sub_core_grids_not_empty(sub_core_grids);
    using ttnn::operations::data_movement::untilize_codegen::codegen_cb_plan_fits_live_l1;
    using ttnn::operations::data_movement::untilize_codegen::is_demoted;
    using ttnn::operations::data_movement::untilize_codegen::supported_by_codegen;
    using ttnn::operations::data_movement::untilize_codegen::supported_execution_controls;

    if (gathered_prefix_tensor.has_value()) {
        // The gathered-prefix form exists only in the codegen prim (its own program; no native counterpart), so it is
        // not routed: an input the codegen prim does not take is an error here, not a silent full untilize.
        const auto output_mem_config = memory_config.value_or(input_tensor.memory_config());
        TT_FATAL(
            operations::data_movement::codegen_supported_on_arch(input_tensor) &&
                supported_execution_controls(use_multicore, sub_core_grids) &&
                supported_by_codegen(input_tensor, output_mem_config),
            "untilize with gathered_prefix_tensor: the input is outside the codegen untilize's scope");
        return ttnn::prim::untilize_codegen(
            input_tensor, output_mem_config, gathered_prefix_tensor, gathered_slab_global, num_segments);
    }

    // Nothing to untilize. The routes below split work by block count, which is 0 for an empty
    // input, so no work unit is emitted while the dataflow buffers are already declared and the
    // spec is rejected. The device operation's validation and output spec are both fine on an
    // empty input, so run them and allocate the result - the only thing skipped is the program,
    // which cannot be built with no work to do.
    if (input_tensor.logical_volume() == 0) {
        // create_device_tensor dereferences the device, which is null for a host tensor.
        TT_FATAL(input_tensor.device() != nullptr, "untilize: input tensor must be allocated on a device");
        // A padded interleaved input belongs to untilize_with_unpadding, which derives the output
        // shard geometry; delegate rather than duplicate that here.
        if (!input_tensor.is_sharded() && input_tensor.logical_shape() != input_tensor.padded_shape()) {
            return operations::data_movement::untilize_native(
                input_tensor, memory_config, use_multicore, sub_core_grids);
        }
        // Everything else is the native prim's to decide. fp32_dest_acc_en, enough_space_height
        // and pf_type only steer factory selection, which is skipped, and neither validate nor
        // compute_output_specs reads them.
        const ttnn::prim::UntilizeOperationAttributes attributes{
            .output_mem_config = memory_config.value_or(input_tensor.memory_config()),
            .use_multicore = use_multicore,
            .fp32_dest_acc_en = false,
            .sub_core_grids = sub_core_grids,
            .enough_space_height = false,
            .pf_type = 0,
        };
        const ttnn::prim::UntilizeTensorArgs tensor_args{input_tensor};
        ttnn::prim::UntilizeDeviceOperation::validate_on_program_cache_miss(attributes, tensor_args);
        return create_device_tensor(
            ttnn::prim::UntilizeDeviceOperation::compute_output_specs(attributes, tensor_args),
            input_tensor.device(),
            input_tensor.tensor_topology());
    }

    const bool controls_ok = supported_execution_controls(use_multicore, sub_core_grids);

    // Route on the same normalized (squeeze_from_ND_to_4D'd) attributes untilize_native applies
    // via build_ndiml_untilize -- otherwise a logical-rank>4 input reaches supported_by_codegen /
    // is_demoted / the codegen dispatch itself on the raw, un-squeezed tensor, while the native
    // path's equivalent decisions run on the squeezed 4D tensor.
    //
    // Three gates, in order: static scope (supported_by_codegen), perf ledger (is_demoted), and
    // the live-L1 gate (codegen_cb_plan_fits_live_l1) -- the last is the codegen op's own CB
    // planner run ahead of dispatch, so a case for which no codegen CB plan fits the L1 free right
    // now takes the native path as a whole (untilize_native -> prim::untilize or
    // untilize_with_unpadding, deriving fp32_dest_acc_en / enough_space_height / pf_type exactly
    // as any other native call) instead of the codegen op building a native program itself.
    auto dispatch = [=](const ttnn::Tensor& normalized_input) -> ttnn::Tensor {
        const auto output_mem_config = memory_config.value_or(normalized_input.memory_config());

        // The codegen untilize path is not supported on Quasar (its kernels build Gen1 DataMovementKernels,
        // which Quasar rejects) and only the native path has been validated there, so always take native on
        // Quasar. device() is null for host/unallocated tensors -- guard it so those still fall through to the
        // native op (which reports the established validation error) instead of dereferencing null here.
        const auto* device = normalized_input.device();
        const bool is_quasar = device != nullptr && device->arch() == tt::ARCH::QUASAR;
        if (!is_quasar && controls_ok && supported_by_codegen(normalized_input, output_mem_config) &&
            !is_demoted(normalized_input, output_mem_config) &&
            codegen_cb_plan_fits_live_l1(normalized_input, output_mem_config)) {
            return ttnn::prim::untilize_codegen(normalized_input, output_mem_config);
        }

        return operations::data_movement::untilize_native(
            normalized_input, memory_config, use_multicore, sub_core_grids);
    };

    return operations::data_movement::build_ndiml_untilize(dispatch)(input_tensor);
}

}  // namespace ttnn
