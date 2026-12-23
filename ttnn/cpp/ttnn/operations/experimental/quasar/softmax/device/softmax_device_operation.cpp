// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "softmax_device_operation.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/tile.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using namespace tt::tt_metal;

namespace ttnn::prim::qsr {

namespace {
// True when the padded shape is the logical shape with only the last two dims rounded up to whole tiles.
bool softmax_is_minimally_tile_padded(const Tensor& t) {
    const auto& logical = t.logical_shape();
    const auto& padded = t.padded_shape();
    const auto& tile = t.tensor_spec().tile();
    // A rank-1 TILE tensor carries an implicit tile-height dim: logical [W] pads to [tile_h, round_up(W)].
    if (logical.rank() == 1) {
        return padded.rank() == 2 && padded[0] == tile.get_height() &&
               padded[1] == tt::round_up(logical[0], tile.get_width());
    }
    if (logical.rank() != padded.rank()) {
        return false;
    }
    for (int d = 0; d < static_cast<int>(logical.rank()); ++d) {
        uint32_t expected = logical[d];
        if (d == static_cast<int>(logical.rank()) - 1) {
            expected = tt::round_up(expected, tile.get_width());
        } else if (d == static_cast<int>(logical.rank()) - 2) {
            expected = tt::round_up(expected, tile.get_height());
        }
        if (padded[d] != expected) {
            return false;
        }
    }
    return true;
}
}  // namespace

SoftmaxDeviceOperation::program_factory_t SoftmaxDeviceOperation::select_program_factory(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& /*tensor_args*/) {
    return SoftmaxProgramFactory{};
}

void SoftmaxDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& a = tensor_args.input;
    TT_FATAL(a.storage_type() == StorageType::DEVICE, "Operands to softmax need to be on device!");
    TT_FATAL(a.buffer() != nullptr, "Operands to softmax need to be allocated in buffers on device!");
    TT_FATAL(a.layout() == Layout::TILE, "Input tensor must have TILE layout, got: {}", a.layout());
    // The factory derives the tile-row count from the padded width, so an empty input has no valid geometry.
    TT_FATAL(
        a.logical_volume() > 0, "Quasar softmax does not support empty tensors (logical shape {})", a.logical_shape());
    TT_FATAL(!a.is_sharded(), "Quasar softmax does not support sharded input.");
    TT_FATAL(!operation_attributes.output_mem_config.is_sharded(), "Quasar softmax does not support sharded output.");
    TT_FATAL(
        a.dtype() == DataType::BFLOAT16 || a.dtype() == DataType::FLOAT32 || is_mx(a.dtype()),
        "Quasar softmax: input must be BFLOAT16, FLOAT32 or an MX format (no BFLOAT8_B on Quasar), got: {}",
        a.dtype());
    TT_FATAL(
        a.dtype() != DataType::FLOAT32 || ttnn::get_fp32_dest_acc_en(operation_attributes.compute_kernel_config),
        "Quasar softmax: FLOAT32 input requires fp32_dest_acc_en in the compute kernel config");
    TT_FATAL(
        !operation_attributes.dim_h || a.logical_shape().rank() >= 2,
        "Quasar softmax over dim -2 needs a tensor of rank 2 or more (logical shape {})",
        a.logical_shape());
    // The padding mask runs on the FPU through a bf16 ring; the FLOAT32 SFPU path has no mask step.
    if (operation_attributes.dim_h) {
        TT_FATAL(
            a.dtype() != DataType::FLOAT32 || a.logical_shape()[-2] % tt::constants::TILE_HEIGHT == 0,
            "Quasar softmax: FLOAT32 input over dim -2 requires that dimension ({}) to be a multiple of {}",
            a.logical_shape()[-2],
            tt::constants::TILE_HEIGHT);
    } else {
        TT_FATAL(
            a.dtype() != DataType::FLOAT32 || a.logical_shape()[-1] % tt::constants::TILE_WIDTH == 0,
            "Quasar softmax: FLOAT32 input requires the last dimension ({}) to be a multiple of {}",
            a.logical_shape()[-1],
            tt::constants::TILE_WIDTH);
    }
    TT_FATAL(
        a.tensor_spec().tile() == Tile{},
        "Quasar softmax requires standard 32x32 tiles, got {}x{}",
        a.tensor_spec().tile().get_height(),
        a.tensor_spec().tile().get_width());
    // The factory schedules the input's physical tiles, so no dim may be padded beyond its last logical tile.
    // Padded columns (or, over dim -2, rows) in the last tile along the softmax dim are masked to -inf by the kernels.
    TT_FATAL(
        softmax_is_minimally_tile_padded(a),
        "Quasar softmax does not support padding beyond the last logical tile (logical {}, padded {})",
        a.logical_shape(),
        a.padded_shape());
}

ttsl::hash::hash_t SoftmaxDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // Tripwire: a new SoftmaxParams field must be hashed below (or its exclusion explained here).
    static_assert(
        reflect::size<operation_attributes_t>() == 8,
        "SoftmaxParams gained or lost a field: add it to compute_program_hash, then update this count.");
    // The hash is taken before validate_on_program_cache_miss runs, and the residency plan is only defined for an
    // input that passes it (an empty or host tensor has no geometry to plan), so the same checks run here first.
    validate_on_program_cache_miss(operation_attributes, tensor_args);
    // `resident` is a request; the program is built from what the factory resolves it to, which also depends on
    // the L1 that is free at the time of the call. Hashing the resolved modes keeps a program whose rings no
    // longer fit from being reused after L1 has filled up, and lets requests that resolve alike share a program.
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<SoftmaxDeviceOperation>,
        operation_attributes.output_mem_config,
        operation_attributes.dim_h,
        operation_attributes.compute_kernel_config,
        operation_attributes.has_explicit_compute_kernel_config,
        operation_attributes.numeric_stable,
        operation_attributes.fast_and_approximate_mode,
        operation_attributes.threads,
        SoftmaxProgramFactory::select_residency(operation_attributes, tensor_args),
        tensor_args);
}

TensorSpec SoftmaxDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // Keep the input's page config and alignment: the factory schedules the input's physical tiles.
    const auto& input = tensor_args.input;
    const auto& in_layout = input.tensor_spec().tensor_layout();
    return TensorSpec(
        input.logical_shape(),
        tt::tt_metal::experimental::tensor_layout_with_custom_alignment(
            input.dtype(),
            in_layout.get_page_config(),
            operation_attributes.output_mem_config,
            in_layout.get_alignment()));
}

Tensor SoftmaxDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.input.device());
}

Tensor softmax(
    const Tensor& input_tensor,
    const MemoryConfig& output_mem_config,
    const DeviceComputeKernelConfig& compute_kernel_config,
    bool numeric_stable,
    bool fast_and_approximate_mode,
    const ThreadPlan& threads,
    bool dim_h,
    bool has_explicit_compute_kernel_config,
    SoftmaxResident resident) {
    return ttnn::device_operation::launch<SoftmaxDeviceOperation>(
        SoftmaxParams{
            .output_mem_config = output_mem_config,
            .dim_h = dim_h,
            .compute_kernel_config = compute_kernel_config,
            .has_explicit_compute_kernel_config = has_explicit_compute_kernel_config,
            .numeric_stable = numeric_stable,
            .fast_and_approximate_mode = fast_and_approximate_mode,
            .threads = threads,
            .resident = resident,
        },
        SoftmaxInputs{.input = input_tensor});
}

}  // namespace ttnn::prim::qsr
