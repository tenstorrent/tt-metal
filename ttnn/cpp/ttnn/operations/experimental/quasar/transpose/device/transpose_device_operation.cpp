// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "transpose_device_operation.hpp"
#include "transpose_utils.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using namespace tt::constants;
using namespace tt::tt_metal;
using ttnn::operations::experimental::quasar::transpose_op::adjust_shard_spec_to_shape;
using ttnn::operations::experimental::quasar::transpose_op::generate_transpose_shard_spec;
using ttnn::operations::experimental::quasar::transpose_op::is_native_transpose_sharding;
using ttnn::operations::experimental::quasar::transpose_op::OutputTiling;

namespace ttnn::prim::qsr {

namespace {

// Output logical+padded shapes per transpose dim. HC TILE: dim[1] = logical H (slot 1 isn't
// tile-padded), dim[2] = round_up(logical C, TILE_HEIGHT). Shared by
// derive_effective_output_memory_config and compute_output_specs.
struct TransposedShapes {
    ttnn::Shape logical;
    ttnn::Shape padded;
};

TransposedShapes transposed_shapes(const Tensor& input_tensor, TransposeOpDim dim) {
    auto output_shape = input_tensor.logical_shape();
    auto output_padded_shape = input_tensor.padded_shape();
    switch (dim) {
        case TransposeOpDim::CN:
            std::swap(output_shape[0], output_shape[1]);
            std::swap(output_padded_shape[0], output_padded_shape[1]);
            break;
        case TransposeOpDim::HC:
            if (input_tensor.layout() == Layout::ROW_MAJOR) {
                std::swap(output_shape[1], output_shape[2]);
                std::swap(output_padded_shape[1], output_padded_shape[2]);
            } else {
                const uint32_t C = output_shape[1];
                const uint32_t C_p = tt::round_up(C, input_tensor.tensor_spec().tile().get_height());
                const uint32_t H = output_shape[2];
                output_shape[1] = H;
                output_shape[2] = C;
                output_padded_shape[1] = H;
                output_padded_shape[2] = C_p;
            }
            break;
        case TransposeOpDim::WH:
            std::swap(output_shape[2], output_shape[3]);
            std::swap(output_padded_shape[2], output_padded_shape[3]);
            if (input_tensor.layout() == Layout::ROW_MAJOR) {
                // The kernels stride by logical rows, so the swapped-in column padding must not become row padding.
                output_padded_shape[2] = output_shape[2];
            }
            break;
        default: TT_THROW("Unsupported transpose dim"); break;
    }
    return {output_shape, output_padded_shape};
}

// Synthesize a shard_spec when the user asks for sharded output without one, so downstream
// (select_program_factory, compute_output_specs) sees a fully-specified config. Falls back to a
// fresh full-grid spec when input shard can't be scaled exactly.
MemoryConfig derive_effective_output_memory_config(
    const TransposeDeviceOperation::operation_attributes_t& operation_attributes,
    const TransposeDeviceOperation::tensor_args_t& tensor_args) {
    auto output_mem_config = operation_attributes.output_mem_config;
    if (!output_mem_config.is_sharded() || output_mem_config.shard_spec().has_value()) {
        return output_mem_config;
    }
    const auto& input_tensor = tensor_args.input;
    const auto output_padded_shape = transposed_shapes(input_tensor, operation_attributes.dim).padded;
    // Reuse input geometry only when layout and buffer type both match; a buffer-type change (e.g.
    // L1 input → DRAM output) must synthesize fresh so shards land on the output's grid.
    if (input_tensor.is_sharded() && input_tensor.shard_spec().has_value() &&
        input_tensor.memory_config().memory_layout() == output_mem_config.memory_layout() &&
        input_tensor.memory_config().buffer_type() == output_mem_config.buffer_type()) {
        auto adjusted = adjust_shard_spec_to_shape(
            input_tensor.shard_spec().value(), input_tensor.padded_shape(), output_padded_shape);
        if (adjusted.has_value()) {
            // TILE sharded factories need tile-aligned shards; adjust_shard_spec_to_shape may now
            // produce sub-tile when transpose legitimately shrinks a dim → fall through to
            // generate_transpose_shard_spec rather than feeding an unusable spec.
            const bool tile_layout = input_tensor.layout() == Layout::TILE;
            const bool tile_aligned = adjusted->shape[0] % tt::constants::TILE_HEIGHT == 0 &&
                                      adjusted->shape[1] % tt::constants::TILE_WIDTH == 0;
            if (!tile_layout || tile_aligned) {
                return MemoryConfig(
                    output_mem_config.memory_layout(), output_mem_config.buffer_type(), std::move(adjusted));
            }
        }
    }
    // Device-op fallback: use tile-inflated synth so the downstream interleaved factory sees a
    // tensor-width-divisor shard (RM synth can produce a shard_w that doesn't divide tensor_w).
    auto shard_spec = generate_transpose_shard_spec(
        input_tensor, output_padded_shape, output_mem_config.memory_layout(), output_mem_config.buffer_type());
    return MemoryConfig(output_mem_config.memory_layout(), output_mem_config.buffer_type(), shard_spec);
}

}  // namespace

TransposeDeviceOperation::program_factory_t TransposeDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    const auto output_memory_config = derive_effective_output_memory_config(operation_attributes, tensor_args);
    const auto& dim = operation_attributes.dim;
    bool is_row_major = input_tensor.layout() == Layout::ROW_MAJOR;

    // !native → fall through to interleaved factories (TensorAccessorArgs handles sharded buffers
    // transparently via NOC).
    bool native = is_native_transpose_sharding(input_tensor.tensor_spec(), output_memory_config);

    // shard_spec.shape is in padded terms; comparisons below use padded dims.
    const auto& input_padded_shape = input_tensor.padded_shape();
    const auto output_padded_shape = transposed_shapes(input_tensor, dim).padded;
    uint32_t N = input_padded_shape[0], C = input_padded_shape[1];
    uint32_t output_width = output_padded_shape[-1];
    uint32_t output_height = output_padded_shape[-2];

    bool input_height_sharded = native && input_tensor.is_sharded() && input_tensor.shard_spec().has_value() &&
                                input_tensor.shard_spec()->shape[1] == input_padded_shape[-1];
    bool input_width_and_height_fully_in_shard =
        input_height_sharded && input_tensor.shard_spec()->shape[0] % input_padded_shape[-2] == 0;
    bool output_height_sharded = native && output_memory_config.is_sharded() &&
                                 output_memory_config.shard_spec().has_value() &&
                                 output_memory_config.shard_spec()->shape[1] == output_width;
    bool output_width_sharded = native && output_memory_config.is_sharded() &&
                                output_memory_config.shard_spec().has_value() &&
                                output_memory_config.shard_spec()->shape[0] == output_height;
    bool output_width_and_height_fully_in_shard =
        output_height_sharded && output_memory_config.shard_spec()->shape[0] % output_height == 0;
    // Second disjunct is TILE-only; the RM branch below dispatches on use_sharded_wh_rm, not use_sharded_wh.
    bool use_sharded_wh =
        native && ((input_width_and_height_fully_in_shard && output_width_and_height_fully_in_shard) ||
                   (N == 1 && C == 1 && input_height_sharded && output_width_sharded));
    // RM factory hardcodes num_hw_blocks_per_core = shard_height/H and writes each core's output shard from its own
    // input shard, so RM demands the fully-in-shard subset with both shards assigned to cores in the same order. Its
    // reader steps by logical row bytes, so a padded input row pitch must take the interleaved factory.
    bool use_sharded_wh_rm = native && input_width_and_height_fully_in_shard &&
                             output_width_and_height_fully_in_shard &&
                             input_tensor.shard_spec()->orientation == output_memory_config.shard_spec()->orientation &&
                             input_tensor.logical_shape()[-1] == input_padded_shape[-1];

    // The HC sharded factory writes output shard i on the core that holds input shard i, so it needs the output
    // sharded like the input: native already requires the same grid, and this adds shard shape and orientation.
    bool output_shards_match_input =
        input_height_sharded && output_height_sharded &&
        output_memory_config.shard_spec()->shape == input_tensor.shard_spec()->shape &&
        output_memory_config.shard_spec()->orientation == input_tensor.shard_spec()->orientation;
    bool use_sharded_hc = output_shards_match_input && is_row_major;

    auto parallelization_strategy = get_parallelization_strategy(operation_attributes, tensor_args);

    switch (parallelization_strategy) {
        case TransposeOpParallelizationStrategy::MULTI_CORE_WH:
            if (is_row_major) {
                if (use_sharded_wh_rm) {
                    return TransposeWHShardedRMProgramFactory{};
                }
            } else if (use_sharded_wh) {
                return TransposeWHShardedProgramFactory{};
            }
            return TransposeWHProgramFactory{};

        case TransposeOpParallelizationStrategy::MULTI_CORE_HC:
            if (use_sharded_hc) {
                return TransposeHCShardedProgramFactory{};
            }
            if (is_row_major) {
                return TransposeHCRMProgramFactory{};
            }
            return TransposeHCTiledInterleavedProgramFactory{};

        case TransposeOpParallelizationStrategy::MULTI_CORE_CN: return TransposeCNProgramFactory{};

        default: TT_THROW("Unsupported parallelization strategy");
    }
}

TransposeOpParallelizationStrategy TransposeDeviceOperation::get_parallelization_strategy(
    const operation_attributes_t& operation_attributes, const tensor_args_t& /*tensor_args*/) {
    switch (operation_attributes.dim) {
        case TransposeOpDim::WH: return TransposeOpParallelizationStrategy::MULTI_CORE_WH;
        case TransposeOpDim::HC: return TransposeOpParallelizationStrategy::MULTI_CORE_HC;
        case TransposeOpDim::CN: return TransposeOpParallelizationStrategy::MULTI_CORE_CN;
        default: TT_THROW("Unsupported transpose dim for parallelization strategy");
    }
}

void TransposeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    const auto& dim = operation_attributes.dim;
    const float pad_value = operation_attributes.pad_value;

    TT_FATAL(input_tensor.storage_type() == StorageType::DEVICE, "Operands to transpose need to be on device!");
    TT_FATAL(input_tensor.is_allocated(), "Operands to transpose need to be allocated in buffers on device!");
    TT_FATAL(
        !(dim != TransposeOpDim::HC && pad_value != 0.0f),
        "Non-zero padding {} is not supported for any transpose other than HC.",
        pad_value);
    TT_FATAL(
        dim == TransposeOpDim::HC || dim == TransposeOpDim::WH || dim == TransposeOpDim::CN,
        "Transpose HC, WH, CN are the only supported transpose operations. Transpose {} is not supported.",
        static_cast<int>(dim));

    const auto& shape = input_tensor.padded_shape();
    bool row_major = input_tensor.layout() == Layout::ROW_MAJOR;
    uint32_t W = shape[3], H = shape[2];

    if (!row_major) {
        TT_FATAL(
            W % TILE_WIDTH == 0 && H % TILE_HEIGHT == 0,
            "Tiled tensor H {} W {} must be a multiple of TILE HEIGHT {} and TILE WIDTH",
            H,
            W,
            TILE_HEIGHT,
            TILE_WIDTH);
        TT_FATAL(
            input_tensor.physical_volume() % TILE_HW == 0,
            "Tiled tensor volume {} must be a multiple of TILE HEIGHT * TILE WIDTH",
            input_tensor.physical_volume(),
            TILE_HW);
    }
}

tt::tt_metal::TensorSpec TransposeDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    const auto output_mem_config = derive_effective_output_memory_config(operation_attributes, tensor_args);
    const auto [output_shape, output_padded_shape] = transposed_shapes(input_tensor, operation_attributes.dim);

    return tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            input_tensor.dtype(),
            PageConfig(input_tensor.layout()),
            output_mem_config,
            output_shape,
            output_padded_shape));
}

Tensor TransposeDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.input.device());
}

tt::tt_metal::operation::OpPerformanceModelGeneral<Tensor> TransposeDeviceOperation::create_op_performance_model(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args, const Tensor& output) {
    const auto& input_tensor = tensor_args.input;
    int ideal_dev_clock_cycles = ttnn::operations::data_movement::common_tm_bw_model(input_tensor, output);
    tt::tt_metal::operation::OpPerformanceModelGeneral<Tensor> result({input_tensor}, {output}, ideal_dev_clock_cycles);
    return result;
}

}  // namespace ttnn::prim::qsr

namespace ttnn::prim::qsr {
ttnn::Tensor transpose(
    const Tensor& input_tensor,
    ttnn::prim::qsr::TransposeOpDim dim,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    float pad_value) {
    using OperationType = ttnn::prim::qsr::TransposeDeviceOperation;
    const auto attributes = [&](const tt::tt_metal::MemoryConfig& mem_config) {
        return OperationType::operation_attributes_t{
            .dim = dim,
            .output_mem_config = mem_config,
            .pad_value = pad_value,
        };
    };
    return ttnn::operations::data_movement::launch_with_aligned_shard_rows(
        input_tensor,
        output_mem_config,
        std::nullopt,
        [&] {
            return OperationType::compute_output_specs(
                attributes(output_mem_config), TransposeInputs{.input = input_tensor});
        },
        [&](const Tensor& input, const std::optional<tt::tt_metal::MemoryConfig>& explicit_mem_config) {
            return ttnn::device_operation::launch<OperationType>(
                attributes(explicit_mem_config.value_or(output_mem_config)), TransposeInputs{.input = input});
        });
}
}  // namespace ttnn::prim::qsr
