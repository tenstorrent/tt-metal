// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "softmax_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include <utility>

#include "ttnn/device_operation.hpp"
#include "softmax_operation_types.hpp"

#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp"
#include "ttnn/operations/data_movement/reshape_view/reshape.hpp"
#include "ttnn/operations/normalization/shard_spec_validation.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {
/**
 * @brief L1 memory threshold for small tensor optimizations (512KB)
 *
 * Tensors that require less than this amount of L1 memory can use
 * the "small" optimized implementations which keep all data in L1.
 */
#define L1_512KB (512 * 1024)

/**
 * @brief Check if small-width softmax optimization is available
 *
 * This function calculates the total L1 memory requirement for the small-width
 * implementation and compares it against available device L1 memory.
 *
 * @param tensor Input tensor to analyze
 * @param compute_kernel_config Compute configuration affecting memory usage
 * @return true if tensor fits in L1 memory for small-width optimization
 */
bool is_softmax_general_w_small_available(
    const Tensor& tensor, const DeviceComputeKernelConfig& compute_kernel_config) {
    const uint32_t tile_width = tensor.tensor_spec().tile().get_width();
    auto w = tensor.logical_shape()[-1];
    int32_t Wt = (w + tile_width - 1) / tile_width;

    auto arch = tensor.device()->arch();
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(arch, compute_kernel_config);

    auto data_format = tt::tt_metal::datatype_to_dataformat_converter(tensor.dtype());
    // Must match the format logic in softmax_program_factory_general_w_small
    auto intermed_data_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    auto mask_scaler_format = (data_format == tt::DataFormat::Bfp8_b) ? tt::DataFormat::Float16_b : data_format;

    auto tile_size = tt::tile_size(data_format);
    auto intermed_tile_size = tt::tile_size(intermed_data_format);
    auto mask_scaler_tile_size = tt::tile_size(mask_scaler_format);

    // Calculate total circular buffer memory requirements
    int32_t cb_usage = 0;                   // bytes
    cb_usage += Wt * tile_size;             // input buffer
    cb_usage += 1 * mask_scaler_tile_size;  // mask buffer
    cb_usage += 1 * mask_scaler_tile_size;  // scaler buffer

    cb_usage += Wt * tile_size;  // output buffer

    cb_usage += Wt * intermed_tile_size;  // exp(x) intermediate buffer
    cb_usage += 1 * intermed_tile_size;   // reduce intermediate buffer
    cb_usage += 1 * intermed_tile_size;   // max intermediate buffer
    cb_usage += Wt * intermed_tile_size;  // x - max intermediate buffer
    cb_usage += 1 * intermed_tile_size;   // tmp intermediate buffer

    return (tensor.device()->allocator()->get_base_allocator_addr(HalMemType::L1) + cb_usage <= L1_512KB);
}

/**
 * @brief Check if small-height softmax optimization is available
 *
 * Similar to small-width check but for height dimension operations.
 */
bool is_softmax_general_h_small_available(
    const Tensor& tensor, const DeviceComputeKernelConfig& compute_kernel_config) {
    const uint32_t tile_height = tensor.tensor_spec().tile().get_height();
    auto h = tensor.logical_shape()[-2];
    int32_t Ht = (h + tile_height - 1) / tile_height;

    auto arch = tensor.device()->arch();
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(arch, compute_kernel_config);

    auto data_format = tt::tt_metal::datatype_to_dataformat_converter(tensor.dtype());
    // Must match the format logic in softmax_program_factory_general_h_small
    auto intermed_data_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    auto mask_scaler_format = (data_format == tt::DataFormat::Bfp8_b) ? tt::DataFormat::Float16_b : data_format;

    auto tile_size = tt::tile_size(data_format);
    auto intermed_tile_size = tt::tile_size(intermed_data_format);
    auto mask_scaler_tile_size = tt::tile_size(mask_scaler_format);

    int32_t cb_usage = 0;                   // bytes
    cb_usage += Ht * tile_size;             // input;
    cb_usage += 1 * mask_scaler_tile_size;  // mask;
    cb_usage += 1 * mask_scaler_tile_size;  // scaler;

    cb_usage += Ht * tile_size;  // output;

    cb_usage += Ht * intermed_tile_size;  // exp(x);
    cb_usage += 1 * intermed_tile_size;   // reduce;
    cb_usage += 1 * intermed_tile_size;   // max;
    cb_usage += Ht * intermed_tile_size;  // x - max;
    cb_usage += 1 * intermed_tile_size;   // tmp;

    return (tensor.device()->allocator()->get_base_allocator_addr(HalMemType::L1) + cb_usage <= L1_512KB);
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

SoftmaxDeviceOperation::program_factory_t SoftmaxDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // Determine if we should use sharded multi-core program factory
    const auto input_tensor_shape = tensor_args.input_tensor.padded_shape();
    const auto rank = input_tensor_shape.size();

    if (operation_attributes.softmax_type == SoftmaxOperationType::SoftmaxInPlace ||
        operation_attributes.softmax_type == SoftmaxOperationType::ScaleMaskSoftmaxInPlace ||
        operation_attributes.softmax_type == SoftmaxOperationType::ScaleMaskSoftmax ||
        operation_attributes.softmax_type == SoftmaxOperationType::ScaleCausalMaskHWSoftmaxInPlace) {
        return std::visit(
            [&](const auto& program_config) -> program_factory_t {
                using ProgramConfigType = std::decay_t<decltype(program_config)>;
                if constexpr (std::is_same_v<ProgramConfigType, SoftmaxShardedMultiCoreProgramConfig>) {
                    return SoftmaxShardedProgramFactoryAttentionOptimized{};
                } else {
                    return SoftmaxProgramFactoryAttentionOptimized{};
                }
            },
            operation_attributes.program_config);
        return SoftmaxProgramFactoryAttentionOptimized{};
    }
    if (operation_attributes.softmax_type == SoftmaxOperationType::Softmax && operation_attributes.dim == rank - 1 &&
        rank == 4) {
        return std::visit(
            [&](const auto& program_config) -> program_factory_t {
                using ProgramConfigType = std::decay_t<decltype(program_config)>;
                if constexpr (std::is_same_v<ProgramConfigType, SoftmaxShardedMultiCoreProgramConfig>) {
                    return SoftmaxShardedProgramFactoryAttentionOptimized{};
                } else {
                    return SoftmaxProgramFactoryAttentionOptimized{};
                }
            },
            operation_attributes.program_config);
        return SoftmaxProgramFactoryAttentionOptimized{};
    }
    if (rank - 1 == operation_attributes.dim) {
        if (CMAKE_UNIQUE_NAMESPACE::is_softmax_general_w_small_available(
                tensor_args.input_tensor, operation_attributes.compute_kernel_config)) {
            return SoftmaxProgramFactoryGeneralWSmall{};
        }
        return SoftmaxProgramFactoryGeneralWLarge{};
    }
    if (rank - 2 == operation_attributes.dim) {
        if (CMAKE_UNIQUE_NAMESPACE::is_softmax_general_h_small_available(
                tensor_args.input_tensor, operation_attributes.compute_kernel_config)) {
            return SoftmaxProgramFactoryGeneralHSmall{};
        }
        return SoftmaxProgramFactoryGeneralHLarge{};
    }
    return SoftmaxProgramFactoryGeneralCLarge{};
}

void SoftmaxDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attributes, const tensor_args_t& tensors_args) {
    TT_FATAL(
        tensors_args.input_tensor.storage_type() == StorageType::DEVICE, "Operands to softmax need to be on device!");
    TT_FATAL(
        tensors_args.input_tensor.is_allocated(), "Operands to softmax need to be allocated in buffers on device!");
    TT_FATAL((tensors_args.input_tensor.layout() == Layout::TILE), "Inputs to softmax must be tilized");
    TT_FATAL(
        tensors_args.input_tensor.dtype() == DataType::FLOAT32 ||
            tensors_args.input_tensor.dtype() == DataType::BFLOAT16 ||
            tensors_args.input_tensor.dtype() == DataType::BFLOAT8_B,
        "Input tensor must be FLOAT32, BFLOAT16, or BFLOAT8_B, got: {}",
        tensors_args.input_tensor.dtype());
    // FLOAT32 on the attention-optimized factories needs an FP32 Dest unless fast_and_approximate_mode allows the
    // FPU path. The general factories reject FLOAT32 without an FP32 Dest themselves; Quasar has only the FPU path.
    const auto factory = select_program_factory(attributes, tensors_args);
    const bool has_fp32_sfpu_path = std::holds_alternative<SoftmaxProgramFactoryAttentionOptimized>(factory) ||
                                    std::holds_alternative<SoftmaxShardedProgramFactoryAttentionOptimized>(factory);
    TT_FATAL(
        tensors_args.input_tensor.dtype() != DataType::FLOAT32 || attributes.fast_and_approximate_mode ||
            ttnn::get_fp32_dest_acc_en(attributes.compute_kernel_config) || !has_fp32_sfpu_path ||
            tensors_args.input_tensor.device()->arch() == tt::ARCH::QUASAR,
        "softmax: FLOAT32 input requires fp32_dest_acc_en=True in compute_kernel_config, or "
        "fast_and_approximate_mode=True for the FPU path");

    // subblock_w == 0 reaches `block_w % subblock_w` in the mask branch below, a modulo by zero on
    // the host that kills the process with SIGFPE, so the zero check runs here, ahead of both branches.
    std::visit(
        [&](const auto& program_config) {
            using ProgramConfigType = std::decay_t<decltype(program_config)>;
            if constexpr (std::is_same_v<ProgramConfigType, SoftmaxShardedMultiCoreProgramConfig>) {
                TT_FATAL(program_config.subblock_w > 0, "subblock_w must be greater than 0.");
            }
        },
        attributes.program_config);

    if (tensors_args.mask.has_value()) {
        const auto& mask = tensors_args.mask.value();
        TT_FATAL(mask.storage_type() == StorageType::DEVICE, "Operands to softmax need to be on device!");
        TT_FATAL(
            tensors_args.input_tensor.device() == mask.device(), "Input tensor and mask must be on the same device");
        if (mask.is_sharded()) {  // sharded mask
            TT_FATAL(mask.layout() == Layout::TILE, "Sharded mask must have TILE layout");
            TT_FATAL(
                mask.padded_shape() == tensors_args.input_tensor.padded_shape(),
                "Sharded mask shape must match input tensor shape");
        } else {
            if (mask.layout() == Layout::ROW_MAJOR) {
                const auto tile_width = tensors_args.input_tensor.tensor_spec().tile().get_width();
                const auto tile_height = tensors_args.input_tensor.tensor_spec().tile().get_height();
                ttnn::Shape expected_shape(
                    {mask.padded_shape()[0],
                     1,
                     tensors_args.input_tensor.padded_shape()[-1] / tile_width,
                     tile_height});
                TT_FATAL(mask.padded_shape() == expected_shape, "Non-sharded mask shape must match expected shape");
            } else {
                const auto& input_tile = tensors_args.input_tensor.tensor_spec().tile();
                TT_FATAL(
                    mask.padded_shape()[-2] >= input_tile.get_height() &&
                        mask.padded_shape()[-1] >= input_tile.get_width(),
                    "Non-sharded TILE mask must span at least one {}x{} input tile, got padded shape {}",
                    input_tile.get_height(),
                    input_tile.get_width(),
                    mask.padded_shape());
            }
            for (uint32_t i = 1; i < tensors_args.input_tensor.padded_shape().rank() - 2; i++) {
                TT_FATAL(
                    mask.padded_shape()[i] == 1,
                    "Non-sharded mask intermediate dimensions must be 1, got {} at dimension {}. This path requires "
                    "head-uniform masks; apply a per-head bias with a separate ttnn::add before ttnn::softmax.",
                    mask.padded_shape()[i],
                    i);
            }
            std::visit(
                [&](const auto& program_config) {
                    using ProgramConfigType = std::decay_t<decltype(program_config)>;
                    if constexpr (std::is_same_v<ProgramConfigType, SoftmaxDefaultProgramConfig>) {
                        if (mask.layout() == Layout::TILE) {
                            // The readers walk one mask tile per input tile column: a narrower mask is read past
                            // its buffer and a wider one is silently truncated. scale_mask_softmax already checks this.
                            TT_FATAL(
                                tensors_args.input_tensor.padded_shape()[-1] == mask.padded_shape()[-1],
                                "Input and mask inner dimensions must match, got input: {} vs mask: {}",
                                tensors_args.input_tensor.padded_shape()[-1],
                                mask.padded_shape()[-1]);
                        }
                        TT_FATAL(
                            tensors_args.input_tensor.padded_shape()[0] == tensors_args.mask.value().padded_shape()[0],
                            "Input and mask batch sizes must match, got {} for input and {} for mask",
                            tensors_args.input_tensor.padded_shape(),
                            tensors_args.mask.value().padded_shape());
                        TT_FATAL(
                            !attributes.is_scale_causal_mask_hw_dims_softmax,
                            "Scale causal mask HW dims softmax not supported in default program config");
                    } else if constexpr (std::is_same_v<ProgramConfigType, SoftmaxShardedMultiCoreProgramConfig>) {
                        // Ensure input tensor is sharded when using sharded program config
                        TT_FATAL(
                            tensors_args.input_tensor.is_sharded() &&
                                tensors_args.input_tensor.shard_spec().has_value(),
                            "Input tensor must be sharded when using SoftmaxShardedMultiCoreProgramConfig");
                        const auto& shape = tensors_args.input_tensor.padded_shape();
                        uint32_t M = tensors_args.input_tensor.physical_volume() / shape[-1];
                        uint32_t K = shape[-1];

                        TT_FATAL(
                            M % tensors_args.input_tensor.tensor_spec().tile().get_height() == 0,
                            "M must be divisible by tile height.");
                        TT_FATAL(
                            K % tensors_args.input_tensor.tensor_spec().tile().get_width() == 0,
                            "K must be divisible by tile width.");
                        TT_FATAL(
                            program_config.block_w % program_config.subblock_w == 0,
                            "block_w must be divisible by subblock_w.");
                        TT_FATAL(
                            program_config.block_w * tensors_args.input_tensor.tensor_spec().tile().get_width() ==
                                shape[3],
                            "shard width must equal to input tensor shape[3]!");

                        TT_FATAL(attributes.inplace, "Operation must be inplace for sharded multi-core program config");
                        if (!attributes.is_scale_causal_mask_hw_dims_softmax) {
                            // grid
                            auto num_cores_c = program_config.compute_with_storage_grid_size.x;
                            auto num_cores_r = program_config.compute_with_storage_grid_size.y;
                            // check dims
                            const auto shard_volume = program_config.block_w * program_config.block_h *
                                                      tensors_args.input_tensor.tensor_spec().tile().get_tile_hw();
                            TT_FATAL(
                                shard_volume > 0,
                                "block_h must be greater than 0 and block_w * block_h * tile_hw must not overflow; got "
                                "block_w = {}, block_h = {}",
                                program_config.block_w,
                                program_config.block_h);
                            TT_FATAL(
                                M * K / shard_volume == num_cores_r * num_cores_c,
                                "number of shards must equal to number of cores. M = {}, K = {}, block_w = {}, block_h "
                                "= {}, num_cores = {}",
                                M,
                                K,
                                program_config.block_w,
                                program_config.block_h,
                                num_cores_r * num_cores_c);
                            if (attributes.is_causal_mask && mask.layout() == Layout::TILE) {
                                // The causal reader steps the mask by whole batches and rewinds it every mask_Ht
                                // tile rows, so it needs one mask per input batch and a shard of whole mask heights.
                                TT_FATAL(
                                    tensors_args.input_tensor.padded_shape()[0] == mask.padded_shape()[0],
                                    "Input and mask batch sizes must match, got input: {} vs mask: {}",
                                    tensors_args.input_tensor.padded_shape(),
                                    mask.padded_shape());
                                const uint32_t mask_Ht = mask.padded_shape()[-2] /
                                                         tensors_args.input_tensor.tensor_spec().tile().get_height();
                                TT_FATAL(
                                    mask_Ht > 0 && program_config.block_h % mask_Ht == 0,
                                    "block_h ({}) must be a positive multiple of the causal mask height in tiles "
                                    "({}). Mask shape is {}.",
                                    program_config.block_h,
                                    mask_Ht,
                                    mask.padded_shape());
                            }
                        } else {
                            TT_FATAL(
                                attributes.is_causal_mask,
                                "Causal mask is required for scale causal mask HW dims softmax");
                            TT_FATAL(
                                mask.layout() == Layout::TILE,
                                "Mask must have TILE layout for scale causal mask HW dims softmax");
                            TT_FATAL(
                                mask.is_sharded() == false,
                                "Mask must not be sharded for scale causal mask HW dims softmax");
                            TT_FATAL(
                                tensors_args.input_tensor.layout() == Layout::TILE,
                                "Input must have TILE layout for scale causal mask HW dims softmax");
                            TT_FATAL(
                                tensors_args.input_tensor.is_sharded(),
                                "Input must be sharded for scale causal mask HW dims softmax");
                            TT_FATAL(
                                tensors_args.input_tensor.shard_spec()->orientation ==
                                    tt::tt_metal::ShardOrientation::ROW_MAJOR,
                                "Input must have ROW_MAJOR shard orientation for scale causal mask HW dims softmax");
                            TT_FATAL(
                                attributes.scale.has_value(),
                                "Scale value is required for scale causal mask HW dims softmax");
                            // Sliced Falcon attention may consume only part of the last repeated mask.
                            // Each mask row must still contain exactly one input row's worth of tiles.
                            TT_FATAL(
                                mask.padded_shape()[-2] > 0 &&
                                    mask.padded_shape()[-1] == tensors_args.input_tensor.padded_shape()[-1],
                                "Mask width must match the input and mask height must be positive for "
                                "scale causal mask HW dims softmax, got mask {} and input {}",
                                mask.padded_shape(),
                                tensors_args.input_tensor.padded_shape());
                        }
                    }
                },
                attributes.program_config);
        }
    } else {
        TT_FATAL(not attributes.scale.has_value(), "Scale value must not be set when mask is not present");
    }

    // Validate SoftmaxShardedMultiCoreProgramConfig parameters regardless of mask presence
    std::visit(
        [&](const auto& program_config) {
            using ProgramConfigType = std::decay_t<decltype(program_config)>;
            if constexpr (std::is_same_v<ProgramConfigType, SoftmaxShardedMultiCoreProgramConfig>) {
                // Validate block_h and block_w match the actual shard dimensions in tiles
                TT_FATAL(
                    attributes.output_mem_config.shard_spec().has_value(),
                    "output_mem_config must have a shard_spec when using SoftmaxShardedMultiCoreProgramConfig");
                const auto& shard_shape = attributes.output_mem_config.shard_spec().value().shape;
                uint32_t shard_height_in_tiles =
                    shard_shape[0] / tensors_args.input_tensor.tensor_spec().tile().get_height();
                uint32_t shard_width_in_tiles =
                    shard_shape[1] / tensors_args.input_tensor.tensor_spec().tile().get_width();
                TT_FATAL(
                    program_config.block_h == shard_height_in_tiles,
                    "block_h ({}) must match the shard height in tiles ({}). Shard shape is [{}, {}] with tile "
                    "height {}.",
                    program_config.block_h,
                    shard_height_in_tiles,
                    shard_shape[0],
                    shard_shape[1],
                    tensors_args.input_tensor.tensor_spec().tile().get_height());
                TT_FATAL(
                    program_config.block_w == shard_width_in_tiles,
                    "block_w ({}) must match the shard width in tiles ({}). Shard shape is [{}, {}] with tile "
                    "width {}.",
                    program_config.block_w,
                    shard_width_in_tiles,
                    shard_shape[0],
                    shard_shape[1],
                    tensors_args.input_tensor.tensor_spec().tile().get_width());

                const auto& a = tensors_args.input_tensor;
                if (a.is_sharded()) {
                    ttnn::operations::normalization::detail::validate_sharded_input(
                        a, program_config.compute_with_storage_grid_size);
                }

                // Each core reduces only its own shard, with no reduction across cores.
                const auto& input_shape = a.padded_shape();
                const uint32_t shard_width = a.is_sharded() && a.shard_spec().has_value()
                                                 ? a.shard_spec()->shape[1]
                                                 : program_config.block_w * a.tensor_spec().tile().get_width();
                TT_FATAL(
                    shard_width == input_shape[-1],
                    "Sharded softmax normalizes each shard on its own core, so every shard must hold whole rows: "
                    "the shard width {} must equal the row width {}. Shard the input by height instead.",
                    shard_width,
                    input_shape[-1]);

                if (tensors_args.mask.has_value()) {
                    const auto& mask = tensors_args.mask.value();
                    TT_FATAL(
                        !(attributes.is_causal_mask && mask.layout() == Layout::ROW_MAJOR),
                        "A causal mask needs TILE layout with SoftmaxShardedMultiCoreProgramConfig; a ROW_MAJOR mask "
                        "holds one row per batch, which the sharded reader streams only once");
                    if (attributes.is_causal_mask && mask.is_sharded()) {
                        // The compute reads the resident mask shard as if it had the input's shard geometry.
                        TT_FATAL(
                            mask.memory_config().memory_layout() == a.memory_config().memory_layout() &&
                                mask.shard_spec() == a.shard_spec(),
                            "A sharded causal mask must be sharded like the input; got a {} mask with shard spec {} "
                            "and a {} input with shard spec {}",
                            mask.memory_config().memory_layout(),
                            mask.shard_spec(),
                            a.memory_config().memory_layout(),
                            a.shard_spec());
                    }
                    if (attributes.is_causal_mask && !attributes.is_scale_causal_mask_hw_dims_softmax &&
                        !mask.is_sharded()) {
                        // The reader streams the whole mask, from its first tile row, block_h / mask_Ht times per
                        // shard, and compute takes block_h tile rows of it.
                        // In tiles of the input's height, the unit block_h and the factory's mask_Ht are in.
                        const uint32_t mask_ht = mask.padded_shape()[-2] / a.tensor_spec().tile().get_height();
                        TT_FATAL(
                            mask_ht > 0 && program_config.block_h % mask_ht == 0,
                            "A causal mask of {} tile rows needs block_h to be a multiple of it, so that each shard "
                            "holds whole masks; got block_h = {}",
                            mask_ht,
                            program_config.block_h);
                    }
                    if (!attributes.is_scale_causal_mask_hw_dims_softmax && !mask.is_sharded() &&
                        mask.padded_shape()[0] > 1 && a.is_sharded()) {
                        // The reader moves to the next batch's mask only between cores, never within a shard.
                        const auto& shard_shape = a.shard_spec()->shape;
                        const uint64_t batch_volume =
                            static_cast<uint64_t>(input_shape[1]) * input_shape[2] * input_shape[3];
                        const uint64_t shard_volume = static_cast<uint64_t>(shard_shape[0]) * shard_shape[1];
                        TT_FATAL(
                            batch_volume % shard_volume == 0,
                            "With a mask of {} batches, each input shard must lie within one batch: a batch holds {} "
                            "elements and a [{}, {}] shard holds {}",
                            mask.padded_shape()[0],
                            batch_volume,
                            shard_shape[0],
                            shard_shape[1],
                            shard_volume);
                    }
                }
            }
        },
        attributes.program_config);
}

SoftmaxDeviceOperation::spec_return_value_t SoftmaxDeviceOperation::compute_output_specs(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    if ((attributes.softmax_type == SoftmaxOperationType::SoftmaxInPlace ||
         attributes.softmax_type == SoftmaxOperationType::ScaleMaskSoftmaxInPlace ||
         attributes.softmax_type == SoftmaxOperationType::ScaleCausalMaskHWSoftmaxInPlace) &&
        attributes.inplace) {
        return tensor_args.input_tensor.tensor_spec();
    }
    return {tt::tt_metal::TensorSpec(
        tensor_args.input_tensor.logical_shape(),
        tt::tt_metal::TensorLayout(
            tensor_args.input_tensor.dtype(),
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            attributes.output_mem_config))};
}

SoftmaxDeviceOperation::tensor_return_value_t SoftmaxDeviceOperation::create_output_tensors(
    const operation_attributes_t& attributes, const tensor_args_t& tensor_args) {
    // Inplace config
    if ((attributes.softmax_type == SoftmaxOperationType::SoftmaxInPlace ||
         attributes.softmax_type == SoftmaxOperationType::ScaleMaskSoftmaxInPlace ||
         attributes.softmax_type == SoftmaxOperationType::ScaleCausalMaskHWSoftmaxInPlace) &&
        attributes.inplace) {
        return tensor_args.input_tensor;
    }
    // Standard
    return {create_device_tensor(compute_output_specs(attributes, tensor_args), tensor_args.input_tensor.device())};
}

tt::tt_metal::operation::OpPerformanceModelGeneral<SoftmaxDeviceOperation::tensor_return_value_t>
SoftmaxDeviceOperation::create_op_performance_model(
    const operation_attributes_t& /*attributes*/, const tensor_args_t& tensor_args, const Tensor& output_tensor) {
    const auto& input_tensor = tensor_args.input_tensor;
    int ideal_dev_clock_cycles = ttnn::operations::data_movement::common_tm_bw_model(input_tensor, output_tensor);
    tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> result(
        {input_tensor}, {output_tensor}, ideal_dev_clock_cycles);
    return result;
}

// fp32_dest_acc_en deliberately does not follow the input dtype. The SUM reduce over the
// exponentials folds one tile at a time into a single Dest accumulator, so with a 16-bit Dest the
// per-tile increment lands near one ulp of the running sum: round-to-nearest quantises every
// increment up to a whole ulp, and once the increment falls below half an ulp the accumulator
// stops moving at all. The sum the reciprocal is taken of comes out too large, and the op returns
// a probability row that does not sum to 1 (0.865 at a row length of 8192, bfloat16 and bfloat8_b
// alike). The generic reduce op defaults this to true for the same reason and for the same
// reduction; see ttnn/cpp/ttnn/operations/reduction/generic/device/reduce_op.cpp.
//
// One exception. A caller-supplied sharded program config keeps the default main has always had,
// fp32 accumulation for a FLOAT32 input only. Turning it on there also widens every intermediate
// buffer of the sharded factory to Float32, which is an L1 and throughput change for the models
// that ship sharded configs, and belongs in its own change. A caller who wants fp32 there passes
// it explicitly.
static bool fp32_dest_acc_default(const SoftmaxProgramConfig& program_config, bool is_fp32_input) {
    return std::visit(
        [&](const auto& config) {
            using ConfigType = std::decay_t<decltype(config)>;
            if constexpr (std::is_same_v<ConfigType, SoftmaxShardedMultiCoreProgramConfig>) {
                return is_fp32_input;
            }
            return true;
        },
        program_config);
}

static DeviceComputeKernelConfig softmax_init_compute_kernel_config(
    tt::ARCH arch,
    const std::optional<const DeviceComputeKernelConfig>& compute_kernel_config,
    const SoftmaxProgramConfig& program_config = SoftmaxDefaultProgramConfig{},
    bool is_fp32_input = false) {
    const auto is_wormhole = arch == tt::ARCH::WORMHOLE_B0;
    const auto default_fp32_acc = fp32_dest_acc_default(program_config, is_fp32_input);
    // hw bug (#38306): on Wormhole B0, HiFi4 with fp32 accumulation can produce less accurate
    // results than HiFi3 for some inputs. Use HiFi3 as the safe default when fp32 acc is enabled.
    const auto default_fidelity =
        (is_wormhole && default_fp32_acc) ? tt::tt_metal::MathFidelity::HiFi3 : tt::tt_metal::MathFidelity::HiFi4;
    verify_numerical_configuration(arch, compute_kernel_config);
    // Float32 inputs default the exp approximation off, matching ttnn.exp's own default
    // (fast_and_approximate_mode=False). Other dtypes keep the approximate default so existing model perf is
    // unaffected. Callers who explicitly pass a compute_kernel_config are unaffected -- this only changes the
    // default when none is supplied.
    const auto default_approx_mode = !is_fp32_input;
    return init_device_compute_kernel_config(
        arch,
        compute_kernel_config,
        default_fidelity,
        /*default_approx_mode=*/default_approx_mode,
        /*default_fp32_acc=*/default_fp32_acc,
        /*default_l1_acc=*/false);
}

static void check_input_on_device(const Tensor& input_tensor) {
    TT_FATAL(
        input_tensor.device() != nullptr,
        "input_tensor.device() == nullptr, No device found, move input_tensor to device");
}

Tensor softmax(
    const Tensor& input_tensor,
    int8_t dim,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    bool numeric_stable,
    bool fast_and_approximate_mode) {
    check_input_on_device(input_tensor);

    const auto compute_kernel_config_val = softmax_init_compute_kernel_config(
        input_tensor.device()->arch(),
        compute_kernel_config,
        SoftmaxDefaultProgramConfig{},
        input_tensor.dtype() == DataType::FLOAT32);

    const auto rank = input_tensor.logical_shape().size();
    const auto dim_calculated = dim < 0 ? rank + dim : dim;
    // Above rank 4, an FP32 softmax over W folds the leading dims into 4D, where the attention-optimized factory computes
    // FP32 on the SFPU, and reshapes back. Other dtypes keep the general W kernel and its results.
    const bool fold_fp32_w = input_tensor.dtype() == DataType::FLOAT32 && dim_calculated == rank - 1;
    if (rank > 4 && !fold_fp32_w) {
        // General-purpose softmax
        return ttnn::prim::softmax(
            SoftmaxOperationType::Softmax,
            /*input_tensor=*/input_tensor,
            /*dim=*/dim_calculated,
            /*mask=*/std::nullopt,
            /*scale=*/std::nullopt,
            /*inplace=*/false,
            /*output_mem_config=*/output_mem_config,
            /*program_config=*/SoftmaxDefaultProgramConfig{},
            /*is_causal_mask=*/false,
            /*compute_kernel_config=*/compute_kernel_config_val,
            /*is_scale_causal_mask_hw_dims_softmax=*/false,
            /*numeric_stable=*/numeric_stable,
            /*has_explicit_compute_kernel_config=*/compute_kernel_config.has_value(),
            /*fast_and_approximate_mode=*/fast_and_approximate_mode);
    }

    auto input_tensor_4D = rank > 4 ? ttnn::operations::data_movement::squeeze_from_ND_to_4D(input_tensor)
                                    : ttnn::unsqueeze_to_4D(input_tensor);
    const auto dim_adjusted = dim < 0 ? input_tensor_4D.logical_shape().size() + dim : dim + (4 - rank);
    if (dim_adjusted == rank - 1) {
        // Input tensor formatting
        const ttnn::Shape input_pad_shape =
            ttnn::operations::data_movement::pad_to_tile_shape(input_tensor_4D.padded_shape());
        auto formatted_input_tensor = input_tensor_4D;
        if (formatted_input_tensor.layout() != Layout::TILE) {
            formatted_input_tensor = ttnn::tilize_with_val_padding(
                input_tensor_4D,
                input_pad_shape,
                -std::numeric_limits<float>::infinity(),
                input_tensor_4D.memory_config());
        }

        // Attention optimized softmax
        return ttnn::prim::softmax(
            SoftmaxOperationType::Softmax,
            /*input_tensor=*/formatted_input_tensor,
            /*dim=*/dim_adjusted,
            /*mask=*/std::nullopt,
            /*scale=*/std::nullopt,
            /*inplace=*/false,
            /*output_mem_config=*/output_mem_config,
            /*program_config=*/SoftmaxDefaultProgramConfig{},
            /*is_causal_mask=*/false,
            /*compute_kernel_config=*/compute_kernel_config_val,
            /*is_scale_causal_mask_hw_dims_softmax=*/false,
            /*numeric_stable=*/numeric_stable,
            /*has_explicit_compute_kernel_config=*/compute_kernel_config.has_value(),
            /*fast_and_approximate_mode=*/fast_and_approximate_mode);
    }
    // General-purpose softmax
    auto output_tensor = ttnn::prim::softmax(
        SoftmaxOperationType::Softmax,
        /*input_tensor=*/input_tensor_4D,
        /*dim=*/dim_adjusted,
        /*mask=*/std::nullopt,
        /*scale=*/std::nullopt,
        /*inplace=*/false,
        /*output_mem_config=*/output_mem_config,
        /*program_config=*/SoftmaxDefaultProgramConfig{},
        /*is_causal_mask=*/false,
        /*compute_kernel_config=*/compute_kernel_config_val,
        /*is_scale_causal_mask_hw_dims_softmax=*/false,
        /*numeric_stable=*/numeric_stable,
        /*has_explicit_compute_kernel_config=*/compute_kernel_config.has_value(),
        /*fast_and_approximate_mode=*/fast_and_approximate_mode);
    return rank > 4 ? output_tensor.reshape(input_tensor.logical_shape()) : output_tensor;
}

Tensor scale_mask_softmax(
    const Tensor& input_tensor,
    std::optional<float> scale,
    const std::optional<const Tensor>& mask,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    bool is_causal_mask,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    bool numeric_stable,
    bool fast_and_approximate_mode) {
    check_input_on_device(input_tensor);

    const auto compute_kernel_config_val = softmax_init_compute_kernel_config(
        input_tensor.device()->arch(),
        compute_kernel_config,
        SoftmaxDefaultProgramConfig{},
        input_tensor.dtype() == DataType::FLOAT32);

    // Input tensor formatting
    const ttnn::Shape input_pad_shape = ttnn::operations::data_movement::pad_to_tile_shape(input_tensor.padded_shape());
    auto formatted_input_tensor = input_tensor;
    if (formatted_input_tensor.layout() != Layout::TILE) {
        formatted_input_tensor = ttnn::tilize_with_val_padding(
            input_tensor, input_pad_shape, -std::numeric_limits<float>::infinity(), input_tensor.memory_config());
    }
    const auto rank = formatted_input_tensor.logical_shape().size();
    const auto dim = rank - 1;

    if (mask.has_value()) {
        TT_FATAL(
            input_tensor.padded_shape()[-1] == mask.value().padded_shape()[-1],
            "Input and mask inner dimensions must match, got input: {} vs mask: {}",
            input_tensor.padded_shape()[-1],
            mask.value().padded_shape()[-1]);
        TT_FATAL(
            input_tensor.padded_shape()[0] == mask.value().padded_shape()[0],
            "Input and mask batch sizes must match, got input: {} vs mask: {}",
            input_tensor.padded_shape()[0],
            mask.value().padded_shape()[0]);
        TT_FATAL(
            mask.value().padded_shape()[-2] == 1 or
                mask.value().padded_shape()[-2] == input_tensor.tensor_spec().tile().get_height(),
            "Mask height must be 1 or input tensor tile height ({}), got: {}. A full causal mask is not accepted "
            "here; for causal attention use ttnn::transformer::scaled_dot_product_attention with is_causal=true.",
            input_tensor.tensor_spec().tile().get_height(),
            mask.value().padded_shape()[-2]);
        for (uint32_t i = 1; i < input_tensor.padded_shape().rank() - 2; i++) {
            TT_FATAL(
                mask.value().padded_shape()[i] == 1,
                "Mask intermediate dimension {} must be 1, got: {}. This path requires head-uniform masks; apply a "
                "per-head bias with a separate ttnn::add before ttnn::softmax.",
                i,
                mask.value().padded_shape()[i]);
        }
        const ttnn::Shape mask_pad_shape =
            ttnn::operations::data_movement::pad_to_tile_shape(mask.value().padded_shape());
        auto formatted_mask = mask.value();
        if (formatted_mask.layout() != Layout::TILE) {
            formatted_mask = ttnn::tilize_with_val_padding(
                formatted_mask, mask_pad_shape, -std::numeric_limits<float>::infinity(), mask.value().memory_config());
        }

        // Operation
        return ttnn::prim::softmax(
            SoftmaxOperationType::ScaleMaskSoftmax,
            /*input_tensor=*/formatted_input_tensor,
            /*dim=*/dim,
            /*mask=*/formatted_mask,
            /*scale=*/scale,
            /*inplace=*/false,
            /*output_mem_config=*/output_mem_config,
            /*program_config=*/SoftmaxDefaultProgramConfig{},
            /*is_causal_mask=*/is_causal_mask,
            /*compute_kernel_config=*/compute_kernel_config_val,
            /*is_scale_causal_mask_hw_dims_softmax=*/false,
            /*numeric_stable=*/numeric_stable,
            /*has_explicit_compute_kernel_config=*/compute_kernel_config.has_value(),
            /*fast_and_approximate_mode=*/fast_and_approximate_mode);
    }

    // Operation
    return ttnn::prim::softmax(
        SoftmaxOperationType::ScaleMaskSoftmax,
        /*input_tensor=*/formatted_input_tensor,
        /*dim=*/dim,
        /*mask=*/mask,
        /*scale=*/scale,
        /*inplace=*/false,
        /*output_mem_config=*/output_mem_config,
        /*program_config=*/SoftmaxDefaultProgramConfig{},
        /*is_causal_mask=*/is_causal_mask,
        /*compute_kernel_config=*/compute_kernel_config_val,
        /*is_scale_causal_mask_hw_dims_softmax=*/false,
        /*numeric_stable=*/numeric_stable,
        /*has_explicit_compute_kernel_config=*/compute_kernel_config.has_value(),
        /*fast_and_approximate_mode=*/fast_and_approximate_mode);
}

Tensor softmax_in_place(
    Tensor& input_tensor,
    int8_t dim,
    SoftmaxProgramConfig program_config,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    bool numeric_stable,
    bool fast_and_approximate_mode) {
    check_input_on_device(input_tensor);

    const auto compute_kernel_config_val = softmax_init_compute_kernel_config(
        input_tensor.device()->arch(),
        compute_kernel_config,
        program_config,
        input_tensor.dtype() == DataType::FLOAT32);

    // Operation specific checks
    TT_FATAL(
        dim == input_tensor.logical_shape().size() - 1,
        "Invalid dimension: {}. Currently softmax inplace supports dim -1.",
        dim);
    TT_FATAL(
        input_tensor.logical_shape().size() == 4,
        "Invalid tensor shape: {}. Currently softmax inplace supports 4D tensors.",
        input_tensor.logical_shape().size());

    // Operation
    return ttnn::prim::softmax(
        SoftmaxOperationType::SoftmaxInPlace,
        /*input_tensor=*/input_tensor,
        /*dim=*/dim,
        /*mask=*/std::nullopt,
        /*scale=*/std::nullopt,
        /*inplace=*/true,
        /*output_mem_config=*/input_tensor.memory_config(),
        /*program_config=*/program_config,
        /*is_causal_mask=*/false,
        /*compute_kernel_config=*/compute_kernel_config_val,
        /*is_scale_causal_mask_hw_dims_softmax=*/false,
        /*numeric_stable=*/numeric_stable,
        /*has_explicit_compute_kernel_config=*/compute_kernel_config.has_value(),
        /*fast_and_approximate_mode=*/fast_and_approximate_mode);
}

Tensor scale_mask_softmax_in_place(
    Tensor& input_tensor,
    std::optional<float> scale,
    const std::optional<const Tensor>& mask,
    SoftmaxProgramConfig program_config,
    bool is_causal_mask,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    bool numeric_stable,
    bool fast_and_approximate_mode) {
    check_input_on_device(input_tensor);

    const auto compute_kernel_config_val = softmax_init_compute_kernel_config(
        input_tensor.device()->arch(),
        compute_kernel_config,
        program_config,
        input_tensor.dtype() == DataType::FLOAT32);
    const auto rank = input_tensor.logical_shape().size();
    const auto dim = rank - 1;

    // Only the sharded factory has a ROW_MAJOR-mask reader. The default (interleaved, attention-optimized)
    // factory reads every mask page as a tile, so the documented unsharded ROW_MAJOR form [B, 1, W/32, 32]
    // was misread (and for W < 1024 its height made mask_Ht zero, a host divide-by-zero). Tilize it here, as the
    // non-in-place scale_mask_softmax tilizes ROW_MAJOR masks: row-major [B, 1, W/32, 32] has the element order of
    // [B, 1, 1, W].
    // Only the documented shape is converted; anything else keeps reaching the ROW_MAJOR shape check in validation.
    const bool tilize_rm_mask = [&] {
        if (!mask.has_value() || mask->layout() != Layout::ROW_MAJOR || mask->is_sharded() || is_causal_mask ||
            !std::holds_alternative<SoftmaxDefaultProgramConfig>(program_config)) {
            return false;
        }
        const auto& tile = input_tensor.tensor_spec().tile();
        const ttnn::Shape documented_shape(
            {mask->padded_shape()[0], 1, input_tensor.padded_shape()[-1] / tile.get_width(), tile.get_height()});
        return mask->padded_shape() == documented_shape;
    }();
    const std::optional<const Tensor> formatted_mask = [&]() -> std::optional<const Tensor> {
        if (!tilize_rm_mask) {
            return mask;
        }
        const auto& mask_shape = mask->padded_shape();
        const ttnn::Shape flat_shape({mask_shape[0], 1, 1, mask_shape[-2] * mask_shape[-1]});
        return ttnn::tilize_with_val_padding(
            ttnn::reshape(*mask, flat_shape),
            ttnn::operations::data_movement::pad_to_tile_shape(flat_shape),
            -std::numeric_limits<float>::infinity(),
            mask->memory_config());
    }();

    // Operation
    return ttnn::prim::softmax(
        SoftmaxOperationType::ScaleMaskSoftmaxInPlace,
        /*input_tensor=*/input_tensor,
        /*dim=*/dim,
        /*mask=*/formatted_mask,
        /*scale=*/scale,
        /*inplace=*/true,
        /*output_mem_config=*/input_tensor.memory_config(),
        /*program_config=*/program_config,
        /*is_causal_mask=*/is_causal_mask,
        /*compute_kernel_config=*/compute_kernel_config_val,
        /*is_scale_causal_mask_hw_dims_softmax=*/false,
        /*numeric_stable=*/numeric_stable,
        /*has_explicit_compute_kernel_config=*/compute_kernel_config.has_value(),
        /*fast_and_approximate_mode=*/fast_and_approximate_mode);
}

Tensor scale_causal_mask_hw_dims_softmax_in_place(
    Tensor& input_tensor,
    std::optional<float> scale,
    const std::optional<const Tensor>& mask,
    SoftmaxProgramConfig program_config,
    std::optional<const DeviceComputeKernelConfig> compute_kernel_config,
    bool numeric_stable,
    bool fast_and_approximate_mode) {
    check_input_on_device(input_tensor);

    const auto compute_kernel_config_val = softmax_init_compute_kernel_config(
        input_tensor.device()->arch(),
        compute_kernel_config,
        program_config,
        input_tensor.dtype() == DataType::FLOAT32);
    const auto rank = input_tensor.logical_shape().size();
    const auto dim = rank - 1;

    // Operation
    return ttnn::prim::softmax(
        SoftmaxOperationType::ScaleCausalMaskHWSoftmaxInPlace,
        /*input_tensor=*/input_tensor,
        /*dim=*/dim,
        /*mask=*/mask,
        /*scale=*/scale,
        /*inplace=*/true,
        /*output_mem_config=*/input_tensor.memory_config(),
        /*program_config=*/program_config,
        /*is_causal_mask=*/true,
        /*compute_kernel_config=*/compute_kernel_config_val,
        /*is_scale_causal_mask_hw_dims_softmax=*/true,
        /*numeric_stable=*/numeric_stable,
        /*has_explicit_compute_kernel_config=*/compute_kernel_config.has_value(),
        /*fast_and_approximate_mode=*/fast_and_approximate_mode);
}

Tensor softmax(
    SoftmaxOperationType softmax_type,
    const Tensor& input_tensor,
    int8_t dim,
    const std::optional<const Tensor>& mask,
    std::optional<float> scale,
    bool inplace,
    tt::tt_metal::MemoryConfig output_mem_config,
    SoftmaxProgramConfig program_config,
    bool is_causal_mask,
    DeviceComputeKernelConfig compute_kernel_config,
    bool is_scale_causal_mask_hw_dims_softmax,
    bool numeric_stable,
    bool has_explicit_compute_kernel_config,
    bool fast_and_approximate_mode) {
    return ttnn::device_operation::launch<SoftmaxDeviceOperation>(
        SoftmaxParams{
            softmax_type,
            dim,
            scale,
            inplace,
            std::move(output_mem_config),
            program_config,
            is_causal_mask,
            compute_kernel_config,
            is_scale_causal_mask_hw_dims_softmax,
            numeric_stable,
            has_explicit_compute_kernel_config,
            fast_and_approximate_mode && input_tensor.dtype() == DataType::FLOAT32},
        SoftmaxInputs{input_tensor, mask});
}
}  // namespace ttnn::prim
