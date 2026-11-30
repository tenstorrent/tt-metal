// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "conv3d_device_operation.hpp"
#include "conv3d_device_operation_types.hpp"
#include "conv3d_program_factory.hpp"
#include "ttnn/operation.hpp"
#include <array>
#include <cstdint>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/tensor/tensor_ops.hpp"
#include <tt-metalium/discovery/hal.hpp>
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

namespace detail {
std::tuple<uint32_t, uint32_t, uint32_t> compute_output_dims(
    uint32_t T_in,
    uint32_t H_in,
    uint32_t W_in,
    const std::array<uint32_t, 3>& padding,
    const std::array<uint32_t, 3>& stride,
    const std::array<uint32_t, 3>& kernel_size,
    const std::array<uint32_t, 3>& dilation) {
    TT_FATAL(
        stride[0] > 0 && stride[1] > 0 && stride[2] > 0,
        "stride must be greater than 0, got ({}, {}, {})",
        stride[0],
        stride[1],
        stride[2]);
    uint32_t T_out = ((T_in + 2 * padding[0] - (dilation[0] * (kernel_size[0] - 1)) - 1) / stride[0]) + 1;
    uint32_t H_out = ((H_in + 2 * padding[1] - (dilation[1] * (kernel_size[1] - 1)) - 1) / stride[1]) + 1;
    uint32_t W_out = ((W_in + 2 * padding[2] - (dilation[2] * (kernel_size[2] - 1)) - 1) / stride[2]) + 1;
    return {T_out, H_out, W_out};
}
}  // namespace detail

void Conv3dDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor_a = tensor_args.input_tensor;
    const auto& input_shape = input_tensor_a.logical_shape();

    TT_FATAL(
        input_tensor_a.logical_shape().size() == 5,
        "Activation tensor must have 5 dimensions. got {}",
        input_tensor_a.logical_shape().size());
    // check row-major
    TT_FATAL(input_tensor_a.layout() == Layout::ROW_MAJOR, "Activation tensor must be row-major.");

    // Validate data types. Memory layout can be interleaved or sharded.
    TT_FATAL(
        input_tensor_a.dtype() == DataType::BFLOAT16 || input_tensor_a.dtype() == DataType::FLOAT32,
        "Activation tensor must be bfloat16 or float32. got {}",
        input_tensor_a.dtype());

    if (input_tensor_a.is_sharded()) {
        const auto& shard_spec = input_tensor_a.memory_config().shard_spec().value();
        const uint32_t page_size_bytes = input_tensor_a.buffer()->page_size();
        const uint32_t alignment_requirement = hal::get_l1_alignment();
        const uint32_t shard_width = shard_spec.shape[1];
        TT_FATAL(
            page_size_bytes == input_tensor_a.buffer()->aligned_page_size(),
            "Input row-major shard width {} with data type {} gives page size {} bytes, which must be aligned to {} "
            "bytes",
            shard_width,
            input_tensor_a.dtype(),
            page_size_bytes,
            alignment_requirement);
    }

    const auto& weight_tensor = tensor_args.weight_tensor;
    TT_FATAL(
        weight_tensor.dtype() == DataType::BFLOAT16 || weight_tensor.dtype() == DataType::FLOAT32,
        "Weight tensor must be bfloat16 or float32. got {}",
        weight_tensor.dtype());
    TT_FATAL(weight_tensor.layout() == Layout::TILE, "Weight tensor must be tile.");
    TT_FATAL(
        input_tensor_a.dtype() == weight_tensor.dtype(),
        "Input and weight tensors must have the same dtype. got {} vs {}",
        input_tensor_a.dtype(),
        weight_tensor.dtype());

    if (tensor_args.bias_tensor.has_value()) {
        const auto& bias_tensor = tensor_args.bias_tensor.value();
        TT_FATAL(bias_tensor.layout() == Layout::TILE, "Bias tensor must be tiled.");
        TT_FATAL(
            bias_tensor.dtype() == input_tensor_a.dtype(),
            "Bias tensor must have the same dtype as input tensor. got {} vs {}",
            bias_tensor.dtype(),
            input_tensor_a.dtype());
        TT_FATAL(
            bias_tensor.logical_shape().size() == 2,
            "Bias tensor must have 2 dimensions. got {}",
            bias_tensor.logical_shape().size());
    }

    TT_FATAL(args.groups > 0, "groups must be greater than 0");
    TT_FATAL(
        input_tensor_a.logical_shape()[4] % args.groups == 0,
        "Input channels must be divisible by groups. Got input channels {} and groups {}",
        input_tensor_a.logical_shape()[4],
        args.groups);
    TT_FATAL(
        args.output_channels % args.groups == 0,
        "Output channels must be divisible by groups. Got output channels {} and groups {}",
        args.output_channels,
        args.groups);
    // assert padding on T is zero
    TT_FATAL(
        args.padding_mode == "zeros" || args.padding_mode == "replicate",
        "Padding mode must be zeros or replicate. got {}",
        args.padding_mode);
    TT_FATAL(
        args.dilation[0] >= 1 && args.dilation[1] >= 1 && args.dilation[2] >= 1,
        "Dilation must be >= 1 for all dimensions. got ({}, {}, {})",
        args.dilation[0],
        args.dilation[1],
        args.dilation[2]);
    auto effective_kernel = [](uint32_t k, uint32_t d) -> uint64_t { return (static_cast<uint64_t>(d) * (k - 1)) + 1; };
    const uint64_t T_in = input_shape[1];
    const uint64_t H_in = input_shape[2];
    const uint64_t W_in = input_shape[3];
    const uint64_t effective_k_t = effective_kernel(args.kernel_size[0], args.dilation[0]);
    const uint64_t effective_k_h = effective_kernel(args.kernel_size[1], args.dilation[1]);
    const uint64_t effective_k_w = effective_kernel(args.kernel_size[2], args.dilation[2]);
    TT_FATAL(
        T_in + 2 * static_cast<uint64_t>(args.padding[0]) >= effective_k_t,
        "Effective kernel size exceeds padded T dimension (T_in={}, pad_t={}, k_t={}, d_t={})",
        T_in,
        args.padding[0],
        args.kernel_size[0],
        args.dilation[0]);
    TT_FATAL(
        H_in + 2 * static_cast<uint64_t>(args.padding[1]) >= effective_k_h,
        "Effective kernel size exceeds padded H dimension (H_in={}, pad_h={}, k_h={}, d_h={})",
        H_in,
        args.padding[1],
        args.kernel_size[1],
        args.dilation[1]);
    TT_FATAL(
        W_in + 2 * static_cast<uint64_t>(args.padding[2]) >= effective_k_w,
        "Effective kernel size exceeds padded W dimension (W_in={}, pad_w={}, k_w={}, d_w={})",
        W_in,
        args.padding[2],
        args.kernel_size[2],
        args.dilation[2]);

    TT_FATAL(
        args.config.T_out_block > 0 && args.config.H_out_block > 0 && args.config.W_out_block > 0,
        "T_out_block ({}), H_out_block ({}) and W_out_block ({}) must be greater than 0",
        args.config.T_out_block,
        args.config.H_out_block,
        args.config.W_out_block);

    if (args.config.C_out_block > 0) {
        uint32_t padded_C_out = tt::round_up(args.output_channels, tt::constants::TILE_WIDTH);
        TT_FATAL(
            padded_C_out % args.config.C_out_block == 0 && args.config.C_out_block % tt::constants::TILE_WIDTH == 0,
            "C_out_block must be a multiple of {} and divide evenly into padded output channels ({}). Got "
            "C_out_block={} and output_channels={}.",
            tt::constants::TILE_WIDTH,
            padded_C_out,
            args.config.C_out_block,
            args.output_channels);
    }

    const auto& d2s = args.output_depth_to_space;
    const uint32_t d2s_factor = d2s[0] * d2s[1] * d2s[2];
    if (d2s_factor > 1 || args.output_trim_t_front > 0) {
        TT_FATAL(
            d2s[0] > 0 && d2s[1] > 0 && d2s[2] > 0 && args.output_channels % d2s_factor == 0,
            "output_depth_to_space ({}, {}, {}) must be positive and divide output_channels ({})",
            d2s[0],
            d2s[1],
            d2s[2],
            args.output_channels);
        const uint32_t d2s_C = args.output_channels / d2s_factor;
        const uint32_t c_out_block = args.config.C_out_block > 0
                                         ? args.config.C_out_block
                                         : tt::round_up(args.output_channels, tt::constants::TILE_WIDTH);
        TT_FATAL(
            d2s_C % tt::constants::TILE_WIDTH == 0 && args.output_channels % c_out_block == 0 &&
                (c_out_block % d2s_C == 0 || d2s_C % c_out_block == 0) && c_out_block / d2s_C <= 8,
            "Depth-to-space output needs output_channels / ({} * {} * {}) = {} to be a multiple of {} and to nest "
            "with C_out_block ({}), with at most 8 groups per block",
            d2s[0],
            d2s[1],
            d2s[2],
            d2s_C,
            tt::constants::TILE_WIDTH,
            c_out_block);
        TT_FATAL(
            args.output_pad_h == 0 && args.output_pad_w == 0,
            "Depth-to-space output does not support padded-output mode");
        const auto [T_out_conv, H_out_conv, W_out_conv] = detail::compute_output_dims(
            input_shape[1], input_shape[2], input_shape[3], args.padding, args.stride, args.kernel_size, args.dilation);
        TT_FATAL(
            args.output_trim_t_front < T_out_conv * d2s[0],
            "output_trim_t_front ({}) must be less than the unpacked output frames ({})",
            args.output_trim_t_front,
            T_out_conv * d2s[0]);

        // The reader pushes each block's patches in TILE_HEIGHT-page chunks into a vol2col_rm ring of
        // min(n, 2 * TILE_HEIGHT) pages when n is not tile aligned. For n > 2 * TILE_HEIGHT those pushes
        // do not divide the ring, a chunk straddles its end and the device hangs. Checked on this path only.
        const uint32_t num_patches = args.config.T_out_block * args.config.H_out_block * args.config.W_out_block;
        TT_FATAL(
            num_patches % tt::constants::TILE_HEIGHT == 0 || num_patches <= 2 * tt::constants::TILE_HEIGHT,
            "T_out_block * H_out_block * W_out_block ({} * {} * {} = {}) must be a multiple of {} or at most {}: "
            "other blockings overrun the vol2col CB ring and hang the device.",
            args.config.T_out_block,
            args.config.H_out_block,
            args.config.W_out_block,
            num_patches,
            tt::constants::TILE_HEIGHT,
            2 * tt::constants::TILE_HEIGHT);
    }

    // Validate weight shape and config arguments
    const auto patch_size =
        args.kernel_size[0] * args.kernel_size[1] * args.kernel_size[2] * input_tensor_a.logical_shape()[4];
    TT_FATAL(
        weight_tensor.logical_shape()[0] == patch_size,
        "Weight patch size must match input patch size. got {} vs {}",
        weight_tensor.logical_shape()[0],
        patch_size);
    TT_FATAL(
        weight_tensor.logical_shape()[1] == args.output_channels,
        "Weight output channels must match input output channels. got {} vs {}",
        weight_tensor.logical_shape()[1],
        args.output_channels);
    if (tensor_args.bias_tensor.has_value()) {
        const auto& bias_tensor = tensor_args.bias_tensor.value();
        TT_FATAL(
            bias_tensor.logical_shape()[1] == args.output_channels,
            "Bias must match output channels. got {} vs {}",
            bias_tensor.logical_shape()[1],
            args.output_channels);
    }

    if (args.config.enable_fp32_operand_split) {
        TT_FATAL(
            tensor_args.weight_lo_tensor.has_value(),
            "enable_fp32_operand_split needs weight_lo_tensor (the W - bf16(W) residual).");
        const auto& weight_lo = tensor_args.weight_lo_tensor.value();
        TT_FATAL(
            input_tensor_a.dtype() == DataType::FLOAT32,
            "enable_fp32_operand_split recovers fp32 operand bits; the activation must be float32. got {}",
            input_tensor_a.dtype());
        TT_FATAL(weight_lo.layout() == Layout::TILE, "weight_lo_tensor must be tiled.");
        TT_FATAL(
            weight_lo.dtype() == weight_tensor.dtype() && weight_lo.logical_shape() == weight_tensor.logical_shape(),
            "weight_lo_tensor must match weight_tensor in dtype and shape. got {} {} vs {} {}",
            weight_lo.dtype(),
            weight_lo.logical_shape(),
            weight_tensor.dtype(),
            weight_tensor.logical_shape());
        [[maybe_unused]] const auto [fidelity, approx, fp32_dest_acc, l1_acc, full_sync] =
            get_compute_kernel_config_args(input_tensor_a.device()->arch(), args.compute_kernel_config);
        TT_FATAL(
            fp32_dest_acc,
            "enable_fp32_operand_split accumulates three products in fp32 DST; fp32_dest_acc_en must be set.");
    } else {
        TT_FATAL(
            !tensor_args.weight_lo_tensor.has_value(),
            "weight_lo_tensor is only read with enable_fp32_operand_split=True.");
    }

    // Add grid size validation
    const auto& device_grid = input_tensor_a.device()->compute_with_storage_grid_size();
    TT_FATAL(
        args.config.compute_with_storage_grid_size.x <= device_grid.x &&
            args.config.compute_with_storage_grid_size.y <= device_grid.y,
        "Requested grid size ({}, {}) exceeds device grid size ({}, {})",
        args.config.compute_with_storage_grid_size.x,
        args.config.compute_with_storage_grid_size.y,
        device_grid.x,
        device_grid.y);

    uint32_t C_in = input_tensor_a.logical_shape()[4];
    const uint32_t l1_alignment = hal::get_l1_alignment();
    if (args.config.C_in_block > 0) {
        TT_FATAL(
            C_in % args.config.C_in_block == 0,
            "Input channels ({}) must be divisible by C_in_block ({})",
            C_in,
            args.config.C_in_block);
        TT_FATAL(
            args.config.C_in_block % l1_alignment == 0,
            "C_in_block ({}) must be a multiple of {}",
            args.config.C_in_block,
            l1_alignment);
        // Prepared weights pack C_in blocks back to back, while the kernels step through them in whole tiles.
        const uint32_t kernel_volume = args.kernel_size[0] * args.kernel_size[1] * args.kernel_size[2];
        TT_FATAL(
            C_in == args.config.C_in_block || (kernel_volume * args.config.C_in_block) % tt::constants::TILE_WIDTH == 0,
            "kernel volume ({}) * C_in_block ({}) must be a multiple of {} when C_in is split into multiple blocks",
            kernel_volume,
            args.config.C_in_block,
            tt::constants::TILE_WIDTH);
    }

    // The reader pushes each block's patches in TILE_HEIGHT-page chunks into a vol2col_rm ring of
    // min(n, 2 * TILE_HEIGHT) pages when n is not tile aligned. For n > 2 * TILE_HEIGHT those pushes
    // do not divide the ring, a chunk straddles its end and the device hangs.
    const uint32_t num_patches = args.config.T_out_block * args.config.H_out_block * args.config.W_out_block;
    TT_FATAL(
        num_patches % tt::constants::TILE_HEIGHT == 0 || num_patches <= 2 * tt::constants::TILE_HEIGHT,
        "T_out_block * H_out_block * W_out_block ({} * {} * {} = {}) must be a multiple of {} or at most {}: "
        "other blockings overrun the vol2col CB ring and hang the device.",
        args.config.T_out_block,
        args.config.H_out_block,
        args.config.W_out_block,
        num_patches,
        tt::constants::TILE_HEIGHT,
        2 * tt::constants::TILE_HEIGHT);

    // Verify number of C_in_blocks is <= the number of cores
    uint32_t C_in_block = (args.config.C_in_block > 0) ? args.config.C_in_block : C_in;
    uint32_t C_in_blocks = C_in / C_in_block;
    uint32_t total_cores = args.config.compute_with_storage_grid_size.x * args.config.compute_with_storage_grid_size.y;
    TT_FATAL(
        C_in_blocks <= total_cores,
        "Number of C_in blocks ({}) must be <= the number of cores ({})",
        C_in_blocks,
        total_cores);

    if (tensor_args.halo_buffer.has_value()) {
        // Replicate clamps only T in halo mode; the H/W boundary always comes from the halo buffer.
        TT_FATAL(
            args.padding_mode == "zeros" || args.padding_mode == "replicate",
            "Halo mode requires padding_mode \"zeros\" or \"replicate\". got {}",
            args.padding_mode);
        // Halo reads exist only on the shard-gather path. The direct reader (no spatial reuse, or
        // any dilation) zero-pads boundaries with no halo branch, so it would drop the halo.
        const bool has_spatial_reuse = args.kernel_size[0] > 1 || args.kernel_size[1] > 1 || args.kernel_size[2] > 1;
        const bool has_no_dilation = args.dilation[0] == 1 && args.dilation[1] == 1 && args.dilation[2] == 1;
        TT_FATAL(
            has_spatial_reuse && has_no_dilation,
            "Halo mode requires a kernel with spatial reuse and no dilation. got kernel_size=({}, {}, {}), "
            "dilation=({}, {}, {})",
            args.kernel_size[0],
            args.kernel_size[1],
            args.kernel_size[2],
            args.dilation[0],
            args.dilation[1],
            args.dilation[2]);
        const uint64_t outer = static_cast<uint64_t>(input_shape[0]) * static_cast<uint64_t>(input_shape[1]);
        const uint64_t h_total = H_in + (2 * static_cast<uint64_t>(args.padding[1]));
        const uint64_t required_pages =
            2 * outer *
            ((static_cast<uint64_t>(args.padding[1]) * W_in) + (static_cast<uint64_t>(args.padding[2]) * h_total));
        const auto& halo_tensor = tensor_args.halo_buffer.value();
        TT_FATAL(
            halo_tensor.dtype() == input_tensor_a.dtype(),
            "Halo buffer dtype must match the input dtype. got {} vs {}",
            halo_tensor.dtype(),
            input_tensor_a.dtype());
        TT_FATAL(halo_tensor.layout() == Layout::ROW_MAJOR, "Halo buffer must be row-major.");
        TT_FATAL(
            halo_tensor.buffer()->num_pages() >= required_pages,
            "Halo buffer holds {} pages but the [Htop|Hbot|Wleft|Wright] sections need {} (N*T_in={}, H_in={}, "
            "W_in={}, pad_h={}, pad_w={})",
            halo_tensor.buffer()->num_pages(),
            required_pages,
            outer,
            H_in,
            W_in,
            args.padding[1],
            args.padding[2]);
        TT_FATAL(
            halo_tensor.buffer()->aligned_page_size() == input_tensor_a.buffer()->aligned_page_size(),
            "Halo buffer page size ({} B) must match the input's ({} B); the reader fetches halo sticks with the "
            "input's row size",
            halo_tensor.buffer()->aligned_page_size(),
            input_tensor_a.buffer()->aligned_page_size());
    }

    if (tensor_args.pad_offset_tensor.has_value()) {
        // The reader blind-reads [h_start, w_start] out of page 0 to evaluate the logical-pad mask.
        const auto& offset_tensor = tensor_args.pad_offset_tensor.value();
        TT_FATAL(
            offset_tensor.dtype() == DataType::UINT32,
            "Pad offset tensor must be uint32. got {}",
            offset_tensor.dtype());
        TT_FATAL(
            offset_tensor.buffer()->aligned_page_size() >= 2 * sizeof(uint32_t),
            "Pad offset tensor page 0 must hold [h_start, w_start] ({} B); got a {} B page",
            2 * sizeof(uint32_t),
            offset_tensor.buffer()->aligned_page_size());
    }

    if (tensor_args.residual_tensor.has_value()) {
        // The writer reads residual rows with the output's page index and channel offset, and compute
        // adds them as bf16 pages after the untilize.
        const auto& residual = tensor_args.residual_tensor.value();
        TT_FATAL(residual.storage_type() == StorageType::DEVICE, "Residual tensor must be on device");
        TT_FATAL(residual.buffer() != nullptr, "Residual tensor must be allocated in a buffer on device");
        TT_FATAL(residual.layout() == Layout::ROW_MAJOR, "Residual tensor must be row-major");
        TT_FATAL(
            residual.dtype() == DataType::BFLOAT16 && input_tensor_a.dtype() == DataType::BFLOAT16 &&
                args.dtype == DataType::BFLOAT16,
            "Residual epilogue needs bfloat16 input, residual and output; got input {}, residual {}, output {}",
            input_tensor_a.dtype(),
            residual.dtype(),
            args.dtype);
        TT_FATAL(
            residual.buffer()->buffer_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED &&
                residual.buffer()->is_dram(),
            "Residual tensor must be DRAM interleaved");
        TT_FATAL(
            args.output_pad_h == 0 && args.output_pad_w == 0 && d2s_factor == 1 && args.output_trim_t_front == 0,
            "Residual epilogue does not support output padding or depth-to-space");
        const auto output_spec = compute_output_specs(args, tensor_args);
        TT_FATAL(
            residual.padded_shape() == output_spec.padded_shape(),
            "Residual shape {} must match the output shape {}",
            residual.padded_shape(),
            output_spec.padded_shape());
        const uint32_t C_out_block = args.config.C_out_block > 0
                                         ? args.config.C_out_block
                                         : tt::round_up(args.output_channels, tt::constants::TILE_WIDTH);
        TT_FATAL(
            (C_out_block * residual.element_size()) % tt::tt_metal::hal::get_dram_alignment() == 0,
            "Residual epilogue needs C_out_block ({}) rows aligned to DRAM reads",
            C_out_block);
    }
}

// The framework runs the hit validator on every call, so the L1 plan is only derived here, on a miss:
// it raises with the blocking and the span in the message when the static circular buffers cannot be
// placed below the top of L1 even at out_subblock_h=1.
void Conv3dDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    validate_on_program_cache_hit(args, tensor_args);
    select_l1_plan(args, tensor_args);
}

tt::tt_metal::TensorSpec Conv3dDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& input_tensor_a = tensor_args.input_tensor;
    const auto& input_tensor_a_shape = input_tensor_a.logical_shape();
    uint32_t N = input_tensor_a_shape[0];
    uint32_t T_in = input_tensor_a_shape[1];
    uint32_t H_in = input_tensor_a_shape[2];
    uint32_t W_in = input_tensor_a_shape[3];
    uint32_t C_out = args.output_channels;
    uint32_t padded_C_out = tt::round_up(C_out, tt::constants::TILE_WIDTH);

    auto [T_out, H_out, W_out] =
        detail::compute_output_dims(T_in, H_in, W_in, args.padding, args.stride, args.kernel_size, args.dilation);

    // Padded-output mode: allocate a spatially padded output; the writer fills only the interior.
    H_out += 2 * args.output_pad_h;
    W_out += 2 * args.output_pad_w;

    // Depth-to-space output: C_out = (p1, p2, p3, C) is unpacked into T, H and W.
    const auto& d2s = args.output_depth_to_space;
    const uint32_t d2s_factor = d2s[0] * d2s[1] * d2s[2];
    if (d2s_factor > 1 || args.output_trim_t_front > 0) {
        C_out /= d2s_factor;
        padded_C_out = C_out;
        T_out = (T_out * d2s[0]) - args.output_trim_t_front;
        H_out *= d2s[1];
        W_out *= d2s[2];
    }

    ttnn::Shape output_shape({N, T_out, H_out, W_out, C_out});
    ttnn::Shape padded_output_shape({N, T_out, H_out, W_out, padded_C_out});

    const auto& memory_config = args.output_mem_config;
    auto dtype = args.dtype;

    return tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            dtype, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), memory_config, output_shape, padded_output_shape));
}

Tensor Conv3dDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.input_tensor.device());
}

tt::tt_metal::operation::OpPerformanceModelGeneral<Tensor> Conv3dDeviceOperation::create_op_performance_model(
    const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output_tensor) {
    const auto& input_shape = tensor_args.input_tensor.logical_shape();
    uint32_t batch_size = input_shape[0];
    uint32_t T_in = input_shape[1];
    uint32_t H_in = input_shape[2];
    uint32_t W_in = input_shape[3];
    uint32_t C_in = input_shape[4];

    uint32_t filter_t = args.kernel_size[0];
    uint32_t filter_h = args.kernel_size[1];
    uint32_t filter_w = args.kernel_size[2];

    const CoreCoord compute_grid = output_tensor.device()->compute_with_storage_grid_size();
    const int num_cores = compute_grid.x * compute_grid.y;
    // The Wormhole/Blackhole matrix engine performs 8x16 x 16x16 = 8x16 in a single cycle.
    // This is 2*8*16*16 = 4096 muladds in a single cycle.
    constexpr int tensix_mul_adds_per_cycle_lofi = 4096;

    auto [T_out, H_out, W_out] =
        detail::compute_output_dims(T_in, H_in, W_in, args.padding, args.stride, args.kernel_size, args.dilation);

    // Calculate number of mul/add operations
    int64_t num_mul_adds_per_elem =
        static_cast<int64_t>(C_in) * filter_t * filter_h * filter_w * 2;  // 1 multiply and 1 add per element
    int64_t num_mul_adds = num_mul_adds_per_elem * T_out * H_out * W_out * args.output_channels * batch_size;
    // The fp32 operand split runs three matmul products per block (x_hi*W_hi + x_hi*W_lo + x_lo*W_hi). Not modeled:
    // the SFPU hi/lo split of each activation tile, and the extra weight reads -- the split disables weight sharing,
    // so every core reads W_hi and W_lo from DRAM itself, while the byte count below takes each tensor once.
    if (args.config.enable_fp32_operand_split) {
        num_mul_adds *= 3;
    }

    int ideal_dev_clock_cycles = std::ceil(
        (static_cast<float>(num_mul_adds) / static_cast<float>(num_cores * tensix_mul_adds_per_cycle_lofi)) *
        static_cast<float>(tt::tt_metal::operation::OpPerformanceModel::fidelity_multiplier(
            get_math_fidelity(args.compute_kernel_config))));

    Tensors input_tensors = {tensor_args.input_tensor, tensor_args.weight_tensor};
    if (tensor_args.bias_tensor.has_value()) {
        input_tensors.push_back(tensor_args.bias_tensor.value());
    }
    if (tensor_args.halo_buffer.has_value()) {
        input_tensors.push_back(tensor_args.halo_buffer.value());
    }
    if (tensor_args.weight_lo_tensor.has_value()) {
        input_tensors.push_back(tensor_args.weight_lo_tensor.value());
    }
    if (tensor_args.residual_tensor.has_value()) {
        input_tensors.push_back(tensor_args.residual_tensor.value());
    }
    tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> result(
        input_tensors, output_tensor, ideal_dev_clock_cycles);

    return result;
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

ttnn::experimental::prim::Conv3dDeviceOperation::tensor_return_value_t conv3d(
    const Tensor& input_tensor,
    const Tensor& weight_tensor,
    const std::optional<Tensor>& bias_tensor,
    const ttnn::experimental::prim::Conv3dConfig& config,
    tt::tt_metal::DataType dtype_,
    uint32_t output_channels_,
    const std::array<uint32_t, 3>& kernel_size_,
    const std::array<uint32_t, 3>& stride_,
    const std::array<uint32_t, 3>& padding_,
    const std::array<uint32_t, 3>& dilation_,
    const std::string& padding_mode_,
    uint32_t groups_,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<ttnn::DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<Tensor>& halo_buffer,
    uint32_t logical_h_mask,
    uint32_t logical_w_mask,
    const std::optional<Tensor>& pad_offset_tensor,
    uint32_t output_pad_h,
    uint32_t output_pad_w,
    const std::optional<Tensor>& weight_lo_tensor,
    const std::array<uint32_t, 3>& output_depth_to_space,
    uint32_t output_trim_t_front,
    const std::optional<Tensor>& residual_tensor) {
    using OperationType = ttnn::experimental::prim::Conv3dDeviceOperation;

    auto kernel_config_val = init_device_compute_kernel_config(
        input_tensor.device()->arch(), compute_kernel_config, tt::tt_metal::MathFidelity::HiFi2, true, false, false);

    const std::array<uint32_t, 3> default_dilation = {1, 1, 1};

    auto operation_attributes = OperationType::operation_attributes_t{
        .config = config,
        .output_mem_config = memory_config.value_or(tt::tt_metal::operation::DEFAULT_OUTPUT_MEMORY_CONFIG),
        .compute_kernel_config = kernel_config_val,
        .dtype = dtype_,
        .output_channels = output_channels_,
        .kernel_size = kernel_size_,
        .stride = stride_,
        .padding = padding_,
        .dilation =
            (config.dilation != default_dilation && dilation_ == default_dilation) ? config.dilation : dilation_,
        .padding_mode = padding_mode_,
        .groups = groups_,
        .logical_h_mask = logical_h_mask,
        .logical_w_mask = logical_w_mask,
        .output_pad_h = output_pad_h,
        .output_pad_w = output_pad_w,
        .output_depth_to_space = output_depth_to_space,
        .output_trim_t_front = output_trim_t_front};
    TT_FATAL(
        config.dilation == default_dilation || dilation_ == default_dilation || config.dilation == dilation_,
        "dilation in Conv3dConfig and op args must match when both are set. config=({}, {}, {}), args=({}, {}, {})",
        config.dilation[0],
        config.dilation[1],
        config.dilation[2],
        dilation_[0],
        dilation_[1],
        dilation_[2]);
    auto tensor_args = OperationType::tensor_args_t{
        .input_tensor = input_tensor,
        .weight_tensor = weight_tensor,
        .bias_tensor = bias_tensor,
        .halo_buffer = halo_buffer,
        .pad_offset_tensor = pad_offset_tensor,
        .weight_lo_tensor = weight_lo_tensor,
        .residual_tensor = residual_tensor};

    if (residual_tensor.has_value() &&
        !ttnn::experimental::prim::residual_epilogue_fits(operation_attributes, tensor_args)) {
        // The epilogue's CBs would cost this blocking its prefetch shard or its L1 headroom (halo mode refuses
        // it outright): run the plain conv and add the residual separately, as the unfused caller does. The
        // residual is still held to the fused path's checks, so both paths accept the same arguments.
        OperationType::validate_on_program_cache_hit(operation_attributes, tensor_args);
        log_debug(
            tt::LogOp,
            "conv3d: residual epilogue does not fit L1 at T_out_block={}, H_out_block={}, W_out_block={}, "
            "C_in_block={}, C_out_block={}; adding the residual separately",
            config.T_out_block,
            config.H_out_block,
            config.W_out_block,
            config.C_in_block,
            config.C_out_block);
        tensor_args.residual_tensor = std::nullopt;
        const Tensor output = ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
        return ttnn::add(residual_tensor.value(), output);
    }

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
