// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <optional>
#include <string>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn::experimental::prim {

struct Conv3dConfig {
    Conv3dConfig(
        tt::tt_metal::DataType weights_dtype_ = tt::tt_metal::DataType::BFLOAT16,
        tt::tt_metal::Layout output_layout_ = tt::tt_metal::Layout::ROW_MAJOR,
        uint32_t T_out_block_ = 1,
        uint32_t W_out_block_ = 1,
        uint32_t H_out_block_ = 1,
        uint32_t C_out_block_ = 0,
        uint32_t C_in_block_ = 0,
        std::array<uint32_t, 3> dilation_ = {1, 1, 1},
        uint32_t alignment_ = 32,
        tt::tt_metal::CoreCoord compute_with_storage_grid_size_ = {1, 1},
        bool enable_fp32_operand_split_ = false) :
        weights_dtype(weights_dtype_),
        output_layout(output_layout_),
        T_out_block(T_out_block_),
        W_out_block(W_out_block_),
        H_out_block(H_out_block_),
        C_out_block(C_out_block_),
        C_in_block(C_in_block_),
        dilation(dilation_),
        alignment(alignment_),
        compute_with_storage_grid_size(compute_with_storage_grid_size_),
        enable_fp32_operand_split(enable_fp32_operand_split_) {}

    tt::tt_metal::DataType weights_dtype;
    tt::tt_metal::Layout output_layout;
    uint32_t T_out_block;
    uint32_t W_out_block;
    uint32_t H_out_block;
    uint32_t C_out_block;
    uint32_t C_in_block;
    std::array<uint32_t, 3> dilation;
    uint32_t alignment;
    tt::tt_metal::CoreCoord compute_with_storage_grid_size;
    // FP32-only precision mode. The kernel splits the fp32 activation x into x_hi = bf16(x) and x_lo = x - x_hi and
    // accumulates x_hi*W_hi + x_hi*W_lo + x_lo*W_hi in one pass (x_lo*W_lo is dropped), where W_hi / W_lo are the
    // bf16 weight and its residual W - bf16(W). Requires float32 input, a matching weight_lo_tensor prepared from
    // W_lo exactly as the weight tensor is prepared from W_hi, and compute_kernel_config.fp32_dest_acc_en.
    // Three matmul products per block instead of one.
    bool enable_fp32_operand_split;

    static constexpr auto attribute_names = std::make_tuple(
        "weights_dtype",
        "output_layout",
        "T_out_block",
        "W_out_block",
        "H_out_block",
        "C_out_block",
        "C_in_block",
        "dilation",
        "alignment",
        "compute_with_storage_grid_size",
        "enable_fp32_operand_split");

    auto attribute_values() const {
        return std::forward_as_tuple(
            this->weights_dtype,
            this->output_layout,
            this->T_out_block,
            this->W_out_block,
            this->H_out_block,
            this->C_out_block,
            this->C_in_block,
            this->dilation,
            this->alignment,
            this->compute_with_storage_grid_size,
            this->enable_fp32_operand_split);
    }
};

struct Conv3dParams {
    Conv3dConfig config;
    tt::tt_metal::MemoryConfig output_mem_config;
    DeviceComputeKernelConfig compute_kernel_config;
    tt::tt_metal::DataType dtype;
    uint32_t output_channels;
    std::array<uint32_t, 3> kernel_size;
    std::array<uint32_t, 3> stride;
    std::array<uint32_t, 3> padding;
    std::array<uint32_t, 3> dilation;
    std::string padding_mode;
    uint32_t groups;
    // Logical-pad masking (opt-in)
    // 0 == disabled.
    uint32_t logical_h_mask = 0;
    uint32_t logical_w_mask = 0;
    // Padded-output mode (opt-in)
    // 0 == compact output.
    uint32_t output_pad_h = 0;
    uint32_t output_pad_w = 0;
    // One program for every input size with the same T (runtime_shape=True of ttnn.experimental.conv3d): the
    // kernels take the spatial sizes and their output ranges as runtime args, and the H and W work split
    // follows the core grid only. Taken for an interleaved input and output without halo, masking or a
    // pad offset; otherwise ignored.
    bool runtime_shape = false;
};

struct Conv3dInputs {
    Tensor input_tensor;
    Tensor weight_tensor;
    std::optional<const Tensor> bias_tensor;
    std::optional<const Tensor> halo_buffer;
    std::optional<const Tensor> pad_offset_tensor;
    std::optional<const Tensor> weight_lo_tensor;
};

namespace detail {
std::tuple<uint32_t, uint32_t, uint32_t> compute_output_dims(
    uint32_t T_in,
    uint32_t H_in,
    uint32_t W_in,
    const std::array<uint32_t, 3>& padding,
    const std::array<uint32_t, 3>& stride,
    const std::array<uint32_t, 3>& kernel_size,
    const std::array<uint32_t, 3>& dilation);

// Whether this call takes the runtime_shape path: the flag is set, the input and output are interleaved,
// and there is no halo, masking or pad offset, whose kernels and buffers follow the spatial size.
bool conv3d_is_shape_free(const Conv3dParams& operation_attributes, const Conv3dInputs& tensor_args);
}  // namespace detail

}  // namespace ttnn::experimental::prim
