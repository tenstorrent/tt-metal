// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ct2_dw_conv1d_device_operation.hpp"

#include <tt-metalium/constants.hpp>

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

void Ct2DwConv1dDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    using namespace tt::constants;
    const auto& x = tensor_args.input;
    const auto& w = tensor_args.weight_packed;
    TT_FATAL(x.layout() == Layout::TILE, "ct2_dw_conv1d: input must be TILE layout");
    TT_FATAL(w.layout() == Layout::TILE || w.layout() == Layout::ROW_MAJOR,
             "ct2_dw_conv1d: weight_packed must be TILE or ROW_MAJOR layout");
    TT_FATAL(x.dtype() == DataType::BFLOAT16, "ct2_dw_conv1d: input must be BFLOAT16");
    TT_FATAL(w.dtype() == DataType::BFLOAT16, "ct2_dw_conv1d: weight_packed must be BFLOAT16");
    TT_FATAL(!x.is_sharded(), "ct2_dw_conv1d: input must be interleaved");
    TT_FATAL(!w.is_sharded(), "ct2_dw_conv1d: weight_packed must be interleaved");
    TT_FATAL(args.kernel_size % 2 == 1 && args.kernel_size <= 15, "ct2_dw_conv1d: kernel_size must be odd <= 15");
    TT_FATAL(args.seq_len % TILE_HEIGHT == 0, "ct2_dw_conv1d: seq_len must be multiple of 32");
    const auto& xshape = x.logical_shape();
    TT_FATAL(xshape.rank() == 4, "ct2_dw_conv1d: input must be rank 4 [1, 1, B*T, D]");
    TT_FATAL(xshape[2] == args.batch_size * args.seq_len, "ct2_dw_conv1d: input H != B * seq_len");
    TT_FATAL(xshape[3] % TILE_WIDTH == 0, "ct2_dw_conv1d: D must be multiple of 32");
    const auto& wshape = w.logical_shape();
    if (w.layout() == Layout::ROW_MAJOR) {
        TT_FATAL(wshape[2] == xshape[3] / TILE_WIDTH, "ct2_dw_conv1d: RM weight_packed H != C_tiles");
        TT_FATAL(wshape[3] == (args.kernel_size + 1) * TILE_WIDTH, "ct2_dw_conv1d: RM weight_packed W != (K+1)*32");
    } else {
        TT_FATAL(wshape[2] == (args.kernel_size + 1) * TILE_HEIGHT, "ct2_dw_conv1d: weight_packed H != (K+1)*32");
        TT_FATAL(wshape[3] == xshape[3], "ct2_dw_conv1d: weight_packed D != input D");
    }
}

TensorSpec Ct2DwConv1dDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& x = tensor_args.input;
    const auto out_dt = args.out_bfp8 ? DataType::BFLOAT8_B : DataType::BFLOAT16;
    return TensorSpec(
        x.logical_shape(),
        TensorLayout(out_dt, PageConfig(Layout::TILE), args.output_mem_config));
}

Tensor Ct2DwConv1dDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.input.device());
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor ct2_dw_conv1d(
    const Tensor& input,
    const Tensor& weight_packed,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t kernel_size,
    bool apply_silu,
    bool out_bfp8,
    const MemoryConfig& output_mem_config) {
    using OperationType = ttnn::experimental::prim::Ct2DwConv1dDeviceOperation;
    auto attrs = OperationType::operation_attributes_t{
        .batch_size = batch_size,
        .seq_len = seq_len,
        .kernel_size = kernel_size,
        .apply_silu = apply_silu,
        .out_bfp8 = out_bfp8,
        .output_mem_config = output_mem_config,
    };
    auto inputs = OperationType::tensor_args_t{
        .input = input,
        .weight_packed = weight_packed,
    };
    return ttnn::device_operation::launch<OperationType>(attrs, inputs);
}

}  // namespace ttnn::prim
