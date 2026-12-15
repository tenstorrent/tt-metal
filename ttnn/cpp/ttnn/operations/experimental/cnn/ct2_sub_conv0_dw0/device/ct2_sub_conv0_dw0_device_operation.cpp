// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ct2_sub_conv0_dw0_device_operation.hpp"

#include <tt-metalium/constants.hpp>

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

void Ct2SubConv0Dw0DeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& t) {
    TT_FATAL(t.input.layout() == Layout::ROW_MAJOR && t.input.dtype() == DataType::BFLOAT16,
             "ct2_sub_conv0_dw0: input must be ROW_MAJOR BFLOAT16");
    TT_FATAL(t.lengths.layout() == Layout::ROW_MAJOR && t.lengths.dtype() == DataType::INT32,
             "ct2_sub_conv0_dw0: lengths must be ROW_MAJOR INT32");
    TT_FATAL(t.w0_mat.layout() == Layout::TILE && t.w0_mat.dtype() == DataType::BFLOAT16,
             "ct2_sub_conv0_dw0: w0_mat must be TILE BFLOAT16");
    TT_FATAL(t.w1_packed.layout() == Layout::TILE && t.w1_packed.dtype() == DataType::BFLOAT16,
             "ct2_sub_conv0_dw0: w1_packed must be TILE BFLOAT16");
    TT_FATAL(t.e_sel.layout() == Layout::TILE && t.e_sel.dtype() == DataType::BFLOAT16,
             "ct2_sub_conv0_dw0: e_sel must be TILE BFLOAT16");
    TT_FATAL(t.pw0_w.layout() == Layout::TILE && t.pw0_w.dtype() == DataType::BFLOAT16,
             "ct2_sub_conv0_dw0: pw0_w must be TILE BFLOAT16");
    TT_FATAL(t.pw0_b.layout() == Layout::TILE && t.pw0_b.dtype() == DataType::BFLOAT16,
             "ct2_sub_conv0_dw0: pw0_b must be TILE BFLOAT16");
    TT_FATAL(args.input_width == 128, "ct2_sub_conv0_dw0: input_width must be 128");
    TT_FATAL(args.input_height % 32 == 0, "ct2_sub_conv0_dw0: input_height must be multiple of 32");
    const uint32_t in_w = t.input.logical_shape()[3];
    TT_FATAL(in_w % args.input_width == 0, "ct2_sub_conv0_dw0: input width must be a multiple of input_width");
    const uint32_t rows_per_page = in_w / args.input_width;
    TT_FATAL(rows_per_page == 1 || rows_per_page == 16, "ct2_sub_conv0_dw0: rows_per_page must be 1 or 16");
    TT_FATAL(t.w0_mat.logical_shape()[3] == 256, "ct2_sub_conv0_dw0: out_channels must be 256");
}

TensorSpec Ct2SubConv0Dw0DeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& t) {
    const uint32_t H2 = args.input_height / 4;
    const uint32_t W2 = args.input_width / 4;  // 32
    const uint32_t C = t.w0_mat.logical_shape()[3];  // 256
    return TensorSpec(
        Shape({1, 1, args.batch_size * H2 * W2, C}),
        TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), args.output_mem_config));
}

Tensor Ct2SubConv0Dw0DeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(args, t), t.input.device());
}

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor ct2_sub_conv0_dw0(
    const Tensor& input,
    const Tensor& lengths,
    const Tensor& w0_mat,
    const Tensor& w1_packed,
    const Tensor& e_sel,
    const Tensor& pw0_w,
    const Tensor& pw0_b,
    uint32_t batch_size,
    uint32_t input_height,
    uint32_t input_width,
    const MemoryConfig& output_mem_config) {
    using OperationType = ttnn::experimental::prim::Ct2SubConv0Dw0DeviceOperation;
    auto attrs = OperationType::operation_attributes_t{
        .batch_size = batch_size,
        .input_height = input_height,
        .input_width = input_width,
        .output_mem_config = output_mem_config,
    };
    auto inputs = OperationType::tensor_args_t{
        .input = input,
        .lengths = lengths,
        .w0_mat = w0_mat,
        .w1_packed = w1_packed,
        .e_sel = e_sel,
        .pw0_w = pw0_w,
        .pw0_b = pw0_b,
    };
    return ttnn::device_operation::launch<OperationType>(attrs, inputs);
}

}  // namespace ttnn::prim
