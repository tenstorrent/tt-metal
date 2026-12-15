// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "convert_to_chw.hpp"

#include "device/convert_to_chw_device_operation.hpp"

namespace ttnn::experimental {

ttnn::Tensor convert_to_chw(const Tensor& input, const std::optional<DataType>& dtype) {
    return ttnn::prim::convert_to_chw(input, dtype);
}

}  // namespace ttnn::experimental

#include "../ct2_dw_conv1d/device/ct2_dw_conv1d_program_factory.cpp"
#include "../ct2_dw_conv1d/device/ct2_dw_conv1d_device_operation.cpp"
#include "../ct2_dw_conv1d/ct2_dw_conv1d.cpp"
#include "../ct2_sub_conv0_dw0/device/ct2_sub_conv0_dw0_program_factory.cpp"
#include "../ct2_sub_conv0_dw0/device/ct2_sub_conv0_dw0_device_operation.cpp"
#include "../ct2_sub_conv0_dw0/ct2_sub_conv0_dw0.cpp"
#include "../ct2_fused_ops/device/ct2_fused_ops_device_operation.cpp"
#include "../ct2_fused_ops/ct2_fused_ops.cpp"
