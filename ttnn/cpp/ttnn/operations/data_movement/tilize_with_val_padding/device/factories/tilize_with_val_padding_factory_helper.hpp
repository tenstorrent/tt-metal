// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/legacy/host_api.hpp>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim::detail {

uint32_t get_packed_value(const ttnn::Tensor& tensor, const ttnn::PadValue& pad_value);

// The DFB format of a tilize operand of this dtype on this arch.
tt::DataFormat get_dfb_data_format(tt::tt_metal::DataType dtype, tt::ARCH arch);

}  // namespace ttnn::prim::detail
