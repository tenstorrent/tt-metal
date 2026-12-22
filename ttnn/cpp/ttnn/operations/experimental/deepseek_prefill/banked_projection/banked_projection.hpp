// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::banked_projection {
Tensor banked_projection(const Tensor& x, const Tensor& weight, tt::tt_metal::DataType dtype);
}
