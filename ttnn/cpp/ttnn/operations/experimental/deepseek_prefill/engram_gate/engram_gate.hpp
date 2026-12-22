// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::engram_gate {
Tensor engram_gate(const Tensor& streams, const Tensor& projected, const Tensor& weight, float eps);
}
