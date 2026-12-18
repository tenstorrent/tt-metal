// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <ttnn/tensor/tensor.hpp>
#include <tt-metalium/vocabulary/shape.hpp>
#include <tt_stl/span.hpp>

#include <cstdint>

#include "ttnn/tensor/types.hpp"

namespace ttnn::operations::data_movement::detail {

tt::tt_metal::Shape infer_dims_for_reshape(const ttnn::Tensor& tensor, ttsl::Span<const int32_t> shape);

// Whether a TILE tensor is padded past the next tile multiple in either of its last two dims, as
// ttnn.tilize_with_val_padding can give. Its tiles then hold padding rows or columns between the values of
// consecutive slices.
bool is_padded_past_next_tile(const ttnn::Tensor& tensor);

}  // namespace ttnn::operations::data_movement::detail

using PadValue = ttnn::PadValue;
