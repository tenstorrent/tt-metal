// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::normalization::detail {

// The normalization kernels walk a TILE tensor's tiles on the default tile grid of its logical shape and reduce over
// its padded width or height. An interleaved tensor whose padded shape has whole tiles past that grid (e.g. from
// tilize_with_val_padding) is returned rebuilt on it; any other tensor is returned as is.
Tensor on_default_tile_grid(const Tensor& tensor);

// An operand of an op whose input went from input_arg to input through on_default_tile_grid, made to match input. It
// is returned as is when the input kept its padded shape (a row-major or sharded input, or one already on the default
// grid). Otherwise width it had for the input's old padded columns is trimmed to the input's new padded width: the
// last dim of a TILE operand, the 32-wide pages of a row-major operand such as gamma; then it goes on the default grid.
Tensor operand_on_input_grid(const Tensor& operand, const Tensor& input_arg, const Tensor& input);

}  // namespace ttnn::operations::normalization::detail
