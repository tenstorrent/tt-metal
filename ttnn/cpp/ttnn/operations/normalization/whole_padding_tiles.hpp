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

// An operand whose logical and padded shapes must equal the input's (a residual), rebuilt on the default grid like the
// input. It is never trimmed, so a mismatched one still reaches the caller's validation, which rejects it.
Tensor same_shape_operand_on_input_grid(const Tensor& operand, const Tensor& input_arg, const Tensor& input);

// A TILE attention mask, made to match an input rebuilt by on_default_tile_grid. The validation compares padded widths,
// so the mask's padding (e.g. -inf) applies to input columns past its logical width; those columns are kept, with
// their values, up to the input's new padded width.
Tensor mask_on_input_grid(const Tensor& mask, const Tensor& input_arg, const Tensor& input);

}  // namespace ttnn::operations::normalization::detail
