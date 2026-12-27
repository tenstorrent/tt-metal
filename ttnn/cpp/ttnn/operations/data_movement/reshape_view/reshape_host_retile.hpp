// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <ttnn/tensor/tensor.hpp>

// Host-side reshape of a TILE tensor, shared by ttnn.reshape and ttnn.experimental.quasar.reshape.
namespace ttnn::operations::data_movement::detail {

// ttnn.reshape of a host tensor when a view of it isn't the reshape: a plain reshape (padded_shape equal to
// logical_shape) of a TILE tensor whose tiles don't keep their order. Returns the tensor re-tiled for logical_shape,
// with pad_value in the new tile padding as on device: when given and not skipped, and always for a BFLOAT8_B or
// BFLOAT4_B output. Returns std::nullopt when the caller's view is the reshape, including when the caller passes its
// own padded shape to relabel the logical shape inside the existing padding (conv weight preparation does). Throws
// for an MX tensor that would need the re-tile: MX tensors take only views.
std::optional<ttnn::Tensor> retile_host_reshape(
    const ttnn::Tensor& tensor,
    const ttnn::Shape& logical_shape,
    const ttnn::Shape& padded_shape,
    const std::optional<ttnn::PadValue>& pad_value,
    bool skip_padding_fill);

}  // namespace ttnn::operations::data_movement::detail
