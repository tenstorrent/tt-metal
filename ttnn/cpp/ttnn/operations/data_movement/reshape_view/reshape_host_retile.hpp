// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <ttnn/tensor/tensor.hpp>

// Host-side reshape of a TILE tensor, shared by ttnn.reshape and ttnn.experimental.quasar.reshape.
namespace ttnn::operations::data_movement::detail {

// A host TILE buffer is stored in tile order, so giving it a new shape is a reshape only when the tiles keep
// their order: the this_is_view conditions minus the memory-config clauses, since a host tensor has no
// placement. The input must also have the standard tile padding for its shape: with a caller-chosen padded
// shape, the buffer holds more tiles than the new shape's spec describes. An ND-only readback is never kept as a
// view: the host view of an ND-sharded tensor takes no change of padded shape. Otherwise the data goes through
// row-major on the host and is tiled again with the input's dtype and tile shape. Block and MX formats have no
// row-major form, so that copy is FLOAT32.
bool host_tile_view_keeps_order(const ttnn::Tensor& tensor, const ttnn::Shape& logical_shape);

// fill is the value for the new shape's tile padding (see the call site); without it the padding is 0. A host
// readback keeps its device memory config, whose shard spec is sized for the old shape. So the row-major copy is
// interleaved, and a sharded output gets a shard spec derived for the new shape, as the device reshape derives an
// inherited one.
ttnn::Tensor retile_host_tensor(
    const ttnn::Tensor& tensor, const ttnn::Shape& logical_shape, std::optional<float> fill);

}  // namespace ttnn::operations::data_movement::detail
