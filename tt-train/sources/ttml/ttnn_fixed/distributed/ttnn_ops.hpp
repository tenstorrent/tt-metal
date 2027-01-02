// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <core/ttnn_all_includes.hpp>

namespace ttml::ttnn_fixed::distributed {

ttnn::Tensor all_gather(
    const ttnn::Tensor& tensor, const int dim, const std::optional<uint32_t> cluster_axis = std::nullopt);
ttnn::Tensor all_reduce(const ttnn::Tensor& tensor, const std::optional<uint32_t> cluster_axis = std::nullopt);
ttnn::Tensor reduce_scatter(
    const ttnn::Tensor& tensor, const int dim, const std::optional<uint32_t> cluster_axis = std::nullopt);

// Whether all_gather_matmul can run on cluster_axis: every device on the axis must live on this host.
bool supports_all_gather_matmul(const std::optional<uint32_t> cluster_axis = std::nullopt);

// input @ gathered^T, or with transpose_b false input @ gathered, where every device holds its stripe of `gathered`
// along `dim` (-2 or -1) and `input` is whole on every device. For a linear weight [output features, input features]
// that covers the forward (transpose_b) and the activation's grad in the backward (no transpose_b), whichever of its
// dims is sharded. The stripes are gathered over fabric while the matmul runs, so no whole copy of `gathered` is built
// first. The stripe must be a whole number of tiles.
ttnn::Tensor all_gather_matmul(
    const ttnn::Tensor& input,
    const ttnn::Tensor& gathered,
    const std::optional<uint32_t> cluster_axis = std::nullopt,
    int32_t dim = -2,
    bool transpose_b = true);

// Whether reduce_scatter of a matmul's product [M, N] along its rows can run as one fused op on cluster_axis: the axis
// has to be a ring, or hold 2 devices, and the product has to split into whole tiles per device. When rows_are_sharded
// is true, M is already one device's stripe of rows rather than the whole product.
bool supports_matmul_reduce_scatter(
    uint32_t M, uint32_t N, const std::optional<uint32_t> cluster_axis = std::nullopt, bool rows_are_sharded = false);

// The product of input and weight, summed over the devices of cluster_axis, with every device keeping its slice of
// the product's rows M: reduce_scatter of the whole product along its rows, done while the matmul runs. input is
// stored [1, 1, K, M] (transpose_a) or [1, 1, M, K], weight [1, 1, K, N] or, with transpose_b, [1, 1, N, K]. Without
// transpose_a, dims of input before its last two are batch entries of the product and every device keeps its slice of
// each one's rows; with transpose_a, leading dims stack along K and the output has leading dims of 1.
ttnn::Tensor matmul_reduce_scatter(
    const ttnn::Tensor& input,
    const ttnn::Tensor& weight,
    const std::optional<uint32_t> cluster_axis = std::nullopt,
    bool transpose_a = true,
    bool transpose_b = false);

// gathered @ weight^T, or with transpose_b false gathered @ weight, where every device holds its stripe of
// `gathered`'s rows, [1, 1, M / n, K], and `weight` is whole on every device. The rows are gathered over fabric while
// the matmul runs, so no whole copy of `gathered` is built first. The result is [1, 1, M, N] on every device.
// With `keep_gathered`, the op also returns the gathered tensor, [1, 1, M, K], in its gather buffer. With
// batch entries, [batch, 1, M / n, K], every one of them is gathered: the result and the buffer keep the batch dims.
std::pair<ttnn::Tensor, std::optional<ttnn::Tensor>> all_gather_rows_matmul(
    const ttnn::Tensor& gathered,
    const ttnn::Tensor& weight,
    const std::optional<uint32_t> cluster_axis = std::nullopt,
    bool transpose_b = true,
    bool keep_gathered = false);

// Local, communication-free per-device shard extraction along `dim` on `cluster_axis`.
// Each device slices out its own `size(dim) / axis_size` partition based on its mesh
// coordinate — the inverse of all_gather with NO collective. Only correct/meaningful
// when the input is replicated across `cluster_axis`; requires `dim` divisible by the
// axis size. A share that ends inside a tile is cut in ROW_MAJOR (ttnn issue #64626).
ttnn::Tensor mesh_partition(
    const ttnn::Tensor& tensor, const int dim, const std::optional<uint32_t> cluster_axis = std::nullopt);

/**
 * Direction for ring shift operation.
 */
enum class RingShiftDirection {
    Forward,  // device i sends to device (i+1) % ring_size
    Backward  // device i sends to device (i-1+ring_size) % ring_size
};

/**
 * Ring shift operation - shifts tensor to next/previous device in the ring.
 *
 * @param tensor The input tensor to shift
 * @param cluster_axis Optional axis of the device mesh along which to perform the ring shift.
          E.g. for 2d case and direction == RingShiftDirection::Forward, if cluster axis == 0, then
          each device with coordinate (idx0, idx1) sends to ((idx0 + 1) % mesh_shape[0], idx1),
          otherwise if cluster axis == 1, then
          each device with coordinate (idx0, idx1) sends to (idx0, (idx1 + 1) % mesh_shape[1])
 *        If std::nullopt (the default) and the device fabric is 1D, axis 1 is used.
 *        For multi-dimensional fabrics, this parameter must be explicitly specified.
 * @param direction Direction to shift: Forward (i -> i+1) or Backward (i -> i-1)
 * @return The tensor received from the neighbor device
 */
ttnn::Tensor ring_shift(
    const ttnn::Tensor& tensor,
    const std::optional<uint32_t> cluster_axis = std::nullopt,
    const RingShiftDirection direction = RingShiftDirection::Forward);

}  // namespace ttml::ttnn_fixed::distributed
