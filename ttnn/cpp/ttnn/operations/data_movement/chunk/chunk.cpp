// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#include "chunk.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/utils/math.hpp>

namespace ttnn {

std::vector<ttnn::Tensor> chunk(const ttnn::Tensor& input_tensor, const uint32_t num_chunks, int dim) {
    TT_FATAL(num_chunks > 0, "Number of chunks must be greater than zero");

    auto size = input_tensor.logical_shape();
    int num_dims = size.rank();

    const int input_dim = dim;
    if (dim < 0) {
        dim += num_dims;
    }
    TT_FATAL(
        dim >= 0 && dim < num_dims,
        "chunk: dim {} is out of range for a rank {} tensor (expected a value in [{}, {}])",
        input_dim,
        num_dims,
        -num_dims,
        num_dims - 1);

    int size_along_dim = size[dim];
    int chunk_size = tt::div_up(size_along_dim, num_chunks);

    std::vector<ttnn::Tensor> chunks;
    // A chunk holds at least one element, so fewer than num_chunks are produced for a small dim.
    chunks.reserve(std::min(num_chunks, static_cast<uint32_t>(size_along_dim)));
    int start = 0;

    while (start < size_along_dim) {
        int end = std::min(start + chunk_size, size_along_dim);

        ttsl::SmallVector<int> slice_start(num_dims, 0);
        ttsl::SmallVector<int> slice_end(num_dims);
        for (int i = 0; i < num_dims; ++i) {
            slice_end[i] = size[i];
        }
        slice_start[dim] = start;
        slice_end[dim] = end;
        ttsl::SmallVector<int> slice_step(num_dims, 1);

        ttnn::Tensor chunk_tensor = ttnn::slice(input_tensor, slice_start, slice_end, slice_step);

        chunks.push_back(std::move(chunk_tensor));

        start = end;
    }

    return chunks;
}

}  // namespace ttnn
