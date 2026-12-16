// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-side helpers shared by the matmul examples.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/tensor/spec/tensor_spec.hpp>

namespace matmul_common {

// Reference implementation of matrix multiplication.
// Array A is of size MxK, Array B is of size KxN, and the output C is of size MxN, all in row-major order.
// The implementation is bare bones and does not include optimizations such as tiling or vectorization.
// This is intended to be used as a golden reference for testing the Metalium implementation.
inline void golden_matmul(
    const std::vector<bfloat16>& a,
    const std::vector<bfloat16>& b,
    std::vector<bfloat16>& output,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    for (uint32_t i = 0; i < M; i++) {
        for (uint32_t j = 0; j < N; j++) {
            uint32_t idx_a = i * K;
            uint32_t idx_b = j;
            float c_f = 0;
            for (uint32_t k = 0; k < K; k++) {
                c_f += static_cast<float>(a[idx_a]) * static_cast<float>(b[idx_b]);
                idx_a += 1;
                idx_b += N;
            }
            output.at(j + (i * N)) = bfloat16(c_f);
        }
    }
}

// Pearson correlation coefficient (PCC) between two vectors: a measure of how similar they are.
// A PCC close to 1 indicates that the two vectors are very similar.
inline float check_bfloat16_vector_pcc(const std::vector<bfloat16>& vec_a, const std::vector<bfloat16>& vec_b) {
    // Calculate the mean of x and y values
    float x_mean = 0.0f;
    float y_mean = 0.0f;
    for (size_t i = 0; i < vec_a.size(); i++) {
        x_mean += static_cast<float>(vec_a[i]);
        y_mean += static_cast<float>(vec_b[i]);
    }
    x_mean /= vec_a.size();
    y_mean /= vec_b.size();

    // Calculate the covariance and standard deviation of x and y values
    float covariance = 0.0f;
    float x_stddev = 0.0f;
    float y_stddev = 0.0f;
    for (size_t i = 0; i < vec_a.size(); i++) {
        float x_diff = static_cast<float>(vec_a[i]) - x_mean;
        float y_diff = static_cast<float>(vec_b[i]) - y_mean;

        covariance += x_diff * y_diff;
        x_stddev += x_diff * x_diff;
        y_stddev += y_diff * y_diff;
    }
    covariance /= vec_a.size();
    x_stddev /= vec_a.size();
    y_stddev /= vec_b.size();

    // Calculate the correlation coefficient
    return covariance / (std::sqrt(x_stddev) * std::sqrt(y_stddev));
}

// Spec of a rows x cols bfloat16 matrix in DRAM, in TILE layout: the device stores (and the kernels move) the matrix
// as 32x32 tiles, one tile per page, with the tiles in row-major order (tile (r, c) is page r * (cols / 32) + c).
inline tt::tt_metal::TensorSpec matrix_spec(uint32_t rows, uint32_t cols) {
    using namespace tt::tt_metal;
    return TensorSpec(
        Shape{rows, cols},
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
}

}  // namespace matmul_common
