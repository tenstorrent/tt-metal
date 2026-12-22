// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <vector>

// TODO: RT these functions should be templated for different data formats
namespace unit_tests::compute {

// Used if golden function needs tile details
struct GoldenConfig {
    int num_tiles_r_dim{};
    int num_tiles_c_dim{};
    int face_r_dim = 16;
    int face_c_dim = 16;
    int num_faces = 4;
    bool tiny_tile = false;
    uint32_t datum_bytes = 2;  // bytes per element: 2=BF16 (default), 1=FP8, 4=FP32
    int num_faces_c_dim = 2;   // used by gold_standard_untilize
};

std::vector<uint32_t> gold_standard_untilize(const std::vector<uint32_t>& src_vec, const GoldenConfig& config);

std::vector<uint32_t> gold_standard_tilize(const std::vector<uint32_t>& src_vec, const GoldenConfig& config);

// src_vec is expected to be untilized
// result is also untilized
// Templated on the element type (e.g. uint16_t for BF16 bit-patterns,
// uint32_t for Float32 bit-patterns or Int32). Explicitly instantiated in the .cpp.
template <typename T>
std::vector<T> gold_transpose_wh(const std::vector<T>& src_vec, const std::vector<uint32_t>& shape);

// input shape.x is assumed to have the full number of elements in bfloat16
// src_vec is expected to be untilized
// result is also untilized
// red_type : {SUM, AVG, MAX}; i.e. {0, 1, 2};
std::vector<uint16_t> gold_reduce_h(
    const std::vector<uint16_t>& src_vec,
    const std::vector<uint32_t>& shape,
    float scaler,
    uint8_t red_type = 0,
    bool zeropad = true);

// input shape.x is assumed to have the full number of elements in bfloat16
// src_vec is expected to be untilized
// result is also untilized
// red_type : {SUM, AVG, MAX}; i.e. {0, 1, 2};
std::vector<uint16_t> gold_reduce_w(
    const std::vector<uint16_t>& src_vec,
    const std::vector<uint32_t>& shape,
    float scaler,
    uint8_t red_type = 0,
    bool zeropad = true);

// input shape.x is assumed to have the full number of elements in bfloat16
// src_vec is expected to be untilized
// result is also untilized
// red_type : {SUM, AVG, MAX}; i.e. {0, 1, 2};
std::vector<uint16_t> gold_reduce_hw(
    const std::vector<uint16_t>& src_vec,
    const std::vector<uint32_t>& shape,
    float scaler,
    uint8_t red_type = 0,
    bool zeropad = true);

// Takes untilized src0_vec and tilized src1_vec
// returns tilized result of eltwise addition
// Assumes all elements in bfloat16
std::vector<uint32_t> gold_standard_tilize_w_elwadd(
    const std::vector<uint32_t>& src0_vec, const std::vector<uint32_t>& src1_vec, const GoldenConfig& config);

// Tilizes row-major src0_vec, then performs reduce column with PoolType::MAX.
// Returns tilized result with only row 0 populated per tile (reduce mask zeros the rest).
// src1_vec is the scaler tile; the scaler is extracted from its first element.
std::vector<uint32_t> gold_standard_tilize_w_reduce_col_max(
    const std::vector<uint32_t>& src0_vec, const std::vector<uint32_t>& src1_vec, const GoldenConfig& config);

// Tilizes row-major src0_vec, then performs reduce row with PoolType::MAX on faces the tilize unpack leaves
// untransposed: lane r is the max of column r of the faces in the face row.
// Only the first column of the first face of each face row holds the reduced value; the other lanes are zero here
// and unspecified on the device. src1_vec is the scaler tile; the scaler is extracted from its first element.
std::vector<uint32_t> gold_standard_tilize_w_reduce_row_max(
    const std::vector<uint32_t>& src0_vec, const std::vector<uint32_t>& src1_vec, const GoldenConfig& config);

}  // namespace unit_tests::compute
