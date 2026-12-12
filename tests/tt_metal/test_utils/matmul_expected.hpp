// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "tt_metal/test_utils/float8_utils.hpp"

namespace tt::test_utils {

// Host reference matmul over face-major tiles: in0 is M x K tiles, in1 is K x N and the output M x N, row-major in
// tiles. An in0 tile is in0_tile_h x 32 and an in1 tile 32 x in1_tile_w, so an output tile is in0_tile_h x in1_tile_w.
inline std::vector<float> make_expected_matmul(
    const std::vector<float>& in0_floats,
    const std::vector<float>& in1_floats,
    std::uint32_t M,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t in0_tile_h = tt::constants::TILE_HEIGHT,
    std::uint32_t in1_tile_w = tt::constants::TILE_WIDTH) {
    // Where element (x, y) sits in a tile `width` wide: its 16x16 faces one after the other, row by row.
    const auto at = [](std::uint32_t x, std::uint32_t y, std::uint32_t width) {
        const std::uint32_t face =
            (y / tt::constants::FACE_HEIGHT) * (width / tt::constants::FACE_WIDTH) + x / tt::constants::FACE_WIDTH;
        return face * tt::constants::FACE_HW + (y % tt::constants::FACE_HEIGHT) * tt::constants::FACE_WIDTH +
               x % tt::constants::FACE_WIDTH;
    };
    const size_t in0_hw = in0_tile_h * tt::constants::TILE_WIDTH;
    const size_t in1_hw = tt::constants::TILE_HEIGHT * in1_tile_w;
    const size_t out_hw = in0_tile_h * in1_tile_w;
    std::vector<float> expected_floats(M * N * out_hw, 0.0f);
    for (std::uint32_t mt = 0; mt < M; mt++) {
        for (std::uint32_t nt = 0; nt < N; nt++) {
            const size_t out_tile_off = (mt * N + nt) * out_hw;
            for (std::uint32_t y = 0; y < in0_tile_h; y++) {
                for (std::uint32_t x = 0; x < in1_tile_w; x++) {
                    float acc = 0.0f;
                    for (std::uint32_t kt = 0; kt < K; kt++) {
                        const size_t in0_tile_off = (mt * K + kt) * in0_hw;
                        const size_t in1_tile_off = (kt * N + nt) * in1_hw;
                        for (std::uint32_t z = 0; z < tt::constants::TILE_WIDTH; z++) {
                            acc += in0_floats[in0_tile_off + at(z, y, tt::constants::TILE_WIDTH)] *
                                   in1_floats[in1_tile_off + at(x, z, in1_tile_w)];
                        }
                    }
                    expected_floats[out_tile_off + at(x, y, in1_tile_w)] = acc;
                }
            }
        }
    }
    return expected_floats;
}

}  // namespace tt::test_utils
