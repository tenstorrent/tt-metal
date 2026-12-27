// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Quasar 2.0 compute API tilize (tilize_block) and untilize (copy_block + pack_untilize_dest_block) at SyncHalf,
// 16/32-bit Dest, Float16_b L1, two tile rows each. Checked bit-exact against a host re-layout of the input; outputs
// start as a sentinel. Test names: tilize_b<block>_<dest>, untilize_b<block>_f<full>_<dest>; _e<n>: every DFB entry
// holds n tiles (the operand's tile index scales the DFB entry cursor). untilize_b4_f4_fp32in: Float32 L1 at a 32-bit
// Dest, copied with copy_direct_to_dest_block under one Dest borrow, then pack_untilize_dest_block. _rt<n>_off<k>: one
// pack_untilize_dest_block packs n tile rows (block_rt_dim) from Dest tile 2 * k (both Dest offsets are k).

#include "compute_api_2_0_test_common.hpp"

namespace tt::tt_metal {
namespace {

using namespace compute_api_2_0;

struct TilizeCase {
    bool untilize;
    std::uint32_t block;
    std::uint32_t full;  // row width in tiles (tilize: == block)
    bool fp32;
    std::uint32_t entry = 1;  // tiles per DFB entry (divides block)
    bool fp32_l1 = false;     // untilize only: Float32 in and out (needs fp32); copy_direct_to_dest under one borrow
    std::uint32_t rt = 1;     // untilize only: tile rows per pack_untilize_dest_block (divides ROWS)
    std::uint32_t off = 0;    // untilize only: tile_dst_ct_offset and tile_dst_rt_offset
};

std::string tilize_case_name(const ::testing::TestParamInfo<TilizeCase>& info) {
    const TilizeCase& c = info.param;
    const char* format = "_fp16b";
    if (c.fp32_l1) {
        format = "_fp32in";
    } else if (c.fp32) {
        format = "_fp32";
    }
    return std::string(c.untilize ? "untilize" : "tilize") + "_b" + std::to_string(c.block) +
           (c.untilize ? "_f" + std::to_string(c.full) : "") + format +
           (c.entry > 1 ? "_e" + std::to_string(c.entry) : "") +
           (c.rt > 1 ? "_rt" + std::to_string(c.rt) + "_off" + std::to_string(c.off) : "");
}

constexpr std::uint32_t ROWS = 2;  // tile rows

// Row-major element (R, C) of a tensor `width` tiles wide <-> element of its tile (R / 32) * width + C / 32.
std::uint32_t tiled_index(std::uint32_t row, std::uint32_t col, std::uint32_t width) {
    return ((row / 32) * width + col / 32) * TILE_ELEMS + tile_elem(row % 32, col % 32);
}

// Untilize input stream position of tile (row, col): the kernel reads `rt` tile rows of one column block, then the
// next column block (rt == 1: plain row-major tile order).
std::uint32_t untilize_in_tile(const TilizeCase& c, std::uint32_t row, std::uint32_t col) {
    return (row / c.rt) * c.rt * c.full + (col / c.block) * c.rt * c.block + (row % c.rt) * c.block + col % c.block;
}

class Quasar2_0Tilize : public LLKQuasarMeshDeviceSingleCardFixture,
                        public ::testing::WithParamInterface<TilizeCase> {};

TEST_P(Quasar2_0Tilize, Run) {
    const TilizeCase& c = GetParam();
    const std::uint32_t n = ROWS * c.full;
    ProgramIo io;
    io.compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/tilize_untilize_compute_api_2_0.cpp";
    io.fp32_dest = c.fp32;
    io.fp32_l1 = c.fp32_l1;
    const std::uint32_t h = c.fp32_l1 ? 2 : 1;  // uint16 halves per element
    io.entry_tiles = c.entry;
    io.ct_args = {
        {"op", c.untilize ? 1u : 0u},
        {"rows", ROWS},
        {"block", c.block},
        {"full", c.full},
        {"entry", c.entry},
        {"rt", c.rt},
        {"off", c.off}};
    io.inputs.push_back(random_tiles(h * n, 7 * c.block + c.full + (c.fp32 ? 100 : 0)));
    io.out_tiles.push_back(n);
    io.in_depth.push_back(2 * c.rt * c.block / c.entry);
    io.out_depth.push_back(2 * c.rt * c.full / c.entry);
    const std::vector<Tiles> outs = run_program(*this->devices_.at(0), io);

    const Tiles& in = io.inputs[0];
    Tiles want(in.size());
    const std::uint32_t width = c.full * 32;
    for (std::uint32_t row = 0; row < ROWS * 32; ++row) {
        for (std::uint32_t col = 0; col < width; ++col) {
            const std::uint32_t rm = row * width + col, tiled = tiled_index(row, col, c.full);
            for (std::uint32_t k = 0; k < h; ++k) {
                if (c.untilize) {
                    const std::uint32_t src =
                        untilize_in_tile(c, row / 32, col / 32) * TILE_ELEMS + tile_elem(row % 32, col % 32);
                    want[rm * h + k] = in[src * h + k];
                } else {
                    want[tiled * h + k] = in[rm * h + k];
                }
            }
        }
    }
    EXPECT_TRUE(tiles_equal(outs[0], want));
}

INSTANTIATE_TEST_SUITE_P(
    Quasar2_0,
    Quasar2_0Tilize,
    ::testing::Values(
        TilizeCase{false, 1, 1, false},
        TilizeCase{false, 4, 4, false},
        TilizeCase{false, 4, 4, true},
        TilizeCase{true, 1, 1, false},
        TilizeCase{true, 4, 4, false},
        TilizeCase{true, 4, 8, false},
        TilizeCase{true, 4, 4, true},
        TilizeCase{false, 4, 4, false, 4},
        TilizeCase{true, 4, 8, false, 4},
        TilizeCase{true, 4, 4, true, 1, true},
        TilizeCase{true, 2, 4, false, 1, false, 2, 1}),
    tilize_case_name);

}  // namespace
}  // namespace tt::tt_metal
