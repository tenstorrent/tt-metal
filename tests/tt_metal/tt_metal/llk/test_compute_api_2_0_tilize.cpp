// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// 2.0 compute API tilize (tilize_block) and untilize (copy_block + pack_untilize_dest_block) at SyncHalf,
// 16/32-bit Dest, Float16_b L1, two tile rows each, on Quasar2_0 and Blackhole2_0. Checked bit-exact against a host
// re-layout of the input; outputs start as a sentinel. Test names: tilize_b<block>_<dest>,
// untilize_b<block>_f<full>_<dest>; _e<n>: every DFB entry holds n tiles (the operand's tile index scales the DFB entry
// cursor). untilize_b4_f4_fp32in: Float32 L1 at a 32-bit Dest, copied with copy_direct_to_dest_block under one Dest
// borrow, then pack_untilize_dest_block. tilize_b4_fp32in: Blackhole only, Float32 L1 at a 32-bit Dest (tilize_block
// unpacks it straight to Dest). untilize_src_*: Blackhole only, untilize straight from the in DFB with
// pack_untilize_src_to_dest_block (unpack, copy and pack in one call). _rt<n>_off<k>: one pack_untilize_dest_block
// packs n tile rows (block_rt_dim) from Dest tile 2 * k (both Dest offsets are k). _idx: every tile row is reserved
// (untilize_src: and waited for) at once and each block is picked by the block op's input / output tile index.
// _relu: the untilize init's packer ReLU, Relu::MaxThreshold at 0.5 (clamp to [0, 0.5]).
// _r<n>: untilize to out tiles of n rows x 32 (a tile row of the output is n rows): the first n rows of each Dest tile.
// The input tiles, and so the Dest tiles, have the same shape.
// _lateinit: the untilize init is called for every block, right before its pack (after the math), not once up front.
// On Blackhole it shows a start-up that leaves the Dest remap off only as a core's first untilize: run it alone.
// _narrow: Quasar only, narrow_row with row_num_datums 16: only the first face column of each tile is untilized, so the
// output has 16 columns per tile and a tile row takes full / 2 out tiles.
// _mxint8 / _mxint4: Quasar only, untilize to an MX output (Float16_b in): the output is read back as MX tiles whose
// blocks of 32 elements, in storage order, are the row-major rows one tile wide. Checked within the MX element step. An
// odd block makes the untilize pack its last tile twice (the LLK's packer workaround), and the next block follows it.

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
    bool fp32_l1 = false;     // Float32 in and out (needs fp32). Untilize: copy_direct_to_dest under one borrow.
                              // Tilize: Blackhole only
    std::uint32_t rt = 1;     // untilize only: tile rows per pack_untilize_dest_block (divides ROWS)
    std::uint32_t off = 0;    // untilize only: tile_dst_ct_offset and tile_dst_rt_offset
    bool src = false;         // untilize only, Blackhole: pack_untilize_src_to_dest_block
    bool at_once = false;  // untilize only: one reserve (src: and one wait) for all rows; tile indices pick the block
    bool relu = false;     // untilize only: the init's Relu::MaxThreshold at 0.5
    std::uint32_t out_rows = 32;  // untilize only: rows of an out tile
    bool late_init = false;       // untilize only: the init is called for every block, right before its pack
    bool narrow = false;          // untilize only, Quasar: narrow_row, the first face column (16 datums) of each tile
    tt::DataFormat out_fmt = tt::DataFormat::Float16_b;  // untilize only, Quasar: an MX output (Float16_b in)
};

std::string tilize_case_name(const ::testing::TestParamInfo<TilizeCase>& info) {
    const TilizeCase& c = info.param;
    const char* format = "_fp16b";
    if (c.fp32_l1) {
        format = "_fp32in";
    } else if (c.fp32) {
        format = "_fp32";
    }
    const char* op = "tilize";
    if (c.untilize) {
        op = c.src ? "untilize_src" : "untilize";
    }
    return std::string(op) + "_b" + std::to_string(c.block) + (c.untilize ? "_f" + std::to_string(c.full) : "") +
           format + (c.entry > 1 ? "_e" + std::to_string(c.entry) : "") +
           (c.rt > 1 ? "_rt" + std::to_string(c.rt) + "_off" + std::to_string(c.off) : "") + (c.at_once ? "_idx" : "") +
           (c.relu ? "_relu" : "") + (c.out_rows != 32 ? "_r" + std::to_string(c.out_rows) : "") +
           (c.late_init ? "_lateinit" : "") + (c.narrow ? "_narrow" : "") + fmt_suffix(c.out_fmt);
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

void run_tilize_case(distributed::MeshDevice& device, const TilizeCase& c) {
    const std::uint32_t n = ROWS * c.full;
    ProgramIo io;
    io.compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/tilize_untilize_compute_api_2_0.cpp";
    io.fp32_dest = c.fp32;
    io.fp32_l1 = c.fp32_l1;
    const bool mx_out = c.out_fmt != tt::DataFormat::Float16_b;
    if (mx_out) {
        io.l1_format = c.out_fmt;  // the output DFB
        io.in_formats = {tt::DataFormat::Float16_b};
    }
    const std::uint32_t h = c.fp32_l1 ? 2 : 1;  // uint16 halves per element
    io.entry_tiles = c.entry;
    // kernel op: 0 tilize, 1 untilize, 2 untilize from L1; + 4: all rows at once; + 8: ReLU;
    // + 16: init before every pack; + 32: narrow_row
    std::uint32_t op = 0;
    if (c.untilize) {
        op = (c.src ? 2 : 1) + (c.at_once ? 4 : 0) + (c.relu ? 8 : 0) + (c.late_init ? 16 : 0) + (c.narrow ? 32 : 0);
    }
    const std::uint32_t in_rows = c.out_rows;
    io.in_tile_rows = in_rows;
    io.out_tile_rows = c.out_rows;
    io.ct_args = {
        {"op", op},
        {"rows", ROWS},
        {"block", c.block},
        {"full", c.full},
        {"entry", c.entry},
        {"rt", c.rt},
        {"off", c.off}};
    io.inputs.push_back(random_tiles(h * n, 7 * c.block + c.full + (c.fp32 ? 100 : 0)));
    io.inputs[0].resize(h * n * in_rows * 32);
    io.out_tiles.push_back(c.narrow ? n / 2 : n);  // a narrow row is half a tile wide per tile
    io.in_depth.push_back((c.src && c.at_once ? ROWS * c.full : 2 * c.rt * c.block) / c.entry);
    io.out_depth.push_back(2 * c.rt * c.full / c.entry);
    const std::vector<Tiles> outs = run_program(device, io);

    const Tiles& in = io.inputs[0];
    const std::uint32_t width = c.full * 32;
    if (c.narrow) {
        // Row-major output of the first face column of every tile: 16 columns per tile.
        Tiles want(ROWS * 32 * c.full * 16);
        for (std::uint32_t row = 0; row < ROWS * 32; ++row) {
            for (std::uint32_t col = 0; col < c.full * 16; ++col) {
                want[row * c.full * 16 + col] =
                    in[untilize_in_tile(c, row / 32, col / 16) * TILE_ELEMS + tile_elem(row % 32, col % 16)];
            }
        }
        EXPECT_TRUE(tiles_equal(outs[0], want));
        return;
    }
    if (c.out_rows != 32) {
        // Row-major output, out_rows rows per tile row: the first out_rows rows of each input tile's top faces.
        const std::uint32_t face_elems = in_rows * 16;
        Tiles want(ROWS * c.out_rows * width);
        for (std::uint32_t row = 0; row < ROWS * c.out_rows; ++row) {
            for (std::uint32_t col = 0; col < width; ++col) {
                want[row * width + col] =
                    in[untilize_in_tile(c, row / c.out_rows, col / 32) * in_rows * 32 + (col % 32 / 16) * face_elems +
                       (row % c.out_rows) * 16 + col % 16];
            }
        }
        EXPECT_TRUE(tiles_equal(outs[0], want));
        return;
    }
    Tiles want(in.size());
    for (std::uint32_t row = 0; row < ROWS * 32; ++row) {
        for (std::uint32_t col = 0; col < width; ++col) {
            const std::uint32_t rm = row * width + col, tiled = tiled_index(row, col, c.full);
            for (std::uint32_t k = 0; k < h; ++k) {
                if (c.untilize) {
                    const std::uint32_t src =
                        untilize_in_tile(c, row / 32, col / 32) * TILE_ELEMS + tile_elem(row % 32, col % 32);
                    const std::uint16_t v = in[src * h + k];
                    want[rm * h + k] = v;
                    if (c.relu) {  // ReLU cases are Float16_b: negatives -> 0, above 0.5 (0x3F00) -> 0.5.
                        want[rm * h + k] = (v & 0x8000) ? 0 : std::min<std::uint16_t>(v, 0x3F00);
                    }
                } else {
                    want[tiled * h + k] = in[rm * h + k];
                }
            }
        }
    }
    if (mx_out) {
        std::vector<std::uint32_t> words;
        for (std::size_t i = 0; i + 1 < outs[0].size(); i += 2) {
            words.push_back(outs[0][i] | (static_cast<std::uint32_t>(outs[0][i + 1]) << 16));
        }
        Tiles got;
        for (float v : tt::test_utils::mx_to_floats(c.out_fmt, words)) {
            got.push_back(float_to_bf16(v));
        }
        std::vector<float> want_vals;
        for (std::uint16_t v : want) {
            want_vals.push_back(bf16_to_float(v));
        }
        // Inputs are in [-1, 1): one MxInt8 step, half an MxInt4 step (plus the bf16 rounding of the readback).
        EXPECT_TRUE(tiles_close(got, want_vals, 0.0f, c.out_fmt == tt::DataFormat::MxInt8 ? 1.0f / 64 : 0.13f));
        return;
    }
    EXPECT_TRUE(tiles_equal(outs[0], want));
}

std::vector<TilizeCase> tilize_cases() {
    return {
        {false, 1, 1, false},
        {false, 4, 4, false},
        {false, 4, 4, true},
        {true, 1, 1, false},
        {true, 4, 4, false},
        {true, 4, 8, false},
        {true, 4, 4, true},
        {false, 4, 4, false, 4},
        {true, 4, 8, false, 4},
        {true, 4, 4, true, 1, true},
        {true, 2, 4, false, 1, false, 2, 1},
        {.untilize = true, .block = 2, .full = 4, .fp32 = false, .at_once = true},
        {.untilize = true, .block = 2, .full = 4, .fp32 = false, .relu = true},
        {.untilize = true, .block = 2, .full = 4, .fp32 = false, .out_rows = 1},
        {.untilize = true, .block = 4, .full = 4, .fp32 = false, .late_init = true},
    };
}

class Quasar2_0Tilize : public LLKQuasarMeshDeviceSingleCardFixture,
                        public ::testing::WithParamInterface<TilizeCase> {};

TEST_P(Quasar2_0Tilize, Run) { run_tilize_case(*this->devices_.at(0), GetParam()); }

std::vector<TilizeCase> quasar_tilize_cases() {
    std::vector<TilizeCase> cases = tilize_cases();
    // MX output, 32x32 tiles: an odd and an even block width, and a format narrower than 8 bits.
    for (const auto& [block, full] : {std::pair{3u, 3u}, {2u, 4u}}) {
        cases.push_back(
            {.untilize = true, .block = block, .full = full, .fp32 = false, .out_fmt = tt::DataFormat::MxInt8});
    }
    cases.push_back({.untilize = true, .block = 3, .full = 3, .fp32 = false, .out_fmt = tt::DataFormat::MxInt4});
    // narrow_row: two column blocks at a 32-bit Dest with one reserve per tile row (the second row starts past entry
    // 0), and an odd row width with both tile rows in one call.
    cases.push_back({.untilize = true, .block = 2, .full = 4, .fp32 = true, .narrow = true});
    cases.push_back({.untilize = true, .block = 3, .full = 3, .fp32 = false, .rt = 2, .narrow = true});
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Quasar2_0, Quasar2_0Tilize, ::testing::ValuesIn(quasar_tilize_cases()), tilize_case_name);

class Blackhole2_0Tilize : public LLKBlackholeSingleCardFixture, public ::testing::WithParamInterface<TilizeCase> {};

TEST_P(Blackhole2_0Tilize, Run) { run_tilize_case(*this->devices_.at(0), GetParam()); }

std::vector<TilizeCase> bh_tilize_cases() {
    std::vector<TilizeCase> cases = tilize_cases();
    for (const auto& [block, full] : {std::pair{1u, 1u}, {4u, 4u}, {4u, 8u}}) {
        cases.push_back({.untilize = true, .block = block, .full = full, .fp32 = false, .src = true});
    }
    cases.push_back({.untilize = true, .block = 2, .full = 4, .fp32 = false, .src = true, .at_once = true});
    cases.push_back({.untilize = true, .block = 2, .full = 4, .fp32 = false, .src = true, .relu = true});
    // Float32 in and out at a 32-bit Dest: tilize_block's 32-bit branch (the input is unpacked straight to Dest).
    // Blackhole only: the Quasar tilize takes Float16_b input.
    cases.push_back({.untilize = false, .block = 4, .full = 4, .fp32 = true, .fp32_l1 = true});
    return cases;
}

INSTANTIATE_TEST_SUITE_P(Blackhole2_0, Blackhole2_0Tilize, ::testing::ValuesIn(bh_tilize_cases()), tilize_case_name);

}  // namespace
}  // namespace tt::tt_metal
