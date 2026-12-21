// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The experimental compute API dest_tile_chain.h on Quasar (the DST tile chain: DST handed from thread to thread a
// tile at a time) against the same sums on the host, bit for bit. The kernel, dest_tile_chain_quasar.cpp, runs passes
// over accumulators in DST: a pass sums products into some tiles of one section of DST and packs them, the first pass
// from a cleared DST and every later one from rows that the SFPU thread copies into the tiles the packer has read.
// A failure of the chain can show as a kernel that does not end rather than as wrong data: a thread then waits for a
// unit that does not come, and the host's wait for a kernel has no limit on the simulator.

#include "llk_device_fixture.hpp"
#include "single_node_dfb_program.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-logger/tt-logger.hpp>

using namespace tt;
using namespace tt::tt_metal;

// (in a namespace of its own: the suite's files are compiled together, and their helpers share names)
namespace {
namespace dest_tile_chain_test {
constexpr std::uint32_t TILE = 32;
constexpr std::uint32_t FACE = 16;
constexpr std::uint32_t TILE_DATUMS = TILE * TILE;
constexpr std::uint32_t TILE_WORDS = TILE_DATUMS / 2;  // two bf16 datums a word
constexpr std::uint32_t IN0_POOL = 5;                  // in0's tiles; product n takes tile n mod IN0_POOL
constexpr std::uint32_t IN1_POOL = 7;          // in1's tiles of one K step; product n takes tile n mod IN1_POOL of them
constexpr std::uint32_t ROW_TILES = 5;         // the tiles whose first rows the passes start from
constexpr std::size_t ROWS_INPUT = 2;          // the rows' place among the kernel's inputs: in0, in1, rows
constexpr std::uint32_t MAX_TILES_NAMED = 12;  // of the output tiles that differ, in a failure's message
// The values are small integers, so that every sum is exact in bf16, which holds the integers below EXACT_INTEGERS:
// in0's tiles have a single one in each row (a product copies rows of in1), in1's hold K_STEP_BITS bits a K step,
// shifted by those of the K steps before it, and the start rows are multiples of START_ROW_UNIT, above the bits of
// two K steps.
constexpr std::uint32_t EXACT_INTEGERS = 256;
constexpr std::uint32_t K_STEP_BITS = 2;
constexpr std::uint32_t START_ROW_UNIT = 16;

struct DestTileChainCase {
    std::vector<std::uint32_t> pass_tiles;  // the tiles of each pass, two to eight less first_tile
    std::uint32_t kt_dim;                   // the products summed into a tile
    std::uint32_t first_tile;               // the tile of its section that a pass's first one is
    std::uint32_t shared_tiles;             // a pass's last tiles that are handed over with one unit, two at least
};

// The place of datum (row, col) in a tile as it lies in L1: its four 16x16 faces (top-left, top-right, bottom-left,
// bottom-right), each row-major.
constexpr std::uint32_t tile_index(std::uint32_t row, std::uint32_t col) {
    return ((row / FACE) * 2 + col / FACE) * FACE * FACE + (row % FACE) * FACE + col % FACE;
}

// The row of a pass's two start rows that its tile at place q takes: first, second, second, first, ...
constexpr std::uint32_t start_row(std::uint32_t q) { return (q ^ (q >> 1)) & 1; }

// The first `count` of the values, separated by commas.
template <typename T>
std::string list_of(const std::vector<T>& values, std::size_t count) {
    std::ostringstream list;
    for (std::size_t i = 0; i < count; ++i) {
        list << (i == 0 ? "" : ", ") << values[i];
    }
    return list.str();
}

std::vector<std::uint32_t> pack_values(const std::vector<std::uint32_t>& values) {
    std::vector<bfloat16> datums;
    datums.reserve(values.size());
    for (const std::uint32_t value : values) {
        datums.emplace_back(static_cast<float>(value));
    }
    return pack_bfloat16_vec_into_uint32_vec(datums);
}

// Runs the kernel on a case and compares its output with the host's sums, bit for bit.
void run_dest_tile_chain(distributed::MeshDevice& mesh_device, const DestTileChainCase& tc, std::uint32_t seed) {
    namespace single_node_dfb = tt::tt_metal::unit_tests::llk::single_node_dfb;
    const std::string description = "dest_tile_chain pass_tiles={" + list_of(tc.pass_tiles, tc.pass_tiles.size()) +
                                    "} kt_dim=" + std::to_string(tc.kt_dim) +
                                    " first_tile=" + std::to_string(tc.first_tile) +
                                    " shared_tiles=" + std::to_string(tc.shared_tiles);
    SCOPED_TRACE(description);
    log_info(tt::LogTest, "{}", description);

    std::mt19937 rng(seed);
    const auto below = [&rng](std::uint32_t bound) {
        return std::uniform_int_distribution<std::uint32_t>(0, bound - 1)(rng);
    };

    // in0, row-major: tile t is rows [32 t, 32 t + 32) of 32 datums; one_at holds the column of each row's one.
    std::vector<std::uint32_t> one_at(IN0_POOL * TILE);
    std::vector<std::uint32_t> in0(IN0_POOL * TILE_DATUMS, 0);
    for (std::uint32_t row = 0; row < IN0_POOL * TILE; ++row) {
        one_at[row] = below(TILE);
        in0[row * TILE + one_at[row]] = 1;
    }
    // in1, tiled: K step k's tiles from tile k * IN1_POOL on.
    const std::uint32_t in1_tiles = tc.kt_dim * IN1_POOL;
    std::vector<std::uint32_t> in1(in1_tiles * TILE_DATUMS);
    for (std::uint32_t k = 0; k < tc.kt_dim; ++k) {
        for (std::uint32_t i = 0; i < IN1_POOL * TILE_DATUMS; ++i) {
            in1[k * IN1_POOL * TILE_DATUMS + i] = below(1u << K_STEP_BITS) << (K_STEP_BITS * k);
        }
    }
    // The start rows: the first row of a tile is the first rows of its two top faces.
    std::vector<std::uint32_t> rows(ROW_TILES * TILE_DATUMS);
    for (std::uint32_t& value : rows) {
        value = START_ROW_UNIT * (1 + below(EXACT_INTEGERS / START_ROW_UNIT - 1));
    }

    // The reference, as the kernel runs: product n takes tile n mod IN0_POOL of in0 and tile n mod IN1_POOL of its K
    // step's in1 tiles; pass p's tiles start from the first rows of the tiles 2 (p - 1) and 2 (p - 1) + 1 of the
    // rows; a pass's tiles go to the output in the reverse of their order in DST.
    std::uint32_t out_tiles = 0;
    for (const std::uint32_t tiles : tc.pass_tiles) {
        out_tiles += tiles;
    }
    std::vector<std::uint32_t> golden(out_tiles * TILE_DATUMS);
    std::vector<std::string> names(out_tiles);
    std::uint32_t product = 0;
    std::uint32_t out_tile = 0;
    for (std::uint32_t p = 0; p < tc.pass_tiles.size(); ++p) {
        const std::uint32_t tiles = tc.pass_tiles[p];
        for (std::uint32_t q = 0; q < tiles; ++q) {
            const std::uint32_t tile = out_tile + tiles - 1 - q;
            names[tile] = "pass " + std::to_string(p) + " tile " + std::to_string(q);
            std::uint32_t* const sums = golden.data() + tile * TILE_DATUMS;
            if (p != 0) {
                const std::uint32_t row_tile = (2 * (p - 1) + start_row(q)) % ROW_TILES;
                for (std::uint32_t row = 0; row < TILE; ++row) {
                    for (std::uint32_t col = 0; col < TILE; ++col) {
                        sums[tile_index(row, col)] = rows[row_tile * TILE_DATUMS + tile_index(0, col)];
                    }
                }
            }
        }
        for (std::uint32_t k = 0; k < tc.kt_dim; ++k) {
            for (std::uint32_t q = 0; q < tiles; ++q, ++product) {
                std::uint32_t* const sums = golden.data() + (out_tile + tiles - 1 - q) * TILE_DATUMS;
                const std::uint32_t* const in0_ones = one_at.data() + (product % IN0_POOL) * TILE;
                const std::uint32_t* const in1_tile = in1.data() + (k * IN1_POOL + product % IN1_POOL) * TILE_DATUMS;
                for (std::uint32_t row = 0; row < TILE; ++row) {
                    for (std::uint32_t col = 0; col < TILE; ++col) {
                        sums[tile_index(row, col)] += in1_tile[tile_index(in0_ones[row], col)];
                    }
                }
            }
        }
        out_tile += tiles;
    }
    ASSERT_LT(*std::max_element(golden.begin(), golden.end()), EXACT_INTEGERS) << "a sum is not exact in bf16";

    const std::vector<std::uint32_t> result = single_node_dfb::run(
        mesh_device,
        {.name = "dest_tile_chain",
         .inputs =
             {{.data = pack_values(in0),
               .format = tt::DataFormat::Float16_b,
               .num_tiles = IN0_POOL,
               .accessor = "in0",
               .num_entries = IN0_POOL},
              {.data = pack_values(in1),
               .format = tt::DataFormat::Float16_b,
               .num_tiles = in1_tiles,
               .accessor = "in1",
               .num_entries = in1_tiles},
              {.data = pack_values(rows),
               .format = tt::DataFormat::Float16_b,
               .num_tiles = ROW_TILES,
               .accessor = "rows",
               .num_entries = ROW_TILES}},
         // (the entry behind the output's tiles is the pack thread's scratch row, which is never pushed)
         .output =
             {.format = tt::DataFormat::Float16_b,
              .num_tiles = out_tiles,
              .accessor = "out",
              .num_entries = out_tiles + 1},
         .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/dest_tile_chain_quasar.cpp",
         .compile_time_args =
             {{"kt_dim", tc.kt_dim},
              {"first_tile", tc.first_tile},
              {"shared_tiles", tc.shared_tiles},
              {"in0_pool", IN0_POOL},
              {"in1_pool", IN1_POOL},
              {"row_tiles", ROW_TILES}},
         .compile_time_array_args = {{"pass_tiles", tc.pass_tiles}},
         // (the kernel's SFPU thread consumes the rows, in place of its unpack thread)
         .hw_config = ComputeHardwareConfig{
             .fpu_math_fidelity = MathFidelity::LoFi,
             .config_2xx = ComputeHardwareConfig::Compute2XXConfig{
                 .sfpu_pipeline_consumed_dfbs = {single_node_dfb::input_dfb_name(ROWS_INPUT)}}}});

    const std::vector<std::uint32_t> expected = pack_values(golden);
    ASSERT_EQ(result.size(), expected.size());
    std::vector<std::string> wrong;
    wrong.reserve(out_tiles);
    for (std::uint32_t tile = 0; tile < out_tiles; ++tile) {
        const auto first = result.begin() + tile * TILE_WORDS;
        if (!std::equal(first, first + TILE_WORDS, expected.begin() + tile * TILE_WORDS)) {
            wrong.push_back(names[tile]);
        }
    }
    const std::size_t named = std::min<std::size_t>(wrong.size(), MAX_TILES_NAMED);
    ASSERT_TRUE(wrong.empty()) << wrong.size() << " of " << out_tiles
                               << " output tiles differ from the host's sums: " << list_of(wrong, named)
                               << (wrong.size() > named ? ", ..." : "");
}
}  // namespace dest_tile_chain_test
}  // namespace

// First a case in which the math thread is back at a section while tiles packed from it still wait for their start
// values: a full section handed over with one unit, a pass of two tiles on the other section, the full section again.
// Products that do not wait for their section (dest_tile_chain_acquire) show there as wrong sums. The other cases
// are ordered so that the first failure localises: one chained pass with a unit a pass (the SFPU thread writes a
// section that nothing was packed from); three passes with a unit a tile and one unit for the last two (it writes
// tiles that the packer has read); passes that shrink (units taken for tiles that get no start value); passes that
// shrink and grow (tiles written with no unit to take beside tiles with one); four passes on both sections full, one
// unit for the last four tiles of each; a unit a pass on full sections; sections taken from their sixth tile on, up
// to the last tile of DST, with one K step.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarDestTileChain) {
    const std::vector<dest_tile_chain_test::DestTileChainCase> cases = {
        {.pass_tiles = {8, 2, 8}, .kt_dim = 1, .first_tile = 0, .shared_tiles = 8},
        {.pass_tiles = {2, 2}, .kt_dim = 1, .first_tile = 0, .shared_tiles = 2},
        {.pass_tiles = {4, 4, 4}, .kt_dim = 2, .first_tile = 0, .shared_tiles = 2},
        {.pass_tiles = {8, 6, 4, 2}, .kt_dim = 2, .first_tile = 0, .shared_tiles = 4},
        {.pass_tiles = {8, 6, 4, 2, 6, 8, 3}, .kt_dim = 2, .first_tile = 0, .shared_tiles = 4},
        {.pass_tiles = {8, 8, 8, 8}, .kt_dim = 2, .first_tile = 0, .shared_tiles = 4},
        {.pass_tiles = {8, 8, 8}, .kt_dim = 2, .first_tile = 0, .shared_tiles = 8},
        {.pass_tiles = {3, 3, 3, 3}, .kt_dim = 1, .first_tile = 5, .shared_tiles = 2},
    };
    std::uint32_t seed = 1;
    for (const auto& tc : cases) {
        ASSERT_NO_FATAL_FAILURE(dest_tile_chain_test::run_dest_tile_chain(*this->devices_.at(0), tc, seed++));
    }
}
