// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The experimental compute API matmul_tilize_in0.h (with unpack_wait_stream.h and pack_relu_drained.h) on Quasar:
// a matmul whose in0 streams into its DFB row-major and is tilized by the unpacker, against the matmul of the same
// bf16 values on the host, with the packer's ReLU on for every other section (see matmul_tilize_in0_quasar.cpp), and
// the same matmul added onto a broadcast row (mm_tilize_in0_bcast_row, see matmul_tilize_in0_bcast_row_quasar.cpp).

#include "llk_device_fixture.hpp"
#include "single_node_dfb_program.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-logger/tt-logger.hpp>

#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/float8_utils.hpp"

using namespace tt;
using namespace tt::tt_metal;

namespace {
constexpr std::uint32_t TILE = 32;
constexpr std::uint32_t FACE = 16;

struct MatmulTilizeIn0Case {
    std::uint32_t rt_dim;
    std::uint32_t ct_dim;
    std::uint32_t kt_dim;
};

constexpr std::uint32_t SECTION_ROWS = 2;  // tile-rows a section of the kernel's serpentine

// A rows x cols row-major matrix in the order its tiles stream: tiles row-major, each tile as its four 16x16 faces
// (top-left, top-right, bottom-left, bottom-right), each face row-major.
template <typename T>
std::vector<T> to_tiles(const std::vector<T>& m, std::uint32_t rows, std::uint32_t cols) {
    std::vector<T> tiled;
    tiled.reserve(m.size());
    for (std::uint32_t tr = 0; tr < rows / TILE; ++tr) {
        for (std::uint32_t tc = 0; tc < cols / TILE; ++tc) {
            for (std::uint32_t face = 0; face < 4; ++face) {
                for (std::uint32_t r = 0; r < FACE; ++r) {
                    for (std::uint32_t c = 0; c < FACE; ++c) {
                        const std::uint32_t row = tr * TILE + (face / 2) * FACE + r;
                        const std::uint32_t col = tc * TILE + (face % 2) * FACE + c;
                        tiled.push_back(m[row * cols + col]);
                    }
                }
            }
        }
    }
    return tiled;
}

void run_matmul_tilize_in0(distributed::MeshDevice& mesh_device, const MatmulTilizeIn0Case& tc) {
    namespace single_node_dfb = tt::tt_metal::unit_tests::llk::single_node_dfb;
    const std::uint32_t m = tc.rt_dim * TILE;
    const std::uint32_t k = tc.kt_dim * TILE;
    const std::uint32_t n = tc.ct_dim * TILE;
    log_info(tt::LogTest, "matmul_tilize_in0 rt_dim={} ct_dim={} kt_dim={}", tc.rt_dim, tc.ct_dim, tc.kt_dim);

    // Values in [-1, 1).
    const std::vector<bfloat16> a = create_random_vector_of_bfloat16_native(m * k * sizeof(bfloat16), 2.0f, 7, -1.0f);
    const std::vector<bfloat16> b = create_random_vector_of_bfloat16_native(k * n * sizeof(bfloat16), 2.0f, 11, -1.0f);

    std::vector<float> golden(m * n, 0.0f);
    for (std::uint32_t i = 0; i < m; ++i) {
        for (std::uint32_t kk = 0; kk < k; ++kk) {
            const float av = static_cast<float>(a[i * k + kk]);
            for (std::uint32_t j = 0; j < n; ++j) {
                golden[i * n + j] += av * static_cast<float>(b[kk * n + j]);
            }
        }
    }
    for (std::uint32_t i = 0; i < m; ++i) {
        if ((i / TILE / SECTION_ROWS) % 2 == 1) {  // the odd sections: the packer's ReLU
            for (std::uint32_t j = 0; j < n; ++j) {
                golden[i * n + j] = std::max(golden[i * n + j], 0.0f);
            }
        }
    }

    // in0 streams row-major in tile-sized entries, kt of them a tile-row. Its ring holds 3 tile-rows, so sections run
    // across the ring's end (mm_tilize_in0_next_row wraps).
    const std::uint32_t in0_entries = 3 * tc.kt_dim;
    std::vector<std::uint32_t> result = single_node_dfb::run(
        mesh_device,
        {.name = "matmul_tilize_in0",
         .inputs =
             {{.data = pack_bfloat16_vec_into_uint32_vec(a),
               .format = tt::DataFormat::Float16_b,
               .num_tiles = tc.rt_dim * tc.kt_dim,
               .accessor = "in0",
               .num_entries = in0_entries},
              {.data = pack_bfloat16_vec_into_uint32_vec(to_tiles(b, k, n)),
               .format = tt::DataFormat::Float16_b,
               .num_tiles = tc.kt_dim * tc.ct_dim,
               .accessor = "in1",
               .num_entries = tc.kt_dim * tc.ct_dim}},
         .output =
             {.format = tt::DataFormat::Float16_b,
              .num_tiles = tc.rt_dim * tc.ct_dim,
              .accessor = "out",
              .num_entries = 2 * SECTION_ROWS * tc.ct_dim},
         .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_tilize_in0_quasar.cpp",
         .compile_time_args = {{"rt_dim", tc.rt_dim}, {"ct_dim", tc.ct_dim}, {"kt_dim", tc.kt_dim}}});

    const std::vector<float> got = tt::test_utils::bf16_to_floats(result);
    const std::vector<float> expected = to_tiles(golden, m, n);
    // A 16-bit Dest accumulates over kt_dim * 32 products, so the error grows with K; the PCC catches misplaced tiles.
    const float rtol = 0.05f;
    const float atol = tc.kt_dim > 1 ? 0.4f : 0.2f;
    bool pass = tt::test_utils::is_close_vectors<float>(
        got, expected, [&](float x, float y) { return tt::test_utils::is_close(x, y, rtol, atol); });
    pass &= tt::test_utils::check_pcc(got, expected, /*min_pcc=*/0.99);
    ASSERT_TRUE(pass);
}

// out = row + in0 x in1: every accumulator starts from the first row of its column's tile of a third buffer, copied
// down its 32 rows by mm_tilize_in0_bcast_row under the matmul's set-up. The buffer's other rows have the other sign,
// and its tiles lie in reverse column order, so a copy of another row, of another tile or into another accumulator
// shows.
void run_matmul_tilize_in0_bcast_row(
    distributed::MeshDevice& mesh_device, const MatmulTilizeIn0Case& tc, bool enable_32_bit_dest) {
    namespace single_node_dfb = tt::tt_metal::unit_tests::llk::single_node_dfb;
    const std::uint32_t m = tc.rt_dim * TILE;
    const std::uint32_t k = tc.kt_dim * TILE;
    const std::uint32_t n = tc.ct_dim * TILE;
    log_info(
        tt::LogTest,
        "matmul_tilize_in0 bcast_row rt_dim={} ct_dim={} kt_dim={} 32-bit dest={}",
        tc.rt_dim,
        tc.ct_dim,
        tc.kt_dim,
        enable_32_bit_dest);

    // Products of values in [-1, 1); the rows in [2, 6): the broadcast row positive, the tile's other rows negative.
    const std::vector<bfloat16> a = create_random_vector_of_bfloat16_native(m * k * sizeof(bfloat16), 2.0f, 7, -1.0f);
    const std::vector<bfloat16> b = create_random_vector_of_bfloat16_native(k * n * sizeof(bfloat16), 2.0f, 11, -1.0f);
    std::vector<bfloat16> rows = create_random_vector_of_bfloat16_native(TILE * n * sizeof(bfloat16), 4.0f, 13, 2.0f);
    for (std::uint32_t i = n; i < TILE * n; ++i) {
        rows[i] = bfloat16(-static_cast<float>(rows[i]));
    }

    std::vector<float> golden(m * n, 0.0f);
    for (std::uint32_t i = 0; i < m; ++i) {
        for (std::uint32_t j = 0; j < n; ++j) {
            // output column tile c takes the buffer's tile ct_dim - 1 - c
            const std::uint32_t row_tile = tc.ct_dim - 1 - j / TILE;
            golden[i * n + j] = static_cast<float>(rows[row_tile * TILE + j % TILE]);
        }
        for (std::uint32_t kk = 0; kk < k; ++kk) {
            const float av = static_cast<float>(a[i * k + kk]);
            for (std::uint32_t j = 0; j < n; ++j) {
                golden[i * n + j] += av * static_cast<float>(b[kk * n + j]);
            }
        }
    }

    const std::uint32_t in0_entries = 3 * tc.kt_dim;  // 3 tile-rows: the sections run across the ring's end
    std::vector<std::uint32_t> result = single_node_dfb::run(
        mesh_device,
        {.name = "matmul_tilize_in0_bcast_row",
         .inputs =
             {{.data = pack_bfloat16_vec_into_uint32_vec(a),
               .format = tt::DataFormat::Float16_b,
               .num_tiles = tc.rt_dim * tc.kt_dim,
               .accessor = "in0",
               .num_entries = in0_entries},
              {.data = pack_bfloat16_vec_into_uint32_vec(to_tiles(b, k, n)),
               .format = tt::DataFormat::Float16_b,
               .num_tiles = tc.kt_dim * tc.ct_dim,
               .accessor = "in1",
               .num_entries = tc.kt_dim * tc.ct_dim},
              {.data = pack_bfloat16_vec_into_uint32_vec(to_tiles(rows, TILE, n)),
               .format = tt::DataFormat::Float16_b,
               .num_tiles = tc.ct_dim,
               .accessor = "row",
               .num_entries = tc.ct_dim}},
         .output =
             {.format = tt::DataFormat::Float16_b,
              .num_tiles = tc.rt_dim * tc.ct_dim,
              .accessor = "out",
              .num_entries = 2 * SECTION_ROWS * tc.ct_dim},
         .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_tilize_in0_bcast_row_quasar.cpp",
         .compile_time_args = {{"rt_dim", tc.rt_dim}, {"ct_dim", tc.ct_dim}, {"kt_dim", tc.kt_dim}},
         .hw_config = ComputeHardwareConfig{.enable_32_bit_dest = enable_32_bit_dest}});

    const std::vector<float> got = tt::test_utils::bf16_to_floats(result);
    const std::vector<float> expected = to_tiles(golden, m, n);
    // The tolerances of the matmul alone (run_matmul_tilize_in0): the row is a copy and adds no error of its own, and
    // a row missed, or taken from elsewhere in its tile, is off by 2 or more.
    const float rtol = 0.05f;
    const float atol = tc.kt_dim > 1 ? 0.4f : 0.2f;
    bool pass = tt::test_utils::is_close_vectors<float>(
        got, expected, [&](float x, float y) { return tt::test_utils::is_close(x, y, rtol, atol); });
    pass &= tt::test_utils::check_pcc(got, expected, /*min_pcc=*/0.99);
    ASSERT_TRUE(pass);
}
}  // namespace

// Ordered so the first failure localises: one section of one column (in0 releases only), then K accumulation, then
// both source releases with the ring wrap (the second section starts at the ring's last tile-row), then three
// sections (the packer's ReLU off, on, off).
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarMatmulTilizeIn0) {
    const std::vector<MatmulTilizeIn0Case> cases = {
        {.rt_dim = 2, .ct_dim = 1, .kt_dim = 1},
        {.rt_dim = 2, .ct_dim = 1, .kt_dim = 3},
        {.rt_dim = 4, .ct_dim = 3, .kt_dim = 3},
        {.rt_dim = 6, .ct_dim = 4, .kt_dim = 2},
    };
    for (const auto& tc : cases) {
        run_matmul_tilize_in0(*this->devices_.at(0), tc);
    }
}

// The row broadcast under the matmul's set-up, on both DEST widths. A 16-bit DEST holds 8 accumulators a section
// (ct_dim up to 4), a 32-bit one 4 (ct_dim up to 2). One column first, then several columns over two sections: the
// second section's broadcast follows products with no init in between.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarMatmulTilizeIn0BcastRow) {
    const std::vector<MatmulTilizeIn0Case> cases_16_bit_dest = {
        {.rt_dim = 2, .ct_dim = 1, .kt_dim = 1},
        {.rt_dim = 4, .ct_dim = 3, .kt_dim = 2},
        {.rt_dim = 4, .ct_dim = 4, .kt_dim = 2},
    };
    for (const auto& tc : cases_16_bit_dest) {
        run_matmul_tilize_in0_bcast_row(*this->devices_.at(0), tc, /*enable_32_bit_dest=*/false);
    }
    const std::vector<MatmulTilizeIn0Case> cases_32_bit_dest = {
        {.rt_dim = 2, .ct_dim = 1, .kt_dim = 1},
        {.rt_dim = 4, .ct_dim = 2, .kt_dim = 2},
    };
    for (const auto& tc : cases_32_bit_dest) {
        run_matmul_tilize_in0_bcast_row(*this->devices_.at(0), tc, /*enable_32_bit_dest=*/true);
    }
}
