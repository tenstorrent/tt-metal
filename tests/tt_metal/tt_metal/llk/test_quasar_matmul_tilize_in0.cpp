// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The experimental compute API matmul_tilize_in0.h (with unpack_wait_stream.h and pack_relu_drained.h) on Quasar:
// a matmul whose in0 streams into its DFB row-major and is tilized by the unpacker, against the matmul of the same
// bf16 values on the host, with the packer's ReLU on for every other section (see matmul_tilize_in0_quasar.cpp).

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
    std::uint32_t walk;  // 0 block, 1 serpentine, 2 serpentine with Z loads
};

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
    const std::uint32_t section_rows = tc.walk == 0 ? 1 : 2;  // tile-rows a section
    log_info(
        tt::LogTest,
        "matmul_tilize_in0 rt_dim={} ct_dim={} kt_dim={} walk={}",
        tc.rt_dim,
        tc.ct_dim,
        tc.kt_dim,
        tc.walk);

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
        if ((i / TILE / section_rows) % 2 == 1) {  // the odd sections: the packer's ReLU
            for (std::uint32_t j = 0; j < n; ++j) {
                golden[i * n + j] = std::max(golden[i * n + j], 0.0f);
            }
        }
    }

    // in0 streams row-major in tile-sized entries, kt of them a tile-row. Its ring holds 3 tile-rows for walks 0
    // and 1, so sections run across the ring's end (mm_tilize_in0_next_row wraps), and two sections for walk 2,
    // whose Z steps need a section's two tile-rows contiguous.
    const std::uint32_t in0_entries = (tc.walk == 2 ? 4 : 3) * tc.kt_dim;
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
              .num_entries = 2 * section_rows * tc.ct_dim},
         .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_tilize_in0_quasar.cpp",
         .compile_time_args = {
             {"rt_dim", tc.rt_dim}, {"ct_dim", tc.ct_dim}, {"kt_dim", tc.kt_dim}, {"walk", tc.walk}}});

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
}  // namespace

// Ordered so the first failure localises: one tile through the block form, then K accumulation and a [1, ct] block,
// then the serpentine (both source releases, the ring wrap), then the Z-counter loads.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarMatmulTilizeIn0) {
    const std::vector<MatmulTilizeIn0Case> cases = {
        {.rt_dim = 1, .ct_dim = 1, .kt_dim = 1, .walk = 0},
        {.rt_dim = 3, .ct_dim = 3, .kt_dim = 2, .walk = 0},
        {.rt_dim = 2, .ct_dim = 1, .kt_dim = 1, .walk = 1},
        {.rt_dim = 4, .ct_dim = 3, .kt_dim = 3, .walk = 1},
        {.rt_dim = 4, .ct_dim = 4, .kt_dim = 2, .walk = 2},
        {.rt_dim = 2, .ct_dim = 1, .kt_dim = 3, .walk = 2},
    };
    for (const auto& tc : cases) {
        run_matmul_tilize_in0(*this->devices_.at(0), tc);
    }
}
