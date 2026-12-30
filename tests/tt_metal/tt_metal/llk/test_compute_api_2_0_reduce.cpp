// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// 2.0 compute API reduce, Quasar2_0 and Blackhole2_0 (reduce_init / reduce_tile / reduce_block / reduce_uninit) with
// Float16_b L1 at 16-bit Dest: data in DFB in0, one scaler tile in DFB in1. Checked against a host float reference: the
// reduced column (ROW), row (COL) or element (SCALAR) of each output tile, zero elsewhere (the packer edge mask). Test
// names: <dim>_<pool>_<tile|block><tiles per output>, e.g. row_max_tile2. Quasar only: _fp32: 32-bit Dest and Float32
// output; _no_uninit: the kernel skips reduce_uninit, then copies and packs one more data tile, which must come out
// whole (the pack init clears the reduce edge mask).

#include <algorithm>
#include <cmath>

#include "compute_api_2_0_test_common.hpp"

namespace tt::tt_metal {
namespace {

using namespace compute_api_2_0;

enum Pool : std::uint32_t { MAX, SUM, AVG };
enum Dim : std::uint32_t { ROW, COL, SCALAR };

struct ReduceCase {
    Dim dim;
    Pool pool;
    bool block;              // reduce_block (each tile to its own DST slot), else reduce_tile accumulating into DST 0
    std::uint32_t n;         // data tiles per output (tile), or per reduce_block call (block)
    std::uint32_t num_out;   // output tiles
    bool fp32 = false;       // 32-bit Dest, Float32 output
    bool no_uninit = false;  // no reduce_uninit; one extra data tile copied and packed after the reduce
};

std::string reduce_case_name(const ::testing::TestParamInfo<ReduceCase>& info) {
    const ReduceCase& c = info.param;
    static const char* dims[] = {"row", "col", "scalar"};
    static const char* pools[] = {"max", "sum", "avg"};
    return std::string(dims[c.dim]) + "_" + pools[c.pool] + (c.block ? "_block" : "_tile") + std::to_string(c.n) +
           (c.fp32 ? "_fp32" : "") + (c.no_uninit ? "_no_uninit" : "");
}

// Host reference: output tile o reduces data tiles [o * n, (o + 1) * n) (tile mode) or tile o alone (block mode).
std::vector<float> reduce_ref(const ReduceCase& c, const Tiles& in, float scaler) {
    const std::uint32_t per_out = c.block ? 1 : c.n;
    std::vector<float> want(c.num_out * TILE_ELEMS, 0.0f);
    for (std::uint32_t o = 0; o < c.num_out; ++o) {
        auto x = [&](std::uint32_t t, std::uint32_t r, std::uint32_t col) {
            return bf16_to_float(in[(o * per_out + t) * TILE_ELEMS + tile_elem(r, col)]);
        };
        float* w = &want[o * TILE_ELEMS];
        const std::uint32_t outer = c.dim == SCALAR ? 1 : TILE_DIM;
        for (std::uint32_t k = 0; k < outer; ++k) {
            float acc = c.pool == MAX ? -INFINITY : 0.0f;
            for (std::uint32_t t = 0; t < per_out; ++t) {
                for (std::uint32_t r = 0; r < TILE_DIM; ++r) {
                    for (std::uint32_t col = 0; col < TILE_DIM; ++col) {
                        const bool in_line = c.dim == SCALAR || (c.dim == ROW ? r == k : col == k);
                        if (!in_line) {
                            continue;
                        }
                        const float v = x(t, r, col);
                        acc = c.pool == MAX ? std::max(acc, v) : acc + v * scaler;
                    }
                }
            }
            std::size_t at = 0;  // SCALAR: element 0
            if (c.dim == ROW) {
                at = tile_elem(k, 0);
            } else if (c.dim != SCALAR) {
                at = tile_elem(0, k);
            }
            w[at] = acc;
        }
    }
    return want;
}

std::vector<ReduceCase> reduce_cases() {
    return {
        {ROW, MAX, false, 2, 2},  // SDPA row max
        {ROW, SUM, false, 2, 2},  // RMSNorm row sum
        {COL, MAX, false, 2, 2},  // ResNet max pool
        {COL, AVG, false, 2, 2},  // ResNet average pool
        {ROW, AVG, false, 1, 2},
        {COL, SUM, false, 1, 2},
        {SCALAR, MAX, false, 1, 2},
        {SCALAR, SUM, false, 1, 2},
        {ROW, MAX, true, 4, 8},
        {COL, AVG, true, 4, 8},
        {SCALAR, SUM, true, 4, 8},
    };
}

// Quasar only: a 32-bit Dest with Float32 output, and a reduce without reduce_uninit (the next pack init clears the
// edge mask through the Quasar packer-mode tracker).
std::vector<ReduceCase> quasar_reduce_cases() {
    std::vector<ReduceCase> cases = reduce_cases();
    cases.push_back({ROW, MAX, false, 2, 2, /*fp32=*/true});
    cases.push_back({ROW, SUM, false, 1, 2, /*fp32=*/false, /*no_uninit=*/true});
    return cases;
}

void run_reduce_case(distributed::MeshDevice& device, const ReduceCase& c) {
    const float scaler = c.pool == AVG ? 1.0f / TILE_DIM : 1.0f;
    ProgramIo io;
    io.compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/reduce_compute_api_2_0.cpp";
    io.ct_args = {
        {"pool", c.pool},
        {"dim", c.dim},
        {"num_out", c.num_out},
        {"tiles_per_out", c.n},
        {"block", c.block},
        {"tail", c.no_uninit}};
    const std::uint32_t tail = c.no_uninit ? 1 : 0;  // extra data tile, copied to one extra output tile
    const std::uint32_t in_tiles = c.block ? c.num_out : c.num_out * c.n;
    io.inputs.push_back(random_tiles(in_tiles + tail, 7 * c.dim + c.pool + (c.block ? 50 : 0)));
    io.inputs.push_back(Tiles(TILE_ELEMS, float_to_bf16(scaler)));
    io.out_tiles = {c.num_out + tail};
    io.in_depth = {2 * c.n, 1};
    io.out_depth = {2 * (c.block ? c.n : 1)};
    if (c.fp32) {
        io.fp32_dest = true;
        io.fp32_l1 = true;  // Float32 output DFB; in_formats keep the inputs Float16_b
        io.in_formats = {tt::DataFormat::Float16_b, tt::DataFormat::Float16_b};
    }
    const std::vector<Tiles> outs = run_program(device, io);
    Tiles got = outs[0];
    if (c.fp32) {  // Float32 out, (lo, hi) halves per element: the high half is the value truncated to bf16
        for (std::size_t i = 0; i < got.size() / 2; ++i) {
            got[i] = got[2 * i + 1];
        }
        got.resize(got.size() / 2);
    }
    std::vector<float> want = reduce_ref(c, io.inputs[0], scaler);
    for (std::uint32_t i = 0; i < tail * TILE_ELEMS; ++i) {
        want.push_back(bf16_to_float(io.inputs[0][in_tiles * TILE_ELEMS + i]));
    }
    const bool scalar_sum = c.dim == SCALAR && c.pool != MAX;  // 1024 bf16 partial sums
    EXPECT_TRUE(tiles_close(got, want, scalar_sum ? 0.05f : 0.02f, scalar_sum ? 0.5f : 0.08f));
}

class Quasar2_0Reduce : public LLKQuasarMeshDeviceSingleCardFixture,
                        public ::testing::WithParamInterface<ReduceCase> {};

TEST_P(Quasar2_0Reduce, Run) { run_reduce_case(*this->devices_.at(0), GetParam()); }

INSTANTIATE_TEST_SUITE_P(Quasar2_0, Quasar2_0Reduce, ::testing::ValuesIn(quasar_reduce_cases()), reduce_case_name);

class Blackhole2_0Reduce : public LLKBlackholeSingleCardFixture, public ::testing::WithParamInterface<ReduceCase> {};

TEST_P(Blackhole2_0Reduce, Run) { run_reduce_case(*this->devices_.at(0), GetParam()); }

INSTANTIATE_TEST_SUITE_P(Blackhole2_0, Blackhole2_0Reduce, ::testing::ValuesIn(reduce_cases()), reduce_case_name);

}  // namespace
}  // namespace tt::tt_metal
