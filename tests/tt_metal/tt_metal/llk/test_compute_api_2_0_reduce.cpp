// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// 2.0 compute API reduce, Quasar2_0 and Blackhole2_0 (reduce_init / reduce_tile / reduce_block / reduce_uninit) with
// Float16_b L1 at 16-bit Dest: data in DFB in0, one scaler tile in DFB in1. Checked against a host float reference: the
// reduced column (ROW), row (COL) or element (SCALAR) of each output tile, zero elsewhere (the packer edge mask). Test
// names: <dim>_<pool>_<tile|block><tiles per output>, e.g. row_max_tile2. Quasar only: _tilize<block>: the column
// reduce with tilize-on-unpack (reduce_tilize_init / _block) of row-major data, <block> tiles per row, and
// _then_copy: a plain copy of one more tile after it; _fp32: 32-bit Dest and Float32
// output; _no_uninit: the kernel skips reduce_uninit, then copies and packs one more data tile, which must come out
// whole (the pack init clears the reduce edge mask); _mxint8 / _mxfp8p / _mxfp8r / _mxint2 / _f32in: the data's L1
// format (scaler Float16_b for MX data, Float32 for Float32 data); _mxout: the output is packed in the data's MX
// format; _dense: dense_tiles (reduce_init or reduce_tilize_init) with 1x32 output tiles, each holding
// the reduced row.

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
    bool fp32 = false;       // 32-bit Dest, Float32 output (unless mx_out)
    bool no_uninit = false;  // no reduce_uninit; one extra data tile copied and packed after the reduce
    tt::DataFormat fmt = tt::DataFormat::Float16_b;  // data L1 format
    bool mx_out = false;                             // output packed in fmt (an MX format)
    bool dense = false;                              // dense_tiles: 1x32 output tiles (dim COL)
    bool tilize = false;                             // reduce_tilize of row-major data, n tiles per row (dim COL)
    bool relu_before = false;                        // a pack init with the packer ReLU runs before reduce_init
};

std::string reduce_case_name(const ::testing::TestParamInfo<ReduceCase>& info) {
    const ReduceCase& c = info.param;
    static const char* dims[] = {"row", "col", "scalar"};
    static const char* pools[] = {"max", "sum", "avg"};
    const char* form = c.block ? "_block" : "_tile";
    const char* after = "";
    if (c.tilize) {
        form = "_tilize";
    }
    if (c.no_uninit) {
        after = c.tilize ? "_then_copy" : "_no_uninit";
    }
    return std::string(dims[c.dim]) + "_" + pools[c.pool] + form + std::to_string(c.n) + (c.fp32 ? "_fp32" : "") +
           after + fmt_suffix(c.fmt) + (c.mx_out ? "_mxout" : "") + (c.dense ? "_dense" : "") +
           (c.relu_before ? "_after_relu" : "");
}

// Host reference: output tile o reduces data tiles [o * n, (o + 1) * n) (tile mode) or tile o alone (block mode).
std::vector<float> reduce_ref(const ReduceCase& c, const std::vector<float>& in, float scaler) {
    const std::uint32_t per_out = c.block ? 1 : c.n;
    std::vector<float> want(c.num_out * TILE_ELEMS, 0.0f);
    for (std::uint32_t o = 0; o < c.num_out; ++o) {
        auto x = [&](std::uint32_t t, std::uint32_t r, std::uint32_t col) {
            return in[(o * per_out + t) * TILE_ELEMS + tile_elem(r, col)];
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
        // Negative row sums must survive: reduce_init leaves no packer ReLU of an earlier pack init behind.
        {.dim = ROW, .pool = SUM, .block = false, .n = 1, .num_out = 2, .relu_before = true},
    };
}

// reduce_tilize: every in0 entry is `rows` row-major rows of n tiles;
// output tile t of an entry holds, in its row 0, the reduce of column tile t over those rows.
void run_reduce_tilize_case(distributed::MeshDevice& device, const ReduceCase& c) {
    const std::uint32_t rows = TILE_DIM, width = c.n * TILE_DIM, steps = c.num_out / c.n;
    const float scaler = c.pool == AVG ? 1.0f / rows : 1.0f;
    ProgramIo io;
    io.compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/reduce_compute_api_2_0.cpp";
    io.ct_args = {
        {"pool", c.pool},
        {"dim", c.dim},
        {"num_out", c.num_out},
        {"tiles_per_out", c.n},
        {"block", 2},
        {"tail", c.no_uninit},
        {"relu_before", c.relu_before}};
    const std::uint32_t tail = c.no_uninit ? TILE_ELEMS : 0;  // one more in0 entry (n = 1), copied to one more out tile
    const std::uint32_t elems = steps * rows * width + tail;
    Operand data = random_operand(c.fmt, (elems + TILE_ELEMS - 1) / TILE_ELEMS, 316 + 7 * c.pool + c.n);
    data.l1.resize(elems);
    if (c.pool == MAX) {  // all negative: a max that sees anything but the data or -inf (the fill) comes out wrong
        for (std::uint32_t i = 0; i < elems; ++i) {
            data.l1[i] |= 0x8000;
            data.vals[i] = -std::fabs(data.vals[i]);
        }
    }
    io.inputs = {data.l1, Tiles(c.n * TILE_ELEMS, float_to_bf16(scaler))};
    io.entry_tiles = c.n;  // one row-major block, one scaler entry and one packed block per step
    io.in_depth = {2, 1};
    io.out_depth = {2};
    io.out_tiles = {c.num_out + tail / TILE_ELEMS};
    const std::uint32_t out_elems = c.dense ? TILE_DIM : TILE_ELEMS;  // dense: 1x32 output tiles (no tail then)
    if (c.dense) {
        io.out_tile_rows = 1;
    }
    const Tiles got = run_program(device, io)[0];
    ASSERT_EQ(got.size(), c.num_out * out_elems + tail);
    for (std::uint32_t i = 0; i < tail; ++i) {  // the copied tile, bit for bit
        ASSERT_EQ(got[c.num_out * TILE_ELEMS + i], data.l1[elems - tail + i]) << "copied tile, element " << i;
    }
    for (std::uint32_t o = 0; o < c.num_out; ++o) {
        for (std::uint32_t col = 0; col < TILE_DIM; ++col) {
            float want = c.pool == MAX ? -INFINITY : 0.0f;
            for (std::uint32_t r = 0; r < rows; ++r) {
                const float v = data.vals[(o / c.n) * rows * width + r * width + (o % c.n) * TILE_DIM + col];
                want = c.pool == MAX ? std::max(want, v) : want + v * scaler;
            }
            const float g = bf16_to_float(got[o * out_elems + (c.dense ? col : tile_elem(0, col))]);
            ASSERT_NEAR(g, want, 0.08f + 0.02f * std::fabs(want)) << "output tile " << o << " column " << col;
        }
    }
}

// Quasar only: a 32-bit Dest with Float32 output, a reduce without reduce_uninit (the next pack init clears the
// edge mask through the Quasar packer-mode tracker), and MX / Float32 data (what the legacy Quasar reduce takes): MX
// data packed back to MX (16-bit and 32-bit Dest), MX data against a Float16_b scaler on the swapped-operand path (row
// SUM), Float32 data at a 16-bit and at a 32-bit Dest.
std::vector<ReduceCase> quasar_reduce_cases() {
    constexpr tt::DataFormat MXINT8 = tt::DataFormat::MxInt8, MXFP8P = tt::DataFormat::MxFp8P,
                             MXFP8R = tt::DataFormat::MxFp8R, F32 = tt::DataFormat::Float32;
    std::vector<ReduceCase> cases = reduce_cases();
    cases.push_back({.dim = COL, .pool = MAX, .n = 1, .num_out = 2, .tilize = true});  // pool: max over sticks
    cases.push_back({.dim = COL, .pool = AVG, .n = 2, .num_out = 4, .tilize = true});
    cases.push_back({.dim = COL, .pool = AVG, .n = 2, .num_out = 4, .dense = true, .tilize = true});      // 1x32 out
    cases.push_back({.dim = COL, .pool = MAX, .n = 1, .num_out = 2, .no_uninit = true, .tilize = true});  // then a copy
    cases.push_back({ROW, MAX, false, 2, 2, /*fp32=*/true});
    cases.push_back({ROW, SUM, false, 1, 2, /*fp32=*/false, /*no_uninit=*/true});
    cases.push_back({COL, MAX, false, 2, 2, false, false, MXINT8, /*mx_out=*/true});
    cases.push_back({COL, MAX, false, 2, 2, false, false, tt::DataFormat::MxFp6R, /*mx_out=*/true});
    cases.push_back({COL, SUM, false, 1, 2, /*fp32=*/true, false, MXFP8P, /*mx_out=*/true});
    cases.push_back({ROW, SUM, false, 1, 2, false, false, MXFP8R});
    cases.push_back({COL, MAX, false, 1, 2, false, false, tt::DataFormat::MxInt2});
    cases.push_back({COL, AVG, false, 2, 2, false, false, F32});
    cases.push_back({ROW, SUM, false, 1, 2, /*fp32=*/true, false, F32});
    cases.push_back({.dim = COL, .pool = MAX, .block = false, .n = 2, .num_out = 2, .dense = true});
    return cases;
}

void run_reduce_case(distributed::MeshDevice& device, const ReduceCase& c) {
    if (c.tilize) {
        run_reduce_tilize_case(device, c);
        return;
    }
    const float scaler = c.pool == AVG ? 1.0f / TILE_DIM : 1.0f;
    ProgramIo io;
    io.compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/reduce_compute_api_2_0.cpp";
    io.ct_args = {
        {"pool", c.pool},
        {"dim", c.dim},
        {"num_out", c.num_out},
        {"tiles_per_out", c.n},
        {"block", c.block},
        {"tail", c.no_uninit},
        {"relu_before", c.relu_before}};
    const std::uint32_t tail = c.no_uninit ? 1 : 0;  // extra data tile, copied to one extra output tile
    const std::uint32_t in_tiles = c.block ? c.num_out : c.num_out * c.n;
    const bool f32 = c.fmt == tt::DataFormat::Float32;
    const Operand data = random_operand(c.fmt, in_tiles + tail, 7 * c.dim + c.pool + (c.block ? 50 : 0));
    io.inputs.push_back(data.l1);
    if (f32) {  // Float32 scaler: (lo, hi) halves per element
        std::uint32_t bits = 0;
        std::memcpy(&bits, &scaler, 4);
        Tiles s;
        for (std::uint32_t i = 0; i < TILE_ELEMS; ++i) {
            s.push_back(bits & 0xFFFF);
            s.push_back(bits >> 16);
        }
        io.inputs.push_back(s);
    } else {
        io.inputs.push_back(Tiles(TILE_ELEMS, float_to_bf16(scaler)));
    }
    io.out_tiles = {c.num_out + tail};
    io.in_depth = {2 * c.n, 1};
    io.out_depth = {2 * (c.block ? c.n : 1)};
    if (c.fp32 || c.fmt != tt::DataFormat::Float16_b) {
        io.in_formats = {c.fmt, f32 ? c.fmt : tt::DataFormat::Float16_b};
    }
    if (c.fp32) {
        io.fp32_dest = true;
        io.fp32_l1 = !c.mx_out;  // Float32 output DFB; in_formats keep the inputs' formats
    }
    if (c.mx_out) {
        io.l1_format = c.fmt;  // the output DFB; in_formats keep the scaler Float16_b
    }
    if (c.dense) {
        io.out_tile_rows = 1;
    }
    const std::vector<Tiles> outs = run_program(device, io);
    Tiles got = outs[0];
    if (c.fp32 &&
        !c.mx_out) {  // Float32 out, (lo, hi) halves per element: the high half is the value truncated to bf16
        for (std::size_t i = 0; i < got.size() / 2; ++i) {
            got[i] = got[2 * i + 1];
        }
        got.resize(got.size() / 2);
    } else if (c.mx_out) {  // MX out: decode the tiles, then compare as bf16
        std::vector<std::uint32_t> words;
        for (std::size_t i = 0; i + 1 < got.size(); i += 2) {
            words.push_back(got[i] | (static_cast<std::uint32_t>(got[i + 1]) << 16));
        }
        got.clear();
        for (float v : tt::test_utils::mx_to_floats(c.fmt, words)) {
            got.push_back(float_to_bf16(v));
        }
    }
    std::vector<float> want = reduce_ref(c, data.vals, scaler);
    for (std::uint32_t i = 0; i < tail * TILE_ELEMS; ++i) {
        want.push_back(data.vals[in_tiles * TILE_ELEMS + i]);
    }
    if (c.dense) {  // 1x32 output tiles: row 0 of each reference tile
        std::vector<float> rows;
        for (std::uint32_t o = 0; o < c.num_out; ++o) {
            for (std::uint32_t col = 0; col < TILE_DIM; ++col) {
                rows.push_back(want[o * TILE_ELEMS + tile_elem(0, col)]);
            }
        }
        want = rows;
    }
    const bool scalar_sum = c.dim == SCALAR && c.pool != MAX;  // 1024 bf16 partial sums
    // An MX float output rounds the result to its mantissa: half a step is 1/8 of the value with 2 mantissa bits
    // (MxFp8P), 1/16 with 3 (MxFp6R). MxInt8 is off by at most one step of its block scale, which is inside the
    // absolute bound for inputs in [-1, 1).
    float rtol = scalar_sum ? 0.05f : 0.02f;
    if (c.mx_out && c.fmt == tt::DataFormat::MxFp8P) {
        rtol = 0.13f;
    } else if (c.mx_out && c.fmt == tt::DataFormat::MxFp6R) {
        rtol = 0.07f;
    }
    EXPECT_TRUE(tiles_close(got, want, rtol, scalar_sum ? 0.5f : 0.08f));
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
