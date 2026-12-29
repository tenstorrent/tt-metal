// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// 2.0 compute API eltwise binary (add / sub / mul) over the Dest-sync cases S1-S8 (Phase 1 matrix):
// SyncHalf/SyncFull x 16/32-bit Dest. S6 switches SrcA datacopy (copy_src_to_dest) <-> add mid-kernel. Checked per
// element against a host reference (rtol/atol 0.02); outputs start as a sentinel. Formats (S1 add and mul): both
// operands in MxFp8P / MxFp8R / Float32, at 16- and 32-bit Dest. S1 add Float32 -> Float32 at 32-bit Dest checks
// Tf32 Src precision (atol 2.5e-3; a bf16 Src misses it). _tile: S2 through the tile forms (add / sub / mul_tiles and
// pack_tile per tile).
// Test names: <S>_<op>_<sync>_<dest>[_<format>][_f32out][_tile].
// Quasar2_0 runs every case. Blackhole2_0 runs the SyncHalf cases and S2 at SyncFull (all three ops on S2 and S8, add
// on the rest), minus what Blackhole does not take: a second output (S7: a third data movement kernel on the core) and
// MX operands (bh_fpu_operand). Blackhole only: add_reuse_dest (S1 with Dest = copy of A, then
// add_reuse_dest_tiles<DEST_TO_SRCA>(B)), and four Float32 cases at a 32-bit Dest, where the buffer is Float32 on its
// way straight to Dest and Tf32 on its way into Src: S6 (the copies unpack to Dest, the adds unpack the same buffer
// into Src), add_reuse_dest with Dest as SrcA and as SrcB (B then comes through either unpacker), and _reconfig (S1 add
// with reconfig_data_format_srca / srcb of both operands between the init and the tiles). Also Blackhole only: S1 add
// with a Float32 output from a 16-bit Dest (_fp16b_f32out); the Quasar packer has no such conversion.

#include "compute_api_2_0_test_common.hpp"

namespace tt::tt_metal {
namespace {

using namespace compute_api_2_0;

struct BinaryCase {
    std::uint32_t s;   // sync case S1..S8
    std::uint32_t op;  // 0 add, 1 sub, 2 mul, 3 / 4 add with Dest reuse as SrcA / SrcB (Blackhole), 5 mul twice
    bool full_sync;
    bool fp32;
    tt::DataFormat fmt = tt::DataFormat::Float16_b;  // A and B L1 format
    bool f32_out = false;                            // Float32 output; tight tolerance at a 32-bit Dest
    bool tile = false;                               // the tile forms instead of the block forms
    bool reconfig = false;                           // Blackhole: reconfig both Src formats after the init
};

constexpr const char* OP_NAMES[] = {"add", "sub", "mul", "add_reuse_dest", "add_reuse_dest_srcb", "mul_twice"};
constexpr std::uint32_t KERNEL_OPS[] = {0, 1, 2, 9, 10, 14};  // op in eltwise_binary_compute_api_2_0.cpp

std::string binary_case_name(const ::testing::TestParamInfo<BinaryCase>& info) {
    const BinaryCase& c = info.param;
    return "S" + std::to_string(c.s) + "_" + (c.s == 6 ? "chain" : OP_NAMES[c.op]) + (c.full_sync ? "_full" : "_half") +
           (c.fp32 ? "_fp32" : "_fp16b") + fmt_suffix(c.fmt) + (c.f32_out ? "_f32out" : "") + (c.tile ? "_tile" : "") +
           (c.reconfig ? "_reconfig" : "");
}

std::vector<BinaryCase> binary_cases() {
    std::vector<BinaryCase> cases;
    for (bool full : {false, true}) {
        for (bool fp32 : {false, true}) {
            // No S1 on its own (S8 is S1 run twice), no S4 and S5 (they took the path of S3).
            for (std::uint32_t s : {2u, 3u, 6u, 7u, 8u}) {
                for (std::uint32_t op = 0; op < 3; ++op) {
                    if (s == 6 && op != 0) {
                        continue;  // S6 = SrcA datacopy <-> add
                    }
                    cases.push_back({s, op, full, fp32});
                }
            }
        }
    }
    for (bool fp32 : {false, true}) {
        for (auto f : {tt::DataFormat::MxFp8P, tt::DataFormat::MxFp8R, tt::DataFormat::Float32}) {
            cases.push_back({1, 0, false, fp32, f});
        }
        for (auto f : {tt::DataFormat::MxFp8P, tt::DataFormat::Float32}) {
            cases.push_back({1, 2, false, fp32, f});
        }
    }
    cases.push_back({1, 0, false, true, tt::DataFormat::Float32, true});
    cases.push_back({1, 0, false, false, tt::DataFormat::MxInt4});  // a narrower MX format through the binary init
    for (std::uint32_t op = 0; op < 3; ++op) {
        cases.push_back({.s = 2, .op = op, .full_sync = false, .fp32 = false, .tile = true});
    }
    // Two mul_tiles into one Dest tile in one section after a default mul_init: the products add up, as with the
    // legacy default.
    cases.push_back({1, 5, false, false});
    return cases;
}

// The cases Blackhole runs (see the header comment).
std::vector<BinaryCase> bh_binary_cases() {
    std::vector<BinaryCase> cases;
    for (const BinaryCase& c : binary_cases()) {
        if (c.s != 7 && bh_fpu_operand(c.fmt) && (!c.full_sync || c.s == 2) && (c.op == 0 || c.s <= 2 || c.s == 8)) {
            cases.push_back(c);
        }
    }
    cases.push_back({1, 3, false, false});
    constexpr tt::DataFormat F32 = tt::DataFormat::Float32;
    cases.push_back({6, 0, false, true, F32});
    cases.push_back({1, 3, false, true, F32});
    cases.push_back({1, 4, false, true, F32});
    cases.push_back({.s = 1, .op = 0, .full_sync = false, .fp32 = true, .fmt = F32, .reconfig = true});
    // A Float32 output from a 16-bit Dest: the Blackhole packer widens Float16_b. The Quasar packer has no such
    // conversion, and the Quasar pack inits refuse the output at compile time.
    cases.push_back({1, 0, false, false, tt::DataFormat::Float16_b, true});
    return cases;
}

float binary_ref(std::uint32_t op, float a, float b) {
    switch (op) {
        case 1: return a - b;
        case 2: return a * b;
        case 5: return 2 * a * b;
        default: return a + b;  // add, add with Dest reuse
    }
}

void run_binary_case(distributed::MeshDevice& device, const BinaryCase& c) {
    const std::uint32_t cap = dest_capacity(c.full_sync, c.fp32);
    std::uint32_t tps = 1, n = 32, mode = 0;
    switch (c.s) {
        case 2:
            tps = cap;
            n = 4 * cap;
            break;
        case 3:
            tps = 3;
            n = 33;
            break;
        case 6:
            tps = 2;
            n = 22;
            mode = 6;
            break;  // copy 3, add 5, copy 3 sections
        case 7:
            tps = 2;
            n = 32;
            mode = 7;
            break;       // A op B -> out0, B op A -> out1
        default: break;  // S1 (the format and Blackhole cases), S8 (S1 twice)
    }
    if (c.reconfig) {
        mode = 8;
    }
    const std::uint32_t b_tiles = mode == 6 ? 5 * tps : n;
    const std::uint32_t runs = c.s == 8 ? 2 : 1;
    for (std::uint32_t run = 0; run < runs; ++run) {
        ProgramIo io;
        io.compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_binary_compute_api_2_0.cpp";
        io.fp32_dest = c.fp32;
        io.full_sync = c.full_sync;
        io.ct_args = {
            {"num_tiles", n}, {"tiles_per_section", tps}, {"op", KERNEL_OPS[c.op]}, {"mode", mode}, {"tile", c.tile}};
        const Operand oa = random_operand(c.fmt, n, 1000 + 100 * c.s + 10 * run + c.op);
        const Operand ob = random_operand(c.fmt, b_tiles, 2000 + 100 * c.s + run);
        io.inputs = {oa.l1, ob.l1};
        if (c.fmt != tt::DataFormat::Float16_b || c.f32_out) {
            io.in_formats = {c.fmt, c.fmt};
        }
        io.fp32_l1 = c.f32_out;  // output DFB Float32; in_formats keep the inputs on the Src path
        io.in_depth = {2 * tps, 2 * tps};
        const std::vector<float>& a = oa.vals;
        const std::vector<float>& b = ob.vals;
        std::vector<std::vector<float>> want;
        auto elem = [&](const std::vector<float>& x, std::uint32_t i) { return x[i]; };
        if (mode == 6) {
            std::vector<float> w(n * TILE_ELEMS);
            const std::uint32_t lo = 3 * tps * TILE_ELEMS, hi = 8 * tps * TILE_ELEMS;
            for (std::uint32_t i = 0; i < w.size(); ++i) {
                w[i] = (i >= lo && i < hi) ? binary_ref(c.op, elem(a, i), elem(b, i - lo)) : elem(a, i);
            }
            want = {w};
        } else if (mode == 7) {
            const std::uint32_t half = n / 2 * TILE_ELEMS;
            std::vector<float> w0(half), w1(half);
            for (std::uint32_t i = 0; i < half; ++i) {
                w0[i] = binary_ref(c.op, elem(a, i), elem(b, i));
                w1[i] = binary_ref(c.op, elem(b, half + i), elem(a, half + i));
            }
            want = {w0, w1};
        } else {
            std::vector<float> w(n * TILE_ELEMS);
            for (std::uint32_t i = 0; i < w.size(); ++i) {
                w[i] = binary_ref(c.op, elem(a, i), elem(b, i));
            }
            want = {w};
        }
        for (const auto& w : want) {
            io.out_tiles.push_back(w.size() / TILE_ELEMS);
            io.out_depth.push_back(2 * tps);
        }
        const std::vector<Tiles> outs = run_program(device, io);
        if (c.f32_out) {
            // Float32 out: (lo, hi) halves. Tf32 inputs in [-1, 1) are off by < 2^-10 each; bf16 by up to 2^-7.
            const Tiles& got = outs[0];
            ASSERT_EQ(got.size(), 2 * want[0].size());
            for (std::size_t i = 0; i < want[0].size(); ++i) {
                const std::uint32_t w = got[2 * i] | (std::uint32_t{got[2 * i + 1]} << 16);
                float g = 0;
                std::memcpy(&g, &w, 4);
                ASSERT_NEAR(g, want[0][i], c.fp32 ? 2.5e-3f : 0.02f) << "elem " << i;
            }
            continue;
        }
        for (std::size_t p = 0; p < want.size(); ++p) {
            EXPECT_TRUE(tiles_close(outs[p], want[p], 0.02f, 0.02f)) << "run " << run << " output " << p;
        }
    }
}

class Quasar2_0EltwiseBinary : public LLKQuasarMeshDeviceSingleCardFixture,
                               public ::testing::WithParamInterface<BinaryCase> {};

TEST_P(Quasar2_0EltwiseBinary, Run) { run_binary_case(*this->devices_.at(0), GetParam()); }

INSTANTIATE_TEST_SUITE_P(Quasar2_0, Quasar2_0EltwiseBinary, ::testing::ValuesIn(binary_cases()), binary_case_name);

class Blackhole2_0EltwiseBinary : public LLKBlackholeSingleCardFixture,
                                  public ::testing::WithParamInterface<BinaryCase> {};

TEST_P(Blackhole2_0EltwiseBinary, Run) { run_binary_case(*this->devices_.at(0), GetParam()); }

INSTANTIATE_TEST_SUITE_P(
    Blackhole2_0, Blackhole2_0EltwiseBinary, ::testing::ValuesIn(bh_binary_cases()), binary_case_name);

// Broadcast (bcast.h), SyncHalf, one tile per section, 16-bit Dest (and unary ROW / COL, mul COL at 32-bit Dest). op: 3
// sub COL, 4 mul COL, 5 mul ROW, 8 mul SCALAR (binary: A op B[r][0] / B[0][c] / B[0][0]); 6 unary ROW, 7 unary COL
// (A[0][c] / A[r][0]; in1 is bound but gets no tiles; Float16_b is checked bit-exact). Formats: mul COL on MxFp8P,
// unary ROW on Float32 (both inputs in that format). _tile: mul COL / ROW / SCALAR through any_tiles_bcast and
// pack_tile. _in1: unary ROW of the second tile of every two A tiles (unary_bcast_tile's in_tile_index; kernel op 11).
// Blackhole2_0 runs every case but the MX one.
// Blackhole only, unary_bcast_init's legacy flags: _exact (unary COL with exact_col_bcast, kernel op 12: -0.0,
// subnormals and NaN reach Dest) and _flush (unary ROW with keep_zero_sign false, kernel op 13: -0.0 and subnormals
// reach Dest as +0.0). The broadcast row / column starts with such values, and the output is UInt16 so that L1 shows
// the Dest bits: the Float16_b packer would turn all of them into +0.0 / inf whatever the flag.
constexpr const char* BCAST_NAMES[] = {"sub_col", "mul_col", "mul_row", "unary_row", "unary_col", "mul_scalar"};

struct BcastCase {
    std::uint32_t op;
    tt::DataFormat fmt = tt::DataFormat::Float16_b;
    bool fp32 = false;  // 32-bit Dest
    bool tile = false;  // the tile forms
    std::uint32_t in_tile = 0;  // unary ROW only: the source tile within each section of in_tile + 1 A tiles
    bool exact = false;         // unary COL, Blackhole: exact_col_bcast
    bool flush = false;         // unary ROW, Blackhole: keep_zero_sign = false
};

void run_bcast_case(distributed::MeshDevice& device, const BcastCase& bc) {
    const std::uint32_t op = bc.op;
    const tt::DataFormat fmt = bc.fmt;
    const std::uint32_t n = 8;
    ProgramIo io;
    io.compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_binary_compute_api_2_0.cpp";
    const std::uint32_t per = bc.in_tile + 1;  // A tiles per section
    // The unary variants have their own kernel op.
    std::uint32_t kernel_op = op;
    if (bc.in_tile != 0) {
        kernel_op = 11;
    } else if (bc.exact) {
        kernel_op = 12;
    } else if (bc.flush) {
        kernel_op = 13;
    }
    io.ct_args = {{"num_tiles", n}, {"tiles_per_section", 1}, {"op", kernel_op}, {"mode", 0}, {"tile", bc.tile}};
    io.fp32_dest = bc.fp32;
    Operand oa = random_operand(fmt, n * per, 3000 + op);
    const bool raw = bc.exact || bc.flush;  // Dest bits through a UInt16 output
    if (raw) {
        // -0.0, two subnormals, two NaNs, a negative subnormal, inf and the smallest normal lead the broadcast line.
        const std::uint16_t special[] = {0x8000, 0x0001, 0x0040, 0x7FC0, 0xFFC0, 0x8040, 0x7F80, 0x0080};
        for (std::uint32_t t = 0; t < n; ++t) {
            for (std::uint32_t k = 0; k < std::size(special); ++k) {
                oa.l1[t * TILE_ELEMS + (op == 6 ? tile_elem(0, k) : tile_elem(k, 0))] = special[k];
            }
        }
        io.l1_format = tt::DataFormat::UInt16;
        io.in_formats = {fmt, fmt};
    }
    const Operand ob = random_operand(fmt, n, 4000 + op);
    const bool unary = op == 6 || op == 7;
    io.inputs = {oa.l1, unary ? Tiles{} : ob.l1};  // the unary kernel never reads in1
    if (fmt != tt::DataFormat::Float16_b) {
        io.in_formats = {fmt, fmt};
    }
    io.in_depth = {2, 2};
    const std::vector<float>& a = oa.vals;
    const std::vector<float>& b = ob.vals;
    std::vector<float> w(n * TILE_ELEMS);
    for (std::uint32_t t = 0; t < n; ++t) {
        auto at = [&](const std::vector<float>& x, std::uint32_t r, std::uint32_t c) {
            return x[t * TILE_ELEMS + tile_elem(r, c)];
        };
        // The unary source tile: tile in_tile of section t.
        auto src = [&](std::uint32_t r, std::uint32_t c) {
            return a[(t * per + bc.in_tile) * TILE_ELEMS + tile_elem(r, c)];
        };
        for (std::uint32_t r = 0; r < 32; ++r) {
            for (std::uint32_t c = 0; c < 32; ++c) {
                const float x = unary ? 0 : at(a, r, c);
                float v = 0;
                switch (op) {
                    case 3: v = x - at(b, r, 0); break;
                    case 4: v = x * at(b, r, 0); break;
                    case 5: v = x * at(b, 0, c); break;
                    case 6: v = src(0, c); break;
                    case 7: v = src(r, 0); break;
                    default: v = x * at(b, 0, 0); break;
                }
                w[t * TILE_ELEMS + tile_elem(r, c)] = v;
            }
        }
    }
    io.out_tiles = {n};
    io.out_depth = {2};
    const std::vector<Tiles> outs = run_program(device, io);
    if (raw) {
        // A 16-bit Dest holds Float16_b as sign | mantissa | exponent.
        Tiles want(w.size());
        for (std::uint32_t t = 0; t < n; ++t) {
            for (std::uint32_t r = 0; r < 32; ++r) {
                for (std::uint32_t c = 0; c < 32; ++c) {
                    const std::uint16_t v = oa.l1[t * TILE_ELEMS + (op == 6 ? tile_elem(0, c) : tile_elem(r, 0))];
                    const std::uint16_t exponent = (v >> 7) & 0xFF;
                    want[t * TILE_ELEMS + tile_elem(r, c)] =
                        bc.flush && exponent == 0 ? 0 : ((v & 0x8000) | ((v & 0x7F) << 8) | exponent);
                }
            }
        }
        EXPECT_TRUE(tiles_equal(outs[0], want));
        return;
    }
    if (unary && fmt == tt::DataFormat::Float16_b) {
        Tiles want(w.size());
        std::transform(w.begin(), w.end(), want.begin(), float_to_bf16);  // a copy: exact
        EXPECT_TRUE(tiles_equal(outs[0], want));
        return;
    }
    EXPECT_TRUE(tiles_close(outs[0], w, 0.02f, 0.02f));
}

std::vector<BcastCase> bcast_cases() {
    std::vector<BcastCase> cases;
    for (std::uint32_t op = 3; op <= 8; ++op) {
        cases.push_back({op});
    }
    cases.push_back({4, tt::DataFormat::MxFp8P});
    cases.push_back({6, tt::DataFormat::Float32});
    for (std::uint32_t op : {4u, 6u, 7u}) {
        cases.push_back({op, tt::DataFormat::Float16_b, true});
    }
    for (std::uint32_t op : {4u, 5u, 8u}) {
        cases.push_back({.op = op, .tile = true});
    }
    cases.push_back({.op = 6, .in_tile = 1});
    return cases;
}

std::vector<BcastCase> bh_bcast_cases() {
    std::vector<BcastCase> cases;
    for (const BcastCase& c : bcast_cases()) {
        if (bh_fpu_operand(c.fmt)) {
            cases.push_back(c);
        }
    }
    cases.push_back({.op = 7, .exact = true});
    cases.push_back({.op = 6, .flush = true});
    return cases;
}

std::string bcast_case_name(const ::testing::TestParamInfo<BcastCase>& info) {
    return std::string(BCAST_NAMES[info.param.op - 3]) + fmt_suffix(info.param.fmt) + (info.param.fp32 ? "_fp32" : "") +
           (info.param.tile ? "_tile" : "") +
           (info.param.in_tile != 0 ? "_in" + std::to_string(info.param.in_tile) : "") +
           (info.param.exact ? "_exact" : "") + (info.param.flush ? "_flush" : "");
}

class Quasar2_0Bcast : public LLKQuasarMeshDeviceSingleCardFixture, public ::testing::WithParamInterface<BcastCase> {};

TEST_P(Quasar2_0Bcast, Run) { run_bcast_case(*this->devices_.at(0), GetParam()); }

INSTANTIATE_TEST_SUITE_P(Quasar2_0, Quasar2_0Bcast, ::testing::ValuesIn(bcast_cases()), bcast_case_name);

class Blackhole2_0Bcast : public LLKBlackholeSingleCardFixture, public ::testing::WithParamInterface<BcastCase> {};

TEST_P(Blackhole2_0Bcast, Run) { run_bcast_case(*this->devices_.at(0), GetParam()); }

INSTANTIATE_TEST_SUITE_P(Blackhole2_0, Blackhole2_0Bcast, ::testing::ValuesIn(bh_bcast_cases()), bcast_case_name);

}  // namespace
}  // namespace tt::tt_metal
