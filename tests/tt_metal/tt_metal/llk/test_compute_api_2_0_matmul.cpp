// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// 2.0 compute API matmul over the Dest-sync cases S1-S13 (Phase 1 matrix; S9, S1 under LLK asserts, is a build
// flag, not a case): SyncHalf/SyncFull x 16/32-bit Dest. Blocks are ct x rt = 2x2, 4x2 or 2x8 (rt > ct) by Dest
// capacity. S6 switches unpack-to-dest copy <-> matmul mid-kernel; S10 accumulates kt = 4 inside a full-capacity block;
// S11 copies a tile, then matmul accumulates on it in the same section (copy, FPU, PACK). fp32mix (S6, S11, 32-bit
// Dest): the copy source is a Float32 in2, so the copy unpacks to Dest (UNPACK -> PACK and FPU -> PACK uses on the same
// regions in S6, UNPACK -> FPU -> PACK in S11) while the matmul operands stay Float16_b. S12 is S1 with each in1 tile
// transposed (matmul_init transpose = 1, SDPA Q x K^T); S13 is a kt = 2 block with in1 transposed. Formats: in1
// (weights) in MxFp8P / MxFp8R / MxInt8 / Float32 against Float16_b in0 (activations) on S1, MxFp8P / Float32 in1 on
// the S10 block, and MxFp8P / Float32 in0 against Float16_b in1 on S1, at 16- and 32-bit Dest; in1 in MxFp6R /
// MxFp6P / MxFp4 / MxInt4 / MxInt2 on S1 at a 16-bit Dest; both operands MxFp4 (the 2x MOP) on S1 and on the S10
// block. The readers stream each section's operand tiles in consumption order. Checked per element against a host
// reference; outputs start as a sentinel. Test names: <S>_<sync>_<dest>[_<in1 format>][_in0<in0 format>].
// Quasar2_0 runs every case. Blackhole2_0 runs the SyncHalf cases and S2 at SyncFull, minus what Blackhole does not
// take: a second output (S7: a third data movement kernel on the core), MX operands (bh_fpu_operand), and fp32mix (on
// Blackhole a copy from a buffer of another format needs reconfig_data_format_srca, which this kernel does not call).
// Blackhole only: S6 and S11 with both operands Float32 at a 32-bit Dest, so the copy unpacks in0 straight to Dest
// (register format Float32) and the matmul unpacks the same buffers into Src (Tf32), in both orders.

#include "compute_api_2_0_test_common.hpp"

namespace tt::tt_metal {
namespace {

using namespace compute_api_2_0;

struct MatmulCase {
    std::uint32_t s;  // sync case S1..S14 (no S9; S14 = S10 with the row MOP, Blackhole only)
    bool full_sync;
    bool fp32;
    bool mix = false;                                 // Float32 copy source in2 (S6, S11; fp32 Dest only)
    tt::DataFormat fmt = tt::DataFormat::Float16_b;   // in1 L1 format
    tt::DataFormat fmt0 = tt::DataFormat::Float16_b;  // in0 L1 format
};

std::string matmul_case_name(const ::testing::TestParamInfo<MatmulCase>& info) {
    const MatmulCase& c = info.param;
    std::string dest = c.fp32 ? "_fp32" : "_fp16b";
    if (c.mix) {
        dest = "_fp32mix";
    }
    const std::string in0 = c.fmt0 == tt::DataFormat::Float16_b ? "" : "_in0" + fmt_suffix(c.fmt0);
    return "S" + std::to_string(c.s) + (c.full_sync ? "_full" : "_half") + dest + fmt_suffix(c.fmt) + in0;
}

std::vector<MatmulCase> matmul_cases() {
    std::vector<MatmulCase> cases;
    for (bool full : {false, true}) {
        for (bool fp32 : {false, true}) {
            for (std::uint32_t s = 1; s <= 13; ++s) {
                if (s == 1 || s == 5 || s == 9) {
                    continue;  // S1: the first run of S8. S5: S3's path. S9: S1 built with LLK asserts.
                }
                cases.push_back({s, full, fp32});
                if (fp32 && (s == 6 || s == 11)) {
                    cases.push_back({s, full, true, true});
                }
            }
        }
    }
    for (bool fp32 : {false, true}) {
        for (auto f :
             {tt::DataFormat::MxFp8P, tt::DataFormat::MxFp8R, tt::DataFormat::MxInt8, tt::DataFormat::Float32}) {
            cases.push_back({1, false, fp32, false, f});
        }
        for (auto f : {tt::DataFormat::MxFp8P, tt::DataFormat::Float32}) {
            cases.push_back({10, false, fp32, false, f});                            // MX / Float32 in1, block
            cases.push_back({1, false, fp32, false, tt::DataFormat::Float16_b, f});  // non-Float16_b in0
        }
    }
    for (auto f : {tt::DataFormat::MxFp6R, tt::DataFormat::MxFp6P, tt::DataFormat::MxInt4, tt::DataFormat::MxInt2}) {
        cases.push_back({1, false, false, false, f});  // the narrower MX weights
    }
    // MxFp4: one operand (Float16_b in Src), and both operands (the doubled Src format and the 2x MOP), tile and block.
    cases.push_back({1, false, false, false, tt::DataFormat::MxFp4});
    cases.push_back({1, false, false, false, tt::DataFormat::MxFp4, tt::DataFormat::MxFp4});
    cases.push_back({10, false, true, false, tt::DataFormat::MxFp4, tt::DataFormat::MxFp4});
    return cases;
}

// The cases Blackhole runs (see the header comment).
std::vector<MatmulCase> bh_matmul_cases() {
    std::vector<MatmulCase> cases;
    for (const MatmulCase& c : matmul_cases()) {
        if (c.s != 7 && !c.mix && bh_fpu_operand(c.fmt) && bh_fpu_operand(c.fmt0) && (!c.full_sync || c.s == 2)) {
            cases.push_back(c);
        }
    }
    for (std::uint32_t s : {6u, 11u}) {
        cases.push_back({s, false, true, false, tt::DataFormat::Float32, tt::DataFormat::Float32});
    }
    cases.push_back({14, false, false});  // row MOP (Blackhole only)
    return cases;
}

// out += a x b (b^T when tb) for one 32x32 tile pair.
void tile_matmul(
    std::vector<float>& out,
    std::size_t o,
    const std::vector<float>& a,
    std::size_t ai,
    const std::vector<float>& b,
    std::size_t bi,
    bool tb = false) {
    for (std::uint32_t r = 0; r < 32; ++r) {
        for (std::uint32_t c = 0; c < 32; ++c) {
            float acc = 0.0f;
            for (std::uint32_t k = 0; k < 32; ++k) {
                acc += a[ai * TILE_ELEMS + tile_elem(r, k)] *
                       b[bi * TILE_ELEMS + (tb ? tile_elem(c, k) : tile_elem(k, c))];
            }
            out[o * TILE_ELEMS + tile_elem(r, c)] += acc;
        }
    }
}

void run_matmul_case(distributed::MeshDevice& device, const MatmulCase& c) {
    const std::uint32_t cap = dest_capacity(c.full_sync, c.fp32);
    // ct x rt = capacity: 2x2 (4), 4x2 (8), 2x8 (16; rt > ct, in0 stepped by kt and strided Dest).
    const std::uint32_t blk_ct = cap == 8 ? 4 : 2, blk_rt = cap / blk_ct;
    // tile mode: tps output tiles per section; block mode: ct x rt per section (see matmul_compute_api_2_0.cpp)
    std::uint32_t tps = 1, n = 32, mode = 0, block = 0, ct = 1, rt = 1, kt = 1, transpose = 0;
    switch (c.s) {
        case 2:
            block = 1;
            ct = blk_ct;
            rt = blk_rt;
            n = 4 * cap;
            break;
        case 3:
            tps = 3;
            n = 33;
            break;
        case 4:
            block = 1;
            ct = cap < 8 ? cap : 8;
            n = 5 * ct;
            break;  // 1 x ct blocks
        case 6:
            tps = 2;
            n = 22;
            mode = 6;
            break;  // copy 3, matmul 5, copy 3 sections
        case 7:
            tps = 2;
            n = 32;
            mode = 7;
            break;  // in0 x in1 -> out0, in1 x in0 -> out1
        case 11:
            n = 8;
            mode = 11;
            break;  // copy + matmul per section
        case 10:
            block = 1;
            ct = blk_ct;
            rt = blk_rt;
            kt = 4;
            n = 3 * cap;
            break;  // kt accumulation
        case 14:
            block = 2;
            ct = blk_ct;
            rt = blk_rt;
            kt = 4;
            n = 3 * cap;
            break;  // S10 with matmul_block_init / matmul_block <..., row_mop = true>
        case 12:
            transpose = 1;
            n = 8;
            break;  // in1 transpose
        case 13:
            block = 1;
            ct = blk_ct;
            rt = blk_rt;
            kt = 2;
            transpose = 1;
            n = 2 * cap;
            break;       // block + in1 transpose
        default: break;  // S1 (the format cases), S8 (S1 twice)
    }
    // Operand tiles each reader streams, and the reference.
    std::uint32_t a_tiles = n * kt, b_tiles = n * kt;
    if (block) {
        a_tiles = n / ct * kt;  // n / (ct * rt) blocks of rt x kt in0 and kt x ct in1 tiles
        b_tiles = n / rt * kt;
    } else if (mode == 6) {
        a_tiles = c.mix ? 5 * tps : n;
        b_tiles = 5 * tps;
    } else if (mode == 11) {
        a_tiles = c.mix ? n : 2 * n;
    }
    const std::uint32_t c_tiles = mode == 6 ? 6 * tps : n;  // copy tiles from in2 (mix)
    const std::uint32_t runs = c.s == 8 ? 2 : 1;
    for (std::uint32_t run = 0; run < runs; ++run) {
        ProgramIo io;
        io.compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_compute_api_2_0.cpp";
        io.fp32_dest = c.fp32;
        io.full_sync = c.full_sync;
        io.ct_args = {
            {"num_tiles", n},
            {"tiles_per_section", tps},
            {"kt", kt},
            {"ct", ct},
            {"rt", rt},
            {"block", block},
            {"mode", mode},
            {"transpose", transpose}};
        const Operand op0 = random_operand(c.fmt0, a_tiles, 3000 + 100 * c.s + run);
        const Operand op1 = random_operand(c.fmt, b_tiles, 4000 + 100 * c.s + run);
        io.inputs = {op0.l1, op1.l1};
        if (c.fmt != tt::DataFormat::Float16_b || c.fmt0 != tt::DataFormat::Float16_b) {
            io.in_formats = {c.fmt0, c.fmt};
        }
        if (block) {
            io.in_depth = {2 * rt * kt, 2 * kt * ct};
        } else if (mode == 11) {
            io.in_depth = {c.mix ? 2u : 4u, 2};
        } else {
            io.in_depth = {2 * tps * kt, 2 * tps * kt};
        }
        if (c.mix) {  // Float32 in2: (lo, hi) halves per element
            io.inputs.push_back(random_tiles(2 * c_tiles, 5000 + 100 * c.s + run));
            io.in_depth.push_back(2 * tps);
            io.fp32_in_mask = 1u << 2;
        }
        const std::vector<float>& a = op0.vals;
        const std::vector<float>& b = op1.vals;
        // Copy source element e of tile t: in0 (bf16), or in2 (Float32) when mixed.
        auto copy_val = [&](std::uint32_t t, std::uint32_t e) {
            if (!c.mix) {
                return a[t * TILE_ELEMS + e];
            }
            const std::size_t i = 2 * (static_cast<std::size_t>(t) * TILE_ELEMS + e);
            const std::uint32_t u = io.inputs[2][i] | (static_cast<std::uint32_t>(io.inputs[2][i + 1]) << 16);
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        std::vector<std::vector<float>> want;
        if (block) {
            std::vector<float> w(n * TILE_ELEMS, 0.0f);
            std::uint32_t o = 0, ai = 0, bi = 0;
            while (o < n) {
                for (std::uint32_t r = 0; r < rt; ++r) {
                    for (std::uint32_t cc = 0; cc < ct; ++cc) {
                        for (std::uint32_t k = 0; k < kt; ++k) {
                            tile_matmul(w, o + r * ct + cc, a, ai + r * kt + k, b, bi + k * ct + cc, transpose != 0);
                        }
                    }
                }
                o += ct * rt;
                ai += rt * kt;
                bi += kt * ct;
            }
            want = {w};
        } else if (mode == 6) {
            std::vector<float> w(n * TILE_ELEMS, 0.0f);
            for (std::uint32_t t = 0; t < n; ++t) {
                if (t >= 3 * tps && t < 8 * tps) {
                    tile_matmul(w, t, a, c.mix ? t - 3 * tps : t, b, t - 3 * tps);
                } else {
                    const std::uint32_t ci = c.mix && t >= 8 * tps ? t - 5 * tps : t;  // in2 skips the matmul tiles
                    for (std::uint32_t e = 0; e < TILE_ELEMS; ++e) {
                        w[t * TILE_ELEMS + e] = copy_val(ci, e);
                    }
                }
            }
            want = {w};
        } else if (mode == 11) {
            std::vector<float> w(n * TILE_ELEMS, 0.0f);
            for (std::uint32_t t = 0; t < n; ++t) {
                for (std::uint32_t e = 0; e < TILE_ELEMS; ++e) {
                    w[t * TILE_ELEMS + e] = copy_val(c.mix ? t : 2 * t, e);
                }
                tile_matmul(w, t, a, c.mix ? t : 2 * t + 1, b, t);
            }
            want = {w};
        } else if (mode == 7) {
            std::vector<float> w0(n / 2 * TILE_ELEMS, 0.0f), w1(n / 2 * TILE_ELEMS, 0.0f);
            for (std::uint32_t t = 0; t < n / 2; ++t) {
                tile_matmul(w0, t, a, t, b, t);
                tile_matmul(w1, t, b, n / 2 + t, a, n / 2 + t);
            }
            want = {w0, w1};
        } else {
            std::vector<float> w(n * TILE_ELEMS, 0.0f);
            for (std::uint32_t t = 0; t < n; ++t) {
                for (std::uint32_t k = 0; k < kt; ++k) {
                    tile_matmul(w, t, a, t * kt + k, b, t * kt + k, transpose != 0);
                }
            }
            want = {w};
        }
        for (const auto& w : want) {
            io.out_tiles.push_back(w.size() / TILE_ELEMS);
            io.out_depth.push_back(2 * (block ? ct * rt : tps));
        }
        const std::vector<Tiles> outs = run_program(device, io);
        for (std::size_t p = 0; p < want.size(); ++p) {
            EXPECT_TRUE(tiles_close(outs[p], want[p], 0.05f, 0.15f)) << "run " << run << " output " << p;
        }
    }
}

class Quasar2_0Matmul : public LLKQuasarMeshDeviceSingleCardFixture,
                        public ::testing::WithParamInterface<MatmulCase> {};

TEST_P(Quasar2_0Matmul, Run) { run_matmul_case(*this->devices_.at(0), GetParam()); }

INSTANTIATE_TEST_SUITE_P(Quasar2_0, Quasar2_0Matmul, ::testing::ValuesIn(matmul_cases()), matmul_case_name);

class Blackhole2_0Matmul : public LLKBlackholeSingleCardFixture, public ::testing::WithParamInterface<MatmulCase> {};

TEST_P(Blackhole2_0Matmul, Run) { run_matmul_case(*this->devices_.at(0), GetParam()); }

INSTANTIATE_TEST_SUITE_P(Blackhole2_0, Blackhole2_0Matmul, ::testing::ValuesIn(bh_matmul_cases()), matmul_case_name);

}  // namespace
}  // namespace tt::tt_metal
