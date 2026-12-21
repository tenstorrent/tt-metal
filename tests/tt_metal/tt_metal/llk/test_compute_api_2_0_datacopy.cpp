// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Quasar 2.0 compute API datacopy over the Dest-sync cases S1-S8 (Phase 1 matrix; S9, S1 under LLK asserts, is a
// build flag, not a case) x SyncHalf/SyncFull x 16/32-bit Dest, with Float16_b L1 (FPU datacopy at either Dest
// width) and, at 32-bit Dest, Float32 L1 (fp32in: unpack-to-dest, all 32 bits). Checked bit-exact against the input;
// outputs start as a sentinel. Test names: <S>_<sync>_<dest>, e.g. S3_full_fp32, S3_half_fp32in.
// _lta: S2 with in/out as resident L1 tensors read through LocalTensorAccessor (no DFBs, no DM kernels), per L1
// format; the Dest sync is the same as the DFB runs, so SyncHalf only.
// T_<rd><ci>_<co><wr>_r<R>c<C>w<W>: a DFB topology, Float16_b, SyncHalf, 16-bit Dest, 64 tiles. R DM readers -> in ->
// C compute threads -> out -> W DM writers; <rd><ci> are the in DFB's producer / consumer patterns and <co><wr> the out
// DFB's (S = STRIDED, B = BLOCKED, A = ALL). 1:N, N:1 and N:M thread counts on every pairing. The DFB rule: a
// multi-tile op needs a BLOCKED side on its ring and adjacent tiles (stride 1), so a compute op moves a block of 4
// tiles where the compute side is BLOCKED or one compute thread faces BLOCKED DM threads, and one tile per wait, op
// and pop everywhere else.
// Blackhole2_0: the same cases on Blackhole silicon, minus what Gen1 host validation rejects: more than one thread per
// kernel (the T_ topologies) and more than two DM kernels per core (S7 has four). The _relu / _l1acc cases are
// Quasar-only for now (not yet run on Blackhole).
// _relu / _l1acc: S2 with the pack features: ReLU (negatives -> 0) and L1 accumulation (each section packed twice,
// out = 2 x in).
// _loop: S2 through a compute self-loop DFB (compute -> compute: in -> compute -> mid -> compute -> out), mid one
// section deep so it wraps every section. _scratch: S2 (two sections) copied out of a compute Scratchpad the unpack
// thread fills (Scratchpad::operand as the unpack source). Both Quasar-only.
// _mix: S7 at 32-bit Dest, in0 Float32 (unpack-to-dest, packed to Float16_b, low halves zero so it is exact) then in1
// Float16_b (SrcA path) after a startup that set the SrcB unpacker to Float32. Quasar-only.
// _bfp8b: S2 with Bfp8_b L1 in and out: every section copies and packs a multi-tile window of block-float tiles, so
// tiles 1.. of a window are right only if the operand's tile stride counts the shared-exponent section. Checked
// against the source floats within the Bfp8 requantization. Blackhole-only: the Quasar Src path takes Float16_b only.

#include "compute_api_2_0_test_common.hpp"

#include <tt-metalium/data_formats/bfloat8.hpp>
#include "tt_metal/test_utils/comparison.hpp"

namespace tt::tt_metal {
namespace {

using namespace compute_api_2_0;

struct CopyCase {
    std::uint32_t s;  // sync case S1..S8; S12-S14 early returns
    bool full_sync;
    bool fp32;
    bool fp32_in = false;    // Float32 L1 in and out (fp32 Dest only)
    bool lta = false;        // operands via LocalTensorAccessor instead of DFBs
    std::uint32_t pack = 0;  // kernel mode for a pack feature: 20 = ReLU, 21 = L1 accumulation
    bool loop = false;       // through a compute self-loop DFB (kernel mode 30)
    bool scratch = false;    // source: a compute Scratchpad (no in DFB)
    bool mix = false;        // S7 at 32-bit Dest with in0 Float32 (unpack-to-dest) and in1 Float16_b (SrcA)
    bool bfp8 = false;       // Bfp8_b L1 in and out (Blackhole only)
    int family = -1;         // >= 0: a topology case FAMILIES[family] with threads r / c / w (S is unused)
    std::uint8_t r = 1, c = 1, w = 1;
};

// DFB pattern pairings of a topology case: reader -> compute on in, compute -> writer on out.
struct Family {
    const char* name;
    DFBAccessPattern reader, in, out, writer;
};
constexpr DFBAccessPattern S_ = DFBAccessPattern::STRIDED, B_ = DFBAccessPattern::BLOCKED, A_ = DFBAccessPattern::ALL;
constexpr Family FAMILIES[] = {
    {"SS_SS", S_, S_, S_, S_},
    {"SB_BS", S_, B_, B_, S_},
    {"SA_SS", S_, A_, S_, S_},
    {"BB_BB", B_, B_, B_, B_},
    {"BA_BS", B_, A_, B_, S_},
    {"BS_SB", B_, S_, S_, B_},
    {"SS_SA", S_, S_, S_, A_},
    {"SB_BA", S_, B_, B_, A_},
};
constexpr std::uint32_t TOPO_BLOCK = 4;

std::string copy_case_name(const ::testing::TestParamInfo<CopyCase>& info) {
    const CopyCase& c = info.param;
    if (c.family >= 0) {
        return std::string("T_") + FAMILIES[c.family].name + "_r" + std::to_string(c.r) + "c" + std::to_string(c.c) +
               "w" + std::to_string(c.w);
    }
    std::string name = "S" + std::to_string(c.s) + (c.full_sync ? "_full" : "_half");
    if (c.fp32_in) {
        name += "_fp32in";
    } else if (c.bfp8) {
        name += "_bfp8b";
    } else if (c.fp32) {
        name += "_fp32";
    } else {
        name += "_fp16b";
    }
    if (c.lta) {
        name += "_lta";
    } else if (c.pack == 20) {
        name += "_relu";
    } else if (c.pack == 21) {
        name += "_l1acc";
    } else if (c.loop) {
        name += "_loop";
    } else if (c.scratch) {
        name += "_scratch";
    } else if (c.mix) {
        name += "_mix";
    }
    return name;
}

std::vector<CopyCase> copy_cases() {
    std::vector<CopyCase> cases;
    for (bool full : {false, true}) {
        for (bool fp32 : {false, true}) {
            for (std::uint32_t s = 1; s <= 8; ++s) {
                cases.push_back({s, full, fp32});
                if (fp32) {
                    cases.push_back({s, full, true, true});
                }
            }
            for (std::uint32_t s = 12; s <= 14 && !fp32; ++s) {
                cases.push_back({s, full, fp32});
            }
        }
    }
    cases.push_back({2, false, false, false, true});
    cases.push_back({2, false, true, false, true});
    // Float32 _lta: no DFB, so the kernel has no UnpackMode and UnpackToDestEn is false; copy_direct_to_dest still
    // unpacks to Dest under the caller's borrow.
    cases.push_back({2, false, true, true, true});
    // Readers + writers <= 6 DM threads, ALL consumers <= 4.
    constexpr std::uint8_t TOPOS[][3] = {
        {1, 2, 1}, {1, 4, 1}, {2, 1, 1}, {2, 1, 2}, {4, 1, 2}, {2, 2, 2}, {2, 4, 2}, {4, 2, 2}};
    for (int f = 0; f < static_cast<int>(std::size(FAMILIES)); ++f) {
        for (const auto& t : TOPOS) {
            cases.push_back({.s = 0, .full_sync = false, .fp32 = false, .family = f, .r = t[0], .c = t[1], .w = t[2]});
        }
    }
    for (std::uint32_t pack : {20u, 21u}) {
        cases.push_back({.s = 2, .full_sync = false, .fp32 = false, .pack = pack});
    }
    cases.push_back({.s = 2, .full_sync = false, .fp32 = false, .loop = true});
    cases.push_back({.s = 2, .full_sync = false, .fp32 = false, .scratch = true});
    cases.push_back({.s = 7, .full_sync = false, .fp32 = true, .mix = true});
    return cases;
}

// The cases Blackhole runs (see the header comment).
std::vector<CopyCase> bh_copy_cases() {
    std::vector<CopyCase> cases;
    for (const CopyCase& c : copy_cases()) {
        if (c.family < 0 && c.s != 7 && c.pack == 0 && !c.loop && !c.scratch) {  // (also drops S7_*_mix)
            cases.push_back(c);
        }
    }
    cases.push_back({.s = 2, .full_sync = false, .fp32 = false, .bfp8 = true});
    return cases;
}

// Random floats in [-10, 10) as Bfp8_b tiles: the uint16 halves of the L1 words.
Tiles bfp8_tiles(const std::vector<float>& vals) {
    Tiles t;
    for (std::uint32_t w :
         pack_as_bfp8_tiles(ttsl::make_const_span(vals), /*row_major_input=*/true, /*is_exp_a=*/false)) {
        t.push_back(w & 0xFFFF);
        t.push_back(w >> 16);
    }
    return t;
}

// A copied Bfp8_b stream against its source floats, within the Bfp8 requantization.
void expect_bfp8_close(const Tiles& got, const std::vector<float>& want) {
    std::vector<std::uint32_t> words(got.size() / 2);
    for (std::size_t i = 0; i < words.size(); ++i) {
        words[i] = got[2 * i] | (static_cast<std::uint32_t>(got[2 * i + 1]) << 16);
    }
    const std::vector<float> floats =
        unpack_bfp8_tiles_into_float_vec(ttsl::make_const_span(words), /*row_major_output=*/true, /*is_exp_a=*/false);
    ASSERT_EQ(floats.size(), want.size());
    EXPECT_TRUE(tt::test_utils::is_close_vectors<float>(
        want, floats, [](float a, float b) { return tt::test_utils::is_close(a, b, /*rtol=*/0.3f, /*atol=*/0.3f); }));
    EXPECT_TRUE(tt::test_utils::check_pcc(want, floats, /*min_pcc=*/0.9999));
}

void run_copy_case(distributed::MeshDevice& device, const CopyCase& c) {
    const std::uint32_t cap = dest_capacity(c.full_sync, c.fp32);
    // tiles per section, total tiles, mode (see datacopy_compute_api_2_0.cpp)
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
        case 4:
            tps = cap < 8 ? cap : 8;
            n = 37;
            break;  // 37 is prime: block 1
        case 5:
            tps = 2;
            n = 32;
            break;  // DFB depth 4 < N
        case 6:
            tps = 2;
            n = 22;
            mode = 6;
            break;  // 3 + 5 + 3 sections, re-init between
        case 7:
            tps = 2;
            n = 32;
            mode = 7;
            break;  // two DFB pairs
        case 12:
        case 13:
        case 14:
            tps = 2;
            n = 8;
            mode = 12;
            break;       // an early return, then a checked run
        default: break;  // S1, S8 (S1 twice)
    }
    if (c.pack != 0) {
        mode = c.pack;
    }
    if (c.loop) {
        mode = 30;
    }
    if (c.scratch) {
        n = 2 * tps;
    }
    const Family* fam = c.family >= 0 ? &FAMILIES[c.family] : nullptr;
    std::uint32_t block = TOPO_BLOCK;
    if (fam) {
        // One tile per op, unless the compute side is BLOCKED (BA_BS: both sides take the reader's block) or the
        // compute thread is alone on its rings.
        const bool compute_blocked = fam->in == B_ || fam->out == B_;
        const bool dm_blocked = fam->reader == B_ || fam->writer == B_;
        tps = compute_blocked || (dm_blocked && c.c == 1) ? TOPO_BLOCK : 1;
        if (!compute_blocked && dm_blocked) {
            block = tps * c.c;  // a STRIDED compute thread's share of a BLOCKED DM side's block is one op
        }
        n = 64;
    }
    const bool all = fam && fam->in == A_;
    const std::uint32_t threads = fam ? c.c : 1;
    // Copies of each input tile in the output, in a row: one per ALL compute thread, then one per ALL writer.
    const std::uint32_t reps = (all ? threads : 1) * (fam && fam->writer == A_ ? c.w : 1);
    // The copies of ALL compute threads follow each other per tile, or per block on a BLOCKED out side.
    const std::uint32_t group = all && fam->out == B_ ? TOPO_BLOCK : 1;
    // Skip per run (datacopy_compute_api_2_0.cpp mode 12): S12 returns before compute_kernel_hw_startup, S13 right after it,
    // S14 with Dest left unpacked; the next run is checked. A run with skip != 0 is not checked. Two programs per test:
    // more do not fit one emulator session.
    std::vector<std::uint32_t> skips{0};
    if (c.s >= 12) {
        skips = {c.s - 11, 0};
    } else if (c.s == 8) {
        skips = {0, 0};
    }
    for (std::uint32_t run = 0; run < skips.size(); ++run) {
        const std::uint32_t skip = skips[run];
        ProgramIo io;
        io.compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/datacopy_compute_api_2_0.cpp";
        io.fp32_dest = c.fp32;
        io.full_sync = c.full_sync;
        io.fp32_l1 = c.fp32_in;
        io.lta = c.lta;
        io.mid_depth = c.loop ? tps : 0;
        io.scratch_tiles = c.scratch ? n : 0;
        io.fp32_in_mask = c.mix ? 1 : 0;
        io.l1_format = c.bfp8 ? tt::DataFormat::Bfp8_b : tt::DataFormat::Float16_b;
        std::vector<float> bfp8_src;  // bfp8: the source floats
        // uint16 halves per element of input p
        auto halves = [&](std::uint32_t p) -> std::uint32_t { return c.fp32_in || (c.mix && p == 0) ? 2 : 1; };
        if (fam) {
            io.threads = c.c;
            io.readers = c.r;
            io.writers = c.w;
            io.block = block;
            io.reader_pattern = fam->reader;
            io.pattern = fam->in;
            io.out_pattern = fam->out;
            io.writer_pattern = fam->writer;
        }
        // num_tiles is per compute thread: an ALL thread copies every tile, the others share them.
        io.ct_args = {{"num_tiles", all ? n : n / threads}, {"tiles_per_section", tps}, {"mode", mode}};
        io.rt_args = {{"skip", skip}};
        const std::uint32_t pairs = mode == 7 ? 2 : 1;
        for (std::uint32_t p = 0; p < pairs; ++p) {
            // Early returns move only what the kernel consumes and packs: a DFB left with entries hangs the DM kernels.
            std::uint32_t in_tiles = 0;
            std::uint32_t out_tiles = 0;
            if (skip == 0) {
                in_tiles = n / pairs;
                out_tiles = all ? n * threads : n / pairs;
            } else if (skip == 3) {
                in_tiles = 2 * tps;
                out_tiles = tps;
            }
            io.out_tiles.push_back(out_tiles);
            io.out_depth.push_back(fam ? 32 : 2 * tps);
            if (c.scratch) {
                continue;  // no in DFB: the kernel fills the scratchpad
            }
            if (c.bfp8) {
                std::mt19937 gen(42);
                std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
                bfp8_src.resize(in_tiles * TILE_ELEMS);
                std::generate(bfp8_src.begin(), bfp8_src.end(), [&] { return dist(gen); });
                io.inputs.push_back(bfp8_tiles(bfp8_src));
                io.in_depth.push_back(2 * tps);
                continue;
            }
            io.inputs.push_back(random_tiles(halves(p) * in_tiles, 100 * c.s + 10 * run + p));
            if (c.mix && p == 0) {
                // Float32 in -> Float16_b out: zero low halves make the packer's narrowing exact.
                for (std::size_t i = 0; i < io.inputs[p].size(); i += 2) {
                    io.inputs[p][i] = 0;
                }
            }
            io.in_depth.push_back(fam ? 32 : 2 * tps);
        }
        const std::vector<Tiles> outs = run_program(device, io);
        if (skip != 0) {
            continue;
        }
        if (c.bfp8) {
            expect_bfp8_close(outs[0], bfp8_src);
            continue;
        }
        if (c.scratch) {
            Tiles want(n * TILE_ELEMS);
            for (std::uint32_t i = 0; i < want.size(); ++i) {
                want[i] = ((i >> 7) & 1) << 15 | 0x3F80 | (i & 0x7F);  // pad_value in datacopy_compute_api_2_0.cpp
            }
            EXPECT_TRUE(tiles_equal(outs[0], want));
            continue;
        }
        for (std::uint32_t p = 0; p < pairs; ++p) {
            Tiles want;
            const std::uint32_t h = halves(p);
            const std::size_t elems = group * h * TILE_ELEMS;
            for (std::size_t k = 0; k < io.inputs[p].size() / elems; ++k) {
                for (std::uint32_t t = 0; t < reps; ++t) {
                    want.insert(want.end(), io.inputs[p].begin() + k * elems, io.inputs[p].begin() + (k + 1) * elems);
                }
            }
            if (c.mix && p == 0) {
                Tiles hi;  // the Float16_b output keeps each element's high half
                for (std::size_t i = 1; i < want.size(); i += 2) {
                    hi.push_back(want[i]);
                }
                want = hi;
            }
            for (std::uint16_t& v : want) {
                if (c.pack == 20 && (v & 0x8000)) {
                    v = 0;  // ReLU
                } else if (c.pack == 21) {
                    v = float_to_bf16(2.0f * bf16_to_float(v));  // exact: a doubling
                }
            }
            EXPECT_TRUE(tiles_equal(outs[p], want)) << "run " << run << " output " << p;
        }
    }
}

class Quasar2_0Datacopy : public LLKQuasarMeshDeviceSingleCardFixture,
                          public ::testing::WithParamInterface<CopyCase> {};

TEST_P(Quasar2_0Datacopy, Run) { run_copy_case(*this->devices_.at(0), GetParam()); }

INSTANTIATE_TEST_SUITE_P(Quasar2_0, Quasar2_0Datacopy, ::testing::ValuesIn(copy_cases()), copy_case_name);

class Blackhole2_0Datacopy : public LLKBlackholeSingleCardFixture, public ::testing::WithParamInterface<CopyCase> {};

TEST_P(Blackhole2_0Datacopy, Run) { run_copy_case(*this->devices_.at(0), GetParam()); }

INSTANTIATE_TEST_SUITE_P(Blackhole2_0, Blackhole2_0Datacopy, ::testing::ValuesIn(bh_copy_cases()), copy_case_name);

}  // namespace
}  // namespace tt::tt_metal
