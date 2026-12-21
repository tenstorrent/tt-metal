// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Quasar 2.0 compute API datacopy over the Dest-sync cases S2, S3, S6, S7 and S8 (S8 is S1 run twice; S4 and S5 took
// the paths of S1 and S3; S9, S1 under LLK asserts, is a build flag, not a case) x SyncHalf/SyncFull x 16/32-bit Dest,
// with Float16_b L1 (FPU datacopy at either Dest width) and, at 32-bit Dest, Float32 L1 (fp32in: unpack-to-dest, all 32
// bits). Checked bit-exact against the input; outputs start as a sentinel. Test names: <S>_<sync>_<dest>, e.g.
// S3_full_fp32, S3_half_fp32in. _lta: S2 with in/out as resident L1 tensors read through LocalTensorAccessor (no DFBs,
// no DM kernels), per L1 format; the Dest sync is the same as the DFB runs, so SyncHalf only.
// T_<rd><ci>_<co><wr>_r<R>c<C>w<W>: a DFB topology, Float16_b, SyncHalf, 16-bit Dest, 64 tiles. R DM readers -> in ->
// C compute threads -> out -> W DM writers; <rd><ci> are the in DFB's producer / consumer patterns and <co><wr> the out
// DFB's (S = STRIDED, B = BLOCKED, A = ALL). 1:N, N:1 and N:M thread counts on every pairing. The DFB rule: a
// block form needs a BLOCKED side on its ring and adjacent tiles (stride 1), so a compute op moves a block of 4
// tiles where the compute side is BLOCKED or one compute thread faces BLOCKED DM threads, and one tile per wait and
// pop through the tile forms everywhere else.
// Blackhole2_0: the same cases on Blackhole silicon, minus what Gen1 host validation rejects: more than one thread per
// kernel (the T_ topologies) and more than two DM kernels per core (S7 has four). The _l1acc case is Quasar-only for
// now (not yet run on Blackhole).
// _relu / _l1acc: S2 with the pack features: ReLU (negatives -> 0 in the first half of the tiles; the second half is
// packed after a plain pack_init, which turns the ReLU off; _relumax / _relumin: the threshold modes at 0.5, clamp to
// [0, 0.5] and x <= 0.5 -> 0) and L1 accumulation (each section packed twice,
// out = 2 x in).
// _loop: S2 through a compute self-loop DFB (compute -> compute: in -> compute -> mid -> compute -> out), mid one
// section deep so it wraps every section. _scratch: S2 (two sections) copied out of a compute Scratchpad the unpack
// thread fills (Scratchpad::operand as the unpack source). Both Quasar-only.
// _mix: S7 at 32-bit Dest, in0 Float32 (unpack-to-dest, packed to Float16_b, low halves zero so it is exact) then in1
// Float16_b (SrcA path) after a startup that set the SrcB unpacker to Float32. Quasar-only.
// _tile: S2 through the tile forms (copy_src_to_dest_tile, or copy_direct_to_dest_tile for _fp32in, and pack_tile).
// Blackhole-only cases (added to the filtered list):
//   * _<in>[_to_<out>]: S2 with L1 formats other than Float16_b / Float32, in fp8 (Fp8_e4m3), bfp8b, bf16 (Float16_b).
//     With Bfp8_b a section copies and packs a multi-tile window of block-float tiles, so tiles 1.. of a window are
//     right only if the operand's tile stride counts the shared-exponent section. in != out is a typecast in the
//     copy. Checked against the source floats within the output format's quantization (the Quasar Src path takes
//     Float16_b only).
//   * _reconfig: S2 with reconfig_data_format_srca(in) before every section's copy (same format: the copy must
//     survive).
//   * _inface: S1 with transpose_init<false>, every 16x16 face transposed in place (bf16 at a 32-bit Dest).
// Both architectures: _transpose: S1 with every tile transposed by the unpacker: transpose_init / transpose_tile.
// _fp32in_transpose / _fp32in_inface (a 32-bit register format does not fit SrcA):
// copy_direct_to_dest_block under one Dest borrow, then transpose_dest_init / transpose_dest_tile (_inface:
// transpose_of_faces false). _transpose_dest / _inface_dest: the same Dest-only transpose of Float16_b tiles at a
// 16-bit Dest, after copy_src_to_dest_block (_inface_dest is Quasar-only: Blackhole has no 16-bit in-face-only form).

#include "compute_api_2_0_test_common.hpp"

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/bfloat8.hpp>
#include <tt-metalium/data_formats/float8.hpp>
#include "tt_metal/test_utils/bfloat_utils.hpp"
#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/float8_utils.hpp"

namespace tt::tt_metal {
namespace {

using namespace compute_api_2_0;

struct CopyCase {
    std::uint32_t s;  // sync case S1..S8; S12-S14 early returns
    bool full_sync;
    bool fp32;
    bool fp32_in = false;  // Float32 L1 in and out (fp32 Dest only)
    bool lta = false;      // operands via LocalTensorAccessor instead of DFBs
    // kernel mode of a one-run variant: 20 = ReLU, 21 = L1 accumulation, 40 = tile forms, 41 = reconfig, 42 =
    // transpose, 43 = pack tile-dimension reconfig, 44 = transpose within the faces only, 45 / 46 = 42 / 44 with the
    // Dest-only transpose
    std::uint32_t variant = 0;
    bool loop = false;     // through a compute self-loop DFB (kernel mode 30)
    bool scratch = false;  // source: a compute Scratchpad (no in DFB)
    bool mix = false;      // S7 at 32-bit Dest with in0 Float32 (unpack-to-dest) and in1 Float16_b (SrcA)
    // L1 formats when not Float16_b (or Float32 with fp32_in): Bfp8_b, Fp8_e4m3 (Blackhole only)
    tt::DataFormat in_fmt = tt::DataFormat::Float16_b, out_fmt = tt::DataFormat::Float16_b;
    int family = -1;  // >= 0: a topology case FAMILIES[family] with threads r / c / w (S is unused)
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

// L1 formats that are not the default Float16_b in and out.
bool typed(const CopyCase& c) {
    return c.in_fmt != tt::DataFormat::Float16_b || c.out_fmt != tt::DataFormat::Float16_b;
}

std::string copy_case_name(const ::testing::TestParamInfo<CopyCase>& info) {
    const CopyCase& c = info.param;
    if (c.family >= 0) {
        return std::string("T_") + FAMILIES[c.family].name + "_r" + std::to_string(c.r) + "c" + std::to_string(c.c) +
               "w" + std::to_string(c.w);
    }
    std::string name = "S" + std::to_string(c.s) + (c.full_sync ? "_full" : "_half");
    if (c.fp32_in) {
        name += "_fp32in";
    } else if (c.fp32) {
        name += "_fp32";
    } else {
        name += "_fp16b";
    }
    auto fmt_name = [](tt::DataFormat f) {
        if (f == tt::DataFormat::Bfp8_b) {
            return "bfp8b";
        }
        return f == tt::DataFormat::Fp8_e4m3 ? "fp8" : "bf16";
    };
    if (typed(c)) {
        name += std::string("_") + fmt_name(c.in_fmt) + (c.in_fmt != c.out_fmt ? "_to_" : "") +
                (c.in_fmt != c.out_fmt ? fmt_name(c.out_fmt) : "");
    }
    if (c.lta) {
        name += "_lta";
    } else if (c.variant == 20) {
        name += "_relu";
    } else if (c.variant == 22) {
        name += "_relumax";
    } else if (c.variant == 23) {
        name += "_relumin";
    } else if (c.variant == 21) {
        name += "_l1acc";
    } else if (c.variant == 40) {
        name += "_tile";
    } else if (c.variant == 41) {
        name += "_reconfig";
    } else if (c.variant == 42) {
        name += "_transpose";
    } else if (c.variant == 43) {
        name += "_packdim";
    } else if (c.variant == 44) {
        name += "_inface";
    } else if (c.variant == 45) {
        name += "_transpose_dest";
    } else if (c.variant == 46) {
        name += "_inface_dest";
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
            // No S1 on its own (S8 is S1 run twice), no S4 and S5 (they took the paths of S1 and S3).
            for (std::uint32_t s : {2u, 3u, 6u, 7u, 8u}) {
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
    for (std::uint32_t variant : {20u, 21u, 22u, 23u, 40u}) {
        cases.push_back({.s = 2, .full_sync = false, .fp32 = false, .variant = variant});
    }
    cases.push_back({.s = 2, .full_sync = false, .fp32 = true, .fp32_in = true, .variant = 40});
    cases.push_back({.s = 2, .full_sync = false, .fp32 = false, .loop = true});
    cases.push_back({.s = 2, .full_sync = false, .fp32 = false, .scratch = true});
    cases.push_back({.s = 7, .full_sync = false, .fp32 = true, .mix = true});
    for (std::uint32_t variant : {42u, 44u}) {  // Float32 tiles transposed in Dest (44: within each face only)
        cases.push_back({.s = 1, .full_sync = false, .fp32 = true, .fp32_in = true, .variant = variant});
        // and Float16_b tiles at a 16-bit Dest (45 / 46)
        cases.push_back({.s = 1, .full_sync = false, .fp32 = false, .variant = variant == 42 ? 45u : 46u});
    }
    // Float16_b tiles through the unpacker transpose (Blackhole lists its own row below).
    cases.push_back({.s = 1, .full_sync = false, .fp32 = false, .variant = 42});
    return cases;
}

// The cases Blackhole runs (see the header comment).
std::vector<CopyCase> bh_copy_cases() {
    std::vector<CopyCase> cases;
    for (const CopyCase& c : copy_cases()) {
        if (c.family < 0 && c.s != 7 && (c.variant == 0 || c.variant == 20 || c.variant == 22 || c.variant == 23) &&
            !c.loop && !c.scratch) {  // (also drops S7_*_mix)
            cases.push_back(c);
        }
    }
    constexpr tt::DataFormat BF16 = tt::DataFormat::Float16_b, BFP8 = tt::DataFormat::Bfp8_b,
                             FP8 = tt::DataFormat::Fp8_e4m3;
    cases.push_back({.s = 2, .full_sync = false, .fp32 = false, .in_fmt = BFP8, .out_fmt = BFP8});
    // The tile forms: Float16_b and Bfp8_b at both Dest widths, Float32, and the Fp8_e4m3 typecasts.
    for (bool fp32 : {false, true}) {
        cases.push_back({.s = 2, .full_sync = false, .fp32 = fp32, .variant = 40});
        cases.push_back({.s = 2, .full_sync = false, .fp32 = fp32, .variant = 40, .in_fmt = BFP8, .out_fmt = BFP8});
    }
    cases.push_back({.s = 2, .full_sync = false, .fp32 = true, .fp32_in = true, .variant = 40});
    for (const auto& [in, out] : {std::pair{FP8, BF16}, {BF16, FP8}, {FP8, BFP8}, {BFP8, FP8}, {FP8, FP8}}) {
        cases.push_back({.s = 2, .full_sync = false, .fp32 = true, .variant = 40, .in_fmt = in, .out_fmt = out});
    }
    cases.push_back({.s = 2, .full_sync = false, .fp32 = false, .variant = 41});
    cases.push_back({.s = 2, .full_sync = false, .fp32 = false, .variant = 43});
    cases.push_back({.s = 1, .full_sync = false, .fp32 = true, .variant = 44});
    cases.push_back({.s = 1, .full_sync = false, .fp32 = false, .variant = 42});
    for (std::uint32_t variant : {42u, 44u}) {
        cases.push_back({.s = 1, .full_sync = false, .fp32 = true, .fp32_in = true, .variant = variant});
    }
    cases.push_back({.s = 1, .full_sync = false, .fp32 = false, .variant = 45});
    return cases;
}

std::vector<std::uint32_t> words_of(const Tiles& t) {
    std::vector<std::uint32_t> words(t.size() / 2);
    for (std::size_t i = 0; i < words.size(); ++i) {
        words[i] = t[2 * i] | (static_cast<std::uint32_t>(t[2 * i + 1]) << 16);
    }
    return words;
}

// Random floats in [-10, 10) as `tiles` L1 tiles of format f: the uint16 halves of the L1 words.
Tiles random_l1(tt::DataFormat f, std::uint32_t tiles) {
    const std::uint32_t bytes = tiles * tt::tile_size(f);
    const int rand_max_float = 20, seed = 42;
    const float offset = -10.0f;
    std::vector<std::uint32_t> words;
    if (f == tt::DataFormat::Bfp8_b) {
        words = tt::test_utils::create_random_vector_of_bfp8(bytes, /*is_exp_a=*/false, rand_max_float, seed, offset);
    } else if (f == tt::DataFormat::Fp8_e4m3) {
        words = create_random_vector_of_float8_e4m3(bytes, rand_max_float, seed, offset);
    } else {
        words = create_random_vector_of_bfloat16(bytes, rand_max_float, seed, offset);
    }
    Tiles t;
    for (std::uint32_t w : words) {
        t.push_back(w & 0xFFFF);
        t.push_back(w >> 16);
    }
    return t;
}

std::vector<float> l1_floats(tt::DataFormat f, const Tiles& t) {
    const std::vector<std::uint32_t> words = words_of(t);
    if (f == tt::DataFormat::Bfp8_b) {
        return unpack_bfp8_tiles_into_float_vec(
            ttsl::make_const_span(words), /*row_major_output=*/false, /*is_exp_a=*/false);
    }
    return f == tt::DataFormat::Fp8_e4m3 ? tt::test_utils::fp8_to_floats(words) : tt::test_utils::bf16_to_floats(words);
}

// A copied (and typecast) stream against its source, within the output format's quantization: exact into Float16_b
// and Fp8_e4m3 -> Fp8_e4m3, the fp8 step when narrowing to Fp8_e4m3, the shared exponent for Bfp8_b.
void expect_typed_copy(const CopyCase& c, const Tiles& in, const Tiles& out) {
    const std::vector<float> src = l1_floats(c.in_fmt, in), dst = l1_floats(c.out_fmt, out);
    ASSERT_EQ(src.size(), dst.size());
    float rtol = 0.0f, atol = 0.0f;
    double pcc = 1.0;
    if (c.out_fmt == tt::DataFormat::Bfp8_b) {
        rtol = atol = 0.3f;
        pcc = 0.9999;
    } else if (c.out_fmt == tt::DataFormat::Fp8_e4m3 && c.in_fmt != c.out_fmt) {
        rtol = 0.125f;
        atol = 0.015625f;
        pcc = 0.999;
    }
    EXPECT_TRUE(tt::test_utils::is_close_vectors<float>(
        src, dst, [&](float a, float b) { return tt::test_utils::is_close(a, b, rtol, atol); }));
    EXPECT_TRUE(tt::test_utils::check_pcc(src, dst, pcc));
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
        default: break;  // S1 (the variants), S8 (S1 twice)
    }
    if (c.variant != 0) {
        mode = c.variant;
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
        if (tps == 1) {
            mode = 40;  // a block form needs adjacent tiles, also for one tile: the tile forms
        }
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
    // Skip per run (datacopy_compute_api_2_0.cpp mode 12): S12 returns before compute_kernel_hw_startup, S13 right
    // after it, S14 with Dest left unpacked; the next run is checked. A run with skip != 0 is not checked. Two programs
    // per test: more do not fit one emulator session.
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
        io.l1_format = c.out_fmt;
        if (c.in_fmt != c.out_fmt) {
            io.in_formats = {c.in_fmt};
        }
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
            if (typed(c)) {
                io.inputs.push_back(random_l1(c.in_fmt, in_tiles));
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
        if (typed(c)) {
            expect_typed_copy(c, io.inputs[0], outs[0]);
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
            if (c.variant >= 42 && c.variant <= 46 && c.variant != 43) {  // every tile transposed
                const bool faces = c.variant == 42 || c.variant == 45;    // else each 16x16 face in place
                Tiles t(want.size());
                for (std::size_t tile = 0; tile < want.size() / h / TILE_ELEMS; ++tile) {
                    for (std::uint32_t r = 0; r < 32; ++r) {
                        for (std::uint32_t col = 0; col < 32; ++col) {
                            for (std::uint32_t k = 0; k < h; ++k) {
                                const std::uint32_t sr = faces ? col : (r & 16) | (col & 15);
                                const std::uint32_t sc = faces ? r : (col & 16) | (r & 15);
                                t[(tile * TILE_ELEMS + tile_elem(r, col)) * h + k] =
                                    want[(tile * TILE_ELEMS + tile_elem(sr, sc)) * h + k];
                            }
                        }
                    }
                }
                want = t;
            }
            for (std::size_t i = 0; i < want.size(); ++i) {
                std::uint16_t& v = want[i];
                const bool relu = (c.variant == 20 || c.variant == 22 || c.variant == 23) && i < want.size() / 2;
                constexpr std::uint16_t HALF = 0x3F00;  // 0.5: positive bf16 patterns order like their values
                if (relu && ((v & 0x8000) || (c.variant == 23 && v <= HALF))) {
                    v = 0;  // ReLU; the min threshold also zeroes x <= 0.5
                } else if (relu && c.variant == 22 && v > HALF) {
                    v = HALF;  // the max threshold clamps
                } else if (c.variant == 21) {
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
