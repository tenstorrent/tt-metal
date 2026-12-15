// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// sfpu_row_sum_band, sfpu_row_sum_band_pair (api/compute/sfpu_row_sum.h) and the band form of addcmul_tile
// (api/compute/eltwise_unary/addcmul.h) on one core, against the device's own view of the inputs: the kernel packs the
// input tiles straight from DEST first, then runs every case on a fresh copy, so a golden is computed from what DEST
// held.
//   RowSum   every band 0..7: column 0 of the band's rows is the row's sum (exact on an integer pattern whose partial
//            sums are representable, within a few ulps on random values); every other row keeps its bits. Then
//            pairs of bands in one call: the two bands' rows have the bits of their single-band sums, every other
//            row keeps its bits
//   Addcmul  ITERATIONS 2, 4, 8 under VectorMode R, C and RC, value 0.5 and 1.0, in place: the lanes the form writes
//            are a + v * b * b, every other lane keeps a's bits
// Configs: fp32 CBs on an fp32 DEST (unpacked straight to DEST on Blackhole), bf16 CBs on an fp32 DEST, bf16 CBs on a
// 16-bit DEST. The kernel is test_kernels/compute/sfpu_band_ops.cpp.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-logger/tt-logger.hpp>

#include "llk_device_fixture.hpp"

namespace tt::tt_metal {
namespace unit_tests::compute::sfpu_band_ops {

constexpr uint32_t kElems = 32 * 32;
constexpr uint32_t kBankId = 0;
constexpr uint32_t kModeRowSum = 0, kModeAddcmul = 1;

struct Config {
    tt::DataFormat df;  // the CBs' format: Float32 or Float16_b
    bool fp32_dest;     // fp32_dest_acc_en
};

std::string config_name(const Config& c) {
    return std::string(c.df == tt::DataFormat::Float32 ? "FP32" : "BF16") + "in_" + (c.fp32_dest ? "FP32" : "BF16") +
           "dest";
}

constexpr uint32_t elem_bytes(tt::DataFormat df) { return df == tt::DataFormat::Float32 ? 4u : 2u; }

// Element (r, c) of a 32x32 tile in device tile order: faces 0..3 of 16x16, row-major within a face.
constexpr uint32_t tile_index(uint32_t r, uint32_t c) { return ((r / 16) * 2 + c / 16) * 256 + (r % 16) * 16 + c % 16; }

using Elems = std::vector<float>;  // row-major, r * 32 + c

uint32_t to_bf16_bits(float f) {
    const uint32_t w = std::bit_cast<uint32_t>(f);
    return ((w + 0x7FFFu + ((w >> 16) & 1u)) >> 16) & 0xFFFFu;
}

Elems quantize(const Elems& e, tt::DataFormat df) {
    if (df == tt::DataFormat::Float32) {
        return e;
    }
    Elems out(kElems);
    for (uint32_t i = 0; i < kElems; i++) {
        out[i] = std::bit_cast<float>(to_bf16_bits(e[i]) << 16);
    }
    return out;
}

// Values in [-2, 2) from a fixed linear congruential sequence.
Elems pattern_random(uint32_t seed) {
    Elems e(kElems);
    uint32_t x = seed;
    for (uint32_t i = 0; i < kElems; i++) {
        x = x * 1664525u + 1013904223u;
        e[i] = static_cast<float>(x >> 8) / static_cast<float>(1u << 24) * 4.0f - 2.0f;
    }
    return e;
}

// Small integers in [-11, 11]: every partial row sum is exact in fp32.
Elems pattern_integer() {
    Elems e(kElems);
    for (uint32_t r = 0; r < 32; r++) {
        for (uint32_t c = 0; c < 32; c++) {
            e[r * 32 + c] = static_cast<float>(static_cast<int>((7 * c + 3 * r) % 23) - 11);
        }
    }
    return e;
}

std::vector<uint32_t> to_tile_words(const Elems& e, tt::DataFormat df) {
    std::vector<uint32_t> tiled(kElems);
    for (uint32_t r = 0; r < 32; r++) {
        for (uint32_t c = 0; c < 32; c++) {
            const uint32_t bits = std::bit_cast<uint32_t>(e[r * 32 + c]);
            tiled[tile_index(r, c)] = df == tt::DataFormat::Float32 ? bits : bits >> 16;
        }
    }
    if (df == tt::DataFormat::Float32) {
        return tiled;
    }
    std::vector<uint32_t> words(kElems / 2);
    for (uint32_t i = 0; i < kElems / 2; i++) {
        words[i] = (tiled[2 * i] & 0xFFFFu) | ((tiled[2 * i + 1] & 0xFFFFu) << 16);
    }
    return words;
}

Elems from_tile_words(const uint32_t* words, tt::DataFormat df) {
    Elems e(kElems);
    for (uint32_t r = 0; r < 32; r++) {
        for (uint32_t c = 0; c < 32; c++) {
            const uint32_t t = tile_index(r, c);
            const uint32_t bits = df == tt::DataFormat::Float32
                                      ? words[t]
                                      : ((t % 2 ? words[t / 2] >> 16 : words[t / 2]) & 0xFFFFu) << 16;
            e[r * 32 + c] = std::bit_cast<float>(bits);
        }
    }
    return e;
}

std::vector<Elems> run(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const Config& cfg,
    uint32_t mode,
    uint32_t out_tiles,
    const Elems& a,
    const Elems& b) {
    auto& cq = mesh_device->mesh_command_queue(0);
    const auto zero_coord = distributed::MeshCoordinate(0, 0);
    const auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    Program program = CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);
    const CoreCoord core = {0, 0};

    const uint32_t tile_bytes = kElems * elem_bytes(cfg.df);
    auto make_dram = [&](uint32_t bytes) {
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = bytes},
            distributed::DeviceLocalBufferConfig{
                .page_size = bytes, .buffer_type = BufferType::DRAM, .bottom_up = false},
            mesh_device.get());
    };
    auto make_cb = [&](uint32_t idx, uint32_t tiles) {
        const auto cb = static_cast<CBIndex>(idx);
        CreateCircularBuffer(
            program_, core, CircularBufferConfig(tiles * tile_bytes, {{cb, cfg.df}}).set_page_size(cb, tile_bytes));
    };
    make_cb(0, 1);
    make_cb(1, 1);
    make_cb(16, 4);
    auto a_buf = make_dram(tile_bytes);
    auto b_buf = make_dram(tile_bytes);
    auto out_buf = make_dram(out_tiles * tile_bytes);
    std::vector<uint32_t> a_words = to_tile_words(a, cfg.df), b_words = to_tile_words(b, cfg.df);
    distributed::WriteShard(cq, a_buf, a_words, zero_coord);
    distributed::WriteShard(cq, b_buf, b_words, zero_coord);

    auto reader = CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    auto writer = CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    std::vector<UnpackToDestMode> utd(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (cfg.df == tt::DataFormat::Float32 && mesh_device->arch() == tt::ARCH::BLACKHOLE) {
        utd[0] = UnpackToDestMode::UnpackToDestFp32;
        utd[1] = UnpackToDestMode::UnpackToDestFp32;
    }
    CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/compute/sfpu_band_ops.cpp",
        core,
        ComputeConfig{
            .fp32_dest_acc_en = cfg.fp32_dest,
            .unpack_to_dest_mode = utd,
            .math_approx_mode = false,
            .compile_args = {mode}});
    SetRuntimeArgs(
        program_, reader, core, {uint32_t(a_buf->address()), kBankId, uint32_t(b_buf->address()), kBankId, 1u});
    SetRuntimeArgs(program_, writer, core, {uint32_t(out_buf->address()), kBankId, out_tiles});
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint32_t> out;
    distributed::ReadShard(cq, out, out_buf, zero_coord);
    const uint32_t words_per_tile = tile_bytes / 4;
    std::vector<Elems> tiles;
    tiles.reserve(out_tiles);
    for (uint32_t t = 0; t < out_tiles; t++) {
        tiles.push_back(from_tile_words(out.data() + t * words_per_tile, cfg.df));
    }
    return tiles;
}

bool same_bits(float x, float y) { return std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y); }

// The result's rounding on top of the fp32 arithmetic: a 16-bit DEST stores bf16, and bf16 CBs pack it to bf16.
double store_tolerance(const Config& cfg, double magnitude) {
    return cfg.fp32_dest && cfg.df == tt::DataFormat::Float32 ? 0.0 : std::ldexp(magnitude, -7);
}

// The pairs of the kernel's sfpu_row_sum_band_pair calls, in its order: neighbours in each half, and one pair across
// the halves with the higher band first.
constexpr std::array<std::array<uint32_t, 2>, 5> kRowSumPairs = {{{0, 1}, {2, 3}, {4, 5}, {6, 7}, {5, 2}}};

bool check_row_sums(const std::shared_ptr<distributed::MeshDevice>& dev, const Config& cfg, bool integer) {
    const Elems a = quantize(integer ? pattern_integer() : pattern_random(7), cfg.df);
    const auto tiles = run(dev, cfg, kModeRowSum, 1 + 8 + kRowSumPairs.size(), a, a);
    const Elems& ref = tiles[0];
    uint32_t bad = 0;
    for (uint32_t band = 0; band < 8; band++) {
        const Elems& got = tiles[1 + band];
        for (uint32_t r = 0; r < 32; r++) {
            if (r / 4 != band) {
                for (uint32_t c = 0; c < 32; c++) {
                    bad += !same_bits(got[r * 32 + c], ref[r * 32 + c]);
                }
                continue;
            }
            double sum = 0.0, mag = 0.0;
            for (uint32_t c = 0; c < 32; c++) {
                sum += ref[r * 32 + c];
                mag += std::fabs(ref[r * 32 + c]);
            }
            // The fp32 sum is exact on the integer pattern; on random values it is within a few ulps of the inputs'
            // magnitude.
            const double tol = (integer ? 0.0 : std::ldexp(mag, -20)) + store_tolerance(cfg, mag);
            const double err = std::fabs(static_cast<double>(got[r * 32]) - sum);
            if (!(err <= tol)) {
                if (bad < 12) {
                    log_error(
                        tt::LogTest,
                        "band {} row {}: got {}, expected {} (tolerance {})",
                        band,
                        r,
                        got[r * 32],
                        sum,
                        tol);
                }
                bad++;
            }
        }
    }
    // The pair form: every row of its two bands has the bits of the band's single form, every other row the input's.
    uint32_t bad_pairs = 0;
    for (size_t p = 0; p < kRowSumPairs.size(); p++) {
        const Elems& got = tiles[1 + 8 + p];
        for (uint32_t r = 0; r < 32; r++) {
            const uint32_t band = r / 4;
            const bool summed = band == kRowSumPairs[p][0] || band == kRowSumPairs[p][1];
            const Elems& want = summed ? tiles[1 + band] : ref;
            for (uint32_t c = 0; c < 32; c++) {
                if (!same_bits(got[r * 32 + c], want[r * 32 + c])) {
                    if (bad_pairs < 12) {
                        log_error(
                            tt::LogTest,
                            "pair ({}, {}) row {} col {}: got {}, expected {}",
                            kRowSumPairs[p][0],
                            kRowSumPairs[p][1],
                            r,
                            c,
                            got[r * 32 + c],
                            want[r * 32 + c]);
                    }
                    bad_pairs++;
                }
            }
        }
    }
    log_info(
        tt::LogTest,
        "row sums, {}, {} pattern: {} mismatches, {} in the pairs",
        config_name(cfg),
        integer ? "integer" : "random",
        bad,
        bad_pairs);
    return bad == 0 && bad_pairs == 0;
}

enum class Faces { R, C, RC };  // the kernel's vector mode

struct AddcmulCase {
    Faces vm;
    uint32_t iterations;
    float value;
};
// The cases of the kernel's addcmul_case, in its order.
const std::vector<AddcmulCase> kAddcmulCases = {
    {Faces::R, 2, 0.5f},
    {Faces::R, 2, 1.0f},
    {Faces::R, 4, 0.5f},
    {Faces::R, 8, 0.5f},
    {Faces::C, 2, 0.5f},
    {Faces::RC, 2, 0.5f},
    {Faces::RC, 8, 1.0f},
};

// Whether a form writes element (r, c): its face is visited and iteration 2 * (face row / 4) + column parity runs.
bool written(const AddcmulCase& k, uint32_t r, uint32_t c) {
    const uint32_t face = (r / 16) * 2 + c / 16;
    const bool visited =
        k.vm == Faces::RC || (k.vm == Faces::R && face < 2) || (k.vm == Faces::C && (face == 0 || face == 2));
    return visited && 2 * ((r % 16) / 4) + c % 2 < k.iterations;
}

bool check_addcmul(const std::shared_ptr<distributed::MeshDevice>& dev, const Config& cfg) {
    const Elems a = quantize(pattern_random(11), cfg.df), b = quantize(pattern_random(23), cfg.df);
    const auto tiles = run(dev, cfg, kModeAddcmul, 2 + kAddcmulCases.size(), a, b);
    const Elems& ref_a = tiles[0];
    const Elems& ref_b = tiles[1];
    uint32_t bad = 0;
    for (size_t k = 0; k < kAddcmulCases.size(); k++) {
        const AddcmulCase& kc = kAddcmulCases[k];
        const Elems& got = tiles[2 + k];
        for (uint32_t r = 0; r < 32; r++) {
            for (uint32_t c = 0; c < 32; c++) {
                const uint32_t i = r * 32 + c;
                if (!written(kc, r, c)) {
                    bad += !same_bits(got[i], ref_a[i]);
                    continue;
                }
                const double x = ref_a[i], y = ref_b[i];
                const double want = x + static_cast<double>(kc.value) * y * y;
                const double mag = std::max({std::fabs(want), std::fabs(x), std::fabs(kc.value * y * y)});
                const double tol = std::ldexp(mag, -22) + store_tolerance(cfg, mag);
                if (!(std::fabs(static_cast<double>(got[i]) - want) <= tol)) {
                    if (bad < 12) {
                        log_error(tt::LogTest, "case {} row {} col {}: got {}, expected {}", k, r, c, got[i], want);
                    }
                    bad++;
                }
            }
        }
    }
    log_info(tt::LogTest, "addcmul band forms, {}: {} mismatches", config_name(cfg), bad);
    return bad == 0;
}

}  // namespace unit_tests::compute::sfpu_band_ops

using unit_tests::compute::sfpu_band_ops::Config;

class SfpuBandOpsFixture : public LLKMeshDeviceFixture, public ::testing::WithParamInterface<Config> {};

TEST_P(SfpuBandOpsFixture, TensixSfpuRowSumBand) {
    if (this->arch_ != tt::ARCH::WORMHOLE_B0 && this->arch_ != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "sfpu_row_sum_band and sfpu_row_sum_band_pair are defined for Wormhole B0 and Blackhole";
    }
    for (auto& dev : this->devices_) {
        EXPECT_TRUE(unit_tests::compute::sfpu_band_ops::check_row_sums(dev, GetParam(), true)) << "integer pattern";
        EXPECT_TRUE(unit_tests::compute::sfpu_band_ops::check_row_sums(dev, GetParam(), false)) << "random pattern";
    }
}

TEST_P(SfpuBandOpsFixture, TensixSfpuAddcmulBand) {
    if (this->arch_ != tt::ARCH::WORMHOLE_B0 && this->arch_ != tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "the band forms of addcmul_tile are defined for Wormhole B0 and Blackhole";
    }
    for (auto& dev : this->devices_) {
        EXPECT_TRUE(unit_tests::compute::sfpu_band_ops::check_addcmul(dev, GetParam()));
    }
}

INSTANTIATE_TEST_SUITE_P(
    SfpuBandOpsAllVariants,
    SfpuBandOpsFixture,
    ::testing::Values(
        Config{tt::DataFormat::Float32, true},
        Config{tt::DataFormat::Float16_b, true},
        Config{tt::DataFormat::Float16_b, false}),
    [](const ::testing::TestParamInfo<Config>& info) {
        return unit_tests::compute::sfpu_band_ops::config_name(info.param);
    });

}  // namespace tt::tt_metal
