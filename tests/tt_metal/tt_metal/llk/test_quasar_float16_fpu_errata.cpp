// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Checks of the workarounds for the Quasar FPU errata that affect Float16 (5-bit exponent) operands with a 16-bit
// DEST. Each test runs one ELWMUL or MVMUL on operands that hit an erratum in that configuration, with a 32-bit DEST or
// as Float16_b instead, and compares the output tile bit-exact against the IEEE result computed on the host.
// Multiplied operands use at most two fraction bits so LoFi, the single fidelity phase used here,
// multiplies them exactly; a multi-phase fidelity would round into DEST once per phase.

#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#include "llk_device_fixture.hpp"
#include "single_node_dfb_program.hpp"

namespace tt::tt_metal {
namespace {

namespace single_node_dfb = unit_tests::llk::single_node_dfb;

constexpr std::uint32_t kTileDim = 32;
constexpr std::uint32_t kTileElems = kTileDim * kTileDim;

// Index of row-major element (r, c) in the 16x16-face tile layout.
std::uint32_t tile_index(std::uint32_t r, std::uint32_t c) {
    return ((((r / 16) * 2) + (c / 16)) * 256) + ((r % 16) * 16) + (c % 16);
}

struct FloatFormat {
    int exp_bits;
    int man_bits;
};

FloatFormat float_format(tt::DataFormat fmt) {
    TT_FATAL(fmt == tt::DataFormat::Float16 || fmt == tt::DataFormat::Float16_b, "Unsupported format {}", fmt);
    return fmt == tt::DataFormat::Float16 ? FloatFormat{5, 10} : FloatFormat{8, 7};
}

// Rounds x to the nearest fmt value, ties to even. Only zero and normal results are supported.
std::uint16_t encode(double x, tt::DataFormat fmt) {
    const FloatFormat f = float_format(fmt);
    const int bias = (1 << (f.exp_bits - 1)) - 1;
    const std::uint16_t sign = std::signbit(x) ? 0x8000 : 0;
    const double a = std::fabs(x);
    if (a == 0.0) {
        return sign;
    }
    int e = 0;
    const double m = std::frexp(a, &e);
    double significand = std::nearbyint(std::ldexp(m, f.man_bits + 1));
    int exp_unbiased = e - 1;
    if (significand == std::ldexp(1.0, f.man_bits + 1)) {
        significand /= 2;
        exp_unbiased++;
    }
    const int biased = exp_unbiased + bias;
    TT_FATAL(biased >= 1 && biased < (1 << f.exp_bits) - 1, "{} is not a normal {} value", x, fmt);
    const auto fraction = static_cast<std::uint32_t>(significand) - (1u << f.man_bits);
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(biased) << f.man_bits) | fraction);
}

double decode(std::uint16_t bits, tt::DataFormat fmt) {
    const FloatFormat f = float_format(fmt);
    const int bias = (1 << (f.exp_bits - 1)) - 1;
    const int biased = (bits & 0x7FFF) >> f.man_bits;
    const std::uint32_t fraction = bits & ((1u << f.man_bits) - 1);
    const double sign = (bits & 0x8000) ? -1.0 : 1.0;
    if (biased == 0) {
        return sign * std::ldexp(static_cast<double>(fraction), 1 - bias - f.man_bits);
    }
    return sign * std::ldexp(static_cast<double>(fraction | (1u << f.man_bits)), biased - bias - f.man_bits);
}

std::vector<std::uint16_t> encode_tile(const std::vector<double>& values, tt::DataFormat fmt) {
    std::vector<std::uint16_t> out(values.size());
    for (size_t i = 0; i < values.size(); i++) {
        out[i] = encode(values[i], fmt);
    }
    return out;
}

std::vector<std::uint32_t> pack_words(const std::vector<std::uint16_t>& halves) {
    std::vector<std::uint32_t> words(halves.size() / 2);
    for (size_t i = 0; i < words.size(); i++) {
        words[i] = halves[2 * i] | (static_cast<std::uint32_t>(halves[(2 * i) + 1]) << 16);
    }
    return words;
}

std::vector<std::uint16_t> unpack_words(const std::vector<std::uint32_t>& words) {
    std::vector<std::uint16_t> halves(words.size() * 2);
    for (size_t i = 0; i < words.size(); i++) {
        halves[2 * i] = words[i] & 0xFFFF;
        halves[(2 * i) + 1] = words[i] >> 16;
    }
    return halves;
}

single_node_dfb::Input tile_input(const std::vector<std::uint16_t>& tile, tt::DataFormat fmt, const char* accessor) {
    return single_node_dfb::Input{
        .data = pack_words(tile), .format = fmt, .num_tiles = 1, .accessor = accessor, .num_entries = 1};
}

// Counts output elements that differ from golden and logs the first few.
size_t count_mismatches(
    const std::vector<std::uint32_t>& result_words, const std::vector<std::uint16_t>& golden, tt::DataFormat fmt) {
    const std::vector<std::uint16_t> result = unpack_words(result_words);
    TT_FATAL(result.size() >= golden.size(), "Output has {} elements, expected {}", result.size(), golden.size());
    size_t mismatches = 0;
    for (size_t i = 0; i < golden.size(); i++) {
        if (result[i] != golden[i] && mismatches++ < 8) {
            log_info(
                tt::LogTest,
                "element {}: got {:#06x} ({}), expected {:#06x} ({})",
                i,
                result[i],
                decode(result[i], fmt),
                golden[i],
                decode(golden[i], fmt));
        }
    }
    return mismatches;
}

ComputeHardwareConfig lofi_config(bool fp32_dest_acc_en) {
    return ComputeHardwareConfig{.fpu_math_fidelity = MathFidelity::LoFi, .enable_32_bit_dest = fp32_dest_acc_en};
}

// One ELWMUL of two uniform tiles holding a and b; returns the number of elements that differ from the IEEE product.
size_t run_eltwise_mul(
    distributed::MeshDevice& mesh_device, double a, double b, tt::DataFormat fmt, bool fp32_dest_acc_en) {
    const std::vector<std::uint16_t> in0(kTileElems, encode(a, fmt));
    const std::vector<std::uint16_t> in1(kTileElems, encode(b, fmt));
    const std::vector<std::uint16_t> golden(kTileElems, encode(decode(in0[0], fmt) * decode(in1[0], fmt), fmt));
    const std::vector<std::uint32_t> result = single_node_dfb::run(
        mesh_device,
        {.name = "float16_fpu_errata_elwmul",
         .inputs = {tile_input(in0, fmt, "in0"), tile_input(in1, fmt, "in1")},
         .output = {.format = fmt, .num_tiles = 1, .accessor = "out", .num_entries = 1},
         .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_mul_single_tile_quasar.cpp",
         .hw_config = lofi_config(fp32_dest_acc_en)});
    return count_mismatches(result, golden, fmt);
}

// One tile matmul out = dest + in0 x in1 on row-major operand values; dest is all zero when empty. Returns the number
// of elements that differ from the IEEE result of the exact sum, rounded once to fmt.
size_t run_matmul(
    distributed::MeshDevice& mesh_device,
    const std::vector<double>& in0_values,
    const std::vector<double>& in1_values,
    const std::vector<double>& dest_values,
    tt::DataFormat fmt,
    bool fp32_dest_acc_en) {
    auto to_tile = [&](const std::vector<double>& row_major) {
        std::vector<double> tiled(kTileElems);
        for (std::uint32_t r = 0; r < kTileDim; r++) {
            for (std::uint32_t c = 0; c < kTileDim; c++) {
                tiled[tile_index(r, c)] = row_major[(r * kTileDim) + c];
            }
        }
        return encode_tile(tiled, fmt);
    };
    const std::vector<std::uint16_t> in0 = to_tile(in0_values);
    const std::vector<std::uint16_t> in1 = to_tile(in1_values);
    const bool has_dest = !dest_values.empty();
    const std::vector<std::uint16_t> dest = has_dest ? to_tile(dest_values) : std::vector<std::uint16_t>(kTileElems, 0);

    // Every partial sum of these operands is exact in a double.
    std::vector<std::uint16_t> golden(kTileElems);
    for (std::uint32_t r = 0; r < kTileDim; r++) {
        for (std::uint32_t c = 0; c < kTileDim; c++) {
            double sum = decode(dest[tile_index(r, c)], fmt);
            for (std::uint32_t k = 0; k < kTileDim; k++) {
                sum += decode(in0[tile_index(r, k)], fmt) * decode(in1[tile_index(k, c)], fmt);
            }
            golden[tile_index(r, c)] = encode(sum, fmt);
        }
    }

    std::vector<single_node_dfb::Input> inputs = {tile_input(in0, fmt, "in0"), tile_input(in1, fmt, "in1")};
    if (has_dest) {
        inputs.push_back(tile_input(dest, fmt, "dest"));
    }
    const std::vector<std::uint32_t> result = single_node_dfb::run(
        mesh_device,
        {.name = "float16_fpu_errata_mvmul",
         .inputs = inputs,
         .output = {.format = fmt, .num_tiles = 1, .accessor = "out", .num_entries = 1},
         .compute_kernel = has_dest
                               ? "tests/tt_metal/tt_metal/test_kernels/compute/matmul_acc_dest_single_tile_quasar.cpp"
                               : "tests/tt_metal/tt_metal/test_kernels/compute/matmul_single_tile_quasar.cpp",
         .hw_config = lofi_config(fp32_dest_acc_en)});
    return count_mismatches(result, golden, fmt);
}

// AIHWE-6520 operands. Products 1024 + 1 + 0.5 = 1025.5 (largest product exponent 10) accumulate onto a DEST of
// -(1 + 2^-9) * 2^-5 (rows 0-15, fraction 0x002, Float16 0xa802) or -(1 + 2^-10) * 2^-5 (rows 16-31, fraction 0x001,
// Float16 0xa801), so DEST sits 15 exponents below the largest product. DEST aligns onto an adder grid of 2^-4 and
// should round to -2^-4: the sum is then 1025.4375 and rounds to 1025 (Float16 0x6401), which is also the IEEE result
// of 1025.5 - 0.0313. The erratum rounds DEST to 0, leaving the exact tie 1025.5, which rounds to even: 1026 (0x6402).
// The three products share one 16-element K face so one MVMUL sees them all with the live DEST.
void run_aihwe6520(distributed::MeshDevice& mesh_device, tt::DataFormat fmt, bool fp32_dest_acc_en) {
    std::vector<double> in0(kTileElems, 0.0);
    std::vector<double> in1(kTileElems, 0.0);
    std::vector<double> dest(kTileElems);
    for (std::uint32_t r = 0; r < kTileDim; r++) {
        in0[(r * kTileDim) + 0] = 1024.0;
        in0[(r * kTileDim) + 1] = 1.0;
        in0[(r * kTileDim) + 2] = 0.5;
        const double dest_fraction = r < 16 ? std::ldexp(1.0, -9) : std::ldexp(1.0, -10);
        for (std::uint32_t c = 0; c < kTileDim; c++) {
            dest[(r * kTileDim) + c] = -(1.0 + dest_fraction) * std::ldexp(1.0, -5);
        }
    }
    for (std::uint32_t k = 0; k < 3; k++) {
        for (std::uint32_t c = 0; c < kTileDim; c++) {
            in1[(k * kTileDim) + c] = 1.0;
        }
    }
    EXPECT_EQ(run_matmul(mesh_device, in0, in1, dest, fmt, fp32_dest_acc_en), 0u);
}

// AIHWE-6487 operands, the TEN-4348 ELWMUL case (-0.01173 x 0.007184) with the fractions cut to the bits LoFi keeps:
// -1.5 * 2^-7 (Float16 0xa200) x 1.75 * 2^-8 (0x1f00). The exponent sum is -15 and the significand product is 2.625,
// so the product -1.3125 * 2^-14 (0x8540) is a normal Float16. The erratum checks underflow on the exponent sum before
// normalisation and flushes it to -0.0 (0x8000).
constexpr double kAihwe6487A = -1.5 / 128.0;
constexpr double kAihwe6487B = 1.75 / 256.0;

void run_aihwe6487_matmul(distributed::MeshDevice& mesh_device, tt::DataFormat fmt, bool fp32_dest_acc_en) {
    std::vector<double> in0(kTileElems, 0.0);
    std::vector<double> in1(kTileElems, 0.0);
    for (std::uint32_t i = 0; i < kTileDim; i++) {
        in0[(i * kTileDim) + 0] = kAihwe6487A;
        in1[(0 * kTileDim) + i] = kAihwe6487B;
    }
    EXPECT_EQ(run_matmul(mesh_device, in0, in1, {}, fmt, fp32_dest_acc_en), 0u);
}

}  // namespace

// AIHWE-6520: the workaround is a 32-bit DEST. Checks that the same Float16 operands give the IEEE result.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixQuasarFloat16MatmulAccumulate32BitDestAihwe6520) {
    run_aihwe6520(device(), tt::DataFormat::Float16, /*fp32_dest_acc_en=*/true);
}

// AIHWE-6520: Float16_b is not affected. Checks that the same operand values as Float16_b give the IEEE result.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixQuasarFloat16bMatmulAccumulate16BitDestAihwe6520) {
    run_aihwe6520(device(), tt::DataFormat::Float16_b, /*fp32_dest_acc_en=*/false);
}

// AIHWE-6487: the workaround is a 32-bit DEST. Checks that the same Float16 operands give the IEEE product.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixQuasarFloat16EltwiseMul32BitDestAihwe6487) {
    EXPECT_EQ(run_eltwise_mul(device(), kAihwe6487A, kAihwe6487B, tt::DataFormat::Float16, true), 0u);
}

// AIHWE-6487: Float16_b is not affected. Checks that the same operand values as Float16_b give the IEEE product.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixQuasarFloat16bEltwiseMul16BitDestAihwe6487) {
    EXPECT_EQ(run_eltwise_mul(device(), kAihwe6487A, kAihwe6487B, tt::DataFormat::Float16_b, false), 0u);
}

// AIHWE-6487: checks that the inferred MVMUL operands give the IEEE result with a 32-bit DEST.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixQuasarFloat16Matmul32BitDestAihwe6487) {
    run_aihwe6487_matmul(device(), tt::DataFormat::Float16, /*fp32_dest_acc_en=*/true);
}

// AIHWE-6487: checks that the inferred MVMUL operands as Float16_b give the IEEE result.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixQuasarFloat16bMatmul16BitDestAihwe6487) {
    run_aihwe6487_matmul(device(), tt::DataFormat::Float16_b, /*fp32_dest_acc_en=*/false);
}

}  // namespace tt::tt_metal
