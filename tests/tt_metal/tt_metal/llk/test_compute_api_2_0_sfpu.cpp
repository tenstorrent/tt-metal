// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// 2.0 compute API SFPU ops (api/compute/experimental/2_0/sfpu.h) on Quasar: each route, with exp, square and add, and
// the activations that take run-time values, checked per element against a host reference. Kernel:
// sfpu_compute_api_2_0.cpp (its header lists the modes and the ops). 4 output tiles through DFBs 2 entries deep, so
// every ring wraps. Outputs start as a sentinel. The values an op takes are runtime args of the kernel.
//   dest_*            Dest route. *_pack_loan: PACK lends Dest instead of MATH. *_fp32: 32-bit Dest, Float32 L1.
//   dest_<activation> relu_max (relu6), clamp (hardtanh) and softplus under both loans: one, two and three run-time
//                     values on every tile call. An activation that takes none goes the way of dest_exp.
//   dest_fmod         An op that takes its values on the init. dest_fill: an op with no input.
//   dest_square_<s>   The shape drives the walk: a 32x32 tile is copied to Dest, the op runs with shape <s>, and only
//                     the rows a tile of <s> holds may change (the others must still equal the input, bit-exact).
//   srcs_*            SrcS route: L1 -> L1 on the SFPU thread, no Dest. srcs_relu_max: with a run-time value.
//   mixed_add         Dest tile + L1 tile -> L1. dest_square_then_mixed_add: a Dest op and a mixed op in one loan,
//                     the mixed op re-inited per tile (sfpu_dest_srcs_reinit).
// What the SFPU op model itself does per op and format is covered by the legacy SfpuOp tests
// (api/dataflow_buffer/test_sfpu_op_dataflow_buffer.cpp); this suite covers the 2.0 functions.

#include <algorithm>
#include <bit>
#include <cmath>
#include <string>
#include <tuple>
#include <vector>

#include "compute_api_2_0_test_common.hpp"

namespace tt::tt_metal {
namespace {

using namespace compute_api_2_0;

struct SfpuCase {
    std::string name;
    std::uint32_t mode;       // kernel mode (route)
    std::uint32_t unary = 0;  // the one-input op: its index in the kernel's UnaryOps (0 and 1 exp, 2 square, ...)
    std::vector<std::uint32_t> values;       // the values the one-input op takes (floats as fp32 bits), at most 3
    bool values_on_init = false;             // the op takes them on its init, not on every tile call
    float rtol = 0.02f;
    float atol = 0.002f;
    bool fp32 = false;  // 32-bit Dest and Float32 L1
    // Shape the Dest ops walk (the tiles in L1 are 32x32).
    std::uint32_t face_r_dim = 16;
    std::uint32_t faces_r = 2;
    std::uint32_t faces_c = 2;
};

std::uint32_t bits(float value) { return std::bit_cast<std::uint32_t>(value); }

std::vector<SfpuCase> sfpu_cases() {
    std::vector<SfpuCase> cases = {
        {.name = "dest_exp", .mode = 0, .rtol = 0.05f, .atol = 0.05f},
        {.name = "dest_exp_pack_loan", .mode = 1, .rtol = 0.05f, .atol = 0.05f},
        {.name = "dest_exp_fp32", .mode = 0, .unary = 1, .rtol = 1e-3f, .atol = 1e-5f, .fp32 = true},
        {.name = "dest_square", .mode = 0, .unary = 2},
        {.name = "dest_square_16x16_1x2", .mode = 0, .unary = 2, .faces_r = 1},
        {.name = "dest_square_8x16_1x2", .mode = 0, .unary = 2, .face_r_dim = 8, .faces_r = 1},
        {.name = "dest_square_1x16_1x1", .mode = 0, .unary = 2, .face_r_dim = 1, .faces_r = 1, .faces_c = 1},
        {.name = "dest_add", .mode = 2},
        {.name = "srcs_exp", .mode = 3, .rtol = 0.05f, .atol = 0.05f},
        {.name = "srcs_add", .mode = 4},
        {.name = "mixed_add", .mode = 5},
        {.name = "dest_square_then_mixed_add", .mode = 6, .atol = 0.01f},
        {.name = "srcs_relu_max", .mode = 3, .unary = 3, .values = {bits(0.5f)}},
        // fmod(x, 0.7183): the values are the divisor and its reciprocal.
        {.name = "dest_fmod",
         .mode = 0,
         .unary = 6,
         .values = {bits(0.7183f), bits(1.0f / 0.7183f)},
         .values_on_init = true},
        {.name = "dest_fill", .mode = 0, .unary = 7, .values = {bits(2.5f)}, .rtol = 0.0f, .atol = 0.0f},
    };
    // The activations that take run-time values, on Dest under both loans. The tolerance is the SFPU approximations'
    // (as the SfpuOp tests).
    const std::tuple<const char*, std::uint32_t, std::vector<std::uint32_t>> activations[] = {
        {"relu_max", 3, {bits(0.5f)}},                           // threshold
        {"clamp", 4, {bits(-0.25f), bits(0.5f)}},                // min, max
        {"softplus", 5, {bits(2.0f), bits(0.5f), bits(20.0f)}},  // beta, 1 / beta, threshold
    };
    for (const auto& [name, unary, values] : activations) {
        for (const std::uint32_t mode : {0u, 1u}) {
            cases.push_back(
                {.name = std::string("dest_") + name + (mode == 1 ? "_pack_loan" : ""),
                 .mode = mode,
                 .unary = unary,
                 .values = values,
                 .rtol = 0.05f,
                 .atol = 0.05f});
        }
    }
    return cases;
}

void run_sfpu_case(distributed::MeshDevice& device, const SfpuCase& c) {
    constexpr std::uint32_t N = 4;
    const tt::DataFormat fmt = c.fp32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const std::uint32_t halves = c.fp32 ? 2 : 1;  // uint16 per element
    const bool pairs = c.mode == 2;               // in0 holds two tiles per output tile
    const Operand a = random_operand(fmt, pairs ? 2 * N : N, 11);
    const Operand b = random_operand(fmt, N, 23);

    ProgramIo io{
        .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/sfpu_compute_api_2_0.cpp",
        .inputs = {a.l1},
        .out_tiles = {N},
        .in_depth = {pairs ? 4u : 2u},
        .out_depth = {2},
        .ct_args =
            {{"num_tiles", N},
             {"mode", c.mode},
             {"unary", c.unary},
             {"init_values", c.values_on_init ? static_cast<std::uint32_t>(c.values.size()) : 0u},
             {"tile_values", c.values_on_init ? 0u : static_cast<std::uint32_t>(c.values.size())},
             {"face_r_dim", c.face_r_dim},
             {"faces_r", c.faces_r},
             {"faces_c", c.faces_c}},
        .rt_args = {{"v0", 0}, {"v1", 0}, {"v2", 0}},
        .fp32_dest = c.fp32,
        .fp32_l1 = c.fp32,
    };
    for (std::size_t k = 0; k < c.values.size(); ++k) {
        io.rt_args[k].second = c.values[k];
    }
    if (c.mode >= 4) {
        io.inputs.push_back(b.l1);
        io.in_depth.push_back(2);
    }
    // The SFPU thread owns every L1 end its ops read or write.
    if (c.mode == 3) {
        io.sfpu_in_mask = 0b01;
    } else if (c.mode == 4) {
        io.sfpu_in_mask = 0b11;
    } else if (c.mode >= 5) {
        io.sfpu_in_mask = 0b10;
    }
    io.sfpu_out = c.mode >= 3;

    const Tiles out = run_program(device, io).at(0);
    ASSERT_EQ(out.size(), N * TILE_ELEMS * halves);

    const auto value = [&](std::size_t k) { return std::bit_cast<float>(c.values.at(k)); };
    auto unary = [&](float x) -> float {
        switch (c.unary) {
            case 2: return x * x;
            case 3: return std::max(0.0f, std::min(x, value(0)));
            case 4: return std::clamp(x, value(0), value(1));
            case 5: return std::log1p(std::exp(value(0) * x)) / value(0);  // every input is below the threshold
            case 6: return std::fmod(x, value(0));
            case 7: return value(0);
            default: return std::exp(x);
        }
    };
    // A Dest op walks the rows a tile of the shape holds, four at a time: Dest row r of a 32x32 tile is element 16 * r.
    const bool dest_route = c.mode <= 2;
    const std::uint32_t faces = c.faces_r * c.faces_c;
    const std::uint32_t shape_elems = dest_route ? faces * c.face_r_dim * 16 : TILE_ELEMS;
    const std::uint32_t walked_elems = (shape_elems + 63) / 64 * 64;
    for (std::uint32_t i = 0; i < N * TILE_ELEMS; ++i) {
        const std::uint32_t tile = i / TILE_ELEMS, e = i % TILE_ELEMS;
        std::uint32_t bits = out[i * halves];
        if (c.fp32) {
            bits |= static_cast<std::uint32_t>(out[i * halves + 1]) << 16;
        }
        float got;
        if (c.fp32) {
            std::memcpy(&got, &bits, 4);
        } else {
            got = bf16_to_float(bits);
        }
        if (e >= walked_elems) {
            // Past the shape: the copy of the input (mode 2 writes a Dest tile no copy filled: nothing to check).
            if (!pairs) {
                ASSERT_EQ(got, a.vals[i]) << c.name << ": tile " << tile << " elem " << e << " is past the shape";
            }
            continue;
        }
        if (e >= shape_elems) {
            continue;  // the rows that round the shape up to 4
        }
        float want;
        switch (c.mode) {
            case 2: want = a.vals[2 * tile * TILE_ELEMS + e] + a.vals[(2 * tile + 1) * TILE_ELEMS + e]; break;
            case 4:
            case 5: want = a.vals[i] + b.vals[i]; break;
            case 6: want = a.vals[i] * a.vals[i] + b.vals[i]; break;
            default: want = unary(a.vals[i]); break;
        }
        // fmod jumps by the divisor where the input is a multiple of it: there the result may be either side's.
        const float tol = c.atol + c.rtol * std::fabs(want);
        const float err = std::fabs(got - want);
        const bool fmod_jump = c.unary == 6 && std::fabs(err - value(0)) <= tol;
        // The sentinel is a NaN, so a tile that was never written fails here too.
        ASSERT_TRUE(err <= tol || fmod_jump)
            << c.name << ": tile " << tile << " elem " << e << ": got " << got << " want " << want;
    }
}

class Quasar2_0Sfpu : public LLKQuasarMeshDeviceSingleCardFixture, public ::testing::WithParamInterface<SfpuCase> {};

TEST_P(Quasar2_0Sfpu, Run) { run_sfpu_case(*this->devices_.at(0), GetParam()); }

INSTANTIATE_TEST_SUITE_P(Quasar2_0, Quasar2_0Sfpu, ::testing::ValuesIn(sfpu_cases()), [](const auto& info) {
    return info.param.name;
});

}  // namespace
}  // namespace tt::tt_metal
