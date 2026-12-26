// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-logger/tt-logger.hpp>

#include <impl/context/metal_context.hpp>

#include "llk_device_fixture.hpp"

// A/B test of the fp32-accurate exp_tile on Blackhole: the recorded replay form (default build) against the sfpi
// form (DISABLE_SFPLOADMACRO), bit for bit, over fp32 inputs that cover every exponent with both signs (zeros,
// subnormals, infinities and NaNs included), the Juffa breakpoints with their ulp neighbours and the rounding ties
// of round(a / ln2), unscaled and with a runtime input scale (scale_en): an fp16b one (ScaleDType::Bf16) and an
// fp32 one, not exact in fp16b (ScaleDType::Fp32). The sfpi form is also held against the host:
// within kFp32ExpRelTol on [-87, 88], +Inf above the overflow threshold, +0 below the underflow threshold and for
// -Inf, NaN for NaN.
//
// One core runs reader_unary -> eltwise_sfpu (exp_tile_init(); exp_tile(0);) -> writer_unary with Float32 CBs; the
// input takes the unpack-to-dest path so every input bit pattern reaches DST unchanged.
//
// TensixSfpuExpFp32ReplayBitExactShapes* repeat the comparison for the other call shapes (ExpShape): 1, 2, 3 and 5
// vectors per face with VectorMode::R, where the replay form computes a last vector alone or a single pair, and one
// 32-vector call over the tile. The elements a shape does not compute hold a marker that must come back unchanged.
//
// TensixSfpuExp*MatmulAfterExp run matmul -> exp -> matmul under one matmul_init: the replayed exp must leave
// the FPU's replay slots, where matmul keeps its recorded MVMUL sequence, intact.

namespace tt::tt_metal {

namespace unit_tests::compute::sfpu::exp_fp32_replay {

constexpr uint32_t kTileHW = 32 * 32;
constexpr uint32_t kTileBytes = kTileHW * sizeof(float);
constexpr uint32_t kNumTiles = 64;
constexpr uint32_t kNumValues = kNumTiles * kTileHW;
constexpr uint32_t kCbTiles = 2;
constexpr uint32_t kDramBankId = 0;  // single-bank DRAM buffers, as reader_unary and writer_unary address them
constexpr size_t kMaxReportedMismatches = 8;
constexpr uint32_t kPerCoreBlockDim = 1;  // eltwise_sfpu compile arg 1: tiles per block
constexpr uint32_t kDestRowElements = 16;  // elements of a tile per DEST row: element i is in row i / 16, column i % 16
constexpr uint32_t kVectorRows = 4;        // DEST rows an SFPU vector spans, taking every other column
constexpr uint32_t kFaceVectors = 8;       // SFPU vectors per face: two per band of kVectorRows rows
// What the elements a call shape does not compute hold. A normal fp32 value (-7.997...), so an exp over it by
// mistake changes it.
constexpr uint32_t kUntouchedMarker = 0xC0FFEE00u;

// A call shape of exp_tile: its vector mode and its `iterations` template argument, the SFPU vectors per kernel call.
// The dispatcher calls the kernel once per face the mode walks, call c starting at face c (RC: all four faces, R:
// faces 0 and 1), or once from the start of the tile (None).
struct ExpShape {
    const char* vector_mode;  // the VectorMode enumerator, as the SFPU_OP_CHAIN_0 define spells it
    uint32_t calls;           // kernel calls per tile
    uint32_t iterations;      // SFPU vectors per call

    // Whether exp_tile computes element i of a tile. Vector v of a tile holds 32 elements of DEST rows
    // 4 * (v / 2) .. 4 * (v / 2) + 3: their even columns when v is even, their odd columns when v is odd.
    bool computes(uint32_t i) const {
        const uint32_t row = i / kDestRowElements;
        const uint32_t vector = 2 * (row / kVectorRows) + (i % 2);
        for (uint32_t call = 0; call < calls; ++call) {
            const uint32_t first = call * kFaceVectors;
            if (vector >= first && vector < first + iterations) {
                return true;
            }
        }
        return false;
    }
    std::string name() const { return fmt::format("VectorMode::{} x {}", vector_mode, iterations); }
};

// exp_tile's defaults, the shape of an eltwise op: every face, all 8 vectors of it.
constexpr ExpShape kShapePerFace{"RC", 4, 8};
// kda_decode's shape (VectorMode::R with an odd `iterations`) and its neighbours: one vector alone, one pair alone,
// one pair and a vector, two pairs and a vector. Faces 2 and 3 and the vectors behind the count are not computed.
// Then sdpa's shape: one call over the whole tile.
constexpr ExpShape kOtherShapes[] = {{"R", 2, 1}, {"R", 2, 2}, {"R", 2, 3}, {"R", 2, 5}, {"None", 1, 32}};

// A runtime input scale (scale_en): an fp16b one (ScaleDType::Bf16) or an fp32 one (ScaleDType::Fp32).
struct ExpScale {
    uint32_t bits;  // fp16b for ScaleDType::Bf16, fp32 for ScaleDType::Fp32
    bool fp32;

    float value() const { return std::bit_cast<float>(fp32 ? bits : bits << 16); }
    std::string name() const { return fp32 ? fmt::format("fp32 0x{:08x}", bits) : fmt::format("fp16b 0x{:04x}", bits); }
    // The init and the call over `shape`, as an SFPU_OP_CHAIN_0 define.
    std::string chain(const ExpShape& shape) const {
        return fp32 ? fmt::format(
                          "exp_tile_init(); exp_tile<false, true, InputClamping::ClampToNegative, {}, DST_ACCUM_MODE, "
                          "ScaleDType::Fp32>(0, VectorMode::{}, 0x{:08x}u);",
                          shape.iterations,
                          shape.vector_mode,
                          bits)
                    : fmt::format(
                          "exp_tile_init(); exp_tile<false, true, InputClamping::ClampToNegative, {}>(0, "
                          "VectorMode::{}, 0x{:04x});",
                          shape.iterations,
                          shape.vector_mode,
                          bits);
    }
};

// fp16b scales (ScaleDType::Bf16): 1.5 and -0.5.
constexpr ExpScale kScalePos{0x3FC0, false};
constexpr ExpScale kScaleNeg{0xBF00, false};
// fp32 scales (ScaleDType::Fp32), neither exact in fp16b: 1/sqrt(128) (an attention scale) and -log2(e).
constexpr ExpScale kScaleFp32Pos{0x3DB504F3, true};
constexpr ExpScale kScaleFp32Neg{0xBFB8AA3B, true};
// Relative bounds on exp against the host. The fp32 body is the accurate exp, within 2e-6 on [-87, 88]. The bf16
// body's exp_21f polynomial plus the rounding to bf16 is within 1 %, the bound test_sfpu_compute.cpp holds it to.
constexpr double kFp32ExpRelTol = 2e-6;
constexpr double kBf16ExpRelTol = 1e-2;

constexpr float kLn2 = std::numbers::ln2_v<float>;
constexpr float kExpOverflow = 88.72283905f;     // ln(FLT_MAX)
constexpr float kExpUnderflow = -87.33654475f;   // ln(FLT_MIN): the kernel flushes every result below it to +0
constexpr float kExpSubnormal = -103.97207708f;  // ln(smallest subnormal)

float nudge(float f, int ulps) { return std::bit_cast<float>(std::bit_cast<int32_t>(f) + ulps); }

// Deterministic fp32 stimulus: special values, breakpoints, multiples and half-multiples of ln2, every exponent
// and sign with random mantissas, then uniform values over the finite range of the function.
std::vector<uint32_t> make_stimulus(uint32_t seed) {
    std::vector<uint32_t> v;
    v.reserve(kNumValues);
    auto push_bits = [&](uint32_t b) { v.push_back(b); };
    auto push_f = [&](float f) { v.push_back(std::bit_cast<uint32_t>(f)); };

    for (uint32_t b :
         {0x00000000u,
          0x80000000u,
          0x7F800000u,
          0xFF800000u,
          0x7FC00000u,
          0xFFC00000u,
          0x7F800001u,
          0xFF800001u,
          0x7FBFFFFFu,
          0xFFBFFFFFu,
          0x00000001u,
          0x80000001u,
          0x007FFFFFu,
          0x807FFFFFu,
          0x00800000u,
          0x80800000u,
          0x7F7FFFFFu,
          0xFF7FFFFFu}) {
        push_bits(b);
    }
    for (float f :
         {kExpOverflow,
          88.0f,
          89.0f,
          kExpUnderflow,
          -87.3f,
          -87.4f,
          kExpSubnormal,
          -103.9f,
          -104.0f,
          0.5f * kLn2,
          -0.5f * kLn2,
          kLn2,
          -kLn2,
          1.0f,
          -1.0f,
          1e-20f,
          -1e-20f}) {
        for (int ulps = -2; ulps <= 2; ++ulps) {
            push_f(nudge(f, ulps));
        }
    }
    for (int k = -150; k <= 130; ++k) {
        for (int ulps = -1; ulps <= 1; ++ulps) {
            push_f(nudge(static_cast<float>(k) * kLn2, ulps));
            push_f(nudge((static_cast<float>(k) + 0.5f) * kLn2, ulps));
        }
    }
    std::mt19937 rng(seed);
    constexpr uint32_t kPerExponentAndSign = 78;
    for (uint32_t e = 0; e < 256; ++e) {
        for (uint32_t s = 0; s < 2; ++s) {
            for (uint32_t n = 0; n < kPerExponentAndSign; ++n) {
                push_bits((s << 31) | (e << 23) | (rng() & 0x7FFFFFu));
            }
        }
    }
    std::uniform_real_distribution<float> dense(-110.0f, 95.0f);
    while (v.size() < kNumValues) {
        push_f(dense(rng));
    }
    v.resize(kNumValues);
    return v;
}

// The values make_stimulus pushes before it starts drawing from its generator: the special bit patterns, the
// breakpoints with their neighbours and the multiples and half-multiples of ln2.
constexpr size_t kDirectedValues = 18 + 17 * 5 + 281 * 6;

// The stimulus laid out for `shape`: the elements the shape computes take the directed values in order and then an
// even sample of the rest of the stimulus; the elements it does not compute take kUntouchedMarker. For a shape that
// computes every element this is the stimulus itself.
std::vector<uint32_t> place_stimulus(const std::vector<uint32_t>& stimulus, const ExpShape& shape) {
    size_t computed = 0;
    for (uint32_t i = 0; i < kTileHW; ++i) {
        computed += shape.computes(i) ? 1 : 0;
    }
    computed *= stimulus.size() / kTileHW;
    const size_t stride =
        computed > kDirectedValues ? (stimulus.size() - kDirectedValues) / (computed - kDirectedValues) : 1;

    std::vector<uint32_t> placed(stimulus.size());
    size_t next = 0;
    for (size_t i = 0; i < placed.size(); ++i) {
        if (shape.computes(i % kTileHW)) {
            placed[i] = stimulus[next < kDirectedValues ? next : kDirectedValues + (next - kDirectedValues) * stride];
            ++next;
        } else {
            placed[i] = kUntouchedMarker;
        }
    }
    return placed;
}

// exp_tile over the input on one core, unscaled or with scale_en and the given scale, in the given call shape;
// plain_path builds the kernel with DISABLE_SFPLOADMACRO.
std::vector<uint32_t> run_exp(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const std::vector<uint32_t>& input,
    bool plain_path,
    std::optional<ExpScale> scale = std::nullopt,
    const ExpShape& shape = kShapePerFace) {
    auto& cq = mesh_device->mesh_command_queue(0);
    const auto zero_coord = distributed::MeshCoordinate(0, 0);
    const auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    Program program = CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);
    const CoreCoord core = {0, 0};

    auto make_dram = [&](uint32_t bytes) {
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = bytes},
            distributed::DeviceLocalBufferConfig{
                .page_size = bytes, .buffer_type = BufferType::DRAM, .bottom_up = false},
            mesh_device.get());
    };
    auto in_buffer = make_dram(kNumTiles * kTileBytes);
    auto out_buffer = make_dram(kNumTiles * kTileBytes);

    CreateCircularBuffer(
        program_,
        core,
        CircularBufferConfig(kCbTiles * kTileBytes, {{CBIndex::c_0, tt::DataFormat::Float32}})
            .set_page_size(CBIndex::c_0, kTileBytes));
    CreateCircularBuffer(
        program_,
        core,
        CircularBufferConfig(kCbTiles * kTileBytes, {{CBIndex::c_16, tt::DataFormat::Float32}})
            .set_page_size(CBIndex::c_16, kTileBytes));

    auto reader_kernel = CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    auto writer_kernel = CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

    const std::string chain = scale ? scale->chain(shape)
                                    : fmt::format(
                                          "exp_tile_init(); exp_tile<false, false, InputClamping::ClampToNegative, "
                                          "{}>(0, VectorMode::{});",
                                          shape.iterations,
                                          shape.vector_mode);
    std::map<std::string, std::string> defines = {{"SFPU_OP_EXP_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", chain}};
    if (plain_path) {
        defines["DISABLE_SFPLOADMACRO"] = "1";
    }
    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_to_dest_mode[CBIndex::c_0] = UnpackToDestMode::UnpackToDestFp32;
    CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp",
        core,
        ComputeConfig{
            .fp32_dest_acc_en = true,
            .unpack_to_dest_mode = unpack_to_dest_mode,
            .math_approx_mode = false,
            .compile_args = {kNumTiles, kPerCoreBlockDim},
            .defines = defines});

    std::vector<uint32_t> in_host = input;
    distributed::WriteShard(cq, in_buffer, in_host, zero_coord);
    SetRuntimeArgs(
        program_, reader_kernel, core, {static_cast<uint32_t>(in_buffer->address()), kDramBankId, kNumTiles});
    SetRuntimeArgs(
        program_, writer_kernel, core, {static_cast<uint32_t>(out_buffer->address()), kDramBankId, kNumTiles});
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint32_t> output;
    distributed::ReadShard(cq, output, out_buffer, zero_coord);
    return output;
}

// The sfpi form against the host, per the kernel's documented contract, over the elements `shape` computes; with a
// scale the kernel's input is the fp32 product of the value and the scale.
size_t count_host_mismatches(
    const std::vector<uint32_t>& input,
    const std::vector<uint32_t>& output,
    std::optional<ExpScale> scale = std::nullopt,
    const ExpShape& shape = kShapePerFace) {
    const float s = scale ? scale->value() : 1.0f;
    size_t mismatches = 0;
    for (size_t i = 0; i < input.size(); ++i) {
        if (!shape.computes(i % kTileHW)) {
            continue;
        }
        const float x = std::bit_cast<float>(input[i]) * s;
        const float y = std::bit_cast<float>(output[i]);
        bool ok = true;
        if (std::isnan(x)) {
            ok = std::isnan(y);
        } else if (x > 88.8f) {
            ok = output[i] == 0x7F800000u;
        } else if (x < -87.4f) {  // below ln(FLT_MIN), with a margin for rounding at the threshold
            ok = output[i] == 0u;
        } else if (x >= -87.0f && x <= 88.0f) {
            const double ref = std::exp(static_cast<double>(x));
            ok = std::fabs(static_cast<double>(y) - ref) <= kFp32ExpRelTol * ref;
        }
        if (!ok) {
            if (mismatches < kMaxReportedMismatches) {
                log_error(tt::LogTest, "exp host mismatch at {}: x={:.9g} device={:.9g}", i, x, y);
            }
            ++mismatches;
        }
    }
    return mismatches;
}

// The elements `shape` does not compute, which must come back with the bits they went in with: the input is unpacked
// straight into an fp32 DEST and packed as Float32.
size_t count_changed_untouched(
    const std::vector<uint32_t>& input, const std::vector<uint32_t>& output, const ExpShape& shape, const char* form) {
    size_t changed = 0;
    for (size_t i = 0; i < input.size(); ++i) {
        if (shape.computes(i % kTileHW) || output[i] == input[i]) {
            continue;
        }
        if (changed < kMaxReportedMismatches) {
            log_error(
                tt::LogTest,
                "exp {} form changed element {} outside {}: 0x{:08x} became 0x{:08x}",
                form,
                i,
                shape.name(),
                input[i],
                output[i]);
        }
        ++changed;
    }
    return changed;
}

}  // namespace unit_tests::compute::sfpu::exp_fp32_replay

namespace unit_tests::compute::sfpu::exp_fp32_replay {

// Replay against sfpi, bit for bit, and sfpi against the host, in the given call shape; the elements the shape does
// not compute against the input.
void check_replay_against_sfpi(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    std::optional<ExpScale> scale,
    const ExpShape& shape = kShapePerFace) {
    const auto input = place_stimulus(make_stimulus(/*seed=*/20261001), shape);
    const auto plain = run_exp(mesh_device, input, /*plain_path=*/true, scale, shape);
    const auto replay = run_exp(mesh_device, input, /*plain_path=*/false, scale, shape);
    ASSERT_EQ(plain.size(), input.size());
    ASSERT_EQ(replay.size(), input.size());

    size_t ab_mismatches = 0;
    for (size_t i = 0; i < input.size(); ++i) {
        if (plain[i] != replay[i]) {
            if (ab_mismatches < kMaxReportedMismatches) {
                log_error(
                    tt::LogTest,
                    "exp A/B mismatch at {}: x={:.9g} (0x{:08x}) sfpi=0x{:08x} replay=0x{:08x}",
                    i,
                    std::bit_cast<float>(input[i]),
                    input[i],
                    plain[i],
                    replay[i]);
            }
            ++ab_mismatches;
        }
    }
    log_info(
        tt::LogTest,
        "exp fp32 A/B over {} values, {}, scale {}: {} mismatches",
        input.size(),
        shape.name(),
        scale ? scale->name() : std::string("none"),
        ab_mismatches);
    EXPECT_EQ(ab_mismatches, 0u);
    EXPECT_EQ(count_host_mismatches(input, plain, scale, shape), 0u);
    EXPECT_EQ(count_changed_untouched(input, plain, shape, "sfpi"), 0u);
    EXPECT_EQ(count_changed_untouched(input, replay, shape, "replay"), 0u);
}

// matmul_exp_matmul.cpp on one core; returns its two output tiles. With a scale, the exp between the products is
// exp_tile<false, true> with an fp16b (ScaleDType::Bf16) or an fp32 (ScaleDType::Fp32) scale. The CBs stay
// Float32 in either DEST mode; the inputs are exact in bf16.
std::vector<uint32_t> run_matmul_exp_matmul(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const std::vector<uint32_t>& a,
    const std::vector<uint32_t>& b,
    bool exp_between,
    bool fp32_dest_acc_en,
    std::optional<ExpScale> scale) {
    auto& cq = mesh_device->mesh_command_queue(0);
    const auto zero_coord = distributed::MeshCoordinate(0, 0);
    const auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    Program program = CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);
    const CoreCoord core = {0, 0};

    auto make_dram = [&](uint32_t bytes) {
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = bytes},
            distributed::DeviceLocalBufferConfig{
                .page_size = bytes, .buffer_type = BufferType::DRAM, .bottom_up = false},
            mesh_device.get());
    };
    auto a_buffer = make_dram(kTileBytes);
    auto b_buffer = make_dram(kTileBytes);
    auto out_buffer = make_dram(2 * kTileBytes);

    for (auto [cb, tiles] : {std::pair{CBIndex::c_0, 1u}, std::pair{CBIndex::c_1, 1u}, std::pair{CBIndex::c_16, 2u}}) {
        CreateCircularBuffer(
            program_,
            core,
            CircularBufferConfig(tiles * kTileBytes, {{cb, tt::DataFormat::Float32}}).set_page_size(cb, kTileBytes));
    }
    auto reader_kernel = CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    auto writer_kernel = CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    std::map<std::string, std::string> defines;
    if (exp_between) {
        defines["EXP_BETWEEN"] = "1";
        if (scale) {
            defines["EXP_SCALE"] =
                scale->fp32 ? fmt::format("0x{:08x}u", scale->bits) : fmt::format("0x{:04x}", scale->bits);
            if (scale->fp32) {
                defines["EXP_SCALE_FP32"] = "1";
            }
        }
    }
    CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/compute/matmul_exp_matmul.cpp",
        core,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = fp32_dest_acc_en,
            .math_approx_mode = false,
            .defines = defines});

    std::vector<uint32_t> a_host = a;
    std::vector<uint32_t> b_host = b;
    distributed::WriteShard(cq, a_buffer, a_host, zero_coord);
    distributed::WriteShard(cq, b_buffer, b_host, zero_coord);
    SetRuntimeArgs(
        program_,
        reader_kernel,
        core,
        {static_cast<uint32_t>(a_buffer->address()),
         kDramBankId,
         static_cast<uint32_t>(b_buffer->address()),
         kDramBankId,
         1u});
    SetRuntimeArgs(program_, writer_kernel, core, {static_cast<uint32_t>(out_buffer->address()), kDramBankId, 2u});
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint32_t> output;
    distributed::ReadShard(cq, output, out_buffer, zero_coord);
    return output;
}

}  // namespace unit_tests::compute::sfpu::exp_fp32_replay

TEST_F(LLKBlackholeSingleCardFixture, TensixSfpuExpFp32ReplayBitExact) {
    using namespace unit_tests::compute::sfpu::exp_fp32_replay;
    if (MetalContext::instance().rtoptions().get_disable_sfploadmacro()) {
        GTEST_SKIP() << "TT_METAL_DISABLE_SFPLOADMACRO builds both forms as sfpi; the A/B comparison would be vacuous";
    }
    check_replay_against_sfpi(this->devices_.at(0), /*scale=*/std::nullopt);
}

TEST_F(LLKBlackholeSingleCardFixture, TensixSfpuExpFp32ReplayBitExactScaled) {
    using namespace unit_tests::compute::sfpu::exp_fp32_replay;
    if (MetalContext::instance().rtoptions().get_disable_sfploadmacro()) {
        GTEST_SKIP() << "TT_METAL_DISABLE_SFPLOADMACRO builds both forms as sfpi; the A/B comparison would be vacuous";
    }
    check_replay_against_sfpi(this->devices_.at(0), kScalePos);
    check_replay_against_sfpi(this->devices_.at(0), kScaleNeg);
}

// ScaleDType::Fp32: the scale is an fp32 register operand, reloaded before every replay, not an fp16b immediate.
TEST_F(LLKBlackholeSingleCardFixture, TensixSfpuExpFp32ReplayBitExactScaledFp32) {
    using namespace unit_tests::compute::sfpu::exp_fp32_replay;
    if (MetalContext::instance().rtoptions().get_disable_sfploadmacro()) {
        GTEST_SKIP() << "TT_METAL_DISABLE_SFPLOADMACRO builds both forms as sfpi; the A/B comparison would be vacuous";
    }
    check_replay_against_sfpi(this->devices_.at(0), kScaleFp32Pos);
    check_replay_against_sfpi(this->devices_.at(0), kScaleFp32Neg);
}

// The other call shapes: with an odd `iterations` the last vector of a call runs alone, with 2 one pair is recorded
// and never replayed, with 32 the replay loop runs 15 times. Unscaled, then with an fp16b and with an fp32 scale.
TEST_F(LLKBlackholeSingleCardFixture, TensixSfpuExpFp32ReplayBitExactShapes) {
    using namespace unit_tests::compute::sfpu::exp_fp32_replay;
    if (MetalContext::instance().rtoptions().get_disable_sfploadmacro()) {
        GTEST_SKIP() << "TT_METAL_DISABLE_SFPLOADMACRO builds both forms as sfpi; the A/B comparison would be vacuous";
    }
    for (const ExpShape& shape : kOtherShapes) {
        SCOPED_TRACE(shape.name());
        check_replay_against_sfpi(this->devices_.at(0), /*scale=*/std::nullopt, shape);
    }
}

TEST_F(LLKBlackholeSingleCardFixture, TensixSfpuExpFp32ReplayBitExactShapesScaled) {
    using namespace unit_tests::compute::sfpu::exp_fp32_replay;
    if (MetalContext::instance().rtoptions().get_disable_sfploadmacro()) {
        GTEST_SKIP() << "TT_METAL_DISABLE_SFPLOADMACRO builds both forms as sfpi; the A/B comparison would be vacuous";
    }
    for (const ExpShape& shape : kOtherShapes) {
        SCOPED_TRACE(shape.name());
        check_replay_against_sfpi(this->devices_.at(0), kScalePos, shape);
    }
}

TEST_F(LLKBlackholeSingleCardFixture, TensixSfpuExpFp32ReplayBitExactShapesScaledFp32) {
    using namespace unit_tests::compute::sfpu::exp_fp32_replay;
    if (MetalContext::instance().rtoptions().get_disable_sfploadmacro()) {
        GTEST_SKIP() << "TT_METAL_DISABLE_SFPLOADMACRO builds both forms as sfpi; the A/B comparison would be vacuous";
    }
    for (const ExpShape& shape : kOtherShapes) {
        SCOPED_TRACE(shape.name());
        check_replay_against_sfpi(this->devices_.at(0), kScaleFp32Pos, shape);
    }
}

namespace unit_tests::compute::sfpu::exp_fp32_replay {

// matmul -> exp -> matmul under one matmul_init, against the same run without the exp. The second product must be
// bit-identical to the first; the exp'd first tile is held against the host within exp_rel_tol of exp(scale * p).
void check_matmul_after_exp(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    bool fp32_dest_acc_en,
    std::optional<ExpScale> scale,
    double exp_rel_tol) {
    std::mt19937 rng(20261021);
    std::uniform_int_distribution<int> k(-2, 2);
    std::vector<uint32_t> a(kTileHW);
    std::vector<uint32_t> b(kTileHW);
    for (auto* m : {&a, &b}) {
        for (auto& w : *m) {
            w = std::bit_cast<uint32_t>(static_cast<float>(k(rng)) / 8.0f);
        }
    }
    const auto reference = run_matmul_exp_matmul(mesh_device, a, b, /*exp_between=*/false, fp32_dest_acc_en, scale);
    const auto with_exp = run_matmul_exp_matmul(mesh_device, a, b, /*exp_between=*/true, fp32_dest_acc_en, scale);
    ASSERT_EQ(reference.size(), 2 * kTileHW);
    ASSERT_EQ(with_exp.size(), 2 * kTileHW);

    const double s = scale ? static_cast<double>(scale->value()) : 1.0;
    size_t nonzero = 0;
    size_t product_mismatches = 0;
    size_t exp_mismatches = 0;
    for (size_t i = 0; i < kTileHW; ++i) {
        const float p = std::bit_cast<float>(reference[i]);
        nonzero += p != 0.0f;
        // The first product of the reference run, unchanged by the second one and by an exp in between.
        if (reference[kTileHW + i] != reference[i] || with_exp[kTileHW + i] != reference[i]) {
            if (product_mismatches < kMaxReportedMismatches) {
                log_error(
                    tt::LogTest,
                    "product after exp, element {}: expected 0x{:08x}, got 0x{:08x}",
                    i,
                    reference[i],
                    with_exp[kTileHW + i]);
            }
            ++product_mismatches;
        }
        const double e = std::exp(s * static_cast<double>(p));
        if (std::fabs(static_cast<double>(std::bit_cast<float>(with_exp[i])) - e) > exp_rel_tol * e) {
            ++exp_mismatches;
        }
    }
    log_info(
        tt::LogTest,
        "matmul -> exp -> matmul ({} DEST, scale {}): {} product mismatches, {} exp mismatches ({} nonzero products)",
        fp32_dest_acc_en ? "fp32" : "bf16",
        scale ? scale->name() : std::string("none"),
        product_mismatches,
        exp_mismatches,
        nonzero);
    EXPECT_GT(nonzero, kTileHW / 2);
    EXPECT_EQ(product_mismatches, 0u);
    EXPECT_EQ(exp_mismatches, 0u);
}

}  // namespace unit_tests::compute::sfpu::exp_fp32_replay

TEST_F(LLKBlackholeSingleCardFixture, TensixSfpuExpFp32MatmulAfterExp) {
    using namespace unit_tests::compute::sfpu::exp_fp32_replay;
    check_matmul_after_exp(
        this->devices_.at(0), /*fp32_dest_acc_en=*/true, /*scale=*/std::nullopt, /*exp_rel_tol=*/kFp32ExpRelTol);
}

// bf16 DEST: the unscaled bf16 body is 16 words and fills the SFPU's replay slots exactly.
TEST_F(LLKBlackholeSingleCardFixture, TensixSfpuExpBf16MatmulAfterExp) {
    using namespace unit_tests::compute::sfpu::exp_fp32_replay;
    check_matmul_after_exp(
        this->devices_.at(0), /*fp32_dest_acc_en=*/false, /*scale=*/std::nullopt, /*exp_rel_tol=*/kBf16ExpRelTol);
}

// bf16 DEST with an input scale: the body is 17 words, one more than the SFPU's replay slots.
TEST_F(LLKBlackholeSingleCardFixture, TensixSfpuExpBf16ScaledMatmulAfterExp) {
    using namespace unit_tests::compute::sfpu::exp_fp32_replay;
    check_matmul_after_exp(
        this->devices_.at(0), /*fp32_dest_acc_en=*/false, /*scale=*/kScalePos, /*exp_rel_tol=*/kBf16ExpRelTol);
}

// ScaleDType::Fp32: the fp32 DEST head is 16 words, all of the SFPU's replay slots, and the bf16 DEST body
// is 17 words, as for exp_tile with a scale.
TEST_F(LLKBlackholeSingleCardFixture, TensixSfpuExpFp32ScaledFp32MatmulAfterExp) {
    using namespace unit_tests::compute::sfpu::exp_fp32_replay;
    check_matmul_after_exp(
        this->devices_.at(0), /*fp32_dest_acc_en=*/true, /*scale=*/kScaleFp32Pos, /*exp_rel_tol=*/kFp32ExpRelTol);
}

TEST_F(LLKBlackholeSingleCardFixture, TensixSfpuExpBf16ScaledFp32MatmulAfterExp) {
    using namespace unit_tests::compute::sfpu::exp_fp32_replay;
    check_matmul_after_exp(
        this->devices_.at(0), /*fp32_dest_acc_en=*/false, /*scale=*/kScaleFp32Pos, /*exp_rel_tol=*/kBf16ExpRelTol);
}

}  // namespace tt::tt_metal
