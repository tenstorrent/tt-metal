// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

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

// exp_tile with a float32 input scale (ScaleDType::Fp32) against exp_tile with a bfloat16 one (the default).
//
// For each DEST mode and each fp32 scale s (neither exact in fp16b), one core runs reader_unary -> eltwise_sfpu ->
// writer_unary three times over the same inputs:
//   - the Fp32 scale s: held against the host's exp(x * s), the product rounded to fp32;
//   - the Bf16 scale s >> 16 and the Fp32 scale s & 0xFFFF0000: bit-identical. The kernels multiply by the same
//     value two ways, the Bf16 one by an SFPMULI immediate and the Fp32 one by an SFPMUL with the scale in a register.
// exp_packthread_tile then runs the Fp32 scale s and the Bf16 scale s >> 16 on the pack thread, after the math thread
// commits the copied tile, and must match the math-thread exp_tile bit for bit.
// fp32 DEST takes the unpack-to-dest path from Float32 CBs; bf16 DEST uses Float16_b CBs and inputs exact in bf16.
// The inputs times s stay inside [-80, 80], where the fp32 DEST exp is within 2e-6 of the host and the bf16 DEST
// exp within 1 %. With the scale cut to fp16b, |x * s| up to 80 misses the golden by up to 30 % (s = log2(e)).

namespace tt::tt_metal {

namespace unit_tests::compute::sfpu::exp_scaled {

constexpr uint32_t kTileHW = 32 * 32;
constexpr uint32_t kNumTiles = 4;
constexpr uint32_t kNumValues = kNumTiles * kTileHW;
constexpr uint32_t kCbTiles = 2;
constexpr uint32_t kDramBankId = 0;       // single-bank DRAM buffers, as reader_unary and writer_unary address them
constexpr uint32_t kPerCoreBlockDim = 1;  // eltwise_sfpu compile arg 1: tiles per block
constexpr size_t kMaxReportedMismatches = 8;

// fp32 scales, neither exact in fp16b: log2(e) and -1/sqrt(128) (a negative attention scale).
constexpr uint32_t kScaleLog2e = 0x3FB8AA3B;
constexpr uint32_t kScaleNegInvSqrt128 = 0xBDB504F3;
// The largest |x * s| the stimulus reaches.
constexpr float kMaxScaledInput = 80.0f;

constexpr double kFp32ExpRelTol = 2e-6;
constexpr double kBf16ExpRelTol = 1e-2;

uint32_t to_bf16_bits(float f) { return std::bit_cast<uint32_t>(f) & 0xFFFF0000u; }

// Inputs with |x * s| <= kMaxScaledInput: uniform over the range, its ends, zeros, and small values; exact in bf16
// when bf16 is set.
std::vector<uint32_t> make_stimulus(float scale, bool bf16, uint32_t seed) {
    const float limit = kMaxScaledInput / std::fabs(scale);
    std::vector<float> v = {0.0f, -0.0f, 1.0f, -1.0f, 1e-3f, -1e-3f, limit, -limit};
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-limit, limit);
    while (v.size() < kNumValues) {
        v.push_back(dist(rng));
    }
    std::vector<uint32_t> bits(kNumValues);
    for (size_t i = 0; i < kNumValues; ++i) {
        bits[i] = bf16 ? to_bf16_bits(v[i]) : std::bit_cast<uint32_t>(v[i]);
    }
    return bits;
}

// 32-bit words -> the packed bf16 halves a Float16_b buffer holds, and back.
std::vector<uint32_t> pack_bf16(const std::vector<uint32_t>& fp32_bits) {
    std::vector<uint32_t> packed(fp32_bits.size() / 2);
    for (size_t i = 0; i < packed.size(); ++i) {
        packed[i] = (fp32_bits[2 * i] >> 16) | (fp32_bits[2 * i + 1] & 0xFFFF0000u);
    }
    return packed;
}

std::vector<uint32_t> unpack_bf16(const std::vector<uint32_t>& packed) {
    std::vector<uint32_t> fp32_bits(packed.size() * 2);
    for (size_t i = 0; i < packed.size(); ++i) {
        fp32_bits[2 * i] = packed[i] << 16;
        fp32_bits[2 * i + 1] = packed[i] & 0xFFFF0000u;
    }
    return fp32_bits;
}

// The chain over the input on one core, as SFPU_OP_CHAIN_0 on the math thread or, with pack_thread, as
// SFPU_OP_PACK_CHAIN_0 on the pack thread; input and output as fp32 bit patterns.
std::vector<uint32_t> run_chain(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const std::vector<uint32_t>& input,
    bool fp32_dest,
    const std::string& chain,
    bool pack_thread = false) {
    auto& cq = mesh_device->mesh_command_queue(0);
    const auto zero_coord = distributed::MeshCoordinate(0, 0);
    const auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    Program program = CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);
    const CoreCoord core = {0, 0};

    const tt::DataFormat format = fp32_dest ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const uint32_t tile_bytes = kTileHW * (fp32_dest ? sizeof(float) : sizeof(uint16_t));
    auto make_dram = [&](uint32_t bytes) {
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = bytes},
            distributed::DeviceLocalBufferConfig{
                .page_size = bytes, .buffer_type = BufferType::DRAM, .bottom_up = false},
            mesh_device.get());
    };
    auto in_buffer = make_dram(kNumTiles * tile_bytes);
    auto out_buffer = make_dram(kNumTiles * tile_bytes);

    for (auto cb : {CBIndex::c_0, CBIndex::c_16}) {
        CreateCircularBuffer(
            program_, core, CircularBufferConfig(kCbTiles * tile_bytes, {{cb, format}}).set_page_size(cb, tile_bytes));
    }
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

    std::vector<UnpackToDestMode> unpack_to_dest_mode(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    if (fp32_dest) {
        unpack_to_dest_mode[CBIndex::c_0] = UnpackToDestMode::UnpackToDestFp32;
    }
    CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp",
        core,
        ComputeConfig{
            .fp32_dest_acc_en = fp32_dest,
            .unpack_to_dest_mode = unpack_to_dest_mode,
            .math_approx_mode = false,
            .compile_args = {kNumTiles, kPerCoreBlockDim},
            .defines = {
                {"SFPU_OP_EXP_INCLUDE", "1"}, {pack_thread ? "SFPU_OP_PACK_CHAIN_0" : "SFPU_OP_CHAIN_0", chain}}});

    std::vector<uint32_t> in_host = fp32_dest ? input : pack_bf16(input);
    distributed::WriteShard(cq, in_buffer, in_host, zero_coord);
    SetRuntimeArgs(
        program_, reader_kernel, core, {static_cast<uint32_t>(in_buffer->address()), kDramBankId, kNumTiles});
    SetRuntimeArgs(
        program_, writer_kernel, core, {static_cast<uint32_t>(out_buffer->address()), kDramBankId, kNumTiles});
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint32_t> output;
    distributed::ReadShard(cq, output, out_buffer, zero_coord);
    return fp32_dest ? output : unpack_bf16(output);
}

std::string exp_tile_chain(uint32_t scale_fp16b) {
    return fmt::format("exp_tile_init(); exp_tile<false, true>(0, VectorMode::RC, 0x{:04x});", scale_fp16b);
}

std::string exp_tile_fp32_scale_chain(uint32_t scale_fp32) {
    return fmt::format(
        "exp_tile_init(); exp_tile<false, true, InputClamping::ClampToNegative, 8, DST_ACCUM_MODE, ScaleDType::Fp32>"
        "(0, VectorMode::RC, 0x{:08x}u);",
        scale_fp32);
}

// exp_packthread_tile, then a wait for the SFPU before the pack reads DEST.
std::string exp_packthread_chain(uint32_t scale, bool fp32_scale) {
    return fmt::format(
        "exp_packthread_tile_init(); exp_packthread_tile<false, true, InputClamping::ClampToNegative, 8, "
        "DST_ACCUM_MODE, ScaleDType::{}>(0, VectorMode::RC, 0x{:x}u); "
        "PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));",
        fp32_scale ? "Fp32" : "Bf16",
        scale);
}

// Elements where a and b differ, logging the first few.
size_t count_bit_mismatches(
    const std::vector<uint32_t>& a,
    const std::vector<uint32_t>& b,
    const std::string& what,
    const char* a_name,
    const char* b_name) {
    size_t mismatches = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            if (mismatches < kMaxReportedMismatches) {
                log_error(tt::LogTest, "{}: element {}: {} 0x{:08x}, {} 0x{:08x}", what, i, a_name, a[i], b_name, b[i]);
            }
            ++mismatches;
        }
    }
    return mismatches;
}

void check_exp_scaled(const std::shared_ptr<distributed::MeshDevice>& mesh_device, bool fp32_dest, uint32_t scale) {
    const float s = std::bit_cast<float>(scale);
    const auto input = make_stimulus(s, /*bf16=*/!fp32_dest, /*seed=*/20261209);
    const double rel_tol = fp32_dest ? kFp32ExpRelTol : kBf16ExpRelTol;
    const std::string what = fmt::format("{} DEST, scale 0x{:08x}", fp32_dest ? "fp32" : "bf16", scale);

    // The Fp32 scale against the host.
    const auto scaled = run_chain(mesh_device, input, fp32_dest, exp_tile_fp32_scale_chain(scale));
    ASSERT_EQ(scaled.size(), input.size());
    size_t host_mismatches = 0;
    double max_rel_err = 0.0;
    for (size_t i = 0; i < input.size(); ++i) {
        const float x = std::bit_cast<float>(input[i]) * s;  // the kernel's fp32 product
        const double ref = std::exp(static_cast<double>(x));
        const double y = std::bit_cast<float>(scaled[i]);
        const double rel_err = std::fabs(y - ref) / ref;
        max_rel_err = std::max(max_rel_err, rel_err);
        if (!(rel_err <= rel_tol)) {
            if (host_mismatches < kMaxReportedMismatches) {
                log_error(
                    tt::LogTest, "{}: element {}: x * s = {:.9g}, device {:.9g}, host {:.9g}", what, i, x, y, ref);
            }
            ++host_mismatches;
        }
    }
    log_info(
        tt::LogTest,
        "exp_tile, Fp32 scale, {}: {} host mismatches over {} values, max relative error {:.3g}",
        what,
        host_mismatches,
        input.size(),
        max_rel_err);
    EXPECT_EQ(host_mismatches, 0u);

    // The same value as a Bf16 scale (SFPMULI immediate) and as an Fp32 scale (SFPMUL by a register), bit for bit.
    const auto via_exp_tile = run_chain(mesh_device, input, fp32_dest, exp_tile_chain(scale >> 16));
    const auto via_scaled = run_chain(mesh_device, input, fp32_dest, exp_tile_fp32_scale_chain(scale & 0xFFFF0000u));
    ASSERT_EQ(via_exp_tile.size(), input.size());
    ASSERT_EQ(via_scaled.size(), input.size());
    EXPECT_EQ(count_bit_mismatches(via_exp_tile, via_scaled, what, "Bf16 scale", "Fp32 scale"), 0u);

    // exp_packthread_tile on the pack thread against exp_tile on the math thread, for both encodings.
    const auto pack_fp32 = run_chain(
        mesh_device, input, fp32_dest, exp_packthread_chain(scale, /*fp32_scale=*/true), /*pack_thread=*/true);
    const auto pack_bf16 = run_chain(
        mesh_device, input, fp32_dest, exp_packthread_chain(scale >> 16, /*fp32_scale=*/false), /*pack_thread=*/true);
    ASSERT_EQ(pack_fp32.size(), input.size());
    ASSERT_EQ(pack_bf16.size(), input.size());
    EXPECT_EQ(count_bit_mismatches(pack_fp32, scaled, what, "pack thread Fp32", "math thread Fp32"), 0u);
    EXPECT_EQ(count_bit_mismatches(pack_bf16, via_exp_tile, what, "pack thread Bf16", "math thread Bf16"), 0u);
}

void check_all_scales(const std::shared_ptr<distributed::MeshDevice>& mesh_device, bool fp32_dest) {
    for (uint32_t scale : {kScaleLog2e, kScaleNegInvSqrt128}) {
        check_exp_scaled(mesh_device, fp32_dest, scale);
    }
}

}  // namespace unit_tests::compute::sfpu::exp_scaled

TEST_F(LLKMeshDeviceFixture, TensixSfpuExpFp32ScaleFp32Dest) {
    using namespace unit_tests::compute::sfpu::exp_scaled;
    for (const auto& mesh_device : this->devices_) {
        if (mesh_device->arch() == tt::ARCH::QUASAR) {
            GTEST_SKIP() << "Quasar's exp does not take an input scale";
        }
        check_all_scales(mesh_device, /*fp32_dest=*/true);
    }
}

TEST_F(LLKMeshDeviceFixture, TensixSfpuExpFp32ScaleBf16Dest) {
    using namespace unit_tests::compute::sfpu::exp_scaled;
    for (const auto& mesh_device : this->devices_) {
        if (mesh_device->arch() == tt::ARCH::QUASAR) {
            GTEST_SKIP() << "Quasar's exp does not take an input scale";
        }
        check_all_scales(mesh_device, /*fp32_dest=*/false);
    }
}

}  // namespace tt::tt_metal
