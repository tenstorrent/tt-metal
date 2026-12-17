// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <random>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-logger/tt-logger.hpp>

#include "llk_device_fixture.hpp"

namespace tt::tt_metal {
namespace unit_tests::compute::exp_mul_pack {

constexpr uint32_t kTileDim = 32U;
constexpr uint32_t kFaceDim = 16U;
constexpr uint32_t kTileHW = kTileDim * kTileDim;
constexpr uint32_t kDramBankId = 0U;
constexpr uint32_t kNoGuardSlot = 8U;
constexpr size_t kMaxReportedMismatches = 8U;

// Moroz et al. exp_21f max relative error is ~1.73e-3 across normal FP32 outputs.
constexpr double kFp32Exp21fRelTol = 2.0e-3;
constexpr double kFp32FusedMulRelTol = 1.0e-5;
constexpr double kBf16RelTol = 1.2e-2;
constexpr float kNormalRangeMin = -87.0f;
constexpr float kNormalRangeMax = 88.7f;
constexpr float kUnderflowThreshold = -88.1f;

constexpr uint32_t tile_index(uint32_t r, uint32_t c) {
    return ((r / kFaceDim) * 2U + (c / kFaceDim)) * (kFaceDim * kFaceDim) + (r % kFaceDim) * kFaceDim + (c % kFaceDim);
}

constexpr uint32_t elem_bytes(tt::DataFormat df) { return df == tt::DataFormat::Float32 ? 4U : 2U; }

std::vector<uint32_t> encode_tiles_raw(const std::vector<float>& values, tt::DataFormat df) {
    if (df == tt::DataFormat::Float32) {
        std::vector<uint32_t> words(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            words[i] = std::bit_cast<uint32_t>(values[i]);
        }
        return words;
    }
    std::vector<bfloat16> bf16(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        bf16[i] = bfloat16(values[i]);
    }
    return pack_bfloat16_vec_into_uint32_vec(bf16);
}

std::vector<float> decode_tiles_raw(const std::vector<uint32_t>& words, tt::DataFormat df) {
    if (df == tt::DataFormat::Float32) {
        std::vector<float> values(words.size());
        for (size_t i = 0; i < words.size(); ++i) {
            values[i] = std::bit_cast<float>(words[i]);
        }
        return values;
    }
    std::vector<float> values;
    values.reserve(words.size() * 2U);
    for (uint32_t w : words) {
        values.push_back(static_cast<float>(std::bit_cast<bfloat16>(static_cast<uint16_t>(w & 0xFFFFU))));
        values.push_back(static_cast<float>(std::bit_cast<bfloat16>(static_cast<uint16_t>(w >> 16))));
    }
    return values;
}

std::shared_ptr<distributed::MeshBuffer> create_dram_buffer(distributed::MeshDevice* device, uint32_t bytes) {
    return distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = bytes},
        distributed::DeviceLocalBufferConfig{.page_size = bytes, .buffer_type = BufferType::DRAM, .bottom_up = false},
        device);
}

void create_cb(
    Program& program, CoreCoord core, CBIndex cb, uint32_t num_tiles, uint32_t tile_bytes, tt::DataFormat df) {
    CreateCircularBuffer(
        program, core, CircularBufferConfig(num_tiles * tile_bytes, {{cb, df}}).set_page_size(cb, tile_bytes));
}

std::pair<KernelHandle, KernelHandle> create_binary_io_kernels(Program& program, CoreCoord core) {
    auto reader = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    auto writer = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_binary.cpp",
        core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    return {reader, writer};
}

void set_binary_io_runtime_args(
    Program& program,
    CoreCoord core,
    KernelHandle reader,
    KernelHandle writer,
    const std::shared_ptr<distributed::MeshBuffer>& in0_buf,
    const std::shared_ptr<distributed::MeshBuffer>& in1_buf,
    const std::shared_ptr<distributed::MeshBuffer>& out0_buf,
    const std::shared_ptr<distributed::MeshBuffer>& out1_buf,
    uint32_t in_tiles,
    uint32_t out_tiles) {
    SetRuntimeArgs(
        program,
        reader,
        core,
        {static_cast<uint32_t>(in0_buf->address()),
         kDramBankId,
         static_cast<uint32_t>(in1_buf->address()),
         kDramBankId,
         in_tiles});
    SetRuntimeArgs(
        program,
        writer,
        core,
        {static_cast<uint32_t>(out0_buf->address()),
         kDramBankId,
         static_cast<uint32_t>(CBIndex::c_16),
         static_cast<uint32_t>(out1_buf->address()),
         kDramBankId,
         static_cast<uint32_t>(CBIndex::c_17),
         out_tiles,
         1U});
}

struct ExpMulRunConfig {
    uint32_t num_batches = 1U;
    uint32_t batch_pairs = 1U;
    uint32_t dst_exp_start = 0U;
    uint32_t dst_mul_start = 1U;
    float scale = 1.0f;
    bool use_single_tile_api = false;
    bool dst_full_sync = false;
    uint32_t guard_dst = kNoGuardSlot;
    tt::DataFormat out_df = tt::DataFormat::Float32;
};

struct ExpMulOutputs {
    std::vector<float> exp_out;
    std::vector<float> mul_out;
};

ExpMulOutputs run_exp_mul_pack(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const ExpMulRunConfig& cfg,
    const std::vector<float>& x_vals,
    const std::vector<float>& y_vals) {
    const uint32_t in_tiles = cfg.num_batches * cfg.batch_pairs;
    const bool has_guard = cfg.guard_dst < kNoGuardSlot;
    const uint32_t out_per_batch = cfg.batch_pairs + (has_guard ? 1U : 0U);
    const uint32_t out_tiles = cfg.num_batches * out_per_batch;
    const uint32_t in_tile_bytes = kTileHW * sizeof(float);
    const uint32_t out_tile_bytes = kTileHW * elem_bytes(cfg.out_df);

    auto& cq = mesh_device->mesh_command_queue(0);
    const auto zero_coord = distributed::MeshCoordinate(0, 0);
    const auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    workload.add_program(device_range, CreateProgram(*mesh_device));
    auto& program = workload.get_programs().at(device_range);
    const CoreCoord core = {0, 0};

    auto x_buf = create_dram_buffer(mesh_device.get(), in_tiles * in_tile_bytes);
    auto y_buf = create_dram_buffer(mesh_device.get(), in_tiles * in_tile_bytes);
    auto out_exp_buf = create_dram_buffer(mesh_device.get(), out_tiles * out_tile_bytes);
    auto out_mul_buf = create_dram_buffer(mesh_device.get(), out_tiles * out_tile_bytes);

    const uint32_t in_cb_tiles = std::max(2U * cfg.batch_pairs, 2U);
    const uint32_t out_cb_tiles = std::max(2U * out_per_batch, 2U);
    create_cb(program, core, CBIndex::c_0, in_cb_tiles, in_tile_bytes, tt::DataFormat::Float32);
    create_cb(program, core, CBIndex::c_1, in_cb_tiles, in_tile_bytes, tt::DataFormat::Float32);
    create_cb(program, core, CBIndex::c_16, out_cb_tiles, out_tile_bytes, cfg.out_df);
    create_cb(program, core, CBIndex::c_17, out_cb_tiles, out_tile_bytes, cfg.out_df);

    const auto [reader, writer] = create_binary_io_kernels(program, core);
    std::vector<UnpackToDestMode> utd(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    utd[CBIndex::c_0] = UnpackToDestMode::UnpackToDestFp32;
    utd[CBIndex::c_1] = UnpackToDestMode::UnpackToDestFp32;
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/compute/exp_mul_pack.cpp",
        core,
        ComputeConfig{
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = cfg.dst_full_sync,
            .unpack_to_dest_mode = utd,
            .math_approx_mode = false,
            .compile_args = {
                cfg.num_batches,
                cfg.batch_pairs,
                cfg.dst_exp_start,
                cfg.dst_mul_start,
                std::bit_cast<uint32_t>(cfg.scale),
                cfg.use_single_tile_api ? 1U : 0U,
                cfg.guard_dst}});

    auto x_words = encode_tiles_raw(x_vals, tt::DataFormat::Float32);
    auto y_words = encode_tiles_raw(y_vals, tt::DataFormat::Float32);
    distributed::WriteShard(cq, x_buf, x_words, zero_coord);
    distributed::WriteShard(cq, y_buf, y_words, zero_coord);
    set_binary_io_runtime_args(
        program, core, reader, writer, x_buf, y_buf, out_exp_buf, out_mul_buf, in_tiles, out_tiles);

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    std::vector<uint32_t> exp_words;
    std::vector<uint32_t> mul_words;
    distributed::ReadShard(cq, exp_words, out_exp_buf, zero_coord);
    distributed::ReadShard(cq, mul_words, out_mul_buf, zero_coord);
    return {decode_tiles_raw(exp_words, cfg.out_df), decode_tiles_raw(mul_words, cfg.out_df)};
}

std::pair<std::vector<float>, std::vector<float>> make_stimulus(uint32_t num_tiles, float scale, uint32_t seed) {
    const size_t total = static_cast<size_t>(num_tiles) * kTileHW;
    std::vector<float> x;
    std::vector<float> y;
    x.reserve(total);
    y.reserve(total);

    const float inv_scale = 1.0f / scale;
    const float ln2 = std::numbers::ln2_v<float>;
    constexpr std::array<float, 24> kScaledEdges = {
        0.0f,
        -0.0f,
        1e-6f,
        -1e-6f,
        0.5f * std::numbers::ln2_v<float>,
        -0.5f * std::numbers::ln2_v<float>,
        std::numbers::ln2_v<float>,
        -std::numbers::ln2_v<float>,
        1.0f,
        -1.0f,
        -4.5f,
        -12.0f,
        -40.0f,
        -87.0f,
        10.0f,
        40.0f,
        88.0f,
        88.7f,
        -88.5f,
        -100.0f,
        -500.0f,
        -1000.0f,
        -1e10f,
        -std::numeric_limits<float>::infinity()};
    constexpr std::array<float, 8> kYEdges = {1.0f, -1.0f, 0.0f, -0.0f, 2.5f, -0.125f, 1e-4f, -37.25f};

    for (size_t i = 0; i < kScaledEdges.size() && x.size() < total; ++i) {
        const float sx = kScaledEdges[i];
        x.push_back(std::isinf(sx) ? (scale > 0.0f ? sx : -sx) : sx * inv_scale);
        y.push_back(kYEdges[i % kYEdges.size()]);
    }
    for (int k = -125; k <= 127 && x.size() < total; ++k) {
        const float sx = static_cast<float>(k) * ln2;
        if (sx >= kNormalRangeMin && sx <= kNormalRangeMax) {
            x.push_back(sx * inv_scale);
            y.push_back(kYEdges[static_cast<size_t>(k + 125) % kYEdges.size()]);
        }
    }

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sx_normal(-40.0f, 40.0f);
    std::uniform_real_distribution<float> sx_wide(-115.0f, 88.5f);
    std::uniform_real_distribution<float> y_dist(-8.0f, 8.0f);
    while (x.size() < total) {
        const float sx = (x.size() % 4U == 0U) ? sx_wide(rng) : sx_normal(rng);
        x.push_back(sx * inv_scale);
        y.push_back(y_dist(rng));
    }
    return {std::move(x), std::move(y)};
}

void verify_exp_mul_pair(
    const float* x,
    const float* y,
    const float* got_exp,
    const float* got_mul,
    size_t count,
    float scale,
    tt::DataFormat out_df) {
    const double rel_tol = out_df == tt::DataFormat::Float32 ? kFp32Exp21fRelTol : kBf16RelTol;
    const float min_normal = std::numeric_limits<float>::min();
    size_t mismatches = 0;

    for (size_t i = 0; i < count; ++i) {
        const double sx = static_cast<double>(x[i]) * static_cast<double>(scale);
        const float p = got_exp[i];
        const float m = got_mul[i];
        bool ok = true;

        if (sx < kUnderflowThreshold) {
            ok = std::isfinite(p) && p >= 0.0f && p < min_normal && m == 0.0f;
        } else if (sx >= kNormalRangeMin && sx <= kNormalRangeMax) {
            const double ref_p = std::exp(sx);
            const double ref_m = ref_p * static_cast<double>(y[i]);
            if (std::isfinite(ref_p) && ref_p < 3.4e38) {
                const bool p_ok = std::isfinite(p) && std::fabs(static_cast<double>(p) - ref_p) <= rel_tol * ref_p;
                bool m_ok = true;
                bool fused_ok = true;
                if (std::isfinite(ref_m) && std::fabs(ref_m) < 3.0e38) {
                    m_ok =
                        std::isfinite(m) &&
                        std::fabs(static_cast<double>(m) - ref_m) <= rel_tol * std::fabs(ref_m) + 1e-37;
                    if (out_df == tt::DataFormat::Float32) {
                        const double py = static_cast<double>(p) * static_cast<double>(y[i]);
                        fused_ok =
                            std::fabs(static_cast<double>(m) - py) <= kFp32FusedMulRelTol * std::fabs(py) + 1e-37;
                    }
                }
                ok = p_ok && m_ok && fused_ok;
            }
        }
        if (!ok) {
            if (mismatches < kMaxReportedMismatches) {
                log_error(
                    tt::LogTest,
                    "exp_mul_pack mismatch at {}: x={:.9g} scale={:.9g} y={:.9g} got_p={:.9g} got_m={:.9g}",
                    i,
                    x[i],
                    scale,
                    y[i],
                    p,
                    m);
            }
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0U);
}

std::vector<float> matmul_32x32_row_major(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<float> c(kTileHW, 0.0f);
    for (uint32_t r = 0U; r < kTileDim; ++r) {
        for (uint32_t col = 0U; col < kTileDim; ++col) {
            double acc = 0.0;
            for (uint32_t k = 0U; k < kTileDim; ++k) {
                acc += static_cast<double>(a[r * kTileDim + k]) * static_cast<double>(b[k * kTileDim + col]);
            }
            c[r * kTileDim + col] = static_cast<float>(acc);
        }
    }
    return c;
}

std::vector<float> tilize_32x32(const std::vector<float>& row_major) {
    std::vector<float> tiled(kTileHW);
    for (uint32_t r = 0U; r < kTileDim; ++r) {
        for (uint32_t c = 0U; c < kTileDim; ++c) {
            tiled[tile_index(r, c)] = row_major[r * kTileDim + c];
        }
    }
    return tiled;
}

std::vector<float> untilize_32x32(const float* tiled) {
    std::vector<float> row_major(kTileHW);
    for (uint32_t r = 0U; r < kTileDim; ++r) {
        for (uint32_t c = 0U; c < kTileDim; ++c) {
            row_major[r * kTileDim + c] = tiled[tile_index(r, c)];
        }
    }
    return row_major;
}

struct MatmulStimulus {
    std::vector<std::vector<float>> a_rm;
    std::vector<std::vector<float>> b_rm;
    std::vector<uint32_t> a_words;
    std::vector<uint32_t> b_words;
};

MatmulStimulus make_matmul_stimulus(uint32_t num_sections, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> q(-3, 3);
    MatmulStimulus stim;
    stim.a_rm.assign(num_sections, std::vector<float>(kTileHW));
    stim.b_rm.assign(num_sections, std::vector<float>(kTileHW));
    std::vector<float> a_tiled;
    std::vector<float> b_tiled;
    a_tiled.reserve(num_sections * kTileHW);
    b_tiled.reserve(num_sections * kTileHW);
    for (uint32_t s = 0U; s < num_sections; ++s) {
        for (uint32_t i = 0U; i < kTileHW; ++i) {
            stim.a_rm[s][i] = static_cast<float>(q(rng)) / 8.0f;
            stim.b_rm[s][i] = static_cast<float>(q(rng)) / 8.0f;
        }
        auto at = tilize_32x32(stim.a_rm[s]);
        auto bt = tilize_32x32(stim.b_rm[s]);
        a_tiled.insert(a_tiled.end(), at.begin(), at.end());
        b_tiled.insert(b_tiled.end(), bt.begin(), bt.end());
    }
    stim.a_words = encode_tiles_raw(a_tiled, tt::DataFormat::Float16_b);
    stim.b_words = encode_tiles_raw(b_tiled, tt::DataFormat::Float16_b);
    return stim;
}

void run_overlapped_matmul_test(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, float scale, tt::DataFormat out_df) {
    constexpr uint32_t kNumSections = 8U;
    const auto stim = make_matmul_stimulus(kNumSections, 20261217U + static_cast<uint32_t>(out_df));
    const uint32_t in_tile_bytes = kTileHW * sizeof(bfloat16);
    const uint32_t out_tile_bytes = kTileHW * elem_bytes(out_df);

    auto& cq = mesh_device->mesh_command_queue(0);
    const auto zero_coord = distributed::MeshCoordinate(0, 0);
    const auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    workload.add_program(device_range, CreateProgram(*mesh_device));
    auto& program = workload.get_programs().at(device_range);
    const CoreCoord core = {0, 0};

    auto a_buf = create_dram_buffer(mesh_device.get(), kNumSections * in_tile_bytes);
    auto b_buf = create_dram_buffer(mesh_device.get(), kNumSections * in_tile_bytes);
    auto out_exp_buf = create_dram_buffer(mesh_device.get(), kNumSections * out_tile_bytes);
    auto out_mul_buf = create_dram_buffer(mesh_device.get(), kNumSections * out_tile_bytes);

    create_cb(program, core, CBIndex::c_0, kNumSections, in_tile_bytes, tt::DataFormat::Float16_b);
    create_cb(program, core, CBIndex::c_1, kNumSections, in_tile_bytes, tt::DataFormat::Float16_b);
    create_cb(program, core, CBIndex::c_16, 4U, out_tile_bytes, out_df);
    create_cb(program, core, CBIndex::c_17, 4U, out_tile_bytes, out_df);

    const auto [reader, writer] = create_binary_io_kernels(program, core);
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/compute/exp_mul_pack_matmul.cpp",
        core,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
            .compile_args = {kNumSections, std::bit_cast<uint32_t>(scale)}});
    set_binary_io_runtime_args(
        program, core, reader, writer, a_buf, b_buf, out_exp_buf, out_mul_buf, kNumSections, kNumSections);

    // Dispatch twice to exercise program reuse and cross-invocation HW state.
    for (uint32_t repeat = 0U; repeat < 2U; ++repeat) {
        SCOPED_TRACE(::testing::Message() << "repeat=" << repeat << " out_df=" << static_cast<int>(out_df));
        distributed::WriteShard(cq, a_buf, stim.a_words, zero_coord);
        distributed::WriteShard(cq, b_buf, stim.b_words, zero_coord);
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);

        std::vector<uint32_t> exp_words;
        std::vector<uint32_t> mul_words;
        distributed::ReadShard(cq, exp_words, out_exp_buf, zero_coord);
        distributed::ReadShard(cq, mul_words, out_mul_buf, zero_coord);
        const auto exp_out = decode_tiles_raw(exp_words, out_df);
        const auto mul_out = decode_tiles_raw(mul_words, out_df);

        for (uint32_t s = 0U; s < kNumSections; ++s) {
            const uint32_t b_next = (s + 1U < kNumSections) ? (s + 1U) : 0U;
            const auto ref_x = matmul_32x32_row_major(stim.a_rm[s], stim.b_rm[s]);
            const auto ref_y = matmul_32x32_row_major(stim.a_rm[s], stim.b_rm[b_next]);
            const auto got_p = untilize_32x32(exp_out.data() + s * kTileHW);
            const auto got_m = untilize_32x32(mul_out.data() + s * kTileHW);
            verify_exp_mul_pair(ref_x.data(), ref_y.data(), got_p.data(), got_m.data(), kTileHW, scale, out_df);
        }
    }
}

}  // namespace unit_tests::compute::exp_mul_pack

TEST_F(LLKBlackholeSingleCardFixture, ExpMulPackUnscaledAndSpecialValues) {
    using namespace unit_tests::compute::exp_mul_pack;
    const ExpMulRunConfig cfg{
        .num_batches = 8U,
        .batch_pairs = 1U,
        .dst_exp_start = 0U,
        .dst_mul_start = 1U,
        .scale = 1.0f,
        .use_single_tile_api = true};
    const auto [x, y] = make_stimulus(cfg.num_batches * cfg.batch_pairs, cfg.scale, /*seed=*/20261201U);
    const auto out = run_exp_mul_pack(this->devices_.at(0), cfg, x, y);
    ASSERT_EQ(out.exp_out.size(), x.size());
    ASSERT_EQ(out.mul_out.size(), y.size());
    verify_exp_mul_pair(x.data(), y.data(), out.exp_out.data(), out.mul_out.data(), x.size(), cfg.scale, cfg.out_df);
}

TEST_F(LLKBlackholeSingleCardFixture, ExpMulPackScaledAndNegativeScale) {
    using namespace unit_tests::compute::exp_mul_pack;
    constexpr std::array<float, 2> kScales = {0.0883883476f /* 1/sqrt(128) */, -0.5f};
    for (float scale : kScales) {
        SCOPED_TRACE(::testing::Message() << "scale=" << scale);
        const ExpMulRunConfig cfg{
            .num_batches = 4U,
            .batch_pairs = 2U,
            .dst_exp_start = 0U,
            .dst_mul_start = 2U,
            .scale = scale,
            .use_single_tile_api = false};
        const auto [x, y] =
            make_stimulus(cfg.num_batches * cfg.batch_pairs, cfg.scale, /*seed=*/20261202U + (scale < 0.0f ? 1U : 0U));
        const auto out = run_exp_mul_pack(this->devices_.at(0), cfg, x, y);
        ASSERT_EQ(out.exp_out.size(), x.size());
        ASSERT_EQ(out.mul_out.size(), y.size());
        verify_exp_mul_pair(
            x.data(), y.data(), out.exp_out.data(), out.mul_out.data(), x.size(), cfg.scale, cfg.out_df);
    }
}

TEST_F(LLKBlackholeSingleCardFixture, ExpMulPackLayoutsReversedAndNeighborPreservation) {
    using namespace unit_tests::compute::exp_mul_pack;
    const std::array<ExpMulRunConfig, 4> kCases = {{
        // Reversed single-tile order (dst_exp > dst_mul) with sentinel guard in slot 3.
        {.num_batches = 4U,
         .batch_pairs = 1U,
         .dst_exp_start = 2U,
         .dst_mul_start = 0U,
         .scale = 0.25f,
         .use_single_tile_api = true,
         .guard_dst = 3U},
        // Non-zero start with sentinel guard in slot 0.
        {.num_batches = 4U,
         .batch_pairs = 1U,
         .dst_exp_start = 1U,
         .dst_mul_start = 3U,
         .scale = 0.5f,
         .use_single_tile_api = true,
         .guard_dst = 0U},
        // Batched 2-tile reversed layout (dst_exp = 2..3, dst_mul = 0..1).
        {.num_batches = 4U,
         .batch_pairs = 2U,
         .dst_exp_start = 2U,
         .dst_mul_start = 0U,
         .scale = 0.125f,
         .use_single_tile_api = false},
        // Back-to-back single-tile calls inside one tile_regs_wait() section.
        {.num_batches = 4U,
         .batch_pairs = 2U,
         .dst_exp_start = 0U,
         .dst_mul_start = 2U,
         .scale = 1.0f,
         .use_single_tile_api = true},
    }};

    for (size_t c = 0; c < kCases.size(); ++c) {
        const auto& cfg = kCases[c];
        SCOPED_TRACE(::testing::Message() << "case=" << c);
        const auto [x, y] = make_stimulus(cfg.num_batches * cfg.batch_pairs, cfg.scale, /*seed=*/20261210U + c);
        const auto out = run_exp_mul_pack(this->devices_.at(0), cfg, x, y);

        const bool has_guard = cfg.guard_dst < kNoGuardSlot;
        const uint32_t out_per_batch = cfg.batch_pairs + (has_guard ? 1U : 0U);
        ASSERT_EQ(out.exp_out.size(), cfg.num_batches * out_per_batch * kTileHW);
        ASSERT_EQ(out.mul_out.size(), cfg.num_batches * out_per_batch * kTileHW);

        for (uint32_t b = 0U; b < cfg.num_batches; ++b) {
            const size_t in_off = static_cast<size_t>(b) * cfg.batch_pairs * kTileHW;
            const size_t out_off = static_cast<size_t>(b) * out_per_batch * kTileHW;
            verify_exp_mul_pair(
                x.data() + in_off,
                y.data() + in_off,
                out.exp_out.data() + out_off,
                out.mul_out.data() + out_off,
                static_cast<size_t>(cfg.batch_pairs) * kTileHW,
                cfg.scale,
                cfg.out_df);

            if (has_guard) {
                const size_t guard_off = out_off + static_cast<size_t>(cfg.batch_pairs) * kTileHW;
                for (uint32_t i = 0U; i < kTileHW; ++i) {
                    const uint32_t want_bits = std::bit_cast<uint32_t>(y[in_off + i]);
                    ASSERT_EQ(std::bit_cast<uint32_t>(out.exp_out[guard_off + i]), want_bits)
                        << "guard corrupted in batch " << b << " elem " << i;
                    ASSERT_EQ(std::bit_cast<uint32_t>(out.mul_out[guard_off + i]), want_bits)
                        << "guard corrupted in batch " << b << " elem " << i;
                }
            }
        }
    }
}

TEST_F(LLKBlackholeSingleCardFixture, ExpMulPackSyncFullEightTileCapacity) {
    using namespace unit_tests::compute::exp_mul_pack;
    for (const auto [exp_start, mul_start] : {std::pair{0U, 4U}, std::pair{4U, 0U}}) {
        SCOPED_TRACE(::testing::Message() << "exp_start=" << exp_start << " mul_start=" << mul_start);
        const ExpMulRunConfig cfg{
            .num_batches = 2U,
            .batch_pairs = 4U,
            .dst_exp_start = exp_start,
            .dst_mul_start = mul_start,
            .scale = 0.0883883476f,
            .use_single_tile_api = false,
            .dst_full_sync = true};
        const auto [x, y] = make_stimulus(cfg.num_batches * cfg.batch_pairs, cfg.scale, /*seed=*/20261220U + exp_start);
        const auto out = run_exp_mul_pack(this->devices_.at(0), cfg, x, y);
        ASSERT_EQ(out.exp_out.size(), x.size());
        ASSERT_EQ(out.mul_out.size(), y.size());
        verify_exp_mul_pair(
            x.data(), y.data(), out.exp_out.data(), out.mul_out.data(), x.size(), cfg.scale, cfg.out_df);
    }
}

TEST_F(LLKBlackholeSingleCardFixture, ExpMulPackOverlappedWithMathMatmul) {
    using namespace unit_tests::compute::exp_mul_pack;
    run_overlapped_matmul_test(this->devices_.at(0), /*scale=*/0.5f, tt::DataFormat::Float32);
    run_overlapped_matmul_test(this->devices_.at(0), /*scale=*/0.5f, tt::DataFormat::Float16_b);
}

}  // namespace tt::tt_metal
