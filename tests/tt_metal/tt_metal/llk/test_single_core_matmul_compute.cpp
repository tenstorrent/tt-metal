// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <chrono>
#include <cmath>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <unistd.h>
#include <array>
#include <map>
#include <memory>
#include <ostream>
#include <random>
#include <utility>
#include <variant>
#include <vector>
#include <tuple>
#include <algorithm>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/bfloat8.hpp>
#include <tt-metalium/data_formats/mxfp4.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "llk_device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "single_core_compute_runners.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include "impl/data_format/bfloat16_utils.hpp"
#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/float8_utils.hpp"
#include "tt_metal/test_utils/packing.hpp"
#include "tt_metal/test_utils/print_helpers.hpp"
#include "tt_metal/test_utils/stimulus.hpp"

namespace tt::tt_metal {

using namespace tt;
using namespace tt::test_utils;

namespace unit_tests::compute::matmul {

// Per-block matmul: out[M x N] = in0[M x K] * in1[K x N]
// Repeated num_blocks times
// If K > 1 -> dest accumulation within each block
// If num_blocks > 1 -> partials accumulation (either l1 accumulation or spill and reload)
struct BlockedMatmulConfig {
    std::uint32_t M = 1;           // per-block rows (tiles)
    std::uint32_t K = 1;           // per-block inner dim (tiles)
    std::uint32_t N = 1;           // per-block cols (tiles)
    std::uint32_t num_blocks = 1;  // number of K-blocks
    bool packer_l1_acc = false;
    // Format / DEST-mode parameters. Defaults preserve the original BF16 + fp32_dest=false
    // behaviour exercised by `TensixTestSingleCoreMultiBlock*ComputeMatmul` (and the Quasar
    // multi-block matmul tests). On Blackhole, any in/out FP8 path requires
    // fp32_dest_acc_en=true (asserted at JIT time in ComputeKernel::set_build_options).
    tt::DataFormat in0_fmt = tt::DataFormat::Float16_b;
    tt::DataFormat in1_fmt = tt::DataFormat::Float16_b;
    tt::DataFormat out_fmt = tt::DataFormat::Float16_b;
    bool fp32_dest_acc_en = false;
};

void create_CBs_for_fused_matmul(
    distributed::MeshWorkload& workload,
    const std::shared_ptr<distributed::MeshDevice>& /*mesh_device*/,
    CoreCoord core,
    bool activations_rm,
    bool output_rm,
    std::uint32_t M,
    std::uint32_t N,
    std::uint32_t in0_block_w,
    std::uint32_t /*out_subblock_h*/) {
    std::uint32_t num_bytes_for_df = 2;
    std::uint32_t in0_cb = 0;
    std::uint32_t in1_cb = 1;
    std::uint32_t tilize_mode_tilized_in0_cb = 24;
    std::uint32_t matmul_partials_cb = 25;
    std::uint32_t untilize_mode_final_matmul_partials_cb = 26;
    std::uint32_t untilize_mode_reblock_cb = 27;
    std::uint32_t out0_cb = 16;

    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    auto& program = workload.get_programs().at(device_range);

    std::uint32_t single_tile_size = num_bytes_for_df * 1024;

    std::uint32_t num_output_tiles = M * N;

    // Invariants
    std::uint32_t cb0_tiles = M * in0_block_w * 2;
    tt_metal::CircularBufferConfig l1_input0_cb_config =
        tt_metal::CircularBufferConfig(cb0_tiles * single_tile_size, {{in0_cb, tt::DataFormat::Float16_b}})
            .set_page_size(in0_cb, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, l1_input0_cb_config);

    std::uint32_t cb1_tiles = N * in0_block_w * 2;
    tt_metal::CircularBufferConfig cb_in1_config =
        tt_metal::CircularBufferConfig(cb1_tiles * single_tile_size, {{in1_cb, tt::DataFormat::Float16_b}})
            .set_page_size(in1_cb, single_tile_size);
    tt_metal::CreateCircularBuffer(program, core, cb_in1_config);

    if (not activations_rm and not output_rm) {  // no tilize, no untilize
        tt_metal::CircularBufferConfig cb_matmul_partials_config =
            tt_metal::CircularBufferConfig(
                num_output_tiles * single_tile_size, {{matmul_partials_cb, tt::DataFormat::Float16_b}})
                .set_page_size(matmul_partials_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_matmul_partials_config);

        // Partials share same L1 address space as output
        tt_metal::CircularBufferConfig cb_output_config =
            tt_metal::CircularBufferConfig(num_output_tiles * single_tile_size, {{out0_cb, tt::DataFormat::Float16_b}})
                .set_page_size(out0_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_output_config);

    } else if (not activations_rm and output_rm) {  // no tilize, just untilize

        tt_metal::CircularBufferConfig cb_matmul_partials_config =
            tt_metal::CircularBufferConfig(
                num_output_tiles * single_tile_size, {{matmul_partials_cb, tt::DataFormat::Float16_b}})
                .set_page_size(matmul_partials_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_matmul_partials_config);

        // Need a new CB to push output block to since other
        // intermediate read pointer changes in enable reload
        // block
        tt_metal::CircularBufferConfig cb_final_matmul_partials_config =
            tt_metal::CircularBufferConfig(
                num_output_tiles * single_tile_size, {{untilize_mode_reblock_cb, tt::DataFormat::Float16_b}})
                .set_page_size(untilize_mode_reblock_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_final_matmul_partials_config);

        // Supposed to be a small CB only responsible for reorganizing
        // the output blocks to fill the whole "per core output block width"
        std::uint32_t reblock_cb_tiles = N;  // Only space for one row
        tt_metal::CircularBufferConfig cb_reblock_config =
            tt_metal::CircularBufferConfig(
                reblock_cb_tiles * single_tile_size, {{untilize_mode_reblock_cb, tt::DataFormat::Float16_b}})
                .set_page_size(untilize_mode_reblock_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_reblock_config);

        tt_metal::CircularBufferConfig cb_output_config =
            tt_metal::CircularBufferConfig(num_output_tiles * single_tile_size, {{out0_cb, tt::DataFormat::Float16_b}})
                .set_page_size(out0_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_output_config);

    } else if (activations_rm and not output_rm) {  // just tilize, no untilize

        tt_metal::CircularBufferConfig cb_src0_tilized_config =
            tt_metal::CircularBufferConfig(
                cb0_tiles * single_tile_size, {{tilize_mode_tilized_in0_cb, tt::DataFormat::Float16_b}})
                .set_page_size(tilize_mode_tilized_in0_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_src0_tilized_config);

        tt_metal::CircularBufferConfig cb_matmul_partials_config =
            tt_metal::CircularBufferConfig(
                num_output_tiles * single_tile_size, {{matmul_partials_cb, tt::DataFormat::Float16_b}})
                .set_page_size(matmul_partials_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_matmul_partials_config);

        tt_metal::CircularBufferConfig cb_output_config =
            tt_metal::CircularBufferConfig(num_output_tiles * single_tile_size, {{out0_cb, tt::DataFormat::Float16_b}})
                .set_page_size(out0_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_output_config);

    } else {  // tilize activations and untilize output

        // Used for placing tilized activations
        tt_metal::CircularBufferConfig cb_src0_tilized_config =
            tt_metal::CircularBufferConfig(
                num_output_tiles * single_tile_size, {{tilize_mode_tilized_in0_cb, tt::DataFormat::Float16_b}})
                .set_page_size(tilize_mode_tilized_in0_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_src0_tilized_config);

        tt_metal::CircularBufferConfig cb_matmul_partials_config =
            tt_metal::CircularBufferConfig(
                num_output_tiles * single_tile_size, {{matmul_partials_cb, tt::DataFormat::Float16_b}})
                .set_page_size(matmul_partials_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_matmul_partials_config);

        // Shares same address space as matmul partials
        tt_metal::CircularBufferConfig cb_final_matmul_partials_config =
            tt_metal::CircularBufferConfig(
                num_output_tiles * single_tile_size,
                {{untilize_mode_final_matmul_partials_cb, tt::DataFormat::Float16_b}})
                .set_page_size(untilize_mode_final_matmul_partials_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_final_matmul_partials_config);

        // Supposed to be a small CB only responsible for reorganizing
        // the output blocks to fill the whole "per core output block width"
        std::uint32_t reblock_cb_tiles = N;  // Only space for one row
        tt_metal::CircularBufferConfig cb_reblock_config =
            tt_metal::CircularBufferConfig(
                reblock_cb_tiles * single_tile_size, {{untilize_mode_reblock_cb, tt::DataFormat::Float16_b}})
                .set_page_size(untilize_mode_reblock_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_reblock_config);

        tt_metal::CircularBufferConfig cb_output_config =
            tt_metal::CircularBufferConfig(num_output_tiles * single_tile_size, {{out0_cb, tt::DataFormat::Float16_b}})
                .set_page_size(out0_cb, single_tile_size);
        tt_metal::CreateCircularBuffer(program, core, cb_output_config);
    }
}

// U(-1, +1) packed inputs (per in_fmt) and float views after quantization.
// Trivial / constant stimulus is avoided so structural K-stride bugs are not
// masked. M=K=N=1 is the single-tile case; larger (M, K, N) for single_block_matmul.
struct MatmulStimulus {
    std::vector<std::uint32_t> packed_input0;
    std::vector<std::uint32_t> packed_input1;
    std::vector<float> in0_floats;
    std::vector<float> in1_floats;
};

// Per-operand stimulus generation. Returns the packed L1 representation and a
// float reference vector in face-major-within-tile order (matching the matmul
// golden's byte_tile_face_major_index addressing).  For Bfp8_b, the float
// reference is the unpack-after-pack roundtrip so the golden reflects the
// values the hardware actually sees, not the raw RNG samples.
struct OperandStimulus {
    std::vector<std::uint32_t> packed;
    std::vector<float> floats;
};

OperandStimulus make_operand_stimulus(
    tt::DataFormat fmt, std::uint32_t tile_count, std::uint32_t seed, std::uint32_t tile_hw = tt::constants::TILE_HW) {
    // Bfp8_b and MxFp4 pack in 32x32 blocks; only element formats support other tile sizes.
    TT_FATAL(
        tile_hw == tt::constants::TILE_HW || fmt == tt::DataFormat::Float16_b || fmt == tt::DataFormat::Fp8_e4m3,
        "make_operand_stimulus: tile_hw {} needs an element format, got {}",
        tile_hw,
        static_cast<int>(fmt));
    constexpr float rng = 1.0f;
    const size_t num_elements = tile_hw * tile_count;
    OperandStimulus out;
    if (fmt == tt::DataFormat::Fp8_e4m3) {
        out.packed = generate_packed_uniform_random_vector<std::uint32_t, float8_e4m3>(
            float8_e4m3(-rng), float8_e4m3(+rng), num_elements, seed);
        out.floats = fp8_to_floats(out.packed);
    } else if (fmt == tt::DataFormat::Float16_b) {
        out.packed = generate_packed_uniform_random_vector<std::uint32_t, bfloat16>(
            bfloat16(-rng), bfloat16(+rng), num_elements, seed);
        out.floats = bf16_to_floats(out.packed);
    } else if (fmt == tt::DataFormat::Bfp8_b) {
        // Generate random floats in face-major tile order (no spatial reshape),
        // pack to Bfp8_b L1 layout, then unpack to get the float values
        // post-quantization for the golden reference.
        std::mt19937 gen(seed);
        std::uniform_real_distribution<float> dist(-rng, +rng);
        std::vector<float> raw(num_elements);
        for (float& v : raw) {
            v = dist(gen);
        }
        out.packed =
            pack_as_bfp8_tiles<float>(ttsl::make_const_span(raw), /*row_major_input=*/false, /*is_exp_a=*/false);
        out.floats = unpack_bfp8_tiles_into_float_vec(
            ttsl::make_const_span(out.packed), /*row_major_output=*/false, /*is_exp_a=*/false);
    } else if (fmt == tt::DataFormat::MxFp4) {
        // MXFP4 (S1E2M1, OCP microscaling) input. Same staging as Bfp8_b: generate random
        // floats in face-major tile order, pack to the MXFP4 L1 layout, then unpack to recover
        // the post-quantization float values used as the golden reference. NOTE: this L1 layout
        // is identical for plain MxFp4 and the register-only MxFp4_2x variants -- the 2x packing
        // happens in the unpacker (L1->SrcReg), not here.
        std::mt19937 gen(seed);
        std::uniform_real_distribution<float> dist(-rng, +rng);
        std::vector<float> raw(num_elements);
        for (float& v : raw) {
            v = dist(gen);
        }
        out.packed = pack_as_mxfp4_tiles<float>(ttsl::make_const_span(raw), /*row_major_input=*/false);
        out.floats = unpack_mxfp4_tiles_into_float_vec(ttsl::make_const_span(out.packed), /*row_major_output=*/false);
    } else {
        TT_FATAL(false, "make_operand_stimulus: unsupported fmt {}", static_cast<int>(fmt));
    }
    return out;
}

MatmulStimulus make_matmul_stimulus(
    tt::DataFormat in0_fmt,
    tt::DataFormat in1_fmt,
    std::uint32_t M,
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t in0_tile_hw = tt::constants::TILE_HW,
    std::uint32_t in1_tile_hw = tt::constants::TILE_HW) {
    OperandStimulus a = make_operand_stimulus(in0_fmt, M * K, /*seed=*/0, in0_tile_hw);
    OperandStimulus b = make_operand_stimulus(in1_fmt, K * N, /*seed=*/1, in1_tile_hw);
    MatmulStimulus out;
    out.packed_input0 = std::move(a.packed);
    out.packed_input1 = std::move(b.packed);
    out.in0_floats = std::move(a.floats);
    out.in1_floats = std::move(b.floats);
    return out;
}

MatmulStimulus make_matmul_stimulus(tt::DataFormat in_fmt, std::uint32_t M, std::uint32_t K, std::uint32_t N) {
    return make_matmul_stimulus(in_fmt, in_fmt, M, K, N);
}

// Host reference matmul over face-major tiles: output layout is M×N tiles × TILE_HW
// elements per tile.
std::vector<float> make_matmul_golden(
    const std::vector<float>& in0_floats,
    const std::vector<float>& in1_floats,
    std::uint32_t M,
    std::uint32_t K,
    std::uint32_t N) {
    std::vector<float> golden_floats(M * N * tt::constants::TILE_HW, 0.0f);
    for (std::uint32_t mt = 0; mt < M; mt++) {
        for (std::uint32_t nt = 0; nt < N; nt++) {
            const size_t out_tile_off = (mt * N + nt) * tt::constants::TILE_HW;
            for (std::uint32_t y = 0; y < tt::constants::TILE_HEIGHT; y++) {
                for (std::uint32_t x = 0; x < tt::constants::TILE_WIDTH; x++) {
                    float acc = 0.0f;
                    for (std::uint32_t kt = 0; kt < K; kt++) {
                        const size_t in0_tile_off = (mt * K + kt) * tt::constants::TILE_HW;
                        const size_t in1_tile_off = (kt * N + nt) * tt::constants::TILE_HW;
                        for (std::uint32_t z = 0; z < tt::constants::TILE_WIDTH; z++) {
                            acc += in0_floats[in0_tile_off + byte_tile_face_major_index(z, y)] *
                                   in1_floats[in1_tile_off + byte_tile_face_major_index(x, z)];
                        }
                    }
                    golden_floats[out_tile_off + byte_tile_face_major_index(x, y)] = acc;
                }
            }
        }
    }
    return golden_floats;
}

inline void dump_matmul_debug(
    const std::vector<float>& in0_floats,
    const std::vector<float>& in1_floats,
    const std::vector<float>& golden_floats,
    const std::vector<float>& dest_floats) {
    log_info(tt::LogTest, "Matmul mismatch; dumping in0/in1/golden/device (face-major, TILE_WIDTH per row):");
    log_info(tt::LogTest, "in0_floats:");
    tt::test_utils::print_vector_fixed_numel_per_row(in0_floats, tt::constants::TILE_WIDTH);
    log_info(tt::LogTest, "in1_floats:");
    tt::test_utils::print_vector_fixed_numel_per_row(in1_floats, tt::constants::TILE_WIDTH);
    log_info(tt::LogTest, "golden_floats:");
    tt::test_utils::print_vector_fixed_numel_per_row(golden_floats, tt::constants::TILE_WIDTH);
    log_info(tt::LogTest, "device_floats:");
    tt::test_utils::print_vector_fixed_numel_per_row(dest_floats, tt::constants::TILE_WIDTH);
}

// Single-tile matmul. Inputs and output formats are programmable; default
// (Float16_b in, Float16_b out, fp32_dest_acc_en=false) preserves the legacy
// BF16 test semantics. Pass Fp8_e4m3 for the FP8 enablement variants on
// Blackhole (see PR #40287/#41142 for the LLK family fix-up).  in0_fmt and
// in1_fmt may differ for mixed-family verification (e.g. Float16_b A x Fp8 B).
bool single_tile_matmul(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    tt::DataFormat in0_fmt = tt::DataFormat::Float16_b,
    tt::DataFormat in1_fmt = tt::DataFormat::Float16_b,
    tt::DataFormat out_fmt = tt::DataFormat::Float16_b,
    bool fp32_dest_acc_en = false) {
    bool pass = true;
    CoreCoord core(0, 0);
    const std::uint32_t in0_cb_index = 0;
    const std::uint32_t in1_cb_index = 1;
    const std::uint32_t out_cb_index = 16;
    const std::uint32_t in0_tile_size = tt::tile_size(in0_fmt);
    const std::uint32_t in1_tile_size = tt::tile_size(in1_fmt);
    const std::uint32_t out_tile_size = tt::tile_size(out_fmt);

    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////
    tt_metal::Program program = tt_metal::CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);

    auto input0_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = in0_tile_size},
        {.page_size = in0_tile_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
        mesh_device.get());
    auto input1_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = in1_tile_size},
        {.page_size = in1_tile_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
        mesh_device.get());
    auto output_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = out_tile_size},
        {.page_size = out_tile_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
        mesh_device.get());

    tt_metal::CreateCircularBuffer(
        program_,
        core,
        tt_metal::CircularBufferConfig(in0_tile_size, {{in0_cb_index, in0_fmt}})
            .set_page_size(in0_cb_index, in0_tile_size));
    tt_metal::CreateCircularBuffer(
        program_,
        core,
        tt_metal::CircularBufferConfig(in1_tile_size, {{in1_cb_index, in1_fmt}})
            .set_page_size(in1_cb_index, in1_tile_size));
    tt_metal::CreateCircularBuffer(
        program_,
        core,
        tt_metal::CircularBufferConfig(out_tile_size, {{out_cb_index, out_fmt}})
            .set_page_size(out_cb_index, out_tile_size));

    auto reader_kernel = tt_metal::CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/compute/unit_tests/matmul/reader_binary.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_1,
            .noc = tt_metal::NOC::RISCV_1_default,
            .compile_args = {in0_cb_index, in1_cb_index}});

    auto writer_kernel = tt_metal::CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/compute/unit_tests/matmul/writer_unary.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt_metal::NOC::RISCV_0_default,
            .compile_args = {out_cb_index}});

    tt_metal::CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/compute/unit_tests/matmul/single_tile_compute.cpp",
        core,
        tt_metal::ComputeConfig{
            .fp32_dest_acc_en = fp32_dest_acc_en, .compile_args = {in0_cb_index, in1_cb_index, out_cb_index}});

    ////////////////////////////////////////////////////////////////////////////
    //                      Stimulus & Golden Generation
    ////////////////////////////////////////////////////////////////////////////
    const MatmulStimulus stimulus = make_matmul_stimulus(in0_fmt, in1_fmt, /*M=*/1, /*K=*/1, /*N=*/1);
    const std::vector<float> golden_floats =
        make_matmul_golden(stimulus.in0_floats, stimulus.in1_floats, /*M=*/1, /*K=*/1, /*N=*/1);

    ////////////////////////////////////////////////////////////////////////////
    //                      Compile and Execute Application
    ////////////////////////////////////////////////////////////////////////////
    distributed::EnqueueWriteMeshBuffer(cq, input0_dram_buffer, stimulus.packed_input0, /*blocking=*/true);
    distributed::EnqueueWriteMeshBuffer(cq, input1_dram_buffer, stimulus.packed_input1, /*blocking=*/true);

    tt_metal::SetRuntimeArgs(
        program_,
        reader_kernel,
        core,
        {(std::uint32_t)input0_dram_buffer->address(),
         (std::uint32_t)0,
         (std::uint32_t)input1_dram_buffer->address(),
         (std::uint32_t)0,
         (std::uint32_t)1});
    tt_metal::SetRuntimeArgs(
        program_,
        writer_kernel,
        core,
        {(std::uint32_t)output_dram_buffer->address(), (std::uint32_t)0, (std::uint32_t)1});

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    ////////////////////////////////////////////////////////////////////////////
    //                      Comparison Checking
    ////////////////////////////////////////////////////////////////////////////
    std::vector<std::uint32_t> dest_buffer_data;
    distributed::EnqueueReadMeshBuffer(cq, dest_buffer_data, output_dram_buffer, /*blocking=*/true);
    std::vector<float> dest_floats;
    if (out_fmt == tt::DataFormat::Fp8_e4m3) {
        dest_floats = fp8_to_floats(dest_buffer_data);
    } else if (out_fmt == tt::DataFormat::Float16_b) {
        dest_floats = bf16_to_floats(dest_buffer_data);
    } else {
        TT_FATAL(false, "single_tile_matmul: unsupported out_fmt {}", static_cast<int>(out_fmt));
    }

    // Tolerances under random U(-1, +1) stimulus: FP8 output tracks ~1/8
    // quantization error; BF16 output (with default fp32_dest_acc=false uses
    // BF16 dest accumulation, so per-element error grows with the K=32 inner
    // dim) needs a few-percent slack.
    float rtol = 0.05f;
    float atol = 0.2f;
    if (out_fmt == tt::DataFormat::Fp8_e4m3) {
        rtol = 0.125f;
        atol = 0.125f;
    }
    pass &= tt::test_utils::is_close_vectors<float>(
        dest_floats, golden_floats, [&](float a, float b) { return tt::test_utils::is_close(a, b, rtol, atol); });
    if (not pass) {
        dump_matmul_debug(stimulus.in0_floats, stimulus.in1_floats, golden_floats, dest_floats);
    }
    return pass;
}
// Single-block matmul: blocking that still fits within Dst (no spill/reload).
// Inputs and output formats are programmable; defaults preserve the legacy
// BF16 test semantics.
bool single_block_matmul(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    std::uint32_t M,
    std::uint32_t K,
    std::uint32_t N,
    tt::DataFormat in_fmt = tt::DataFormat::Float16_b,
    tt::DataFormat out_fmt = tt::DataFormat::Float16_b,
    bool fp32_dest_acc_en = false) {
    bool pass = true;
    CoreCoord core(0, 0);
    const std::uint32_t in0_cb_index = 0;
    const std::uint32_t in1_cb_index = 1;
    const std::uint32_t out_cb_index = 16;
    const size_t in_tile_size = tt::tile_size(in_fmt);
    const size_t out_tile_size = tt::tile_size(out_fmt);
    const size_t in0_byte_size = M * K * in_tile_size;
    const size_t in1_byte_size = K * N * in_tile_size;
    const size_t out_byte_size = M * N * out_tile_size;

    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;

    tt_metal::Program program = tt_metal::CreateProgram(*mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);
    auto input0_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = in0_byte_size},
        {.page_size = in0_byte_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
        mesh_device.get());
    auto input1_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = in1_byte_size},
        {.page_size = in1_byte_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
        mesh_device.get());
    auto output_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = out_byte_size},
        {.page_size = out_byte_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
        mesh_device.get());

    tt_metal::CreateCircularBuffer(
        program_,
        core,
        tt_metal::CircularBufferConfig(in0_byte_size, {{in0_cb_index, in_fmt}})
            .set_page_size(in0_cb_index, in_tile_size));
    tt_metal::CreateCircularBuffer(
        program_,
        core,
        tt_metal::CircularBufferConfig(in1_byte_size, {{in1_cb_index, in_fmt}})
            .set_page_size(in1_cb_index, in_tile_size));
    tt_metal::CreateCircularBuffer(
        program_,
        core,
        tt_metal::CircularBufferConfig(out_byte_size, {{out_cb_index, out_fmt}})
            .set_page_size(out_cb_index, out_tile_size));

    auto reader_kernel = tt_metal::CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/compute/unit_tests/matmul/reader_binary_blocked.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_1,
            .noc = tt_metal::NOC::RISCV_1_default,
            .compile_args = {in0_cb_index, in1_cb_index}});

    auto writer_kernel = tt_metal::CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/compute/unit_tests/matmul/writer_unary.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt_metal::NOC::RISCV_0_default,
            .compile_args = {out_cb_index}});

    tt_metal::CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/compute/unit_tests/matmul/multi_tile_compute.cpp",
        core,
        tt_metal::ComputeConfig{
            .fp32_dest_acc_en = fp32_dest_acc_en,
            .compile_args = {in0_cb_index, in1_cb_index, out_cb_index, M * K, K * N, M * N, M, N, K}});

    ////////////////////////////////////////////////////////////////////////////
    //                      Stimulus & Golden Generation
    ////////////////////////////////////////////////////////////////////////////
    const MatmulStimulus stimulus = make_matmul_stimulus(in_fmt, M, K, N);
    const std::vector<float> golden_floats = make_matmul_golden(stimulus.in0_floats, stimulus.in1_floats, M, K, N);

    ////////////////////////////////////////////////////////////////////////////
    //                      Compile and Execute Application
    ////////////////////////////////////////////////////////////////////////////
    distributed::EnqueueWriteMeshBuffer(cq, input0_dram_buffer, stimulus.packed_input0, /*blocking=*/true);
    distributed::EnqueueWriteMeshBuffer(cq, input1_dram_buffer, stimulus.packed_input1, /*blocking=*/true);

    tt_metal::SetRuntimeArgs(
        program_,
        reader_kernel,
        core,
        {(std::uint32_t)input0_dram_buffer->address(),
         (std::uint32_t)0,
         (std::uint32_t)input1_dram_buffer->address(),
         (std::uint32_t)0,
         (std::uint32_t)1,              // num_blocks
         (std::uint32_t)M * K,          // in0_block_tile_cnt
         (std::uint32_t)K * N,          // in1_block_tile_cnt
         (std::uint32_t)in0_byte_size,  // in0_block_size_bytes
         (std::uint32_t)in1_byte_size});
    tt_metal::SetRuntimeArgs(
        program_,
        writer_kernel,
        core,
        {(std::uint32_t)output_dram_buffer->address(), (std::uint32_t)0, (std::uint32_t)M * N});

    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    ////////////////////////////////////////////////////////////////////////////
    //                      Comparison Checking
    ////////////////////////////////////////////////////////////////////////////
    std::vector<std::uint32_t> dest_buffer_data;
    distributed::EnqueueReadMeshBuffer(cq, dest_buffer_data, output_dram_buffer, /*blocking=*/true);
    std::vector<float> dest_floats;
    // Tolerances under random U(-1, +1) stimulus. FP8 output: ~1/8
    // quantization plus deeper accumulation rounding for K>1. BF16 output
    // (default fp32_dest_acc=false uses BF16 dest accumulation, so per-element
    // error grows with K * TILE_WIDTH inner-dim length) needs a few-percent
    // slack. PCC backstop catches structural mis-permutations that pointwise
    // tolerances would let slip.
    float rtol = 0.05f;
    float atol = (K > 1) ? 0.4f : 0.2f;
    double min_pcc = 0.99;
    if (out_fmt == tt::DataFormat::Fp8_e4m3) {
        dest_floats = fp8_to_floats(dest_buffer_data);
        rtol = 0.125f;
        atol = (K > 1) ? 0.25f : 0.125f;
        min_pcc = (K > 1) ? 0.98 : 0.99;
    } else if (out_fmt == tt::DataFormat::Float16_b) {
        dest_floats = bf16_to_floats(dest_buffer_data);
    } else {
        TT_FATAL(false, "single_block_matmul: unsupported out_fmt {}", static_cast<int>(out_fmt));
    }

    pass &= tt::test_utils::is_close_vectors<float>(
        dest_floats, golden_floats, [&](float a, float b) { return tt::test_utils::is_close(a, b, rtol, atol); });
    pass &= check_pcc(dest_floats, golden_floats, min_pcc);
    if (not pass) {
        dump_matmul_debug(stimulus.in0_floats, stimulus.in1_floats, golden_floats, dest_floats);
    }
    return pass;
}
// blocked matmul has blocking on output, spill/reloads or does l1 accumulation using intermediate
bool blocked_matmul(const std::shared_ptr<distributed::MeshDevice>& mesh_device, const BlockedMatmulConfig& cfg) {
    const std::uint32_t M = cfg.M;
    const std::uint32_t K = cfg.K;
    const std::uint32_t N = cfg.N;
    const std::uint32_t num_blocks = cfg.num_blocks;
    const tt::DataFormat in0_fmt = cfg.in0_fmt;
    const tt::DataFormat in1_fmt = cfg.in1_fmt;
    const tt::DataFormat out_fmt = cfg.out_fmt;

    const bool is_quasar = MetalContext::instance().get_cluster().arch() == ARCH::QUASAR;

    bool pass = true;
    CoreCoord core(0, 0);
    const size_t in0_tile_size = tt::tile_size(in0_fmt);
    const size_t in1_tile_size = tt::tile_size(in1_fmt);
    const size_t out_tile_size = tt::tile_size(out_fmt);
    // Partials CB carries the in-flight DEST tiles. Sizing it as the output format is a
    // conservative bound — it matches existing BF16 behaviour and works for FP8 since the
    // packer gasket converts Float32 DEST → out_fmt at L1 write time.
    const size_t partials_tile_size = out_tile_size;
    const size_t in0_block_size_bytes = M * K * in0_tile_size;
    const size_t in1_block_size_bytes = K * N * in1_tile_size;
    const size_t in0_total_size_bytes = num_blocks * in0_block_size_bytes;
    const size_t in1_total_size_bytes = num_blocks * in1_block_size_bytes;
    const size_t out_byte_size = M * N * out_tile_size;
    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;

    auto input0_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = in0_total_size_bytes},
        {.page_size = in0_total_size_bytes, .buffer_type = tt::tt_metal::BufferType::DRAM},
        mesh_device.get());
    const std::uint32_t in0_dram_addr = input0_dram_buffer->address();
    auto input1_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = in1_total_size_bytes},
        {.page_size = in1_total_size_bytes, .buffer_type = tt::tt_metal::BufferType::DRAM},
        mesh_device.get());
    const std::uint32_t in1_dram_addr = input1_dram_buffer->address();
    auto output_dram_buffer = distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = out_byte_size},
        {.page_size = out_byte_size, .buffer_type = tt::tt_metal::BufferType::DRAM},
        mesh_device.get());
    const std::uint32_t out_dram_addr = output_dram_buffer->address();

    // Metal 2.0: one dataflow-buffer + kernel-spec path for every architecture. Only the hardware
    // config differs (Gen1 = Wormhole/Blackhole, Gen2 = Quasar)
    const DFBSpecName IN0_DFB{"in0_dfb"};
    const DFBSpecName IN1_DFB{"in1_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const DFBSpecName PARTIALS_DFB{"partials_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const NodeCoord node{core.x, core.y};

    const DataflowBufferSpec in0_dfb_spec{
        .unique_id = IN0_DFB,
        .entry_size = static_cast<std::uint32_t>(in0_tile_size),
        .num_entries = M * K,
        .data_format_metadata = in0_fmt,
    };
    const DataflowBufferSpec in1_dfb_spec{
        .unique_id = IN1_DFB,
        .entry_size = static_cast<std::uint32_t>(in1_tile_size),
        .num_entries = K * N,
        .data_format_metadata = in1_fmt,
    };
    const DataflowBufferSpec out_dfb_spec{
        .unique_id = OUT_DFB,
        .entry_size = static_cast<std::uint32_t>(out_tile_size),
        .num_entries = M * N,
        .data_format_metadata = out_fmt,
    };
    const DataflowBufferSpec partials_dfb_spec{
        .unique_id = PARTIALS_DFB,
        .entry_size = static_cast<std::uint32_t>(partials_tile_size),
        .num_entries = M * N,
        .data_format_metadata = out_fmt,
    };

    KernelSpec::CompilerOptions::Defines compute_defines;
    if (cfg.packer_l1_acc) {
        compute_defines.emplace("PACKER_L1_ACC", "1");
    }

    DataMovementHardwareConfig reader_hw_config;
    DataMovementHardwareConfig writer_hw_config;
    ComputeHardwareConfig compute_hw_config;
    if (is_quasar) {
        reader_hw_config = DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
        writer_hw_config = DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
        // Quasar's first fidelity phase covers the Float16_b and MxFp4_2x operands here in full
        compute_hw_config =
            ComputeHardwareConfig{.fpu_math_fidelity = MathFidelity::LoFi, .enable_32_bit_dest = cfg.fp32_dest_acc_en};
    } else {
        reader_hw_config = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_1,
                    .noc = tt_metal::NOC::RISCV_1_default,
                },
        };
        writer_hw_config = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_0,
                    .noc = tt_metal::NOC::RISCV_0_default,
                },
        };
        compute_hw_config = ComputeHardwareConfig{.enable_32_bit_dest = cfg.fp32_dest_acc_en};
    }

    const KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/unit_tests/matmul/reader_binary_blocked_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(IN0_DFB, "in0"), ProducerOf(IN1_DFB, "in1")},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"src0_addr",
                  "src0_dram_bank_id",
                  "src1_addr",
                  "src1_dram_bank_id",
                  "num_blocks",
                  "in0_block_tile_cnt",
                  "in1_block_tile_cnt",
                  "in0_block_size_bytes",
                  "in1_block_size_bytes"}},
        .hw_config = reader_hw_config,
    };

    const KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config = writer_hw_config,
    };

    const KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/unit_tests/matmul/multi_block_compute.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = compute_defines},
        .dfb_bindings =
            {{
                 .dfb_spec_name = IN0_DFB,
                 .accessor_name = "in0",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = IN1_DFB,
                 .accessor_name = "in1",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = OUT_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             // Partials is compute-only scratch (spill/reload, or the L1-acc accumulator), so
             // compute is both its producer and its consumer.
             {
                 .dfb_spec_name = PARTIALS_DFB,
                 .accessor_name = "partials",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = PARTIALS_DFB,
                 .accessor_name = "partials",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .compile_time_args =
            {{"in0_block_num_tiles", M * K},
             {"in1_block_num_tiles", K * N},
             {"out_block_num_tiles", M * N},
             {"out_r", M},
             {"out_c", N},
             {"in0_k", K},
             {"num_blocks", num_blocks}},
        .hw_config = compute_hw_config,
    };

    const WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    const ProgramSpec spec{
        .name = "blocked_matmul",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {in0_dfb_spec, in1_dfb_spec, out_dfb_spec, partials_dfb_spec},
        .work_units = {wu},
    };

    workload.add_program(device_range, Program(*mesh_device, spec));
    auto& program_ = workload.get_programs().at(device_range);

    ////////////////////////////////////////////////////////////////////////////
    //                      Stimulus Generation
    ////////////////////////////////////////////////////////////////////////////
    // Stimulus + reference floats are emitted in face-major-tile order across the full
    // num_blocks × (M×K) / (K×N) tile counts; we slice into per-block windows in the golden loop.
    const OperandStimulus in0_stim = make_operand_stimulus(in0_fmt, num_blocks * M * K, /*seed=*/0);
    const OperandStimulus in1_stim = make_operand_stimulus(in1_fmt, num_blocks * K * N, /*seed=*/1);

    ////////////////////////////////////////////////////////////////////////////
    //                      Golden Generation
    ////////////////////////////////////////////////////////////////////////////
    // Output is M×N tiles in face-major-tile order (TILED_NFACES layout). For each block,
    // accumulate the per-block matmul into the shared golden, using byte_tile_face_major_index
    // for both inputs and output to match the layout the device produces.
    std::vector<float> golden_floats(M * N * tt::constants::TILE_HW, 0.0f);
    for (std::uint32_t b = 0; b < num_blocks; b++) {
        const size_t in0_block_off = b * M * K * tt::constants::TILE_HW;
        const size_t in1_block_off = b * K * N * tt::constants::TILE_HW;
        for (std::uint32_t mt = 0; mt < M; mt++) {
            for (std::uint32_t nt = 0; nt < N; nt++) {
                const size_t out_tile_off = (mt * N + nt) * tt::constants::TILE_HW;
                for (std::uint32_t y = 0; y < tt::constants::TILE_HEIGHT; y++) {
                    for (std::uint32_t x = 0; x < tt::constants::TILE_WIDTH; x++) {
                        float acc = 0.0f;
                        for (std::uint32_t kt = 0; kt < K; kt++) {
                            const size_t in0_tile_off = in0_block_off + (mt * K + kt) * tt::constants::TILE_HW;
                            const size_t in1_tile_off = in1_block_off + (kt * N + nt) * tt::constants::TILE_HW;
                            for (std::uint32_t z = 0; z < tt::constants::TILE_WIDTH; z++) {
                                acc += in0_stim.floats[in0_tile_off + byte_tile_face_major_index(z, y)] *
                                       in1_stim.floats[in1_tile_off + byte_tile_face_major_index(x, z)];
                            }
                        }
                        golden_floats[out_tile_off + byte_tile_face_major_index(x, y)] += acc;
                    }
                }
            }
        }
    }

    ////////////////////////////////////////////////////////////////////////////
    //                      Compile and Execute Application
    ////////////////////////////////////////////////////////////////////////////

    distributed::EnqueueWriteMeshBuffer(cq, input0_dram_buffer, in0_stim.packed, /*blocking=*/true);
    distributed::EnqueueWriteMeshBuffer(cq, input1_dram_buffer, in1_stim.packed, /*blocking=*/true);

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", in0_dram_addr},
                 {"src0_dram_bank_id", 0u},
                 {"src1_addr", in1_dram_addr},
                 {"src1_dram_bank_id", 0u},
                 {"num_blocks", num_blocks},
                 {"in0_block_tile_cnt", M * K},
                 {"in1_block_tile_cnt", K * N},
                 {"in0_block_size_bytes", static_cast<std::uint32_t>(in0_block_size_bytes)},
                 {"in1_block_size_bytes", static_cast<std::uint32_t>(in1_block_size_bytes)}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node, {{"dst_addr", out_dram_addr}, {"bank_id", 0u}, {"num_tiles", M * N}}),
        },
    };
    program_.set_program_run_args(run_args);

    auto blocking = is_quasar;
    distributed::EnqueueMeshWorkload(cq, workload, blocking);
    if (not blocking) {
        distributed::Finish(cq);
    }
    ////////////////////////////////////////////////////////////////////////////
    //                      Comparison Checking
    ////////////////////////////////////////////////////////////////////////////
    std::vector<std::uint32_t> dest_buffer_data;
    distributed::EnqueueReadMeshBuffer(cq, dest_buffer_data, output_dram_buffer, /*blocking=*/true);
    std::vector<float> dest_floats;
    if (out_fmt == tt::DataFormat::Fp8_e4m3) {
        dest_floats = fp8_to_floats(dest_buffer_data);
    } else if (out_fmt == tt::DataFormat::Float16_b) {
        dest_floats = bf16_to_floats(dest_buffer_data);
    } else {
        TT_FATAL(false, "blocked_matmul: unsupported out_fmt {}", static_cast<int>(out_fmt));
    }

    // For BF16 output: per-element close (tight tolerances are realistic).
    // For FP8 output: per-element checks are not meaningful — FP8 quantization compounds
    // across blocks. PCC is the structural-correctness backstop.
    if (out_fmt == tt::DataFormat::Fp8_e4m3) {
        pass &= check_pcc(dest_floats, golden_floats, /*min_pcc=*/0.95);
    } else {
        const float rtol = 0.05f;
        const float atol = 0.05f + 0.05f * static_cast<float>(K * num_blocks);
        pass &= tt::test_utils::is_close_vectors<float>(
            dest_floats, golden_floats, [&](float a, float b) { return tt::test_utils::is_close(a, b, rtol, atol); });
        pass &= check_pcc(dest_floats, golden_floats, /*min_pcc=*/0.99);
    }
    return pass;
}

// Resident-block matmul: out[rt x ct] = in0[rt x kt] * in1[kt x ct] in one dest acquire, through
// the MOP-less (issue #52329) or the regular kernel.
struct MatmulConfig {
    std::uint32_t rt_dim = 1;
    std::uint32_t ct_dim = 1;
    std::uint32_t kt_dim = 1;
    MathFidelity math_fidelity = MathFidelity::LoFi;
    // {rows, cols} of one in0 / in1 tile; the output tile is in0 rows x in1 cols.
    std::array<std::uint32_t, 2> in0_tile = {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH};
    std::array<std::uint32_t, 2> in1_tile = {tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH};
    bool no_mop = true;  // false: the regular (MOP) matmul_block kernel
};

// Face-major offset of (row, col) in one rows x cols tile: faces of min(rows, 16) x 16, row-major,
// the dense layout the unpacker reads and the packer writes for tiny tiles.
inline std::size_t tile_face_major_index(std::uint32_t row, std::uint32_t col, std::uint32_t rows, std::uint32_t cols) {
    constexpr std::uint32_t face_cols = tt::constants::FACE_WIDTH;
    const std::uint32_t face_rows = std::min<std::uint32_t>(rows, tt::constants::FACE_HEIGHT);
    const std::uint32_t face = (row / face_rows) * (cols / face_cols) + col / face_cols;
    return face * face_rows * face_cols + (row % face_rows) * face_cols + col % face_cols;
}

// Host matmul over face-major tiles of any supported shape: in0 is M x K tiles of in0_tile,
// in1 is K x N tiles of in1_tile, the output is M x N tiles of in0 rows x in1 cols.
std::vector<float> make_matmul_golden_tiled(
    const std::vector<float>& in0,
    const std::vector<float>& in1,
    std::uint32_t M,
    std::uint32_t K,
    std::uint32_t N,
    std::array<std::uint32_t, 2> in0_tile,
    std::array<std::uint32_t, 2> in1_tile) {
    const std::uint32_t a_rows = in0_tile[0], a_cols = in0_tile[1];  // a_cols == in1 tile rows
    const std::uint32_t b_rows = in1_tile[0], b_cols = in1_tile[1];
    const std::size_t a_size = a_rows * a_cols, b_size = b_rows * b_cols, o_size = a_rows * b_cols;
    std::vector<float> out(M * N * o_size, 0.0f);
    for (std::uint32_t mt = 0; mt < M; mt++) {
        for (std::uint32_t nt = 0; nt < N; nt++) {
            for (std::uint32_t y = 0; y < a_rows; y++) {
                for (std::uint32_t x = 0; x < b_cols; x++) {
                    float acc = 0.0f;
                    for (std::uint32_t kt = 0; kt < K; kt++) {
                        const std::size_t a_off = (mt * K + kt) * a_size;
                        const std::size_t b_off = (kt * N + nt) * b_size;
                        for (std::uint32_t z = 0; z < a_cols; z++) {
                            acc += in0[a_off + tile_face_major_index(y, z, a_rows, a_cols)] *
                                   in1[b_off + tile_face_major_index(z, x, b_rows, b_cols)];
                        }
                    }
                    out[(mt * N + nt) * o_size + tile_face_major_index(y, x, a_rows, b_cols)] = acc;
                }
            }
        }
    }
    return out;
}

void run_matmul_block_resident(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const MatmulConfig& test_config) {
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;

    const NodeCoord node{0, 0};
    const bool is_quasar = mesh_device->arch() == tt::ARCH::QUASAR;

    const std::uint32_t rt_dim = test_config.rt_dim;
    const std::uint32_t ct_dim = test_config.ct_dim;
    const std::uint32_t kt_dim = test_config.kt_dim;
    const std::uint32_t in0_num_tiles = rt_dim * kt_dim;
    const std::uint32_t in1_num_tiles = kt_dim * ct_dim;
    const std::uint32_t out_num_tiles = rt_dim * ct_dim;
    const auto in0_tile = test_config.in0_tile;
    const auto in1_tile = test_config.in1_tile;
    const std::array<std::uint32_t, 2> out_tile = {in0_tile[0], in1_tile[1]};
    const std::uint32_t in0_tile_size = in0_tile[0] * in0_tile[1] * sizeof(bfloat16);
    const std::uint32_t in1_tile_size = in1_tile[0] * in1_tile[1] * sizeof(bfloat16);
    const std::uint32_t out_tile_size = out_tile[0] * out_tile[1] * sizeof(bfloat16);

    log_info(
        tt::LogTest,
        "Testing matmul_block{} rt_dim={} ct_dim={} kt_dim={} in0={}x{} in1={}x{} fidelity={}",
        test_config.no_mop ? "_no_mop" : "",
        rt_dim,
        ct_dim,
        kt_dim,
        in0_tile[0],
        in0_tile[1],
        in1_tile[0],
        in1_tile[1],
        static_cast<int>(test_config.math_fidelity));

    // One page per buffer, not one per tile: the reader and writer kernels walk a single DRAM bank
    // linearly (one bank_id, the address advancing by one operand tile per transfer), and a page-per-tile
    // buffer is interleaved across the channels, so tile k would be fetched from page
    // k * num_banks and the walk would leave that bank's share of the buffer part way through.
    auto make_dram = [&](std::uint32_t num_tiles, std::uint32_t tile_size) {
        const std::uint32_t buffer_size = tile_size * num_tiles;
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = buffer_size, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
        distributed::ReplicatedBufferConfig cfg{.size = buffer_size};
        return distributed::MeshBuffer::create(cfg, dram_config, mesh_device.get());
    };
    auto in0_dram = make_dram(in0_num_tiles, in0_tile_size);
    auto in1_dram = make_dram(in1_num_tiles, in1_tile_size);
    auto out_dram = make_dram(out_num_tiles, out_tile_size);

    KernelSpec::CompilerOptions::Defines defines_vec;
    defines_vec.emplace("RT_DIM", std::to_string(rt_dim));
    defines_vec.emplace("CT_DIM", std::to_string(ct_dim));
    defines_vec.emplace("KT_DIM", std::to_string(kt_dim));

    const DFBSpecName INP0_DFB{"inp0_dfb"};
    const DFBSpecName INP1_DFB{"inp1_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    auto make_dfb = [&](const DFBSpecName& name,
                        std::uint32_t num_entries,
                        std::uint32_t tile_size,
                        std::array<std::uint32_t, 2> tile) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = tile_size,
            .num_entries = num_entries,
            .data_format_metadata = tt::DataFormat::Float16_b,
            .tile_format_metadata = tt_metal::Tile({tile[0], tile[1]}),
        };
    };

    // One matmul_block call indexes a rt_dim x 1 slice of in0 and a 1 x ct_dim slice of in1 off the
    // read pointer within a single dest acquire, so both operands must be fully resident.
    DataflowBufferSpec inp0_dfb_spec = make_dfb(INP0_DFB, in0_num_tiles, in0_tile_size, in0_tile);
    DataflowBufferSpec inp1_dfb_spec = make_dfb(INP1_DFB, in1_num_tiles, in1_tile_size, in1_tile);
    DataflowBufferSpec out_dfb_spec = make_dfb(OUT_DFB, out_num_tiles, out_tile_size, out_tile);

    // Quasar drives dataflow through the Gen2 config and takes its DFB sync explicitly
    DataMovementHardwareConfig reader_hw_config;
    DataMovementHardwareConfig writer_hw_config;
    ComputeHardwareConfig compute_hw_config;
    if (is_quasar) {
        reader_hw_config = DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
        writer_hw_config = DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
        compute_hw_config = ComputeHardwareConfig{.fpu_math_fidelity = test_config.math_fidelity};
    } else {
        reader_hw_config = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_1,
                    .noc = tt_metal::NOC::RISCV_1_default,
                },
        };
        writer_hw_config = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_0,
                    .noc = tt_metal::NOC::RISCV_0_default,
                },
        };
        compute_hw_config = ComputeHardwareConfig{.fpu_math_fidelity = test_config.math_fidelity};
    }

    // Reads num_tiles into in0 and num_bcast_tiles into in1 from two DRAM buffers, which is exactly
    // the two matmul operands; nothing about it is broadcast-specific.
    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary_bcast_col_reuse.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {{
                 .dfb_spec_name = INP0_DFB,
                 .accessor_name = "in0",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = INP1_DFB,
                 .accessor_name = "in1",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"src0_addr", "src0_bank_id", "src1_addr", "src1_bank_id", "num_tiles", "num_bcast_tiles"}},
        .hw_config = reader_hw_config,
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config = writer_hw_config,
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = test_config.no_mop ? "tests/tt_metal/tt_metal/test_kernels/compute/matmul_no_mop.cpp"
                                     : "tests/tt_metal/tt_metal/test_kernels/compute/matmul_block_resident.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = defines_vec},
        .dfb_bindings =
            {{
                 .dfb_spec_name = INP0_DFB,
                 .accessor_name = "in0",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = INP1_DFB,
                 .accessor_name = "in1",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = OUT_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .hw_config = compute_hw_config,
    };

    WorkUnitSpec wu{
        .name = test_config.no_mop ? "single_core_matmul_no_mop" : "single_core_matmul_block_resident",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };
    ProgramSpec spec{
        .name = test_config.no_mop ? "single_core_matmul_no_mop" : "single_core_matmul_block_resident",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {inp0_dfb_spec, inp1_dfb_spec, out_dfb_spec},
        .work_units = {wu},
    };

    Program built_program(*mesh_device, spec);
    workload.add_program(device_range, std::move(built_program));
    auto& program_run = workload.get_programs().at(device_range);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", static_cast<std::uint32_t>(in0_dram->address())},
                 {"src0_bank_id", 0u},
                 {"src1_addr", static_cast<std::uint32_t>(in1_dram->address())},
                 {"src1_bank_id", 0u},
                 {"num_tiles", in0_num_tiles},
                 {"num_bcast_tiles", in1_num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", static_cast<std::uint32_t>(out_dram->address())},
                 {"bank_id", 0u},
                 {"num_tiles", out_num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program_run.set_program_run_args(params);

    // streams and the order make_matmul_golden_tiled indexes (face-major per operand tile shape), so no
    // tilize/untilize round trip is needed.
    MatmulStimulus stimulus = make_matmul_stimulus(
        tt::DataFormat::Float16_b,
        tt::DataFormat::Float16_b,
        rt_dim,
        kt_dim,
        ct_dim,
        in0_tile[0] * in0_tile[1],
        in1_tile[0] * in1_tile[1]);
    std::vector<float> golden_floats =
        make_matmul_golden_tiled(stimulus.in0_floats, stimulus.in1_floats, rt_dim, kt_dim, ct_dim, in0_tile, in1_tile);

    distributed::WriteShard(cq, in0_dram, stimulus.packed_input0, zero_coord);
    distributed::WriteShard(cq, in1_dram, stimulus.packed_input1, zero_coord);

    distributed::EnqueueMeshWorkload(cq, workload, is_quasar);
    distributed::Finish(cq);

    std::vector<std::uint32_t> dest_buffer_data;
    distributed::ReadShard(cq, dest_buffer_data, out_dram, zero_coord);
    std::vector<float> dest_floats = bf16_to_floats(dest_buffer_data);

    // BF16 dest accumulation, so per-element error grows with the kt_dim * TILE_WIDTH inner length;
    // the PCC backstop catches structural mis-permutations pointwise tolerances would let slip.
    const float rtol = 0.05f;
    const float atol = (kt_dim > 1) ? 0.4f : 0.2f;
    bool pass = tt::test_utils::is_close_vectors<float>(
        dest_floats, golden_floats, [&](float a, float b) { return tt::test_utils::is_close(a, b, rtol, atol); });
    pass &= check_pcc(dest_floats, golden_floats, /*min_pcc=*/0.99);
    if (not pass) {
        dump_matmul_debug(stimulus.in0_floats, stimulus.in1_floats, golden_floats, dest_floats);
    }
    ASSERT_TRUE(pass);
}

// in0/in1 shape pairs validate_matmul_tensor_shapes_ accepts, incl. Blackhole custom_mm's 1/8x32 in0
// with 32x32 and 32x16 in1.
std::vector<std::pair<std::array<std::uint32_t, 2>, std::array<std::uint32_t, 2>>> tiny_matmul_shapes() {
    return {
        {{32, 32}, {32, 32}},
        {{1, 32}, {32, 32}},
        {{8, 32}, {32, 16}},
        {{16, 16}, {16, 16}},
        {{32, 16}, {16, 32}},
    };
}

// (rt, ct, kt): one tile; K accumulation; a block with no K accumulation; reuse_a over several output tiles; !reuse_a.
void run_tiny_matmul(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    std::array<std::uint32_t, 2> in0_tile,
    std::array<std::uint32_t, 2> in1_tile,
    bool no_mop) {
    const std::vector<std::array<std::uint32_t, 3>> dims = {
        {1, 1, 1}, {1, 1, 2}, {2, 2, 1}, {2, 2, 2}, {2, 4, 2}, {4, 2, 2}};
    for (const auto& [rt, ct, kt] : dims) {
        run_matmul_block_resident(
            mesh_device,
            MatmulConfig{
                .rt_dim = rt,
                .ct_dim = ct,
                .kt_dim = kt,
                .in0_tile = in0_tile,
                .in1_tile = in1_tile,
                .no_mop = no_mop,
            });
    }
}

}  // namespace unit_tests::compute::matmul

TEST_F(LLKMeshDeviceFixture, TensixTestSingleCoreSingleTileComputeMatmul) {
    if (arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "single_tile_matmul test is not supported on Quasar";
    }
    for (auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::matmul::single_tile_matmul(device));
    }
}
TEST_F(LLKMeshDeviceFixture, TensixTestSingleCoreSingleBlockSingleTileComputeMatmul) {
    if (arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "single_block_matmul test is not supported on Quasar";
    }
    for (auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::matmul::single_block_matmul(device, 1, 1, 1));
    }
}
TEST_F(LLKMeshDeviceFixture, TensixTestSingleCoreSingleBlockSingleTileAccumulationComputeMatmul) {
    if (arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "single_block_matmul test is not supported on Quasar";
    }
    for (auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::matmul::single_block_matmul(device, 1, 2, 1));
    }
}
TEST_F(LLKMeshDeviceFixture, TensixTestSingleCoreSingleBlockSingleTileNoAccumulationComputeMatmul) {
    if (arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "single_block_matmul test is not supported on Quasar";
    }
    for (auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::matmul::single_block_matmul(device, 2, 1, 2));
    }
}
TEST_F(LLKMeshDeviceFixture, TensixTestSingleCoreMultiBlockSpillReloadComputeMatmul) {
    unit_tests::compute::matmul::BlockedMatmulConfig config{
        .M = 2, .K = 2, .N = 2, .num_blocks = 4, .packer_l1_acc = false};
    for (auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::matmul::blocked_matmul(device, config));
    }
}
TEST_F(LLKMeshDeviceFixture, TensixTestSingleCoreMultiBlockL1AccComputeMatmul) {
    unit_tests::compute::matmul::BlockedMatmulConfig config{
        .M = 2, .K = 2, .N = 2, .num_blocks = 4, .packer_l1_acc = true};
    for (auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::matmul::blocked_matmul(device, config));
    }
}

// Quasar-only test for matmul variant that enables the 2x source format optimization for MxFp4_2x format,
// This optimization allows src register datums to store two elements in one.
// Since MxFp4_2x only supports GAPOOL and MVMUL/MVMULDI instructions, we cannot test it with multiple blocks
// since multi-block matmul kernel uses datacopy from SRC to DST which is not supported by MxFp4_2x format.
// We can still verify the correctness of the optimization with single block matmul.
// L1 acc doesn't work in this case since it also relies on datacopy from SRC to DST for the accumulation.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixTestSingleCoreSingleBlockComputeMatmulMxFp4X2) {
    if (MetalContext::instance().get_cluster().get_quasar_ip_variant() == tt::IpVariant::TRINITY) {
        GTEST_SKIP() << "MxFp4_2x register formats do not exist on Trinity";
    }
    unit_tests::compute::matmul::BlockedMatmulConfig config{
        .M = 2,
        .K = 2,
        .N = 2,
        .num_blocks = 1,
        .packer_l1_acc = false,
        // MxFp4 in0/in1 auto-selects the 2x-packed src-register format for matmul on Quasar.
        .in0_fmt = tt::DataFormat::MxFp4,
        .in1_fmt = tt::DataFormat::MxFp4,
        .out_fmt = tt::DataFormat::Float16_b};
    ASSERT_TRUE(unit_tests::compute::matmul::blocked_matmul(this->devices_.at(0), config));
}

// FP8 variants of the multi-block matmul. Blackhole-gated because Fp8_e4m3 only exists on BH
// and the JIT-time assert in ComputeKernel::set_build_options requires fp32_dest_acc_en=true
// for any FP8 path. Mirrors the BF16 SpillReload test at M=K=N=2, num_blocks=4.
// No FP8 L1Acc variant: packer L1 accumulation does not add FP8 datums (only Float32/Float16/
// Float16_b/Int32, plus Int8/UInt8 on BH); other formats are added as packed 4-byte FP32 words.
TEST_F(LLKBlackholeSingleCardFixture, TensixTestSingleCoreMultiBlockSpillReloadComputeMatmulFp8e4m3) {
    unit_tests::compute::matmul::BlockedMatmulConfig config{
        .M = 2,
        .K = 2,
        .N = 2,
        .num_blocks = 4,
        .packer_l1_acc = false,
        .in0_fmt = tt::DataFormat::Fp8_e4m3,
        .in1_fmt = tt::DataFormat::Fp8_e4m3,
        .out_fmt = tt::DataFormat::Fp8_e4m3,
        .fp32_dest_acc_en = true};
    ASSERT_TRUE(unit_tests::compute::matmul::blocked_matmul(this->devices_.at(0), config));
}

// Sweeps in × out data format (4 cells). fp32_dest_acc_en is fixed to true: BH requires it
// whenever any CB is Fp8 (see ComputeKernel::set_build_options assert), and for the non-Fp8
// cells the fp32-dest=false variant is already covered by other tests.
TEST_F(LLKBlackholeSingleCardFixture, TensixTestSingleCoreSingleTileComputeMatmulFormatSweep) {
    static constexpr std::array<tt::DataFormat, 2> kInFormats = {
        tt::DataFormat::Fp8_e4m3,
        tt::DataFormat::Float16_b,
    };
    static constexpr std::array<tt::DataFormat, 2> kOutFormats = {
        tt::DataFormat::Fp8_e4m3,
        tt::DataFormat::Float16_b,
    };
    static constexpr bool kFp32DestAccEn = true;

    for (tt::DataFormat in_fmt : kInFormats) {
        for (tt::DataFormat out_fmt : kOutFormats) {
            log_info(
                tt::LogTest,
                "TensixTestSingleCoreSingleTileComputeMatmulFormatSweep: in_fmt={} out_fmt={} "
                "fp32_dest_acc_en={}",
                in_fmt,
                out_fmt,
                kFp32DestAccEn);
            ASSERT_TRUE(unit_tests::compute::matmul::single_tile_matmul(
                this->devices_.at(0), in_fmt, in_fmt, out_fmt, kFp32DestAccEn));
        }
    }
}

TEST_F(LLKBlackholeSingleCardFixture, TensixTestSingleCoreSingleBlockSingleTileComputeMatmulFp8e4m3) {
    ASSERT_TRUE(unit_tests::compute::matmul::single_block_matmul(
        this->devices_.at(0),
        1,
        1,
        1,
        tt::DataFormat::Fp8_e4m3,
        tt::DataFormat::Fp8_e4m3,
        /*fp32_dest_acc_en=*/true));
}

TEST_F(LLKBlackholeSingleCardFixture, TensixTestSingleCoreSingleBlockSingleTileAccumulationComputeMatmulFp8e4m3) {
    ASSERT_TRUE(unit_tests::compute::matmul::single_block_matmul(
        this->devices_.at(0),
        1,
        2,
        1,
        tt::DataFormat::Fp8_e4m3,
        tt::DataFormat::Fp8_e4m3,
        /*fp32_dest_acc_en=*/true));
}

// ============================================================================
// Id-free (2.0) matmul, validated against the make_matmul_golden host golden (float reference), not a legacy
// kernel. Covers single-tile (C = A*B, 32x32x32) and a 2x2x2 block matmul. All Float16_b. Runs on Blackhole
// (BH-only API). in0 (A) -> c_0 -> SrcB, in1 (B) -> c_1 -> SrcA (the run_matmul_* convention).
// ============================================================================
TEST_F(LLKBlackholeSingleCardFixture, TensixMatmulSingleTileIdFreeGolden) {
    auto src0 = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b), /*rand_max_float=*/2, /*seed=*/42, /*offset=*/-1.0f);
    auto src1 = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b), /*rand_max_float=*/2, /*seed=*/7, /*offset=*/-1.0f);

    auto golden = unit_tests::compute::matmul::make_matmul_golden(
        bf16_to_floats(src0), bf16_to_floats(src1), /*M=*/1, /*K=*/1, /*N=*/1);
    auto result = unit_tests::llk::single_core::run_matmul_single(
        *this->devices_.at(0), src0, src1, "tests/tt_metal/tt_metal/test_kernels/compute/matmul_idfree.cpp");
    auto result_floats = bf16_to_floats(result);

    EXPECT_TRUE(is_close_vectors<float>(
        result_floats, golden, [](float a, float b) { return is_close(a, b, /*rtol=*/0.05f, /*atol=*/0.2f); }));
    EXPECT_TRUE(check_pcc(result_floats, golden, /*min_pcc=*/0.99));
}

// Block matmul: one matmul_block call produces the whole rt_dim x ct_dim output block (A[rt x kt] * B[kt x ct]).
// kt_dim == 1 here so the block is exercised on the output-grid axes (rt x ct) against a real host golden;
// multi-tile K accumulation is driven by the compute kernel's own K loop (out of this op-level golden's scope).
TEST_F(LLKBlackholeSingleCardFixture, TensixMatmulBlockIdFreeGolden) {
    // rt == ct required by run_matmul_block (reader_binary feeds c_0/c_1 the same count). 2x2 block, kt = 1.
    constexpr std::uint32_t ct_dim = 2, rt_dim = 2, kt_dim = 1;
    auto src0 = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b) * (rt_dim * kt_dim),
        /*rand_max_float=*/2,
        /*seed=*/42,
        /*offset=*/-1.0f);
    auto src1 = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b) * (kt_dim * ct_dim),
        /*rand_max_float=*/2,
        /*seed=*/7,
        /*offset=*/-1.0f);

    auto golden = unit_tests::compute::matmul::make_matmul_golden(
        bf16_to_floats(src0), bf16_to_floats(src1), /*M=*/rt_dim, /*K=*/kt_dim, /*N=*/ct_dim);
    auto result = unit_tests::llk::single_core::run_matmul_block(
        *this->devices_.at(0),
        src0,
        src1,
        ct_dim,
        rt_dim,
        kt_dim,
        "tests/tt_metal/tt_metal/test_kernels/compute/matmul_block_2_0.cpp");
    auto result_floats = bf16_to_floats(result);

    EXPECT_TRUE(is_close_vectors<float>(
        result_floats, golden, [](float a, float b) { return is_close(a, b, /*rtol=*/0.05f, /*atol=*/0.2f); }));
    EXPECT_TRUE(check_pcc(result_floats, golden, /*min_pcc=*/0.99));
}

// Tiny tiles through the Compute API: the operand shapes come from the DFB tile metadata.
// One test per shape pair and kernel (false = MOP, true = no-MOP).
class MatmulTinyTilesFixture
    : public LLKQuasarMeshDeviceSingleCardFixture,
      public ::testing::WithParamInterface<
          std::tuple<std::pair<std::array<std::uint32_t, 2>, std::array<std::uint32_t, 2>>, bool>> {};

TEST_P(MatmulTinyTilesFixture, TensixTestSingleCoreComputeMatmulTinyTiles) {
    const auto& [shapes, no_mop] = GetParam();
    unit_tests::compute::matmul::run_tiny_matmul(this->devices_.at(0), shapes.first, shapes.second, no_mop);
}

INSTANTIATE_TEST_SUITE_P(
    Quasar,
    MatmulTinyTilesFixture,
    ::testing::Combine(::testing::ValuesIn(unit_tests::compute::matmul::tiny_matmul_shapes()), ::testing::Bool()),
    [](const ::testing::TestParamInfo<MatmulTinyTilesFixture::ParamType>& info) {
        const auto& shapes = std::get<0>(info.param);
        const bool no_mop = std::get<1>(info.param);
        return fmt::format(
            "in0_{}x{}_in1_{}x{}_{}",
            shapes.first[0],
            shapes.first[1],
            shapes.second[0],
            shapes.second[1],
            no_mop ? "nomop" : "mop");
    });
}  // namespace tt::tt_metal
