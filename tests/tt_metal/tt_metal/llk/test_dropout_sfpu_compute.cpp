// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <gtest/gtest.h>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <algorithm>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "llk_device_fixture.hpp"
#include "single_node_dfb_program.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "hostdevcommon/kernel_structs.h"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

namespace tt::tt_metal {

using std::vector;
using namespace tt;

/*
 * 1. Host creates one vector of data with constant non-zero values.
 * 2. Device eltwise performs a unary SFPU dropout operation on the data.
 * 3. Read result back and compare percentage of elements droopped out
 *    with probability and if scaling is consistent with scale factor.
 * */

namespace unit_tests::compute::sfpu::dropout {

struct DropoutConfig {
    float probability;
    float fill_constant;
    uint32_t seed_0;
    uint32_t seed_1;
    // Produce the tile dropout works on with an FPU add (c_0 + c_0) instead of a datacopy, so that an FPU
    // binary init is the last ADDR_MOD_3 programmer before dropout_tile (dropout_kernel_init still runs after
    // it and programs ADDR_MOD_7). The input is doubled, so kept = 2 * fill * scale.
    // Defaulted: TensixComputeDropout leaves it unset.
    bool fpu_add_input = false;
};

bool check_dropout(
    std::vector<bfloat16>& src_vec,
    std::vector<bfloat16>& result_vec,
    float probability,
    float scale_factor,
    float input_gain) {
    bool pass = true;
    int vec_size = src_vec.size();
    int zero_count = 0;
    for (int i = 0; i < vec_size; i++) {
        auto srcf = static_cast<float>(src_vec[i]) * input_gain;
        auto resf = static_cast<float>(result_vec[i]);
        if (resf == 0.0f) {
            zero_count++;
        } else if (!is_close(resf, srcf * scale_factor)) {
            log_error(tt::LogTest, "Invalid scaling for dropout src={}, res={}, scaling={}", srcf, resf, scale_factor);
            pass = false;
            break;
        }
    }

    float dropout_rate = (float)zero_count / (float)vec_size;
    bool rate_ok = is_close(probability, dropout_rate, 0.05f, 0.05f);
    if (!rate_ok) {
        log_error(
            tt::LogTest,
            "Dropout rate & probability mismatch probability={}, dropout_rate={}",
            probability,
            dropout_rate);
    } else {
        log_info(tt::LogTest, "dropout probability={}, dropout_rate={} ", probability, dropout_rate);
    }

    pass &= rate_ok;
    return pass;
}

// Unpacks the source and result tiles and checks the dropout rate and the scaling of the kept elements.
bool check_result(
    const std::vector<uint32_t>& src0_vec,
    const std::vector<uint32_t>& result_vec,
    float probability,
    float scale_factor,
    bool fpu_add_input,
    std::vector<bfloat16>& res_vec) {
    auto transform_identity = [](const bfloat16& a) { return a; };
    std::vector<bfloat16> src0_vec_bfloat16 = unpack_uint32_vec_into_bfloat16_vec(src0_vec, transform_identity);
    res_vec = unpack_uint32_vec_into_bfloat16_vec(result_vec, transform_identity);
    // The kernel's add_tiles(in, in) feeds dropout twice the source value.
    constexpr float fpu_add_input_gain = 2.0f;
    const float input_gain = fpu_add_input ? fpu_add_input_gain : 1.0f;
    return check_dropout(src0_vec_bfloat16, res_vec, probability, scale_factor, input_gain);
}

// Quasar: the same dropout program over the 2.0 host API.
bool test_dropout_standalone_quasar(
    distributed::MeshDevice& mesh_device,
    float probability,
    uint32_t seed,
    float const_bias,
    std::vector<bfloat16>& res_vec,
    bool fpu_add_input) {
    const uint32_t int_probability = probability * (double)INT_MAX;
    const float scale_factor_f = 1.0f / (1.0f - probability);
    uint32_t scale_factor;
    std::memcpy(&scale_factor, &scale_factor_f, sizeof(uint32_t));

    constexpr uint32_t single_tile_size = 2 * 1024;
    constexpr uint32_t num_tiles = 128;
    const std::vector<uint32_t> src0_vec = create_constant_vector_of_bfloat16(single_tile_size * num_tiles, const_bias);

    namespace sn = unit_tests::llk::single_node_dfb;
    const std::vector<uint32_t> result_vec = sn::run(
        mesh_device,
        {.name = "dropout",
         .inputs =
             {{.data = src0_vec,
               .format = tt::DataFormat::Float16_b,
               .num_tiles = num_tiles,
               .accessor = "in",
               .num_entries = 2}},
         .output = {.format = tt::DataFormat::Float16_b, .num_tiles = num_tiles, .accessor = "out", .num_entries = 2},
         .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/dropout_sfpu_2_0.cpp",
         .compile_time_args =
             {{"num_tiles", num_tiles},
              {"seed", seed},
              {"int_probability", int_probability},
              {"int_scale_factor", scale_factor},
              {"fpu_add_input", fpu_add_input ? 1u : 0u}},
         .hw_config = ComputeHardwareConfig{}});

    return check_result(src0_vec, result_vec, probability, scale_factor_f, fpu_add_input, res_vec);
}

bool test_dropout_standalone(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    float probability,
    uint32_t seed,
    float const_bias,
    std::vector<bfloat16>& res_vec,
    bool fpu_add_input) {
    if (mesh_device->arch() == tt::ARCH::QUASAR) {
        return test_dropout_standalone_quasar(*mesh_device, probability, seed, const_bias, res_vec, fpu_add_input);
    }
    bool pass = true;
    uint32_t int_probability = probability * (double)INT_MAX;
    float scale_factor_f = 1.0f / (1.0f - probability);
    uint32_t scale_factor;
    std::memcpy(&scale_factor, &scale_factor_f, sizeof(uint32_t));

    try {
        /*
         * Setup program to execute along with its buffers and kernels to use
         */
        auto& cq = mesh_device->mesh_command_queue(0);
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload;
        Program program = CreateProgram(*mesh_device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);

        constexpr CoreCoord core = {0, 0};
        constexpr uint32_t single_tile_size = 2 * 1024;
        constexpr uint32_t num_tiles = 128;
        constexpr uint32_t dram_buffer_size = single_tile_size * num_tiles;

        distributed::ReplicatedBufferConfig global_config{.size = dram_buffer_size};
        distributed::DeviceLocalBufferConfig dram_config{
            .page_size = dram_buffer_size, .buffer_type = tt_metal::BufferType::DRAM};
        auto src0_dram_buffer = distributed::MeshBuffer::create(global_config, dram_config, mesh_device.get());
        auto dst_dram_buffer = distributed::MeshBuffer::create(global_config, dram_config, mesh_device.get());

        /*
         * Use circular buffers to set input and output buffers that the
         * compute engine will use.
         */
        constexpr uint32_t src0_cb_index = CBIndex::c_0;
        constexpr uint32_t num_input_tiles = 2;
        CircularBufferConfig cb_src0_config =
            CircularBufferConfig(num_input_tiles * single_tile_size, {{src0_cb_index, tt::DataFormat::Float16_b}})
                .set_page_size(src0_cb_index, single_tile_size);
        tt_metal::CreateCircularBuffer(program_, core, cb_src0_config);

        constexpr uint32_t output_cb_index = CBIndex::c_16;
        constexpr uint32_t num_output_tiles = 2;
        CircularBufferConfig cb_output_config =
            CircularBufferConfig(num_output_tiles * single_tile_size, {{output_cb_index, tt::DataFormat::Float16_b}})
                .set_page_size(output_cb_index, single_tile_size);
        tt_metal::CreateCircularBuffer(program_, core, cb_output_config);

        /*
         * Specify data movement kernels for reading/writing data to/from
         * DRAM.
         */
        KernelHandle unary_reader_kernel_id = CreateKernel(
            program_,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary.cpp",
            core,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});

        KernelHandle unary_writer_kernel_id = CreateKernel(
            program_,
            "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary.cpp",
            core,
            DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

        /*
         * Set the parameters that the compute kernel will use.
         */
        vector<uint32_t> compute_kernel_args = {num_tiles, 1, seed, int_probability, scale_factor};

        constexpr bool math_approx_mode = false;
        std::map<std::string, std::string> sfpu_defines = {
            {"SFPU_OP_DROPOUT_INCLUDE", "1"},
        };
        if (fpu_add_input) {
            sfpu_defines["DROPOUT_INPUT_FPU_ADD"] = "1";
        }

        CreateKernel(
            program_,
            "tests/tt_metal/tt_metal/test_kernels/compute/dropout_sfpu.cpp",
            core,
            ComputeConfig{
                .math_approx_mode = math_approx_mode,
                .compile_args = compute_kernel_args,
                .defines = sfpu_defines,
            });

        /*
         * Create source data and write to DRAM.
         */
        std::vector<uint32_t> src0_vec = create_constant_vector_of_bfloat16(dram_buffer_size, const_bias);

        distributed::EnqueueWriteMeshBuffer(cq, src0_dram_buffer, src0_vec, /*blocking=*/true);

        /*
         * Configure program and runtime kernel arguments, then execute.
         */
        SetRuntimeArgs(
            program_,
            unary_reader_kernel_id,
            core,
            {
                src0_dram_buffer->address(),
                0,  // dram bank id
                num_tiles,
            });

        SetRuntimeArgs(
            program_,
            unary_writer_kernel_id,
            core,
            {dst_dram_buffer->address(),
             0,  // dram bank id
             num_tiles});

        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);

        /*
         * Read the result and compare to a golden result. Record pass/fail
         * and teardown.
         */
        std::vector<uint32_t> result_vec;
        distributed::EnqueueReadMeshBuffer(cq, result_vec, dst_dram_buffer, /*blocking=*/true);

        pass &= check_result(src0_vec, result_vec, probability, scale_factor_f, fpu_add_input, res_vec);
    } catch (const std::exception& e) {
        log_error(tt::LogTest, "Test failed with exception!");
        log_error(tt::LogTest, "{}", e.what());
        throw;
    }

    return pass;
}

void test_dropout(const std::shared_ptr<distributed::MeshDevice>& mesh_device, const DropoutConfig& test_config) {
    bool pass = true;
    float probability = test_config.probability;
    float fill_constant = test_config.fill_constant;
    uint32_t seed_0 = test_config.seed_0;
    uint32_t seed_1 = test_config.seed_1;

    // Wormhole repeats non-trivial probabilities; one pair misses the seed-store race (#71513).
    // p = 0, p = 1, and Quasar (override-port seed) stay at two launches.
    const bool quasar = mesh_device->arch() == tt::ARCH::QUASAR;
    const int same_seed_repeats = (probability == 0.0f || probability == 1.0f || quasar) ? 2 : 8;
    std::vector<bfloat16> res_0, res_repeat, res_2;
    pass &= test_dropout_standalone(mesh_device, probability, seed_0, fill_constant, res_0, test_config.fpu_add_input);
    for (int attempt = 1; attempt < same_seed_repeats; ++attempt) {
        pass &= test_dropout_standalone(
            mesh_device, probability, seed_0, fill_constant, res_repeat, test_config.fpu_add_input);
        const bool repeatable =
            res_0.size() == res_repeat.size() && std::equal(res_0.begin(), res_0.end(), res_repeat.begin());
        if (!repeatable) {
            log_error(
                tt::LogTest,
                "Same parameters gave different results probability={}, seed={}, attempt={}",
                probability,
                seed_0,
                attempt);
            pass = false;
            break;
        }
    }
    if (pass) {
        log_info(tt::LogTest, "Same parameters matched across {} attempts", same_seed_repeats);
    }

    if (probability != 0.0 && probability != 1.0) {
        pass &=
            test_dropout_standalone(mesh_device, probability, seed_1, fill_constant, res_2, test_config.fpu_add_input);
        bool unique = !std::equal(res_0.begin(), res_0.end(), res_2.begin());
        if (!unique) {
            log_error(
                tt::LogTest,
                "Different seed gave same result probability={}, seed_0={}, seed_1={}",
                probability,
                seed_0,
                seed_1);
        } else {
            log_info(tt::LogTest, "Different seed gave different results");
        }
        pass &= unique;
    }

    EXPECT_TRUE(pass);
}

}  // namespace unit_tests::compute::sfpu::dropout

TEST_F(LLKMeshDeviceFixture, TensixComputeDropout) {
    srand(0);
    int num_tests = 5;
    float fill_constant = 9.0;
    for (int i = 0; i <= num_tests; i++) {
        float probability = (float)i / (float)num_tests;
        unit_tests::compute::sfpu::dropout::DropoutConfig test_config = {
            .probability = probability,
            .fill_constant = fill_constant,
            .seed_0 = static_cast<uint32_t>(rand()),
            .seed_1 = static_cast<uint32_t>(rand())};
        unit_tests::compute::sfpu::dropout::test_dropout(this->devices_.at(0), test_config);
    }
}

// Dropout on a tile the FPU produced (add_tiles) rather than a datacopy. The FPU binary init programs
// ADDR_MOD_3 with a Dest increment; dropout's SFPLOAD/SFPSTORE must step Dest only through dst_reg++
// (no-increment addressing), so every kept element must still read back as 2 * fill * scale.
TEST_F(LLKMeshDeviceFixture, TensixComputeDropoutAfterFpuAdd) {
    srand(0);
    int num_tests = 5;
    float fill_constant = 9.0;
    for (int i = 0; i <= num_tests; i++) {
        float probability = (float)i / (float)num_tests;
        unit_tests::compute::sfpu::dropout::DropoutConfig test_config = {
            .probability = probability,
            .fill_constant = fill_constant,
            .seed_0 = static_cast<uint32_t>(rand()),
            .seed_1 = static_cast<uint32_t>(rand()),
            .fpu_add_input = true};
        unit_tests::compute::sfpu::dropout::test_dropout(this->devices_.at(0), test_config);
    }
}

}  // namespace tt::tt_metal
