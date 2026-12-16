// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <gtest/gtest.h>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "llk_device_fixture.hpp"
#include "single_node_dfb_program.hpp"
#include <tt-metalium/execution/distributed.hpp>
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
    // Produce the tile dropout works on with an FPU add (in + in) instead of a datacopy, so that an FPU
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

// Runs dropout over num_tiles constant tiles on node {0,0}; returns whether rate and scaling check out.
bool test_dropout_standalone(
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

void test_dropout(const std::shared_ptr<distributed::MeshDevice>& mesh_device, const DropoutConfig& test_config) {
    bool pass = true;
    float probability = test_config.probability;
    float fill_constant = test_config.fill_constant;
    uint32_t seed_0 = test_config.seed_0;
    uint32_t seed_1 = test_config.seed_1;

    std::vector<bfloat16> res_0, res_1, res_2;
    pass &= test_dropout_standalone(*mesh_device, probability, seed_0, fill_constant, res_0, test_config.fpu_add_input);
    pass &= test_dropout_standalone(*mesh_device, probability, seed_0, fill_constant, res_1, test_config.fpu_add_input);
    bool repeatable = std::equal(res_0.begin(), res_0.end(), res_1.begin());
    if (!repeatable) {
        log_error(tt::LogTest, "Same parameters gave different results probability={}, seed={}", probability, seed_0);
    } else {
        log_info(tt::LogTest, "Two attempts with same parameters matched");
    }
    pass &= repeatable;

    if (probability != 0.0 && probability != 1.0) {
        pass &=
            test_dropout_standalone(*mesh_device, probability, seed_1, fill_constant, res_2, test_config.fpu_add_input);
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
