// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuOp (api/compute/experimental/sfpu.h) end to end on Quasar: DM -> dfb_in -> compute kernel -> dfb_out -> DM,
// one tile per entry.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "dfb_test_common.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "tt_metal/test_utils/int8.hpp"

namespace tt::tt_metal {

namespace {

enum class SfpuOpRoute {
    Dest,                // unpack, math and pack own the DFB ends; the SFPU op runs on Dest
    DestTwoInputs,       // Dest with a second input, in1
    Srcs,                // trisc3 owns both DFB ends; the SFPU op runs on SrcS
    SrcsTwoInputs,       // Srcs with a second input, in1
    FpuDestAndL1ToSrcs,  // unpack owns in; trisc3 owns in1 and out and reads the FPU result straight from Dest
};

enum class SfpuOpData {
    Bfloat16,     // bfloat16 tiles in and out, compared with a tolerance
    Int8ToInt32,  // Int8 tiles in, sign-magnitude Int32 in a 32-bit Dest, Int32 tiles out, compared exactly
    Float32,      // Float32 tiles in and out (32-bit SrcS layout, 32-bit Dest), compared with a tight tolerance
};

struct SfpuOpDfbCase {
    std::string kernel;
    SfpuOpRoute route;
    SfpuOpData data;
    float (*expected)(float in, float in1);  // in1 is 0 on the routes without a second input
    uint32_t ring_entries;                   // capacity of every DFB
    uint32_t total_entries;                  // tiles sent through
};

// Bytes per element of the L1 tiles and their data formats, by the data type of the case.
struct SfpuOpTileTypes {
    uint32_t in_bytes;
    uint32_t out_bytes;
    tt::DataFormat in_format;
    tt::DataFormat out_format;
};

SfpuOpTileTypes tile_types(SfpuOpData data) {
    switch (data) {
        case SfpuOpData::Int8ToInt32: return {1, 4, tt::DataFormat::Int8, tt::DataFormat::Int32};
        case SfpuOpData::Float32: return {4, 4, tt::DataFormat::Float32, tt::DataFormat::Float32};
        case SfpuOpData::Bfloat16: break;
    }
    return {2, 2, tt::DataFormat::Float16_b, tt::DataFormat::Float16_b};
}

float exp_of_in(float in, float /*in1*/) { return std::exp(in); }
float exp_of_2in(float in, float /*in1*/) { return std::exp(2.0f * in); }
float in_plus_in1(float in, float in1) { return in + in1; }
float two_in_plus_in1(float in, float in1) { return 2.0f * in + in1; }

void run_sfpu_op_dfb_case(distributed::MeshDevice& mesh_device, const SfpuOpDfbCase& test_case) {
    constexpr uint32_t elements_per_tile = 32 * 32;
    const bool is_int = test_case.data == SfpuOpData::Int8ToInt32;
    const bool is_f32 = test_case.data == SfpuOpData::Float32;
    // Int8 tile = 1024 B, bf16 tile = 2048 B, Float32 and Int32 tiles = 4096 B
    const SfpuOpTileTypes types = tile_types(test_case.data);
    const uint32_t in_entry_size = types.in_bytes * elements_per_tile;
    const uint32_t out_entry_size = types.out_bytes * elements_per_tile;
    const tt::DataFormat in_format = types.in_format;
    const tt::DataFormat out_format = types.out_format;
    const uint32_t total_entries = test_case.total_entries;
    const bool has_in1 = test_case.route == SfpuOpRoute::DestTwoInputs ||
                         test_case.route == SfpuOpRoute::SrcsTwoInputs ||
                         test_case.route == SfpuOpRoute::FpuDestAndL1ToSrcs;
    const NodeCoord node{0, 0};

    // One page per tile. The integer and Float32 tiles are moved as raw 32-bit words.
    const DataType tensor_dtype = (is_int || is_f32) ? DataType::UINT32 : DataType::BFLOAT16;
    const auto in_tensor_spec = make_flat_dram_tensor_spec(in_entry_size, total_entries, tensor_dtype);
    const auto out_tensor_spec = make_flat_dram_tensor_spec(out_entry_size, total_entries, tensor_dtype);
    auto in_tensor = MeshTensor::allocate_on_device(mesh_device, in_tensor_spec);
    auto in1_tensor = MeshTensor::allocate_on_device(mesh_device, in_tensor_spec);
    auto out_tensor = MeshTensor::allocate_on_device(mesh_device, out_tensor_spec);

    const DFBSpecName DFB_IN{"dfb_in"};
    const DFBSpecName DFB_IN1{"dfb_in1"};
    const DFBSpecName DFB_OUT{"dfb_out"};
    const KernelSpecName PRODUCER{"producer"};
    const KernelSpecName PRODUCER1{"producer1"};
    const KernelSpecName CONSUMER{"consumer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName IN1_TENSOR{"in1_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    auto make_spec = [&](const DFBSpecName& name) {
        const bool is_out = *name == *DFB_OUT;
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = is_out ? out_entry_size : in_entry_size,
            .num_entries = test_case.ring_entries,
            .data_format_metadata = is_out ? out_format : in_format,
        };
    };
    constexpr auto CONSUME = DFBEndpointType::CONSUMER;
    constexpr auto PRODUCE = DFBEndpointType::PRODUCER;

    auto producer = make_dm_dfb_producer(PRODUCER, DFB_IN, IN_TENSOR, total_entries, /*implicit_sync=*/false);
    auto producer1 = make_dm_dfb_producer(PRODUCER1, DFB_IN1, IN1_TENSOR, total_entries, /*implicit_sync=*/false);
    auto consumer = make_dm_dfb_consumer(
        CONSUMER, DFB_OUT, OUT_TENSOR, total_entries, /*blocked_consumer=*/false, /*implicit_sync=*/false);
    disable_implicit_sync_for(producer, DFB_IN);
    disable_implicit_sync_for(producer1, DFB_IN1);
    disable_implicit_sync_for(consumer, DFB_OUT);

    auto compute = make_compute_kernel(COMPUTE, test_case.kernel);
    // Int32 and Float32 need the 32-bit Dest.
    std::get<ComputeHardwareConfig>(compute.hw_config).enable_32_bit_dest = is_int || is_f32;
    // Bind one DFB end to the compute kernel; on_trisc3 hands that end to the SFPU pipeline.
    auto bind = [&compute](const DFBSpecName& dfb, const char* accessor, DFBEndpointType endpoint, bool on_trisc3) {
        compute.dfb_bindings.push_back(KernelSpec::DFBBinding{
            .dfb_spec_name = dfb,
            .accessor_name = accessor,
            .endpoint_type = endpoint,
            .access_pattern = DFBAccessPattern::STRIDED,
        });
        if (on_trisc3) {
            use_sfpu_pipeline_for(compute, dfb, endpoint);
        }
    };
    std::vector<DataflowBufferSpec> dataflow_buffers = {make_spec(DFB_IN), make_spec(DFB_OUT)};
    switch (test_case.route) {
        case SfpuOpRoute::Dest:
        case SfpuOpRoute::DestTwoInputs:
            bind(DFB_IN, "in", CONSUME, /*on_trisc3=*/false);
            bind(DFB_OUT, "out", PRODUCE, /*on_trisc3=*/false);
            break;
        case SfpuOpRoute::Srcs:
        case SfpuOpRoute::SrcsTwoInputs:
            bind(DFB_IN, "in", CONSUME, /*on_trisc3=*/true);
            bind(DFB_OUT, "out", PRODUCE, /*on_trisc3=*/true);
            break;
        case SfpuOpRoute::FpuDestAndL1ToSrcs:
            bind(DFB_IN, "in", CONSUME, /*on_trisc3=*/false);
            bind(DFB_OUT, "out", PRODUCE, /*on_trisc3=*/true);
            break;
    }
    if (has_in1) {
        bind(DFB_IN1, "in1", CONSUME, /*on_trisc3=*/test_case.route != SfpuOpRoute::DestTwoInputs);
        dataflow_buffers.push_back(make_spec(DFB_IN1));
    }
    // Every kernel here reads a subset of these.
    compute.compile_time_args = {
        {"num_entries", total_entries},
        {"per_core_block_cnt", total_entries},
        {"per_core_block_size", 1u},
    };

    WorkUnitSpec wu{.name = "wu", .kernels = {PRODUCER, CONSUMER, COMPUTE}, .target_nodes = node};
    ProgramSpec spec{
        .name = "sfpu_op_dfb",
        .kernels = {producer, consumer, compute},
        .dataflow_buffers = dataflow_buffers,
        .tensor_parameters =
            {{.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
             {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()}},
    };
    if (has_in1) {
        wu.kernels.push_back(PRODUCER1);
        spec.kernels.push_back(producer1);
        spec.tensor_parameters.push_back({.unique_id = IN1_TENSOR, .spec = in1_tensor.tensor_spec()});
    }
    spec.work_units = {wu};
    Program program(mesh_device, spec);

    const auto dm_run_args = [&](const KernelSpecName& kernel) {
        return ProgramRunArgs::KernelRunArgs{
            .kernel = kernel,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"chunk_offset", 0u}, {"entries_per_core", total_entries}})};
    };
    ProgramRunArgs params;
    params.kernel_run_args = {
        dm_run_args(PRODUCER), dm_run_args(CONSUMER), ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE}};
    params.tensor_args = {{IN_TENSOR, std::cref(in_tensor)}, {OUT_TENSOR, std::cref(out_tensor)}};
    if (has_in1) {
        params.kernel_run_args.push_back(dm_run_args(PRODUCER1));
        params.tensor_args.emplace(IN1_TENSOR, std::cref(in1_tensor));
    }
    program.set_program_run_args(params);

    // bfloat16 inputs in [0, 1), so every expected value stays well inside bfloat16 range. Int8 inputs in
    // [-127, 127], both signs, so the sign-magnitude encoding is exercised. Float32 inputs in [-1, 1): both signs, a
    // full 24-bit mantissa, so a recycled input or output slot shows up as a different float.
    const uint32_t input_bytes = in_entry_size * total_entries;
    const auto random_f32_words = [&](uint32_t seed) {
        std::mt19937 gen(seed);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<uint32_t> words(input_bytes / sizeof(uint32_t));
        for (auto& word : words) {
            const float value = dist(gen);
            std::memcpy(&word, &value, sizeof(word));
        }
        return words;
    };
    const auto random_input = [&](uint32_t seed) {
        if (is_int) {
            return tt::test_utils::create_random_vector_of_int8(input_bytes, seed);
        }
        if (is_f32) {
            return random_f32_words(seed);
        }
        return create_random_vector_of_bfloat16(input_bytes, 1.0f, seed);
    };
    auto input = random_input(0x5F9E);
    auto input1 = random_input(0x1D2B);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input);
    m2_writeshard_barrier_uint32(mesh_device, in_tensor, input);
    if (has_in1) {
        slow_dispatch::WriteToBuffer(in1_tensor.mesh_buffer(), input1);
        m2_writeshard_barrier_uint32(mesh_device, in1_tensor, input1);
    }

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);

    if (is_int) {
        // Int8 in L1 is sign-magnitude, four per word; the packer writes the Dest words, sign-magnitude Int32.
        const size_t num_elements = static_cast<size_t>(elements_per_tile) * total_entries;
        ASSERT_EQ(output.size(), num_elements);
        const auto int8_at = [](const std::vector<uint32_t>& packed, size_t i) {
            return tt::test_utils::sign_mag_byte_to_int8(static_cast<uint8_t>(packed[i / 4] >> (8 * (i % 4))));
        };
        size_t mismatches = 0;
        for (size_t i = 0; i < num_elements; i++) {
            const int in_value = int8_at(input, i);
            const int in1_value = has_in1 ? int8_at(input1, i) : 0;
            const auto expected =
                static_cast<int32_t>(test_case.expected(static_cast<float>(in_value), static_cast<float>(in1_value)));
            const uint32_t expected_word = tt::test_utils::int32_to_sign_mag_word(expected);
            if (output[i] != expected_word) {
                if (mismatches++ < 8) {
                    ADD_FAILURE() << "tile " << i / elements_per_tile << " element " << i % elements_per_tile << ": in "
                                  << in_value << " in1 " << in1_value << std::hex << " out 0x" << output[i]
                                  << " expected 0x" << expected_word;
                }
            }
        }
        EXPECT_EQ(mismatches, 0u) << test_case.kernel;
        return;
    }

    if (is_f32) {
        // Every element of every tile is checked: a Float32 sum differs from the expected one by far more than the
        // tolerance when an input or output slot is recycled before its tile is consumed.
        ASSERT_EQ(output.size(), input.size());
        const auto float_at = [](const std::vector<uint32_t>& words, size_t i) {
            float value;
            std::memcpy(&value, &words[i], sizeof(value));
            return value;
        };
        size_t mismatches = 0;
        for (size_t i = 0; i < output.size(); i++) {
            const float in_value = float_at(input, i);
            const float in1_value = has_in1 ? float_at(input1, i) : 0.0f;
            const float out_value = float_at(output, i);
            const float expected = test_case.expected(in_value, in1_value);
            if (!is_close(out_value, expected, 1e-5f, 1e-6f)) {
                if (mismatches++ < 8) {
                    ADD_FAILURE() << "tile " << i / elements_per_tile << " element " << i % elements_per_tile << ": in "
                                  << in_value << " in1 " << in1_value << " out " << out_value << " expected "
                                  << expected;
                }
            }
        }
        EXPECT_EQ(mismatches, 0u) << test_case.kernel;
        return;
    }

    const auto in_values = unpack_uint32_vec_into_bfloat16_vec(input);
    const auto in1_values = unpack_uint32_vec_into_bfloat16_vec(input1);
    const auto out_values = unpack_uint32_vec_into_bfloat16_vec(output);
    ASSERT_EQ(out_values.size(), in_values.size());
    size_t mismatches = 0;
    for (size_t i = 0; i < in_values.size(); i++) {
        const float in_value = static_cast<float>(in_values[i]);
        const float in1_value = has_in1 ? static_cast<float>(in1_values[i]) : 0.0f;
        const float out_value = static_cast<float>(out_values[i]);
        const float expected = test_case.expected(in_value, in1_value);
        if (!is_close(out_value, expected, 0.05f, 0.05f)) {
            if (mismatches++ < 8) {
                ADD_FAILURE() << "tile " << i / elements_per_tile << " element " << i % elements_per_tile << ": in "
                              << in_value << " in1 " << in1_value << " out " << out_value << " expected " << expected;
            }
        }
    }
    EXPECT_EQ(mismatches, 0u) << test_case.kernel;
}

}  // namespace

#define SFPU_OP_DFB_TEST_DATA(name, kernel_file, op_route, op_data, expected_fn, ring, total) \
    TEST_F(UnitMeshFixture, name) {                                                           \
        if (this->device().arch() != ARCH::QUASAR) {                                          \
            GTEST_SKIP() << "SfpuOp is Quasar-only";                                          \
        }                                                                                     \
        run_sfpu_op_dfb_case(                                                                 \
            this->device(),                                                                   \
            SfpuOpDfbCase{                                                                    \
                .kernel = "tests/tt_metal/tt_metal/test_kernels/compute/" kernel_file,        \
                .route = SfpuOpRoute::op_route,                                               \
                .data = SfpuOpData::op_data,                                                  \
                .expected = (expected_fn),                                                    \
                .ring_entries = (ring),                                                       \
                .total_entries = (total)});                                                   \
    }
#define SFPU_OP_DFB_TEST(name, kernel_file, op_route, expected_fn, ring, total) \
    SFPU_OP_DFB_TEST_DATA(name, kernel_file, op_route, Bfloat16, expected_fn, ring, total)

// SFPU op alone on Dest: copy a tile to Dest, exp in place, pack.
SFPU_OP_DFB_TEST(SfpuOpDestExp, "sfpu_exp_dest_quasar.cpp", Dest, exp_of_in, 8, 8)
// Two-input SFPU op on Dest: copy in and in1 to two Dest tiles, add them into a third, pack.
SFPU_OP_DFB_TEST(SfpuOpDestAdd, "sfpu_add_dest_quasar.cpp", DestTwoInputs, in_plus_in1, 8, 8)
// The same on integers: two Int8 tiles copied through the FPU into a 32-bit Dest (sign-magnitude Int32), added with
// Dest<sfpi::DataLayout::SM32>, packed as Int32.
SFPU_OP_DFB_TEST_DATA(
    SfpuOpDestAddInt32, "sfpu_add_int32_dest_quasar.cpp", DestTwoInputs, Int8ToInt32, in_plus_in1, 8, 8)
// FPU op, then SFPU op on Dest: the FPU adds the tile to itself, exp in place, pack.
SFPU_OP_DFB_TEST(SfpuOpDestExpAfterFpuAdd, "fpu_add_sfpu_exp_dest_quasar.cpp", Dest, exp_of_2in, 8, 8)
// SFPU op on SrcS: trisc3 pops dfb_in and pushes dfb_out around unpacker 2 -> exp -> packer 1.
SFPU_OP_DFB_TEST(SfpuOpSrcsExp, "sfpu_exp_srcs_dfb_quasar.cpp", Srcs, exp_of_in, 8, 8)
// The same with rings smaller than the run: a credit posted before unpacker 2 or packer 1 is done shows up as
// wrong data.
SFPU_OP_DFB_TEST(SfpuOpSrcsExpRingPressure, "sfpu_exp_srcs_dfb_quasar.cpp", Srcs, exp_of_in, 2, 16)
// Two inputs from L1 on SrcS: trisc3 unpacks dfb_in and dfb_in1 and adds them.
SFPU_OP_DFB_TEST(SfpuOpSrcsAdd, "sfpu_add_srcs_dfb_quasar.cpp", SrcsTwoInputs, in_plus_in1, 8, 8)
// The same two-input add on Float32 tiles (the 32-bit SrcS layout) with rings of two entries and 16 tiles, so both
// input slots and the output slot are recycled many times: a slot freed or posted early shows up as a wrong sum.
SFPU_OP_DFB_TEST_DATA(
    SfpuOpSrcsAddFloat32RingPressure, "sfpu_add_srcs_dfb_quasar.cpp", SrcsTwoInputs, Float32, in_plus_in1, 2, 16)
// Two-input SrcS op: input 0 is the FPU result, read straight from Dest; input 1 is a tile trisc3 unpacks from L1.
SFPU_OP_DFB_TEST(
    SfpuOpSrcsAddDestAndL1Inputs, "fpu_add_sfpu_add_srcs_quasar.cpp", FpuDestAndL1ToSrcs, two_in_plus_in1, 8, 8)

#undef SFPU_OP_DFB_TEST
#undef SFPU_OP_DFB_TEST_DATA

}  // namespace tt::tt_metal
