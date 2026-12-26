// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SfpuOp (api/compute/experimental/sfpu.h) end to end on Quasar: DM -> dfb_in -> compute kernel -> dfb_out -> DM,
// one tile per entry.

#include <bit>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "dfb_test_common.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "tt_metal/test_utils/int8.hpp"

namespace tt::tt_metal {

namespace {

enum class SfpuOpRoute {
    Dest,                // unpack, math and pack own the DFB ends; the SFPU op runs on Dest
    DestUnpackToDest,    // Dest, with in unpacked straight into Dest
    DestTwoInputs,       // Dest with a second input, in1
    Srcs,                // trisc3 owns both DFB ends; the SFPU op runs on SrcS
    SrcsTwoInputs,       // Srcs with a second input, in1
    FpuDestAndL1ToSrcs,  // unpack owns in; trisc3 owns in1 and out and reads input 0 straight from Dest
};

enum class SfpuOpData {
    Bfloat16,     // bfloat16 tiles in and out, compared with a tolerance
    Float32,      // float32 tiles in and out, a 32-bit Dest, compared with a tolerance
    Int8ToInt32,  // Int8 tiles in, sign-magnitude Int32 in a 32-bit Dest, Int32 tiles out, compared exactly
    Int32,        // two's-complement Int32 tiles in and out (on Dest: unpacked straight into Dest), compared exactly
};

struct SfpuOpDfbCase {
    std::string kernel;
    SfpuOpRoute route;
    SfpuOpData data;
    float (*expected)(float in, float in1);  // in1 is 0 on the routes without a second input
    uint32_t ring_entries;                   // capacity of every DFB
    uint32_t total_entries;                  // tiles sent through
    uint32_t num_threads;                    // engines that run the compute kernel: 1, 2 or 4
};

float exp_of_in(float in, float /*in1*/) { return std::exp(in); }
float exp_of_2in(float in, float /*in1*/) { return std::exp(2.0f * in); }
float square_of_in(float in, float /*in1*/) { return in * in; }
float in_plus_in1(float in, float in1) { return in + in1; }
float two_in_plus_in1(float in, float in1) { return 2.0f * in + in1; }
float exp_of_in_plus_in1(float in, float in1) { return std::exp(in) + in1; }

// The tiles of one input: the words the host writes, and the value of every element.
struct SfpuOpInput {
    std::vector<uint32_t> words;
    std::vector<float> values;
};

SfpuOpInput make_sfpu_op_input(SfpuOpData data, size_t num_elements, int seed) {
    SfpuOpInput input;
    input.values.resize(num_elements);
    switch (data) {
        case SfpuOpData::Bfloat16: {
            // bfloat16 in [0, 1), so every expected value stays well inside bfloat16 range.
            input.words = create_random_vector_of_bfloat16(2 * num_elements, 1.0f, seed);
            const auto values = unpack_uint32_vec_into_bfloat16_vec(input.words);
            for (size_t i = 0; i < num_elements; i++) {
                input.values[i] = static_cast<float>(values[i]);
            }
            break;
        }
        case SfpuOpData::Float32:
            // float32 in [-1, 1), one word per element: both signs and a full 24-bit mantissa, so a recycled input or
            // output slot shows up as a different float.
            input.values = tt::test_utils::generate_uniform_random_vector<float>(-1.0f, 1.0f, num_elements, seed);
            input.words.resize(num_elements);
            for (size_t i = 0; i < num_elements; i++) {
                input.words[i] = std::bit_cast<uint32_t>(input.values[i]);
            }
            break;
        case SfpuOpData::Int8ToInt32:
            // Int8 in [-127, 127], both signs. Int8 in L1 is sign-magnitude, four per word.
            input.words = tt::test_utils::create_random_vector_of_int8(num_elements, seed);
            for (size_t i = 0; i < num_elements; i++) {
                input.values[i] = static_cast<float>(
                    tt::test_utils::sign_mag_byte_to_int8(static_cast<uint8_t>(input.words[i / 4] >> (8 * (i % 4)))));
            }
            break;
        case SfpuOpData::Int32: {
            // Int32 in [-2^20, 2^20], both signs, one word per element. A float holds these and their sums exactly.
            const auto values =
                tt::test_utils::generate_uniform_random_vector<int32_t>(-(1 << 20), 1 << 20, num_elements, seed);
            input.words.resize(num_elements);
            for (size_t i = 0; i < num_elements; i++) {
                input.values[i] = static_cast<float>(values[i]);
                input.words[i] = static_cast<uint32_t>(values[i]);
            }
            break;
        }
    }
    return input;
}

void run_sfpu_op_dfb_case(distributed::MeshDevice& mesh_device, const SfpuOpDfbCase& test_case) {
    constexpr uint32_t elements_per_tile = 32 * 32;
    const bool is_bf16 = test_case.data == SfpuOpData::Bfloat16;
    const bool is_float = is_bf16 || test_case.data == SfpuOpData::Float32;
    const bool is_int8 = test_case.data == SfpuOpData::Int8ToInt32;
    // Int8 tile = 1024 B, bf16 tile = 2048 B, Float32 and Int32 tile = 4096 B
    uint32_t in_element_size = 4;
    tt::DataFormat in_format = tt::DataFormat::Int32;
    tt::DataFormat out_format = tt::DataFormat::Int32;
    if (is_bf16) {
        in_element_size = 2;
        in_format = out_format = tt::DataFormat::Float16_b;
    } else if (is_int8) {
        in_element_size = 1;
        in_format = tt::DataFormat::Int8;
    } else if (is_float) {
        in_format = out_format = tt::DataFormat::Float32;
    }
    const uint32_t in_entry_size = in_element_size * elements_per_tile;
    const uint32_t out_entry_size = (is_bf16 ? 2 : 4) * elements_per_tile;
    const uint32_t total_entries = test_case.total_entries;
    // One DM producer engine per compute engine; 1, 1 or 2 DM consumer engines for 1, 2 or 4. A node has 6 DM cores
    // for kernels, so a route with two producers runs on at most 2 engines.
    const uint32_t num_threads = test_case.num_threads;
    const uint32_t consumer_threads = num_threads == 4 ? 2 : 1;
    ASSERT_EQ(total_entries % num_threads, 0u);
    const bool has_in1 = test_case.route == SfpuOpRoute::DestTwoInputs ||
                         test_case.route == SfpuOpRoute::SrcsTwoInputs ||
                         test_case.route == SfpuOpRoute::FpuDestAndL1ToSrcs;
    const NodeCoord node{0, 0};

    // One page per tile. The float32 and integer tiles are moved as raw 32-bit words.
    const DataType tensor_dtype = is_bf16 ? DataType::BFLOAT16 : DataType::UINT32;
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

    auto producer = make_dm_dfb_producer(
        PRODUCER,
        DFB_IN,
        IN_TENSOR,
        total_entries / num_threads,
        /*implicit_sync=*/false,
        DFBAccessPattern::STRIDED,
        static_cast<uint8_t>(num_threads));
    auto producer1 = make_dm_dfb_producer(
        PRODUCER1,
        DFB_IN1,
        IN1_TENSOR,
        total_entries / num_threads,
        /*implicit_sync=*/false,
        DFBAccessPattern::STRIDED,
        static_cast<uint8_t>(num_threads));
    auto consumer = make_dm_dfb_consumer(
        CONSUMER,
        DFB_OUT,
        OUT_TENSOR,
        total_entries / consumer_threads,
        /*blocked_consumer=*/false,
        /*implicit_sync=*/false,
        DFBAccessPattern::STRIDED,
        static_cast<uint8_t>(consumer_threads));
    disable_implicit_sync_for(producer, DFB_IN);
    disable_implicit_sync_for(producer1, DFB_IN1);
    disable_implicit_sync_for(consumer, DFB_OUT);

    auto compute = make_compute_kernel(COMPUTE, test_case.kernel, static_cast<uint8_t>(num_threads));
    // Float32 and Int32 need the 32-bit Dest.
    std::get<ComputeHardwareConfig>(compute.hw_config).enable_32_bit_dest = !is_bf16;
    // Unpack mode of an input the Unpack stage owns: to Dest, or stated to SrcA/SrcB for float32; else the default.
    const bool unpack_to_dest = test_case.route == SfpuOpRoute::DestUnpackToDest || test_case.data == SfpuOpData::Int32;
    // Bind one DFB end to the compute kernel; on_trisc3 hands that end to the SFPU pipeline.
    auto bind = [&](const DFBSpecName& dfb, const char* accessor, DFBEndpointType endpoint, bool on_trisc3) {
        compute.dfb_bindings.push_back(KernelSpec::DFBBinding{
            .dfb_spec_name = dfb,
            .accessor_name = accessor,
            .endpoint_type = endpoint,
            .access_pattern = DFBAccessPattern::STRIDED,
        });
        if (on_trisc3) {
            use_sfpu_pipeline_for(compute, dfb, endpoint);
        } else if (endpoint == DFBEndpointType::CONSUMER && (unpack_to_dest || test_case.data == SfpuOpData::Float32)) {
            std::get<ComputeHardwareConfig>(compute.hw_config)
                .unpack_modes.emplace(dfb, unpack_to_dest ? UnpackMode::UnpackToDest : UnpackMode::UnpackToSrc);
        }
    };
    std::vector<DataflowBufferSpec> dataflow_buffers = {make_spec(DFB_IN), make_spec(DFB_OUT)};
    switch (test_case.route) {
        case SfpuOpRoute::Dest:
        case SfpuOpRoute::DestUnpackToDest:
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
    // Every kernel here reads a subset of these. The counts are per engine.
    compute.compile_time_args = {
        {"num_entries", total_entries / num_threads},
        {"per_core_block_cnt", total_entries / num_threads},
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

    const size_t num_elements = static_cast<size_t>(elements_per_tile) * total_entries;
    const SfpuOpInput input = make_sfpu_op_input(test_case.data, num_elements, 0x5F9E);
    const SfpuOpInput input1 = make_sfpu_op_input(test_case.data, num_elements, 0x1D2B);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), input.words);
    m2_writeshard_barrier_uint32(mesh_device, in_tensor, input.words);
    if (has_in1) {
        slow_dispatch::WriteToBuffer(in1_tensor.mesh_buffer(), input1.words);
        m2_writeshard_barrier_uint32(mesh_device, in1_tensor, input1.words);
    }

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> output;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), output);

    // One value per element of the result. Integer results are compared as the words the packer writes.
    std::vector<float> out_values;
    if (is_bf16) {
        for (const auto& value : unpack_uint32_vec_into_bfloat16_vec(output)) {
            out_values.push_back(static_cast<float>(value));
        }
    } else if (is_float) {
        for (const uint32_t word : output) {
            out_values.push_back(std::bit_cast<float>(word));
        }
    }
    ASSERT_EQ(is_float ? out_values.size() : output.size(), num_elements);
    // A float32 result keeps all of its bits, so one truncated to bfloat16 precision fails the float32 bound. An input
    // that comes through the FPU is held in SrcA/SrcB as TF32, 10 mantissa bits: 2 * in is then off by up to 2^-10.
    float rtol = 1e-5f;
    float atol = 1e-6f;
    if (is_bf16) {
        rtol = 0.05f;
        atol = 0.05f;
    } else if (test_case.route == SfpuOpRoute::FpuDestAndL1ToSrcs) {
        rtol = 0.0f;
        atol = 1e-3f;
    }
    size_t mismatches = 0;
    for (size_t i = 0; i < num_elements; i++) {
        const float in_value = input.values[i];
        const float in1_value = has_in1 ? input1.values[i] : 0.0f;
        const float expected = test_case.expected(in_value, in1_value);
        if (is_float) {
            if (!is_close(out_values[i], expected, rtol, atol)) {
                if (mismatches++ < 8) {
                    ADD_FAILURE() << "tile " << i / elements_per_tile << " element " << i % elements_per_tile << ": in "
                                  << in_value << " in1 " << in1_value << " out " << out_values[i] << " expected "
                                  << expected;
                }
            }
            continue;
        }
        const auto expected_int = static_cast<int32_t>(expected);
        const uint32_t expected_word = test_case.data == SfpuOpData::Int32
                                           ? static_cast<uint32_t>(expected_int)
                                           : tt::test_utils::int32_to_sign_mag_word(expected_int);
        if (output[i] != expected_word) {
            if (mismatches++ < 8) {
                ADD_FAILURE() << "tile " << i / elements_per_tile << " element " << i % elements_per_tile << ": in "
                              << in_value << " in1 " << in1_value << std::hex << " out 0x" << output[i]
                              << " expected 0x" << expected_word;
            }
        }
    }
    EXPECT_EQ(mismatches, 0u) << test_case.kernel;
}

}  // namespace

#define SFPU_OP_DFB_TEST_THREADS(name, kernel_file, op_route, op_data, expected_fn, ring, total, threads) \
    TEST_F(UnitMeshFixture, name) {                                                                       \
        if (this->device().arch() != ARCH::QUASAR) {                                                      \
            GTEST_SKIP() << "SfpuOp is Quasar-only";                                                      \
        }                                                                                                 \
        run_sfpu_op_dfb_case(                                                                             \
            this->device(),                                                                               \
            SfpuOpDfbCase{                                                                                \
                .kernel = "tests/tt_metal/tt_metal/test_kernels/compute/" kernel_file,                    \
                .route = SfpuOpRoute::op_route,                                                           \
                .data = SfpuOpData::op_data,                                                              \
                .expected = (expected_fn),                                                                \
                .ring_entries = (ring),                                                                   \
                .total_entries = (total),                                                                 \
                .num_threads = (threads)});                                                               \
    }
#define SFPU_OP_DFB_TEST_DATA(name, kernel_file, op_route, op_data, expected_fn, ring, total) \
    SFPU_OP_DFB_TEST_THREADS(name, kernel_file, op_route, op_data, expected_fn, ring, total, 1)
#define SFPU_OP_DFB_TEST(name, kernel_file, op_route, expected_fn, ring, total) \
    SFPU_OP_DFB_TEST_DATA(name, kernel_file, op_route, Bfloat16, expected_fn, ring, total)

// SFPU op alone on Dest: copy a tile to Dest, exp in place, pack. PACK lends Dest to trisc3 for the exp.
SFPU_OP_DFB_TEST(SfpuOpDestExp, "sfpu_exp_dest_quasar.cpp", Dest, exp_of_in, 8, 8)
// The same with the tile unpacked straight into Dest.
SFPU_OP_DFB_TEST(SfpuOpDestExpUnpackToDest, "sfpu_exp_dest_quasar.cpp", DestUnpackToDest, exp_of_in, 8, 8)
// The same with square, and MATH as the lender.
SFPU_OP_DFB_TEST(SfpuOpDestSquare, "sfpu_square_dest_quasar.cpp", Dest, square_of_in, 8, 8)
// Two-input SFPU op on Dest: copy in and in1 to two Dest tiles, add them into a third, pack.
SFPU_OP_DFB_TEST(SfpuOpDestAdd, "sfpu_add_dest_quasar.cpp", DestTwoInputs, in_plus_in1, 8, 8)
// The same on integers: two Int8 tiles copied through the FPU into a 32-bit Dest (sign-magnitude Int32), added with
// Dest<sfpi::DataLayout::SM32>, packed as Int32.
SFPU_OP_DFB_TEST_DATA(
    SfpuOpDestAddInt32, "sfpu_add_int32_dest_quasar.cpp", DestTwoInputs, Int8ToInt32, in_plus_in1, 8, 8)
// And on two's-complement Int32 tiles unpacked straight into Dest, added with Dest<sfpi::DataLayout::I32>.
SFPU_OP_DFB_TEST_DATA(
    SfpuOpDestAddInt32UnpackToDest, "sfpu_add_int32_unpack_to_dest_quasar.cpp", DestTwoInputs, Int32, in_plus_in1, 8, 8)
// FPU op, then SFPU op on Dest: the FPU adds the tile to itself, exp in place, pack.
SFPU_OP_DFB_TEST(SfpuOpDestExpAfterFpuAdd, "fpu_add_sfpu_exp_dest_quasar.cpp", Dest, exp_of_2in, 8, 8)
// SFPU op on SrcS: trisc3 pops dfb_in and pushes dfb_out around unpacker 2 -> exp -> packer 1.
SFPU_OP_DFB_TEST(SfpuOpSrcsExp, "sfpu_exp_srcs_dfb_quasar.cpp", Srcs, exp_of_in, 8, 8)
// The same with rings smaller than the run: a credit posted before unpacker 2 or packer 1 is done shows up as
// wrong data.
SFPU_OP_DFB_TEST(SfpuOpSrcsExpRingPressure, "sfpu_exp_srcs_dfb_quasar.cpp", Srcs, exp_of_in, 2, 16)
// The same on float32 tiles, a 32-bit SrcS.
SFPU_OP_DFB_TEST_DATA(SfpuOpSrcsExpFloat32, "sfpu_exp_srcs_dfb_quasar.cpp", Srcs, Float32, exp_of_in, 8, 8)
// The same with square.
SFPU_OP_DFB_TEST(SfpuOpSrcsSquare, "sfpu_square_srcs_dfb_quasar.cpp", Srcs, square_of_in, 8, 8)
// Two inputs from L1 on SrcS: trisc3 unpacks dfb_in and dfb_in1 and adds them.
SFPU_OP_DFB_TEST(SfpuOpSrcsAdd, "sfpu_add_srcs_dfb_quasar.cpp", SrcsTwoInputs, in_plus_in1, 8, 8)
// The same on float32 tiles.
SFPU_OP_DFB_TEST_DATA(SfpuOpSrcsAddFloat32, "sfpu_add_srcs_dfb_quasar.cpp", SrcsTwoInputs, Float32, in_plus_in1, 8, 8)
// The same on Int32 tiles: the SrcS add takes the L1 words in two's complement, as a DFB holds them.
SFPU_OP_DFB_TEST_DATA(SfpuOpSrcsAddInt32, "sfpu_add_srcs_dfb_quasar.cpp", SrcsTwoInputs, Int32, in_plus_in1, 8, 8)
// The same two-input add on Float32 tiles (the 32-bit SrcS layout) with rings of two entries and 16 tiles, so both
// input slots and the output slot are recycled many times: a slot freed or posted early shows up as a wrong sum.
SFPU_OP_DFB_TEST_DATA(
    SfpuOpSrcsAddFloat32RingPressure, "sfpu_add_srcs_dfb_quasar.cpp", SrcsTwoInputs, Float32, in_plus_in1, 2, 16)
// Two-input SrcS op: input 0 is the FPU result, read straight from Dest; input 1 is a tile trisc3 unpacks from L1.
SFPU_OP_DFB_TEST(
    SfpuOpSrcsAddDestAndL1Inputs, "fpu_add_sfpu_add_srcs_quasar.cpp", FpuDestAndL1ToSrcs, two_in_plus_in1, 8, 8)
// The same on float32 tiles, a 32-bit Dest and a 32-bit SrcS.
SFPU_OP_DFB_TEST_DATA(
    SfpuOpSrcsAddDestAndL1InputsFloat32,
    "fpu_add_sfpu_add_srcs_quasar.cpp",
    FpuDestAndL1ToSrcs,
    Float32,
    two_in_plus_in1,
    8,
    8)
// SFPU op on Dest tile 1, then the two-input SrcS op with that tile as input 0, in one Dest loan.
SFPU_OP_DFB_TEST(
    SfpuOpDestExpThenSrcsAdd, "sfpu_exp_dest_sfpu_add_srcs_quasar.cpp", FpuDestAndL1ToSrcs, exp_of_in_plus_in1, 8, 8)
// Two and four engines, each with its share of the tiles. The route with two inputs runs on two engines only.
SFPU_OP_DFB_TEST_THREADS(
    SfpuOpDestSquare2Engines, "sfpu_square_dest_quasar.cpp", Dest, Bfloat16, square_of_in, 4, 16, 2)
SFPU_OP_DFB_TEST_THREADS(
    SfpuOpDestSquare4Engines, "sfpu_square_dest_quasar.cpp", Dest, Bfloat16, square_of_in, 8, 16, 4)
SFPU_OP_DFB_TEST_THREADS(SfpuOpSrcsExp2Engines, "sfpu_exp_srcs_dfb_quasar.cpp", Srcs, Bfloat16, exp_of_in, 4, 16, 2)
SFPU_OP_DFB_TEST_THREADS(SfpuOpSrcsExp4Engines, "sfpu_exp_srcs_dfb_quasar.cpp", Srcs, Bfloat16, exp_of_in, 8, 16, 4)
SFPU_OP_DFB_TEST_THREADS(
    SfpuOpSrcsAddDestAndL1Inputs2Engines,
    "fpu_add_sfpu_add_srcs_quasar.cpp",
    FpuDestAndL1ToSrcs,
    Bfloat16,
    two_in_plus_in1,
    4,
    16,
    2)

#undef SFPU_OP_DFB_TEST
#undef SFPU_OP_DFB_TEST_DATA
#undef SFPU_OP_DFB_TEST_THREADS

}  // namespace tt::tt_metal
