// SPDX-FileCopyrightText: © 2026 AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "tt_metal/test_utils/launch_program.hpp"
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "impl/data_format/bfloat16_utils.hpp"

using namespace tt;
using namespace tt::tt_metal;

// ReluType encoding (matches ckernel::ReluType)
enum class PackReluMode : uint32_t {
    NO_RELU = 0,
    ZERO_RELU = 1,
    MIN_THRESHOLD_RELU = 2,
    MAX_THRESHOLD_RELU = 3,
};

// Pack relu config: mode in bits [1:0], bfloat16 threshold in bits [31:16]
uint32_t make_relu_config(PackReluMode mode, float threshold = 0.0f) {
    uint16_t thresh_bf16 = std::bit_cast<uint16_t>(bfloat16(threshold));
    return (static_cast<uint32_t>(thresh_bf16) << 16) | static_cast<uint32_t>(mode);
}

// Run a pack relu test using the same infrastructure as test_direct.cpp's quasar path:
// direct_reader_unary.cpp → eltwise_copy.cpp (with PACK_RELU) → direct_writer_unary.cpp
// fp32_dest: Float32 tiles copied into a 32-bit DEST through UNP_DEST, so only the packer ReLU changes values.
void run_pack_relu_test(
    distributed::MeshDevice& mesh_device,
    uint32_t relu_config,
    const std::function<float(float)>& golden_fn,
    bool fp32_dest = false,
    float threshold = 0.0f) {
    const NodeCoord node{0, 0};
    const tt::DataFormat data_format = fp32_dest ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;

    uint32_t single_tile_size = fp32_dest ? 4 * 1024 : 2 * 1024;
    uint32_t num_tiles = 1;
    uint32_t dram_buffer_size = single_tile_size * num_tiles;

    distributed::DeviceLocalBufferConfig dram_config{.page_size = single_tile_size, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig buffer_config{.size = dram_buffer_size};

    auto src_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, &mesh_device);
    auto dst_dram_buffer = distributed::MeshBuffer::create(buffer_config, dram_config, &mesh_device);
    uint32_t dram_buffer_src_addr = src_dram_buffer->address();
    uint32_t dram_buffer_dst_addr = dst_dram_buffer->address();

    const DFBSpecName INPUT_DFB{"input_dfb"};
    const DFBSpecName OUTPUT_DFB{"output_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    // Implicit sync is enabled by default for both DFBs (no DM kernel opts out
    // via DataMovement2XXConfig::disable_dfb_implicit_sync_for). The program-level
    // reservation flag set below is independent of per-DFB sync mode.
    DataflowBufferSpec input_dfb_spec{
        .unique_id = INPUT_DFB,
        .entry_size = single_tile_size,
        .num_entries = 2,
        .data_format_metadata = data_format,
    };
    DataflowBufferSpec output_dfb_spec{
        .unique_id = OUTPUT_DFB,
        .entry_size = single_tile_size,
        .num_entries = 2,
        .data_format_metadata = data_format,
    };

    ComputeHardwareConfig compute_hw_config{};
    if (fp32_dest) {
        compute_hw_config.enable_32_bit_dest = true;
        compute_hw_config.unpack_modes = {{INPUT_DFB, UnpackMode::UnpackToDest}};
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(INPUT_DFB, "out")},
        .runtime_arg_schema = {.runtime_arg_names = {"src_addr", "src_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = DataMovementHardwareConfig{},
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = DataMovementHardwareConfig{},
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_2_0.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = {{"PACK_RELU", "1"}}},
        .dfb_bindings =
            {{
                 .dfb_spec_name = INPUT_DFB,
                 .accessor_name = "in",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = OUTPUT_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .compile_time_args = {{"per_core_tile_cnt", num_tiles}},
        .runtime_arg_schema = {.runtime_arg_names = {"relu_config"}},
        .hw_config = compute_hw_config,
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "pack_relu",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {input_dfb_spec, output_dfb_spec},
        .work_units = {wu},
    };

    Program program(mesh_device, spec);

    // Stimulus: random bfloat16 (or fp32 kept 1/64 clear of the threshold) in [-1, 1]
    std::vector<uint32_t> src_vec;
    if (fp32_dest) {
        std::mt19937 rng(0xCAFE);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        src_vec.resize(dram_buffer_size / sizeof(uint32_t));
        for (auto& word : src_vec) {
            float v = dist(rng);
            while (std::fabs(v - threshold) < 1.0f / 64.0f) {
                v = dist(rng);
            }
            word = std::bit_cast<uint32_t>(v);
        }
    } else {
        src_vec = create_random_vector_of_bfloat16(dram_buffer_size, 1.0f, 0xCAFE);
    }
    auto& cq = mesh_device.mesh_command_queue();
    distributed::EnqueueWriteMeshBuffer(cq, src_dram_buffer, src_vec, /*blocking=*/true);

    const uint32_t src_aligned_page_size =
        static_cast<uint32_t>(src_dram_buffer->get_reference_buffer()->aligned_page_size());
    const uint32_t dst_aligned_page_size =
        static_cast<uint32_t>(dst_dram_buffer->get_reference_buffer()->aligned_page_size());

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src_addr", dram_buffer_src_addr},
                 {"src_bank_id", 0u},
                 {"num_tiles", num_tiles},
                 {"dram_page_stride", src_aligned_page_size}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", dram_buffer_dst_addr},
                 {"dst_bank_id", 0u},
                 {"num_tiles", num_tiles},
                 {"dram_page_stride", dst_aligned_page_size}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = COMPUTE,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"relu_config", relu_config}}),
        },
    };
    program.set_program_run_args(params);

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> result_vec;
    distributed::EnqueueReadMeshBuffer(cq, result_vec, dst_dram_buffer, /*blocking=*/true);

    auto comparison_function = [](float a, float b) {
        const float atol = 0.02f;
        const float rtol = 0.05f;
        float maxabs = fmaxf(fabsf(a), fabsf(b));
        float absdiff = fabsf(a - b);
        return (absdiff <= atol) || absdiff < rtol * maxabs;
    };

    int argfail = -1;
    bool pass = false;
    if (fp32_dest) {
        ASSERT_EQ(result_vec.size(), src_vec.size());
        for (size_t i = 0; i < src_vec.size() && argfail < 0; ++i) {
            const float expected = golden_fn(std::bit_cast<float>(src_vec[i]));
            if (!comparison_function(std::bit_cast<float>(result_vec[i]), expected)) {
                argfail = static_cast<int>(i);
            }
        }
        pass = argfail < 0;
    } else {
        // Build golden
        std::vector<uint32_t> golden(src_vec.size());
        for (size_t i = 0; i < src_vec.size(); ++i) {
            auto [lo_bf, hi_bf] = unpack_two_bfloat16_from_uint32(src_vec[i]);
            float lo_f = golden_fn(static_cast<float>(lo_bf));
            float hi_f = golden_fn(static_cast<float>(hi_bf));
            golden[i] = pack_two_bfloat16_into_uint32({bfloat16(lo_f), bfloat16(hi_f)});
        }
        pass = packed_uint32_t_vector_comparison(result_vec, golden, comparison_function, &argfail);
    }
    EXPECT_TRUE(pass) << "Failure position=" << argfail;
}

// ZERO_RELU: max(0, x)
TEST_F(QuasarMeshDeviceSingleCardFixture, PackReluZero) {
    run_pack_relu_test(
        this->device(), make_relu_config(PackReluMode::ZERO_RELU), [](float x) { return std::max(0.0f, x); });
}

// MIN_THRESHOLD_RELU: x <= threshold ? 0 : x (threshold = 0.25)
TEST_F(QuasarMeshDeviceSingleCardFixture, PackReluMinThreshold) {
    const float threshold = 0.25f;
    run_pack_relu_test(
        this->device(), make_relu_config(PackReluMode::MIN_THRESHOLD_RELU, threshold), [threshold](float x) {
            return x <= threshold ? 0.0f : x;
        });
}

// MAX_THRESHOLD_RELU: clamp to [0, threshold] (threshold = 0.5)
TEST_F(QuasarMeshDeviceSingleCardFixture, PackReluMaxThreshold) {
    const float threshold = 0.5f;
    run_pack_relu_test(
        this->device(), make_relu_config(PackReluMode::MAX_THRESHOLD_RELU, threshold), [threshold](float x) {
            return x < 0.0f ? 0.0f : std::min(x, threshold);
        });
}

// The same modes on a 32-bit DEST, where the bf16 threshold sits in the high half-word of RELU_THRESHOLD.
TEST_F(QuasarMeshDeviceSingleCardFixture, PackReluZeroFp32Dest) {
    run_pack_relu_test(
        this->device(),
        make_relu_config(PackReluMode::ZERO_RELU),
        [](float x) { return std::max(0.0f, x); },
        /*fp32_dest=*/true);
}

TEST_F(QuasarMeshDeviceSingleCardFixture, PackReluMinThresholdFp32Dest) {
    const float threshold = 0.25f;
    run_pack_relu_test(
        this->device(),
        make_relu_config(PackReluMode::MIN_THRESHOLD_RELU, threshold),
        [threshold](float x) { return x <= threshold ? 0.0f : x; },
        /*fp32_dest=*/true,
        threshold);
}

TEST_F(QuasarMeshDeviceSingleCardFixture, PackReluMaxThresholdFp32Dest) {
    const float threshold = 0.5f;
    run_pack_relu_test(
        this->device(),
        make_relu_config(PackReluMode::MAX_THRESHOLD_RELU, threshold),
        [threshold](float x) { return x < 0.0f ? 0.0f : std::min(x, threshold); },
        /*fp32_dest=*/true,
        threshold);
}
