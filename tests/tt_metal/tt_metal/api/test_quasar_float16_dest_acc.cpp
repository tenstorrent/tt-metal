// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>
#include <string>

#include <gtest/gtest.h>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "device_fixture.hpp"

namespace tt::tt_metal {
namespace {

constexpr const char* kFloat16DestWarningText = "shares a core with a Float16 buffer";

// Builds a reader -> compute -> writer program over Float16 DFBs; constructing it compiles the kernels.
void build_float16_dest_program(distributed::MeshDevice& mesh_device, bool enable_32_bit_dest) {
    constexpr NodeCoord node{0, 0};
    const DFBSpecName IN_DFB{"in_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const auto tile_bytes = static_cast<uint32_t>(tt::tile_size(tt::DataFormat::Float16));

    DataflowBufferSpec in_dfb_spec{
        .unique_id = IN_DFB,
        .entry_size = tile_bytes,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float16};
    DataflowBufferSpec out_dfb_spec{
        .unique_id = OUT_DFB,
        .entry_size = tile_bytes,
        .num_entries = 1,
        .data_format_metadata = tt::DataFormat::Float16};

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_reader_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(IN_DFB, "out")},
        .runtime_arg_schema = {.runtime_arg_names = {"src_addr", "src_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = DataMovementHardwareConfig{},
    };
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/dram/direct_writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "dst_bank_id", "num_tiles", "dram_page_stride"}},
        .hw_config = DataMovementHardwareConfig{},
    };
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path{"tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_2_0.cpp"},
        .num_threads = 1,
        .dfb_bindings =
            {{
                 .dfb_spec_name = IN_DFB,
                 .accessor_name = "in",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = OUT_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .compile_time_args = {{"per_core_tile_cnt", 1u}},
        .hw_config = ComputeHardwareConfig{.enable_32_bit_dest = enable_32_bit_dest},
    };

    ProgramSpec spec{
        .name = "float16_dest_errata",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {in_dfb_spec, out_dfb_spec},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node}},
    };
    Program program(mesh_device, spec);
}

// Returns what build_float16_dest_program printed to stdout, where tt-logger writes unless TT_LOGGER_FILE is set.
std::string capture_float16_dest_program_log(distributed::MeshDevice& mesh_device, bool enable_32_bit_dest) {
    testing::internal::CaptureStdout();
    try {
        build_float16_dest_program(mesh_device, enable_32_bit_dest);
    } catch (...) {
        testing::internal::GetCapturedStdout();
        throw;
    }
    return testing::internal::GetCapturedStdout();
}

}  // namespace

// AIHWE-6520, AIHWE-6487: with Float16 operands and a 16-bit DEST, the Quasar FPU double-rounds MVMUL accumulation and
// flushes small normal ELWMUL/MVMUL products to zero.
// Checks that building a Float16 compute program with a 16-bit DEST logs the errata warning.
TEST_F(MeshDeviceFixture, TensixQuasarFloat16With16BitDestWarnsAihwe6520Aihwe6487) {
    if (this->arch_ != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar-only check";
    }
    const std::string log = capture_float16_dest_program_log(*this->devices_.at(0), /*enable_32_bit_dest=*/false);
    EXPECT_NE(log.find(kFloat16DestWarningText), std::string::npos) << log;
}

// AIHWE-6520, AIHWE-6487: with Float16 operands and a 16-bit DEST, the Quasar FPU double-rounds MVMUL accumulation and
// flushes small normal ELWMUL/MVMUL products to zero.
// Checks that the same program with a 32-bit DEST logs no warning.
TEST_F(MeshDeviceFixture, TensixQuasarFloat16With32BitDestDoesNotWarnAihwe6520Aihwe6487) {
    if (this->arch_ != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar-only check";
    }
    const std::string log = capture_float16_dest_program_log(*this->devices_.at(0), /*enable_32_bit_dest=*/true);
    EXPECT_EQ(log.find(kFloat16DestWarningText), std::string::npos) << log;
}

}  // namespace tt::tt_metal
