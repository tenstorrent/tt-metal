// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>

#include "device_fixture.hpp"
#include "gtest/gtest.h"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

namespace tt::tt_metal {

// Stream scratch register device APIs on a Tensix core. The kernel checks every value it writes and
// hangs (ASSERTs under watcher) on a mismatch.
TEST_F(UnitMeshFixture, StreamScratchRegisterTensixCores) {
    const ProgramSpec spec{
        .name = "stream_scratch_register",
        .kernels = {KernelSpec{
            .unique_id = KernelSpecName{"stream_scratch_register"},
            .source = std::filesystem::path("tests/tt_metal/tt_metal/test_kernels/dataflow/test_stream_scratch_register.cpp"),
            .hw_config = DataMovementHardwareConfig{
                .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0}},
        }},
        .work_units = {WorkUnitSpec{
            .name = "main", .kernels = {KernelSpecName{"stream_scratch_register"}}, .target_nodes = CoreCoord{0, 0}}},
    };
    distributed::MeshWorkload workload(this->device(), spec);
    distributed::EnqueueMeshWorkload(this->device().mesh_command_queue(0), workload, /*blocking=*/true);
}

}  // namespace tt::tt_metal
