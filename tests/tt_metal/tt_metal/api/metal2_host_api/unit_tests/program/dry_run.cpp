// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The internal entry internal::dry_run::queue_kernel_builds (internal/dry_run.hpp), which the ttnn op adapter calls
// in a dry run (tt-metalium/experimental/dry_run.hpp) in place of constructing a MeshWorkload from a ProgramSpec: it
// lowers the spec without compiling it, and it rejects a spec with the lowering rules the constructors apply.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <stdexcept>
#include <vector>

#include <internal/dry_run.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramSpecTestGen1;

// The entry uses the constructors' lowering, so a spec the lowering rejects is rejected with the same error.
TEST_F(ProgramSpecTestGen1, CPU_QueueKernelBuildsRejectsWhatTheConstructorRejects) {
    ProgramSpec spec;
    spec.name = "test_program";
    spec.kernels = {
        MakeMinimalGen1DMKernel("dm_kernel", DataMovementProcessor::RISCV_0),
        MakeMinimalGen1DMKernel("dm_kernel", DataMovementProcessor::RISCV_1)};  // duplicate name
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"dm_kernel"})};
    const distributed::MeshCoordinateRange devices(mesh_device_->shape());

    const auto duplicate_name =
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("Duplicate KernelSpec name 'dm_kernel'"));
    EXPECT_THAT([&] { Program(*mesh_device_, spec); }, duplicate_name);
    EXPECT_THAT([&] { internal::dry_run::queue_kernel_builds(*mesh_device_, devices, spec); }, duplicate_name);
}

}  // namespace
}  // namespace tt::tt_metal::experimental
