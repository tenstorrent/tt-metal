// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// JIT tests (mock Wormhole) of kernel builds queued for a ProgramSpec (internal::dry_run::queue_kernel_builds): the
// constructor that follows loads what the queue built, and a kernel that does not compile is the constructor's error.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <stdexcept>
#include <vector>

#include <internal/dry_run.hpp>
#include <tt-metalium/experimental/dry_run.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "impl/program/program_impl.hpp"
#include "jit_build/build_cache_telemetry.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramSpecTestGen1;

ProgramSpec MakeSingleKernelSpecForQueuedBuilds(const char* source) {
    auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
    dm_kernel.source = KernelSpec::SourceCode{source};
    ProgramSpec spec;
    spec.name = "queued_builds";
    spec.kernels = {dm_kernel};
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"dm_kernel"})};
    return spec;
}

TEST_F(ProgramSpecTestGen1, CPU_ConstructorLoadsTheBinaryTheQueueBuilt) {
    // A source of its own, so that its kernel hash is this test's.
    const ProgramSpec spec = MakeSingleKernelSpecForQueuedBuilds(R"(
void kernel_main() {
    volatile unsigned queued_builds_test = 0x51554555;
    (void)queued_builds_test;
}
)");
    const distributed::MeshCoordinateRange devices(mesh_device_->shape());
    auto& telemetry = BuildCacheTelemetry::inst();
    if (!telemetry.is_enabled()) {
        telemetry.enable();
    }

    internal::dry_run::queue_kernel_builds(*mesh_device_, devices, spec);
    // Runs the queue to its end on this thread and the executor's.
    dry_run::finish_queued_builds(/*drop_queued=*/false);

    const uint32_t compiled_by_now = telemetry.get_compile_count();
    Program program(*mesh_device_, spec);
    EXPECT_TRUE(program.impl().is_compiled());
    EXPECT_EQ(telemetry.get_compile_count(), compiled_by_now) << "the constructor compiled a kernel the queue built";
}

TEST_F(ProgramSpecTestGen1, CPU_KernelThatDoesNotCompileIsTheConstructorsError) {
    const ProgramSpec spec = MakeSingleKernelSpecForQueuedBuilds(R"(
void kernel_main() {
    this_function_does_not_exist_in_queued_builds_test();
}
)");
    const distributed::MeshCoordinateRange devices(mesh_device_->shape());

    // Queuing says nothing about whether the kernel compiles, and a failed queued build is not an error of the queue.
    EXPECT_NO_THROW(internal::dry_run::queue_kernel_builds(*mesh_device_, devices, spec));
    EXPECT_NO_THROW(dry_run::finish_queued_builds(/*drop_queued=*/false));

    // The constructor builds the kernel again and reports the compiler's error.
    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("this_function_does_not_exist_in_queued_builds_test")));
}

}  // namespace
}  // namespace tt::tt_metal::experimental
