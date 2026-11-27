// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// JIT tests (mock Wormhole) of kernel builds queued for a ProgramSpec (internal::dry_run::queue_kernel_builds): the
// constructor that follows loads what the queue built, and a kernel that does not compile is the constructor's error.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include <tt_stl/cleanup.hpp>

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

ProgramSpec MakeSingleKernelSpecForQueuedBuilds(const std::string& source) {
    auto dm_kernel = MakeMinimalGen1DMKernel("dm_kernel");
    dm_kernel.source = KernelSpec::SourceCode{source};
    ProgramSpec spec;
    spec.name = "queued_builds";
    spec.kernels = {dm_kernel};
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {"dm_kernel"})};
    return spec;
}

TEST_F(ProgramSpecTestGen1, CPU_ConstructorLoadsTheBinaryTheQueueBuilt) {
    // A source no run has compiled before (the process id and the clock are in it), so that the kernel cache on disk
    // cannot serve it: somebody has to compile it, and the counts below say who did. Each run leaves one small
    // kernel of its own in the cache.
    const uint64_t ticks = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string unique = std::to_string(ticks ^ (static_cast<uint64_t>(::getpid()) << 40));
    const ProgramSpec spec = MakeSingleKernelSpecForQueuedBuilds(
        "void kernel_main() {\n    volatile unsigned long long queued_builds_test = " + unique +
        "ull;\n    (void)queued_builds_test;\n}\n");
    const distributed::MeshCoordinateRange devices(mesh_device_->shape());
    auto& telemetry = BuildCacheTelemetry::inst();
    const bool telemetry_was_enabled = telemetry.is_enabled();
    if (!telemetry_was_enabled) {
        telemetry.enable();
    }
    const auto restore_telemetry = ttsl::make_cleanup([&] {
        if (!telemetry_was_enabled) {
            telemetry.disable();
        }
    });

    // What earlier tests queued is finished first, so that the counts below are this spec's.
    const size_t kernels_built_before = dry_run::finish_queued_builds(/*drop_queued=*/false);
    const uint32_t compiled_before = telemetry.get_compile_count();

    internal::dry_run::queue_kernel_builds(*mesh_device_, devices, spec);
    // Runs the queue to its end on this thread and the executor's.
    const size_t kernels_built_after = dry_run::finish_queued_builds(/*drop_queued=*/false);
    EXPECT_EQ(kernels_built_after, kernels_built_before + 1) << "the queue did not build the spec's one kernel";
    const uint32_t compiled_by_the_queue = telemetry.get_compile_count();
    EXPECT_GT(compiled_by_the_queue, compiled_before) << "nothing was compiled for a source no run has seen";

    Program program(*mesh_device_, spec);
    EXPECT_TRUE(program.impl().is_compiled());
    EXPECT_EQ(telemetry.get_compile_count(), compiled_by_the_queue)
        << "the constructor compiled a kernel the queue built";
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
