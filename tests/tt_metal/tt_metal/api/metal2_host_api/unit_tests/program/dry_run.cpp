// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The Metal 2.0 invariant in a dry run (tt-metalium/experimental/dry_run.hpp): a Program or MeshWorkload constructed
// from a ProgramSpec is compiled, in a dry run as anywhere else. Only the internal entry
// internal::dry_run::queue_kernel_builds (internal/dry_run.hpp) lowers a spec without compiling it; it returns
// nothing, and it rejects a spec with the lowering rules the constructors apply.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <internal/dry_run.hpp>
#include <tt-metalium/experimental/dry_run.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalGen1ValidProgramSpec;
using test_helpers::MakeMinimalValidProgramSpec;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramSpecTestGen1;
using test_helpers::ProgramSpecTestQuasar;

// The three public constructors, inside a dry run.
void ExpectConstructorsCompileInADryRun(distributed::MeshDevice& mesh_device, const ProgramSpec& spec) {
    const distributed::MeshCoordinateRange devices(mesh_device.shape());
    const dry_run::Scope in_a_dry_run;
    ASSERT_TRUE(dry_run::active());

    Program program(mesh_device, spec);
    EXPECT_TRUE(program.impl().is_compiled());

    distributed::MeshWorkload from_one_spec(mesh_device, spec);
    distributed::MeshWorkload from_specs(
        mesh_device, std::unordered_map<distributed::MeshCoordinateRange, ProgramSpec>{{devices, spec}});
    for (distributed::MeshWorkload* workload : {&from_one_spec, &from_specs}) {
        ASSERT_EQ(workload->get_programs().size(), 1u);
        for (auto& [range, lowered] : workload->get_programs()) {
            EXPECT_TRUE(lowered.impl().is_compiled()) << "range " << range;
        }
    }
}

TEST_F(ProgramSpecTestGen1, CPU_DryRunConstructorsReturnCompiledObjects) {
    ExpectConstructorsCompileInADryRun(*mesh_device_, MakeMinimalGen1ValidProgramSpec());
}

TEST_F(ProgramSpecTestQuasar, CPU_DryRunConstructorsReturnCompiledObjects) {
    ExpectConstructorsCompileInADryRun(*mesh_device_, MakeMinimalValidProgramSpec());
}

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

// On a valid spec the entry returns and hands nothing back: void by type, so no Program can come out of it. The
// device's allocator has the same L1 and DRAM in use before and after, and the spec can be queued again and
// constructed for real afterwards.
TEST_F(ProgramSpecTestGen1, CPU_QueueKernelBuildsHandsNothingBackAndLeavesTheAllocatorAsItWas) {
    const ProgramSpec spec = MakeMinimalGen1ValidProgramSpec();
    const distributed::MeshCoordinateRange devices(mesh_device_->shape());
    static_assert(std::is_void_v<decltype(internal::dry_run::queue_kernel_builds(*mesh_device_, devices, spec))>);
    const auto allocated = [&](BufferType buffer_type) {
        return mesh_device_->allocator()->get_statistics(buffer_type).total_allocated_bytes;
    };
    const auto l1_before = allocated(BufferType::L1);
    const auto dram_before = allocated(BufferType::DRAM);

    EXPECT_NO_THROW(internal::dry_run::queue_kernel_builds(*mesh_device_, devices, spec));
    EXPECT_NO_THROW(internal::dry_run::queue_kernel_builds(*mesh_device_, devices, spec));
    dry_run::finish_queued_builds(/*drop_queued=*/true);
    EXPECT_EQ(allocated(BufferType::L1), l1_before);
    EXPECT_EQ(allocated(BufferType::DRAM), dram_before);

    Program program(*mesh_device_, spec);
    EXPECT_TRUE(program.impl().is_compiled());
}

}  // namespace
}  // namespace tt::tt_metal::experimental
