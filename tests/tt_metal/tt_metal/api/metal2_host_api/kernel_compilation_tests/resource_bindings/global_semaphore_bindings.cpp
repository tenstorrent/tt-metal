// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// JIT-compile smoke test for GlobalSemaphore bindings (mock Wormhole): a data-movement kernel constructs
// GlobalSemaphore(global_sem::<accessor>) and calls every on-chip method and address(). The fabric methods are compiled
// in tests/tt_metal/tt_fabric/fabric_data_movement/test_global_semaphore_fabric.cpp.
// Mock Quasar: a compute kernel calls every method it has, on each of its threads.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <vector>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>

#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramSpecTestGen1;
using test_helpers::ProgramSpecTestQuasar;

constexpr const char* kKernelSource = R"(
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/global_semaphore.h"

void kernel_main() {
    GlobalSemaphore first(global_sem::first);
    GlobalSemaphore second(global_sem::second);
    Noc noc;
    first.up();
    first.up(noc, 1, 1, 2);
    first.wait_min(1);
    first.down(1);
    second.set(0);
    second.wait(0);
    second.set_multicast(noc, 1, 1, 2, 2, 4);
    second.inc_multicast(noc, 1, 1, 2, 2, 1, 4);
    volatile uint32_t value = first.value() + second.value();
    (void)value;
    volatile uint32_t address = first.address();
    (void)address;
}
)";

ProgramSpec MakeSpec(KernelSpec kernel, const char* source) {
    kernel.source = KernelSpec::SourceCode{source};
    for (const char* name : {"first", "second"}) {
        kernel.global_semaphore_bindings.push_back(GlobalSemaphoreBinding{
            .global_semaphore_parameter_name = GlobalSemaphoreParamName{name}, .accessor_name = name});
    }
    ProgramSpec spec;
    spec.name = "global_semaphore_smoke";
    spec.global_semaphore_parameters = {
        GlobalSemaphoreParameter{.unique_id = GlobalSemaphoreParamName{"first"}},
        GlobalSemaphoreParameter{.unique_id = GlobalSemaphoreParamName{"second"}},
    };
    spec.work_units =
        std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", NodeCoord{0, 0}, {kernel.unique_id.get()})};
    spec.kernels = {std::move(kernel)};
    return spec;
}

TEST_F(ProgramSpecTestGen1, CPU_GlobalSemaphoreBindingJITSmoke) {
    Program program(*mesh_device_, MakeSpec(MakeMinimalGen1DMKernel("dm_kernel"), kKernelSource));
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

// up() and down() exist on the UNPACK and PACK threads only; the rest on every compute thread.
constexpr const char* kQuasarComputeKernelSource = R"(
#include "api/dataflow/global_semaphore.h"

void kernel_main() {
    GlobalSemaphore first(global_sem::first);
    GlobalSemaphore second(global_sem::second);
#if defined(TRISC_UNPACK) || defined(TRISC_PACK)
    first.up();
    first.down(1);
#endif
    first.wait_min(0);
    second.set(0);
    second.wait(0);
    volatile uint32_t value = first.value() + second.address();
    (void)value;
}
)";

TEST_F(ProgramSpecTestQuasar, CPU_GlobalSemaphoreComputeBindingJITSmoke) {
    Program program(
        *mesh_device_,
        MakeSpec(test_helpers::MakeMinimalGen2ComputeKernel("compute_kernel"), kQuasarComputeKernelSource));
    EXPECT_NO_THROW(program.impl().compile(mesh_device_.get()));
}

}  // namespace
}  // namespace tt::tt_metal::experimental
