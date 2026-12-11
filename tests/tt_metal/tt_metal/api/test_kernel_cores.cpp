// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/experimental/kernel_cores.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/program.hpp>

#include "impl/program/program_impl.hpp"
#include "mesh_dispatch_fixture.hpp"

namespace tt::tt_metal {
namespace {

bool same_cores(const CoreRangeSet& a, const CoreRangeSet& b) { return a.contains(b) && b.contains(a); }

}  // namespace

// A program's kernel cores are the union of its kernels' cores. A core that holds a semaphore or circular buffer but
// runs no kernel is not one of them.
TEST_F(MeshDispatchFixture, KernelCoresAreTheUnionOfTheProgramsKernels) {
    Program program = CreateProgram(*devices_.at(0));
    EXPECT_TRUE(experimental::GetKernelCores(program).empty());

    const CoreRangeSet reader_cores(std::vector{CoreRange({0, 0}, {1, 1}), CoreRange({4, 2}, {4, 3})});
    const CoreRangeSet compute_cores(CoreRange({1, 1}, {2, 1}));
    const CoreRangeSet object_only_cores(CoreRange({6, 0}, {6, 0}));
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        reader_cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    CreateKernel(program, "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp", compute_cores, ComputeConfig{});
    CreateSemaphore(program, reader_cores.merge(object_only_cores), 0);
    CreateCircularBuffer(
        program,
        compute_cores.merge(object_only_cores),
        CircularBufferConfig(2048, {{0, tt::DataFormat::Float16_b}}).set_page_size(0, 2048));

    EXPECT_TRUE(same_cores(experimental::GetKernelCores(program), reader_cores.merge(compute_cores)));
}

// A compiled program keeps the kernel cores it had when it was compiled.
TEST_F(MeshDispatchFixture, KernelCoresStayTheSameOnceCompiled) {
    Program program = CreateProgram(*devices_.at(0));
    const CoreRangeSet reader_cores(std::vector{CoreRange({0, 0}, {1, 1}), CoreRange({4, 2}, {4, 3})});
    const CoreRangeSet compute_cores(CoreRange({1, 1}, {2, 1}));
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        reader_cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    CreateKernel(program, "tests/tt_metal/tt_metal/test_kernels/compute/blank.cpp", compute_cores, ComputeConfig{});
    const CoreRangeSet before = experimental::GetKernelCores(program);
    EXPECT_TRUE(same_cores(before, reader_cores.merge(compute_cores)));

    program.impl().compile(devices_.at(0).get());
    EXPECT_TRUE(same_cores(experimental::GetKernelCores(program), before));
}

}  // namespace tt::tt_metal
