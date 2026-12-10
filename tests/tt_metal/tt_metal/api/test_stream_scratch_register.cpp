// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "device_fixture.hpp"
#include "gtest/gtest.h"
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "distributed/mesh_device_impl.hpp"

namespace tt::tt_metal {

// Test stream scratch register APIs on Tensix cores
TEST_F(UnitMeshFixture, StreamScratchRegisterTensixCores) {
    if (!MetalContext::instance().hal().has_stream_registers()) {
        GTEST_SKIP() << "This test reads and writes NOC stream scratch registers, and the NOC of this device's "
                        "architecture has no stream registers (Hal::has_stream_registers() is false).";
    }
    // Use core (0,0) for testing
    const NodeCoord test_core{0, 0};

    // Kernel for RISC0 (DataMovementProcessor::RISCV_0)
    const KernelSpecName KERNEL{"stream_scratch_register"};
    KernelSpec kernel_spec{
        .unique_id = KERNEL,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/test_stream_scratch_register.cpp",
        .num_threads = 1,
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0,
                        .noc = NOC::RISCV_0_default,
                    },
            },
    };
    ProgramSpec spec{
        .name = "stream_scratch_register",
        .kernels = {kernel_spec},
        .work_units = {{.name = "main", .kernels = {KERNEL}, .target_nodes = test_core}},
    };
    Program program = Program(this->device(), spec);

    // Execute the program
    LaunchProgram(this->device(), std::move(program));
}

// Test stream scratch register APIs on Erisc cores
TEST_F(UnitMeshFixture, StreamScratchRegisterEriscCores) {
    // Ethernet kernels exist only in the Gen 1 API (EthernetConfig): a Metal 2.0 KernelSpec is a data-movement or
    // compute kernel on a Tensix node. A device without ethernet cores (e.g. Quasar) skips below.
    // Check if device has active ethernet cores
    auto ethernet_cores = this->device().impl().get_devices()[0]->get_active_ethernet_cores(true);
    if (ethernet_cores.empty()) {
        GTEST_SKIP() << "This test runs its kernel on an active ethernet core, and this device has none.";
    }

    Program program = CreateProgram(this->device());

    // Get first available ethernet core
    auto eth_core = *ethernet_cores.begin();

    // Create CoreRangeSet for this single ethernet core
    std::set<CoreRange> eth_core_ranges;
    eth_core_ranges.insert(CoreRange(eth_core, eth_core));

    // Create kernel for ethernet core with EthernetConfig
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/test_stream_scratch_register.cpp",
        eth_core_ranges,
        EthernetConfig{.noc = NOC::NOC_0});

    // Execute the program
    LaunchProgram(this->device(), std::move(program));
}

}  // namespace tt::tt_metal
