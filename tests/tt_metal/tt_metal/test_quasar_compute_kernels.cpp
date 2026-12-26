// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "common/device_fixture.hpp"

#include <tt-logger/tt-logger.hpp>

#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "llrt/rtoptions.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

using namespace tt;
using namespace tt::tt_metal;

TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarComputeKernelMultipleThreads) {
    auto mesh_device = devices_[0];

    if (!MetalContext::instance().rtoptions().get_feature_enabled(tt::llrt::RunTimeDebugFeatureDprint)) {
        std::cerr << "WARNING: Please set the environment variable TT_METAL_DPRINT_CORES to 0,0 to see the output of "
                     "the Compute kernels."
                  << std::endl;
        std::cerr << "WARNING: For example, export TT_METAL_DPRINT_CORES=0,0" << std::endl;
    }

    // We are going to use the first device (0) and the first core (0, 0) on the device.
    const NodeCoord node{0, 0};
    // Command queue lets us submit work (execute programs and read/write buffers) to the device.
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
    // Prepare a workload and a device coordinate range that spans the mesh.
    distributed::MeshWorkload workload;
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    const uint32_t l1_address = MetalContext::instance().hal().get_dev_addr(
        HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    std::vector<uint32_t> init_values(16, 0);
    slow_dispatch::WriteToL1(*mesh_device, node, l1_address, init_values);

    const KernelSpecName COMPUTE_KERNEL{"risc_math"};

    KernelSpec compute_kernel_spec{
        .unique_id = COMPUTE_KERNEL,
        .source =

            OVERRIDE_KERNEL_PREFIX "tests/tt_metal/tt_metal/test_kernels/compute/risc_math.cpp",
        .num_threads = 4,
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"l1_address"},
            },
        .hw_config = ComputeHardwareConfig{},
    };

    WorkUnitSpec main_wu{
        .name = "main",
        .kernels = {COMPUTE_KERNEL},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "compute_kernel_multiple_threads",
        .kernels = {compute_kernel_spec},
        .work_units = {main_wu},
    };
    Program program(*mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = COMPUTE_KERNEL,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"l1_address", l1_address}}),
    }};
    program.set_program_run_args(params);

    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, true);

    std::vector<uint32_t> actual_values(16, 0);
    slow_dispatch::ReadFromL1(*mesh_device, node, l1_address, 16 * sizeof(uint32_t), actual_values);

    const std::vector<uint32_t> expected_values = {4, 6, 5, 9, 8, 10, 9, 13, 12, 14, 13, 17, 16, 18, 17, 21};

    ASSERT_EQ(actual_values, expected_values);
}

// What a plain kernel global and a thread_local read back on each of the four Neos after all four have written their
// own value.
TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarComputeKernelFourNeoGlobalVisibility) {
    auto mesh_device = devices_[0];
    const NodeCoord node{0, 0};
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
    distributed::MeshWorkload workload;
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    const uint32_t l1_address = MetalContext::instance().hal().get_dev_addr(
        HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    constexpr uint32_t num_neos = 4;
    std::vector<uint32_t> init_values(2 * num_neos, 0);
    slow_dispatch::WriteToL1(*mesh_device, node, l1_address, init_values);

    const KernelSpecName PROBE_KERNEL{"four_neo_global_probe"};
    KernelSpec probe_spec{
        .unique_id = PROBE_KERNEL,
        .source = OVERRIDE_KERNEL_PREFIX "tests/tt_metal/tt_metal/test_kernels/compute/four_neo_global_probe.cpp",
        .num_threads = num_neos,
        .runtime_arg_schema = {.runtime_arg_names = {"report_addr"}},
        .hw_config = ComputeHardwareConfig{},
    };
    WorkUnitSpec main_wu{.name = "main", .kernels = {PROBE_KERNEL}, .target_nodes = node};
    ProgramSpec spec{.name = "four_neo_global_probe", .kernels = {probe_spec}, .work_units = {main_wu}};
    Program program(*mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = PROBE_KERNEL,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"report_addr", l1_address}}),
    }};
    program.set_program_run_args(params);
    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, true);

    std::vector<uint32_t> report(2 * num_neos, 0);
    slow_dispatch::ReadFromL1(*mesh_device, node, l1_address, 2 * num_neos * sizeof(uint32_t), report);

    for (uint32_t neo = 0; neo < num_neos; ++neo) {
        log_info(
            tt::LogTest,
            "Neo {}: plain global reads {:#x}, thread_local reads {:#x} (own value {:#x})",
            neo,
            report[2 * neo],
            report[2 * neo + 1],
            0x100 + neo);
        // A thread_local is per Neo: it reads back the Neo's own value.
        EXPECT_EQ(report[2 * neo + 1], 0x100 + neo) << "Neo " << neo;
    }
}

TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarComputeKernelSingleThread) {
    auto mesh_device = devices_[0];

    if (!MetalContext::instance().rtoptions().get_feature_enabled(tt::llrt::RunTimeDebugFeatureDprint)) {
        std::cerr << "WARNING: Please set the environment variable TT_METAL_DPRINT_CORES to 0,0 to see the output of "
                     "the Compute kernels."
                  << std::endl;
        std::cerr << "WARNING: For example, export TT_METAL_DPRINT_CORES=0,0" << std::endl;
    }

    // We are going to use the first device (0) and the first core (0, 0) on the device.
    const NodeCoord node{0, 0};
    // Command queue lets us submit work (execute programs and read/write buffers) to the device.
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
    // Prepare a workload and a device coordinate range that spans the mesh.
    distributed::MeshWorkload workload;
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(mesh_device->shape());

    const uint32_t l1_address = MetalContext::instance().hal().get_dev_addr(
        HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    std::vector<uint32_t> init_values(4, 0);
    slow_dispatch::WriteToL1(*mesh_device, node, l1_address, init_values);

    const KernelSpecName COMPUTE_KERNEL{"risc_math"};

    KernelSpec compute_kernel_spec{
        .unique_id = COMPUTE_KERNEL,
        .source =

            OVERRIDE_KERNEL_PREFIX "tests/tt_metal/tt_metal/test_kernels/compute/risc_math.cpp",
        .num_threads = 1,
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"l1_address"},
            },
        .hw_config = ComputeHardwareConfig{},
    };

    WorkUnitSpec main_wu{
        .name = "main",
        .kernels = {COMPUTE_KERNEL},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "compute_kernel_single_thread",
        .kernels = {compute_kernel_spec},
        .work_units = {main_wu},
    };
    Program program(*mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = COMPUTE_KERNEL,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"l1_address", l1_address}}),
    }};
    program.set_program_run_args(params);

    workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, true);

    std::vector<uint32_t> actual_values(4, 0);
    slow_dispatch::ReadFromL1(*mesh_device, node, l1_address, 4 * sizeof(uint32_t), actual_values);

    const std::vector<uint32_t> expected_values = {4, 6, 5, 9};

    ASSERT_EQ(actual_values, expected_values);
}

// risc_math on 1, 2 and 4 Neos (3 is not a legal compute thread count). Slot 4 * neo + trisc of each running thread
// must hold its value, and every other slot must keep the sentinel.
TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarComputeKernelThreadCounts) {
    auto mesh_device = devices_[0];
    const NodeCoord node{0, 0};
    const uint32_t l1_address = MetalContext::instance().hal().get_dev_addr(
        HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    constexpr uint32_t num_slots = 16;
    constexpr uint32_t sentinel = 0xC0FFEE;
    // Per-TRISC constant in risc_math.cpp (A + B); the kernel adds the slot index to it.
    constexpr uint32_t trisc_base[] = {4, 5, 3, 6};

    for (uint32_t num_threads : {1u, 2u, 4u}) {
        SCOPED_TRACE("num_threads=" + std::to_string(num_threads));
        std::vector<uint32_t> init_values(num_slots, sentinel);
        slow_dispatch::WriteToL1(*mesh_device, node, l1_address, init_values);

        const KernelSpecName COMPUTE_KERNEL{"risc_math"};
        KernelSpec compute_kernel_spec{
            .unique_id = COMPUTE_KERNEL,
            .source = OVERRIDE_KERNEL_PREFIX "tests/tt_metal/tt_metal/test_kernels/compute/risc_math.cpp",
            .num_threads = num_threads,
            .runtime_arg_schema = {.runtime_arg_names = {"l1_address"}},
            .hw_config = ComputeHardwareConfig{},
        };
        WorkUnitSpec main_wu{.name = "main", .kernels = {COMPUTE_KERNEL}, .target_nodes = node};
        ProgramSpec spec{
            .name = "compute_kernel_thread_counts", .kernels = {compute_kernel_spec}, .work_units = {main_wu}};
        Program program(*mesh_device, spec);

        ProgramRunArgs params;
        params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
            .kernel = COMPUTE_KERNEL,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"l1_address", l1_address}}),
        }};
        program.set_program_run_args(params);

        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, true);

        std::vector<uint32_t> actual_values(num_slots, 0);
        slow_dispatch::ReadFromL1(*mesh_device, node, l1_address, num_slots * sizeof(uint32_t), actual_values);
        for (uint32_t slot = 0; slot < num_slots; slot++) {
            const uint32_t expected = slot < 4 * num_threads ? trisc_base[slot % 4] + slot : sentinel;
            EXPECT_EQ(actual_values[slot], expected)
                << "slot " << slot << " (Neo " << slot / 4 << " TRISC" << slot % 4 << ") got 0x" << std::hex
                << actual_values[slot] << " expected 0x" << expected << std::dec;
        }
    }
}

TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarCreateMultipleComputeKernelsSingleCluster) {
    const KernelSpecName COMPUTE_KERNEL_1{"risc_math_1"};
    const KernelSpecName COMPUTE_KERNEL_2{"risc_math_2"};

    KernelSpec compute_kernel_spec_1{
        .unique_id = COMPUTE_KERNEL_1,
        .source =

            OVERRIDE_KERNEL_PREFIX "tests/tt_metal/tt_metal/test_kernels/compute/risc_math.cpp",
        .num_threads = 1,
        .hw_config = ComputeHardwareConfig{},
    };

    KernelSpec compute_kernel_spec_2{
        .unique_id = COMPUTE_KERNEL_2,
        .source =

            OVERRIDE_KERNEL_PREFIX "tests/tt_metal/tt_metal/test_kernels/compute/risc_math.cpp",
        .num_threads = 2,
        .hw_config = ComputeHardwareConfig{},
    };

    WorkUnitSpec main_wu{
        .name = "main",
        .kernels = {COMPUTE_KERNEL_1, COMPUTE_KERNEL_2},
        .target_nodes = NodeCoord{0, 0},
    };

    ProgramSpec spec{
        .name = "multiple_compute_kernels",
        .kernels = {compute_kernel_spec_1, compute_kernel_spec_2},
        .work_units = {main_wu},
    };

    ASSERT_THROW(tt_metal::Program(this->device(), spec), std::runtime_error);
}
