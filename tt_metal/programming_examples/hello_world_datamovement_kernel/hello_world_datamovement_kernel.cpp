// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdlib>
#include <memory>
#include <utility>

#include <fmt/base.h>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

using namespace tt::tt_metal;

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

int main() {
    if (std::getenv("TT_METAL_DPRINT_CORES") == nullptr) {
        fmt::print(
            "WARNING: Please set the environment variable TT_METAL_DPRINT_CORES to 0,0 to see the output of the Data "
            "Movement kernels.\n");
        fmt::print("WARNING: For example, export TT_METAL_DPRINT_CORES=0,0\n");
    }

    // Open device 0 as a 1x1 mesh and get its command queue.
    std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(0);
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);

    // We use the first Tensix node (core), (0, 0).
    constexpr NodeCoord node = {0, 0};

    // There are 2 data movement cores per Tensix. In applications one usually reads data from DRAM and the other
    // writes data. For demonstration purposes, we run the same kernel source on both of them: two KernelSpecs that
    // share a source file, each with its own hardware config. The reader/writer configs pick distinct data movement
    // cores (RISCV_1 / RISCV_0) and NoCs.
    const char* kernel_source =
        OVERRIDE_KERNEL_PREFIX "hello_world_datamovement_kernel/kernels/dataflow/void_dataflow_kernel.cpp";
    KernelSpec data_movement_kernel_0{
        .unique_id = KernelSpecName{"data_movement_0"},
        .source = kernel_source,
        .hw_config = CreateWriterDataMovementConfig(),  // runs on data movement core 0 (RISCV_0)
    };
    KernelSpec data_movement_kernel_1{
        .unique_id = KernelSpecName{"data_movement_1"},
        .source = kernel_source,
        .hw_config = CreateReaderDataMovementConfig(),  // runs on data movement core 1 (RISCV_1)
    };

    ProgramSpec spec{
        .name = "hello_world_data_movement",
        .kernels = {data_movement_kernel_0, data_movement_kernel_1},
        .work_units = {WorkUnitSpec{
            .name = "hello_world",
            .kernels = {KernelSpecName{"data_movement_0"}, KernelSpecName{"data_movement_1"}},
            .target_nodes = node,
        }},
    };
    Program program(*mesh_device, spec);

    fmt::print("Hello, Core {{0, 0}} on Device 0, Please start execution. I will standby for your communication.\n");
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);

    // Wait until the workload finishes. The program should print the following (NC and BR are data movement cores 1
    // and 0 respectively):
    //
    // 0:(x=0,y=0):NC: My logical coordinates are 0,0
    // 0:(x=0,y=0):NC: Hello, host, I am running a void data movement kernel on Data Movement core 1.
    // 0:(x=0,y=0):BR: My logical coordinates are 0,0
    // 0:(x=0,y=0):BR: Hello, host, I am running a void data movement kernel on Data Movement core 0.
    //
    // Deconstructing the output:
    // 0: - Device ID
    // (x=0,y=0): - Tensix core coordinates (so both data movement cores are on the same Tensix core)
    // NC: - Data Movement core 1
    // BR: - Data Movement core 0
    distributed::Finish(cq);
    fmt::print("Thank you, Core {{0, 0}} on Device 0, for the completed task.\n");
    mesh_device->close();
    return 0;
}
