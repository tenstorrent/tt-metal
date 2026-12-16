// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdlib>
#include <memory>
#include <utility>
#include <vector>

#include <fmt/base.h>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

using namespace tt::tt_metal;

// A bit of a hack to handle packaged examples but also work inside the Metalium git repo.
#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

int main() {
    if (std::getenv("TT_METAL_DPRINT_CORES") == nullptr) {
        fmt::print(
            "WARNING: Please set the environment variable TT_METAL_DPRINT_CORES to 0,0 to see the output of the "
            "compute kernel.\n");
        fmt::print("WARNING: For example, export TT_METAL_DPRINT_CORES=0,0\n");
    }

    // Open device 0 as a 1x1 mesh and get its command queue.
    std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(0);
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);

    // We use a single Tensix node (core), the top-left one.
    constexpr NodeCoord node = {0, 0};

    // A program is described by a ProgramSpec: the kernels it runs, the resources they use, and where they run.
    //
    // The compute kernel below does no computation, it only prints a message. Within a Tensix, 3 RISC-V cores run a
    // compute kernel collaboratively: UNPACK, MATH and PACK. A KernelSpec with a ComputeHardwareConfig is a compute
    // kernel; it is compiled for all three of them.
    // See https://github.com/tenstorrent/tt-metal/blob/main/METALIUM_GUIDE.md#tenstorrent-architecture-overview
    KernelSpec compute_kernel{
        .unique_id = KernelSpecName{"void_compute"},
        .source = OVERRIDE_KERNEL_PREFIX "hello_world_compute_kernel/kernels/compute/void_compute_kernel.cpp",
        .hw_config = ComputeHardwareConfig{},
    };

    // A WorkUnitSpec places kernels on nodes: every node in target_nodes runs every kernel in the work unit.
    WorkUnitSpec work_unit{
        .name = "hello_world",
        .kernels = {KernelSpecName{"void_compute"}},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "hello_world_compute",
        .kernels = {compute_kernel},
        .work_units = {work_unit},
    };

    // Build the program for this device. This compiles the kernels.
    Program program(*mesh_device, spec);

    // A MeshWorkload holds the programs to run on (a range of devices in) the mesh. Here: the whole 1x1 mesh.
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    fmt::print("Hello, Core (0, 0) on Device 0, I am sending you a compute kernel. Standby awaiting communication.\n");

    // Wait until the workload finishes. The kernel prints the following messages:
    // 0:(x=0,y=0):TR0: Hello, I am the UNPACK core running the compute kernel
    // 0:(x=0,y=0):TR1: Hello, I am the MATH core running the compute kernel
    // 0:(x=0,y=0):TR2: Hello, I am the PACK core running the compute kernel
    // Deconstructing the output:
    // 0: - Device ID
    // (x=0,y=0): - Tensix core coordinates (so the 3 compute cores are all on the same core {0, 0})
    // TR0: Compute core 0 (UNPACK)
    // TR1: Compute core 1 (MATH)
    // TR2: Compute core 2 (PACK)
    distributed::Finish(cq);
    fmt::print("Thank you, Core {{0, 0}} on Device 0, for the completed task.\n");
    mesh_device->close();
    return 0;
}
