// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <utility>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

// Stand-alone example demonstrating usage of native multi-device TT-Metalium APIs
// for issuing a program dispatch across a mesh of devices.
int main() {
    using namespace tt::tt_metal;
    using namespace tt::tt_metal::distributed;

    auto mesh_device = MeshDevice::create(MeshDeviceConfig(MeshShape(2, 4)));
    auto& cq = mesh_device->mesh_command_queue(0);

    // In a single program, run a void compute kernel on a 2x2 range of Tensix nodes.
    auto target_tensix_nodes = NodeRange{NodeCoord{0, 0} /* start_coord */, NodeCoord{1, 1} /* end_coord */};
    ProgramSpec spec{
        .name = "distributed_program_dispatch",
        .kernels = {KernelSpec{
            .unique_id = KernelSpecName{"void_kernel"},
            .source =
                "tt_metal/programming_examples/distributed/1_distributed_program_dispatch/kernels/void_kernel.cpp",
            .hw_config = ComputeHardwareConfig{},
        }},
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {KernelSpecName{"void_kernel"}},
            .target_nodes = target_tensix_nodes,
        }},
    };
    Program example_program(*mesh_device, spec);

    // Configure the mesh workload: run the program on every device of the mesh.
    auto mesh_workload = MeshWorkload();
    auto target_devices = MeshCoordinateRange(mesh_device->shape());
    mesh_workload.add_program(target_devices, std::move(example_program));

    // Enqueue the workload and wait for it to finish.
    EnqueueMeshWorkload(cq, mesh_workload, false /* blocking */);
    Finish(cq);

    return 0;
}
