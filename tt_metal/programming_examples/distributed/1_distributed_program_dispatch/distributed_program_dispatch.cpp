// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Hardware: needs a 2x4 mesh (8 devices, for example a T3K). On other systems it exits with code 77 (skipped).

#include "hardware_requirements.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

// Stand-alone example demonstrating usage of native multi-device TT-Metalium APIs
// for issuing a program dispatch across a mesh of devices.
int main() {
    using namespace tt::tt_metal;
    using namespace tt::tt_metal::distributed;

    const MeshShape mesh_shape(2, 4);
    examples::require_hardware(mesh_shape);
    auto mesh_device = MeshDevice::create(MeshDeviceConfig(mesh_shape));
    auto& cq = mesh_device->mesh_command_queue(0);

    // In a typical single-device fashion, instantiate a program with
    // an example compute kernel targeting a 2x2 core range.
    auto example_program = CreateProgram(*mesh_device);
    auto target_tensix_cores = CoreRange{
        CoreCoord{0, 0} /* start_coord */, CoreCoord{1, 1} /* end_coord */
    };

    auto compute_kernel_id = CreateKernel(
        example_program,
        "tt_metal/programming_examples/distributed/1_distributed_program_dispatch/kernels/void_kernel.cpp",
        target_tensix_cores,
        ComputeConfig{.compile_args = {}});

    // Configure the runtime arguments for the kernel.
    auto runtime_args = std::vector<uint32_t>{};
    SetRuntimeArgs(example_program, compute_kernel_id, target_tensix_cores, runtime_args);

    // Instantiate a MeshWorkload and attach the example program. We'll broadcast
    // this program by enqueueing it across all devices in our 2x4 mesh.
    auto mesh_workload = MeshWorkload();
    auto target_devices = MeshCoordinateRange(mesh_device->shape());

    mesh_workload.add_program(target_devices, std::move(example_program));
    EnqueueMeshWorkload(cq, mesh_workload, false /* blocking */);

    // Synchronize the mesh command queue to ensure the workload has completed.
    Finish(cq);

    return 0;
}
