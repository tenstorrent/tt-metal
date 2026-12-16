# Basic Compute Kernel

We will build a simple program in TT-Metalium that places a void compute kernel on a node (Tensix core) of a
device. There is nothing for the kernel to compute; the focus is on the general setup of a program.

The full example program is at [hello_world_compute_kernel.cpp](hello_world_compute_kernel.cpp).

To build and execute, you may use the following commands:
```bash
    ./build_metal.sh --build-programming-examples
    ./build/programming_examples/metal_example_hello_world_compute_kernel
```

Before running, set `TT_METAL_DPRINT_CORES=0,0` to see the kernel prints.

## Mesh setup

Open device 0 as a 1x1 mesh and get its command queue. Everything sent to the device goes through the queue.

```cpp
auto mesh_device = distributed::MeshDevice::create_unit_mesh(0);
distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
constexpr NodeCoord node = {0, 0};
```

## Describe the program

A `ProgramSpec` lists the kernels of the program and where they run. A `KernelSpec` names a kernel source; a
`ComputeHardwareConfig` makes it a compute kernel, which runs on the three compute RISC-V cores of the node
(UNPACK, MATH, PACK). A `WorkUnitSpec` places kernels on nodes.

```cpp
KernelSpec compute_kernel{
    .unique_id = KernelSpecName{"void_compute"},
    .source = "tt_metal/programming_examples/hello_world_compute_kernel/kernels/compute/void_compute_kernel.cpp",
    .hw_config = ComputeHardwareConfig{},
};
ProgramSpec spec{
    .name = "hello_world_compute",
    .kernels = {compute_kernel},
    .work_units = {WorkUnitSpec{.name = "hello_world", .kernels = {KernelSpecName{"void_compute"}}, .target_nodes = node}},
};
Program program(*mesh_device, spec);  // compiles the kernel
```

## Launch and wait

Add the program to a mesh workload covering the whole mesh, enqueue it (non-blocking), then wait for completion
and close the device.

```cpp
distributed::MeshWorkload workload;
workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
distributed::Finish(cq);
mesh_device->close();
```

## The kernel

The kernel only prints, once from each compute core:

```cpp
void kernel_main() {
    DPRINT_MATH("Hello, I am the MATH core running the compute kernel.\n");
    DPRINT_UNPACK("Hello, I am the UNPACK core running the compute kernel.\n");
    DPRINT_PACK("Hello, I am the PACK core running the compute kernel.\n");
}
```

## Expected output

With `TT_METAL_DPRINT_CORES=0,0`, the compute kernel prints from the UNPACK (`TR0`), MATH (`TR1`) and PACK
(`TR2`) cores of node `{0,0}`. The host prints a greeting and a closing message.
