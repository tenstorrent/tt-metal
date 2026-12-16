# Basic Data Movement Kernel

We will build a simple program in TT-Metalium that runs a void data movement kernel on both data movement cores
of a node (Tensix core). There is no data to move; the focus is on how data movement kernels are set up.

The full example program is at [hello_world_datamovement_kernel.cpp](hello_world_datamovement_kernel.cpp).

To build and execute, you may use the following commands:
```bash
    ./build_metal.sh --build-programming-examples
    ./build/programming_examples/metal_example_hello_world_datamovement_kernel
```

Before running, set `TT_METAL_DPRINT_CORES=0,0` to see the kernel prints.

## Mesh setup

```cpp
auto mesh_device = distributed::MeshDevice::create_unit_mesh(0);
distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
constexpr NodeCoord node = {0, 0};
```

## Two kernels from one source

Each node has two data movement cores (RISCV_0 and RISCV_1), each with its own NoC. In applications one usually
reads and the other writes. Here, two `KernelSpec`s share one source file; their hardware configs put them on
different data movement cores and NoCs. `CreateWriterDataMovementConfig()` and `CreateReaderDataMovementConfig()`
are the usual choices for the two roles.

```cpp
const char* kernel_source = "tt_metal/programming_examples/hello_world_datamovement_kernel/kernels/dataflow/void_dataflow_kernel.cpp";
KernelSpec data_movement_kernel_0{
    .unique_id = KernelSpecName{"data_movement_0"},
    .source = kernel_source,
    .hw_config = CreateWriterDataMovementConfig(),  // RISCV_0
};
KernelSpec data_movement_kernel_1{
    .unique_id = KernelSpecName{"data_movement_1"},
    .source = kernel_source,
    .hw_config = CreateReaderDataMovementConfig(),  // RISCV_1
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
```

## Launch and wait

```cpp
distributed::MeshWorkload workload;
workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
distributed::Finish(cq);
mesh_device->close();
```

## The kernel

```cpp
void kernel_main() {
    DPRINT("My logical coordinates are {},{}\n", get_absolute_logical_x(), get_absolute_logical_y());
    DPRINT_DATA0("Hello, host, I am running a void data movement kernel on Data Movement core 0.\n");
    DPRINT_DATA1("Hello, host, I am running a void data movement kernel on Data Movement core 1.\n");
}
```

`DPRINT` prints on any core; `DPRINT_DATA0` / `DPRINT_DATA1` only on data movement core 0 / 1.

## Expected output

With `TT_METAL_DPRINT_CORES=0,0`, each data movement core of node `{0,0}` prints its coordinates and its greeting
(`BR` is data movement core 0, `NC` is data movement core 1).
