# DRAM Loopback

We will build a program in TT-Metalium that copies data from one DRAM tensor to another, through an L1 scratchpad
on a Tensix node. We call this concept "loopback".

The full example program is at [loopback.cpp](loopback.cpp), the kernel at
[kernels/loopback_dram_copy.cpp](kernels/loopback_dram_copy.cpp).

To build and execute, you may use the following commands:
```bash
    ./build_metal.sh --build-programming-examples
    ./build/programming_examples/metal_example_loopback
```

## Mesh setup

```cpp
auto mesh_device = distributed::MeshDevice::create_unit_mesh(0);
distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
```

## Tensors in DRAM

Two tensors of 50 bfloat16 tiles each. In TILE layout each tile is one page; interleaved tensors spread their pages
round-robin over the DRAM banks.

```cpp
const TensorSpec tensor_spec(
    Shape{TILE_HEIGHT, TILE_WIDTH * num_tiles},
    TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE),
                 MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
MeshTensor input_tensor = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);
MeshTensor output_tensor = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);
```

## The program

A single data movement kernel on node `{0,0}`. It binds the two tensors and a one-tile scratchpad, and takes the
number of tiles as a named runtime argument.

```cpp
KernelSpec copy_kernel{
    .unique_id = KernelSpecName{"dram_copy"},
    .source = "tt_metal/programming_examples/loopback/kernels/loopback_dram_copy.cpp",
    .scratchpad_bindings = {{.scratchpad_spec_name = ScratchpadSpecName{"staging"}, .accessor_name = "staging"}},
    .tensor_bindings = {{.tensor_parameter_name = TensorParamName{"input"}, .accessor_name = "input"},
                        {.tensor_parameter_name = TensorParamName{"output"}, .accessor_name = "output"}},
    .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
    .hw_config = CreateWriterDataMovementConfig(),
};
ProgramSpec spec{
    .name = "loopback",
    .kernels = {copy_kernel},
    .scratchpads = {ScratchpadSpec{.unique_id = ScratchpadSpecName{"staging"}, .size_per_node = tile_size_bytes}},
    .tensor_parameters = {TensorParameter{.unique_id = TensorParamName{"input"}, .spec = tensor_spec},
                          TensorParameter{.unique_id = TensorParamName{"output"}, .spec = tensor_spec}},
    .work_units = {WorkUnitSpec{.name = "main", .kernels = {KernelSpecName{"dram_copy"}}, .target_nodes = node}},
};
Program program(*mesh_device, spec);
```

## Run arguments

Runtime argument values are given per node; the tensors per run.

```cpp
ProgramRunArgs run_args;
run_args.kernel_run_args = {KernelRunArgs{
    .kernel = KernelSpecName{"dram_copy"},
    .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"num_tiles", num_tiles}}),
}};
run_args.tensor_args = {{TensorParamName{"input"}, TensorArgument{input_tensor}},
                        {TensorParamName{"output"}, TensorArgument{output_tensor}}};
program.set_program_run_args(run_args);
```

## The kernel

```cpp
const uint32_t num_tiles = get_arg(args::num_tiles);
TensorAccessor input(tensor::input);
TensorAccessor output(tensor::output);
Scratchpad<uint8_t> staging(scratch::staging);
const uint32_t tile_size_bytes = staging.size_in_bytes();

Noc noc;
for (uint32_t i = 0; i < num_tiles; i++) {
    noc.async_read(input, staging, tile_size_bytes, {.page_id = i}, {});
    noc.async_read_barrier();
    noc.async_write(staging, output, tile_size_bytes, {}, {.page_id = i});
    noc.async_write_barrier();
}
```

The `TensorAccessor` turns a page index into the address of that page in its DRAM bank.

## Upload, run, read back

```cpp
cq.enqueue_write_tensor(HostTensor::from_vector(input_vec, tensor_spec), input_tensor);
distributed::MeshWorkload workload;
workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
distributed::Finish(cq);
std::vector<bfloat16> result_vec = cq.enqueue_read_tensor(output_tensor).to_vector<bfloat16>();
// compare result_vec to input_vec
```

Finally, close the mesh device after validation.
