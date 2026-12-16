# Adding Two Integers in a Baby RISC-V

A Tensix node (core) has five small ("baby") RISC-V processors: two data movement cores and three compute cores.
We will build a program that adds two integers on one of the data movement cores. This is not how you would add
numbers in practice (the compute engines are far more capable), but it shows how a kernel gets data from DRAM,
works on it in SRAM (L1), and writes it back.

The full example program is at [add_2_integers_in_riscv.cpp](add_2_integers_in_riscv.cpp), the kernel at
[kernels/reader_writer_add_in_riscv.cpp](kernels/reader_writer_add_in_riscv.cpp).

To build and execute, you may use the following commands:
```bash
    ./build_metal.sh --build-programming-examples
    ./build/programming_examples/metal_example_add_2_integers_in_riscv
```

Set `TT_METAL_DPRINT_CORES=0,0` to see the kernel print.

## Mesh setup

```cpp
auto mesh_device = distributed::MeshDevice::create_unit_mesh(0);
distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
constexpr NodeCoord node = {0, 0};
```

## Tensors in DRAM

User data on the device lives in tensors. A `TensorSpec` gives the shape, data type, layout and memory placement.
Each of our three tensors holds one `uint32_t` in DRAM. The inputs are uploaded with `enqueue_write_tensor`; the
command queue executes in order, so they are on the device before the program runs.

```cpp
const TensorSpec int_spec(
    Shape{1, 1},
    TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR),
                 MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
MeshTensor src0_tensor = MeshTensor::allocate_on_device(*mesh_device, int_spec);
// ... src1_tensor, dst_tensor
cq.enqueue_write_tensor(HostTensor::from_vector(std::vector<uint32_t>{14}, int_spec), src0_tensor);
cq.enqueue_write_tensor(HostTensor::from_vector(std::vector<uint32_t>{7}, int_spec), src1_tensor);
```

## Scratchpads in L1

A RISC-V core cannot compute on DRAM directly: the kernel copies the inputs into L1 first. A `ScratchpadSpec`
declares a piece of L1 that the runtime allocates for the program, private to the kernel that binds it.

```cpp
ScratchpadSpec{.unique_id = ScratchpadSpecName{"src0_l1"}, .size_per_node = sizeof(uint32_t)}
```

## The kernel and its bindings

The kernel binds the three tensors and the three scratchpads. The accessor name of each binding becomes a token in
the kernel source (`tensor::src0`, `scratch::src0`, ...).

```cpp
KernelSpec kernel{
    .unique_id = KernelSpecName{"add_in_riscv"},
    .source = "tt_metal/programming_examples/add_2_integers_in_riscv/kernels/reader_writer_add_in_riscv.cpp",
    .scratchpad_bindings = {{.scratchpad_spec_name = ScratchpadSpecName{"src0_l1"}, .accessor_name = "src0"}, ...},
    .tensor_bindings = {{.tensor_parameter_name = TensorParamName{"src0"}, .accessor_name = "src0"}, ...},
    .hw_config = CreateWriterDataMovementConfig(),
};
```

The `ProgramSpec` declares the scratchpads, and declares the tensors as *tensor parameters*: it says what kind of
tensors the program works on, while the actual tensors are passed with each run in `ProgramRunArgs`. The same
compiled program can be run again on other tensors.

```cpp
ProgramSpec spec{
    .name = "add_2_integers_in_riscv",
    .kernels = {kernel},
    .scratchpads = {/* src0_l1, src1_l1, dst_l1 */},
    .tensor_parameters = {TensorParameter{.unique_id = TensorParamName{"src0"}, .spec = int_spec}, /* src1, dst */},
    .work_units = {WorkUnitSpec{.name = "main", .kernels = {KernelSpecName{"add_in_riscv"}}, .target_nodes = node}},
};
Program program(*mesh_device, spec);

ProgramRunArgs run_args;
run_args.tensor_args = {{TensorParamName{"src0"}, TensorArgument{src0_tensor}}, /* src1, dst */};
program.set_program_run_args(run_args);
```

## Kernel code

The kernel reads both inputs over the NoC into its scratchpads, adds them, and writes the sum back to DRAM.
NoC transfers are asynchronous: the barriers wait for them to complete.

```cpp
TensorAccessor src0(tensor::src0);
Scratchpad<uint32_t> src0_l1(scratch::src0);
// ...
Noc noc;
noc.async_read(src0, src0_l1, sizeof(uint32_t), {.page_id = 0}, {});
noc.async_read(src1, src1_l1, sizeof(uint32_t), {.page_id = 0}, {});
noc.async_read_barrier();

dst_l1[0] = src0_l1[0] + src1_l1[0];
(void)ckernel::load_blocking(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(&dst_l1[0]));

noc.async_write(dst_l1, dst, sizeof(uint32_t), {}, {.page_id = 0});
noc.async_write_barrier();
```

The `load_blocking` makes sure the store has landed in L1 before the NoC reads it: the RISC-V core and the NoC
access L1 independently.

## Run and check

```cpp
distributed::MeshWorkload workload;
workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
std::vector<uint32_t> result_vec = cq.enqueue_read_tensor(dst_tensor).to_vector<uint32_t>();  // 21
```
