# Eltwise Binary Operation on the Matrix Engine (FPU)

We will add two vectors of 64 bfloat16 tiles with the matrix engine (FPU) of a Tensix node: `c = a + b`, with `b`
filled with `-1`. The program has a reader, a compute and a writer kernel connected by three dataflow buffers.

The full example program is at [eltwise_binary.cpp](eltwise_binary.cpp).

To build and execute, you may use the following commands:
```bash
    ./build_metal.sh --build-programming-examples
    ./build/programming_examples/metal_example_eltwise_binary
```

## Tensors

Three DRAM tensors in TILE layout (one tile per page). The inputs are uploaded from row-major host vectors; the
conversion to tiles happens on the way.

```cpp
const TensorSpec tensor_spec(
    Shape{TILE_HEIGHT, TILE_WIDTH * n_tiles},
    TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE),
                 MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
MeshTensor a = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);
// ... b, c
cq.enqueue_write_tensor(HostTensor::from_vector(a_data, tensor_spec), a);
cq.enqueue_write_tensor(HostTensor::from_vector(b_data, tensor_spec), b);
```

## Dataflow buffers

Think of dataflow buffers as pipes moving tiles between kernels: `in0` and `in1` from the reader to the compute
kernel, `out` from the compute kernel to the writer. Each has 2 entries of one tile: while the consumer works on one
tile, the producer can prepare the next. More entries allow more overlap but use more L1 (SRAM), a precious resource.

## Kernels and compile-time arguments

The number of tiles is the same for every run, so it is a compile-time argument, baked into the kernel binaries:

```cpp
const KernelSpec::CompileTimeArgs n_tiles_arg = {{"n_tiles", n_tiles}};
KernelSpec reader{
    .unique_id = KernelSpecName{"reader"},
    .source = ".../kernels/dataflow/read_tiles.cpp",
    .dfb_bindings = {ProducerOf(DFBSpecName{"in0"}, "in0"), ProducerOf(DFBSpecName{"in1"}, "in1")},
    .tensor_bindings = {{.tensor_parameter_name = TensorParamName{"a"}, .accessor_name = "a"},
                        {.tensor_parameter_name = TensorParamName{"b"}, .accessor_name = "b"}},
    .compile_time_args = n_tiles_arg,
    .hw_config = CreateReaderDataMovementConfig(),
};
```

The compute kernel uses math fidelity `HiFi4`, the most accurate mode of the matrix engine (the others, `HiFi3`,
`HiFi2` and `LoFi`, trade accuracy for speed):

```cpp
.hw_config = ComputeHardwareConfig{.fpu_math_fidelity = MathFidelity::HiFi4},
```

## Kernel code

Reader: for each tile, reserve an entry in both input DFBs, issue both NoC reads (they overlap), wait, push.

```cpp
in0.reserve_back(1);
in1.reserve_back(1);
noc.async_read(a, in0, tile_size_bytes, {.page_id = i}, {});
noc.async_read(b, in1, tile_size_bytes, {.page_id = i}, {});
noc.async_read_barrier();
in0.push_back(1);
in1.push_back(1);
```

Compute: add the two front tiles into destination register 0 and pack the result.

```cpp
compute_kernel_hw_startup(dfb::in0, dfb::in1, dfb::out);
add_init(dfb::in0, dfb::in1);
for (uint32_t i = 0; i < n_tiles; i++) {
    in0.wait_front(1);
    in1.wait_front(1);
    tile_regs_acquire();
    add_tiles(dfb::in0, dfb::in1, 0, 0, dst_reg);
    tile_regs_commit();
    tile_regs_wait();
    out.reserve_back(1);
    pack_tile(dst_reg, dfb::out);
    out.push_back(1);
    in0.pop_front(1);
    in1.pop_front(1);
    tile_regs_release();
}
```

Writer: wait for a result tile, write it to tile `i` of `c`, pop it.

## Run and check

```cpp
distributed::MeshWorkload workload;
workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
distributed::Finish(cq);  // equivalently: EnqueueMeshWorkload(cq, workload, /*blocking=*/true)
std::vector<bfloat16> result_vec = cq.enqueue_read_tensor(c).to_vector<bfloat16>();
```

Each result is compared with `a[i] - 1` within a bfloat16 tolerance.
