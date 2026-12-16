# Adding Two Integers in a Compute Kernel

We will add two tiles of numbers with the compute engine of a Tensix node (core). This introduces the usual
structure of a Metalium program: a **reader** kernel brings data from DRAM, a **compute** kernel works on it and a
**writer** kernel stores the result, with **dataflow buffers** connecting them.

The full example program is at [add_2_integers_in_compute.cpp](add_2_integers_in_compute.cpp).

To build and execute, you may use the following commands:
```bash
    ./build_metal.sh --build-programming-examples
    ./build/programming_examples/metal_example_add_2_integers_in_compute
```

## Tensors

Tensix computes on tiles of 32x32 values, usually bfloat16 (one tile is 2048 bytes). Our inputs and output are
one-tile tensors in DRAM. With `Layout::TILE`, each tile is one page of the tensor. `HostTensor::from_vector` takes
row-major data and converts it into tiles on the way to the device; `to_vector` converts back.

```cpp
const TensorSpec tile_spec(
    Shape{TILE_HEIGHT, TILE_WIDTH},
    TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE),
                 MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
MeshTensor src0_tensor = MeshTensor::allocate_on_device(*mesh_device, tile_spec);
// ... src1_tensor, dst_tensor
```

## Dataflow buffers

A dataflow buffer (DFB) is a FIFO in the node's L1 with one producer kernel and one consumer kernel. Here `in0`
and `in1` carry tiles from the reader to the compute kernel and `out` carries the result to the writer. Each entry
holds one tile. A DFB used by a compute kernel declares the data format of its entries.

```cpp
DataflowBufferSpec{
    .unique_id = DFBSpecName{"in0"},
    .entry_size = single_tile_size,
    .num_entries = 1,
    .data_format_metadata = tt::DataFormat::Float16_b,
}
```

## Kernels

Each kernel binds the DFBs it uses, as producer or consumer, and the tensors it reads or writes. The reader and
writer run on the two data movement cores; the compute kernel runs on the three compute cores.

```cpp
KernelSpec reader{
    .unique_id = KernelSpecName{"reader"},
    .source = ".../kernels/dataflow/reader_binary_1_tile.cpp",
    .dfb_bindings = {ProducerOf(DFBSpecName{"in0"}, "in0"), ProducerOf(DFBSpecName{"in1"}, "in1")},
    .tensor_bindings = {{.tensor_parameter_name = TensorParamName{"src0"}, .accessor_name = "src0"}, /* src1 */},
    .hw_config = CreateReaderDataMovementConfig(),
};
KernelSpec compute{
    .unique_id = KernelSpecName{"compute"},
    .source = ".../kernels/compute/add_2_tiles.cpp",
    .dfb_bindings = {ConsumerOf(DFBSpecName{"in0"}, "in0"), ConsumerOf(DFBSpecName{"in1"}, "in1"),
                     ProducerOf(DFBSpecName{"out"}, "out")},
    .hw_config = ComputeHardwareConfig{.fpu_math_fidelity = MathFidelity::HiFi4},
};
// writer: ConsumerOf "out", binds tensor "dst"
```

The `ProgramSpec` collects the kernels, the DFBs and the tensor parameters, and puts all three kernels on node
`{0, 0}`. The tensors themselves are passed in `ProgramRunArgs::tensor_args`.

## Kernel code

The reader reserves a DFB entry, reads a tile into it over the NoC, and pushes it to the consumer:

```cpp
TensorAccessor in0(tensor::src0);
DataflowBuffer dfb_in0(dfb::in0);
Noc noc;
dfb_in0.reserve_back(1);
noc.async_read(in0, dfb_in0, dfb_in0.get_entry_size(), {.page_id = 0}, {});
noc.async_read_barrier();
dfb_in0.push_back(1);
```

The compute kernel waits for both input tiles, adds them into the destination registers and packs the result into
`out`. The `dfb::` tokens are passed directly to the compute APIs:

```cpp
compute_kernel_hw_startup(dfb::in0, dfb::in1, dfb::out);
add_init(dfb::in0, dfb::in1);
in0.wait_front(1);
in1.wait_front(1);
tile_regs_acquire();
add_tiles(dfb::in0, dfb::in1, 0, 0, 0);
tile_regs_commit();
tile_regs_wait();
out.reserve_back(1);
pack_tile(0, dfb::out);
tile_regs_release();
in0.pop_front(1);
in1.pop_front(1);
out.push_back(1);
```

The writer waits for the result tile in `out`, writes it to the `dst` tensor and pops it.

## Run and check

Upload the inputs, enqueue the workload, wait, read `dst_tensor` back with `enqueue_read_tensor(...).to_vector<bfloat16>()`
and compare with the sums computed on the host.
