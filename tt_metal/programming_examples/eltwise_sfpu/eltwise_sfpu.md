# Eltwise Unary Operation on the Vector Engine (SFPU)

We will compute `exp(x)` over 64 tiles of bfloat16 data with the vector engine (SFPU) of a Tensix node. The program
has the usual reader / compute / writer structure, connected by two dataflow buffers.

The full example program is at [eltwise_sfpu.cpp](eltwise_sfpu.cpp).

To build and execute, you may use the following commands:
```bash
    ./build_metal.sh --build-programming-examples
    ./build/programming_examples/metal_example_eltwise_sfpu
```

## Tensors and dataflow buffers

The input and output are DRAM tensors of 64 tiles in TILE layout. Two double-buffered DFBs (two one-tile entries)
connect the kernels: `in` from the reader to the compute kernel, `out` from the compute kernel to the writer.
While the consumer works on one entry, the producer can fill the other.

```cpp
DataflowBufferSpec{
    .unique_id = DFBSpecName{"in"},
    .entry_size = tile_size_bytes,
    .num_entries = 2,
    .data_format_metadata = tt::DataFormat::Float16_b,
}
```

## Kernels

The tile count is a compile-time argument of all three kernels (`compile_time_args = {{"n_tiles", n_tiles}}`), read
in the kernels with `constexpr uint32_t n_tiles = get_arg(args::n_tiles);`.

The compute kernel asks for the precise (non-approximated) SFPU functions:

```cpp
KernelSpec compute{
    .unique_id = KernelSpecName{"compute"},
    .source = ".../kernels/compute/eltwise_sfpu.cpp",
    .dfb_bindings = {ConsumerOf(DFBSpecName{"in"}, "in"), ProducerOf(DFBSpecName{"out"}, "out")},
    .compile_time_args = n_tiles_arg,
    .hw_config = ComputeHardwareConfig{.fpu_math_fidelity = MathFidelity::HiFi4,
                                       .sfpu_precision_mode = Precision::Precise},
};
```

## Compute kernel

The SFPU works on tiles in the destination registers: `copy_tile` moves a tile from the input DFB into a register,
`exp_tile` computes in place, and `pack_tile` moves the result into the output DFB.

```cpp
compute_kernel_hw_startup(dfb::in, dfb::out);
copy_init(dfb::in);
exp_tile_init();
for (uint32_t i = 0; i < n_tiles; i++) {
    tile_regs_acquire();
    in.wait_front(1);
    copy_tile(dfb::in, 0, 0);
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    out.reserve_back(1);
    pack_tile(0, dfb::out);
    in.pop_front(1);
    tile_regs_release();
    out.push_back(1);
}
```

The reader and writer loop over the tiles: the reader reserves a DFB entry, reads tile `i` of the input tensor into
it and pushes it; the writer waits for a result tile, writes it to tile `i` of the output tensor and pops it.

## Run and check

Upload random input in `[0, 1)`, run the workload, read the output back and compare with `std::exp` computed on the
host, with a tolerance suited to bfloat16.
