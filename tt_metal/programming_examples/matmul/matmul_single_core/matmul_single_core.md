# Matmul (Single Node)

We will multiply two 640x640 bfloat16 matrices on a single Tensix node, using its matrix engine (FPU), and compare
the result with a reference computed on the host.

The full example program is at [matmul_single_core.cpp](matmul_single_core.cpp).

To build and execute, you may use the following commands:
```bash
    ./build_metal.sh --build-programming-examples
    ./build/programming_examples/metal_example_matmul_single_core
```

## Tiles

The hardware operates on 32x32 tiles rather than on row-major data. In tiles, the problem is `Mt x Kt` times
`Kt x Nt`, with `Mt = M / 32` etc. The matrices are DRAM tensors in TILE layout, so the host-side conversion
(tilizing) happens when they are uploaded and the conversion back when the result is read:

```cpp
const TensorSpec a_spec = matmul_common::matrix_spec(M, K);  // bfloat16, TILE layout, interleaved in DRAM
MeshTensor a_tensor = MeshTensor::allocate_on_device(*mesh_device, a_spec);
cq.enqueue_write_tensor(HostTensor::from_vector(a, a_spec), a_tensor);
// ...
output = cq.enqueue_read_tensor(c_tensor).to_vector<bfloat16>();
```

In TILE layout, tile `(r, c)` of a matrix is page `r * (columns in tiles) + c` of the tensor.

## Program

Three kernels on node `{0, 0}`, connected by three double-buffered dataflow buffers (`in0`, `in1`, `out`). The
dimensions in tiles are compile-time arguments of all three:

```cpp
const KernelSpec::CompileTimeArgs dims = {{"Mt", Mt}, {"Kt", Kt}, {"Nt", Nt}};
```

## Reader

For every output tile `(mt, nt)`, the reader streams the `Kt` tiles of row `mt` of A and column `nt` of B, one pair
at a time:

```cpp
for (uint32_t mt = 0; mt < Mt; mt++) {
    for (uint32_t nt = 0; nt < Nt; nt++) {
        for (uint32_t kt = 0; kt < Kt; kt++) {
            in0.reserve_back(1);
            noc.async_read(a, in0, tile_size_bytes, {.page_id = mt * Kt + kt}, {});
            noc.async_read_barrier();
            in0.push_back(1);

            in1.reserve_back(1);
            noc.async_read(b, in1, tile_size_bytes, {.page_id = kt * Nt + nt}, {});
            noc.async_read_barrier();
            in1.push_back(1);
        }
    }
}
```

## Compute

Matmul needs `SrcOrder::Reverse` at startup. `matmul_tiles` accumulates into the destination register, so each
output tile is the sum over `kt` of the tile products:

```cpp
compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);
matmul_init(dfb::in0, dfb::in1);
for (uint32_t mt = 0; mt < Mt; ++mt) {
    for (uint32_t nt = 0; nt < Nt; ++nt) {
        tile_regs_acquire();
        for (uint32_t kt = 0; kt < Kt; kt++) {
            in0.wait_front(1);
            in1.wait_front(1);
            matmul_tiles(dfb::in0, dfb::in1, 0, 0, 0);
            in0.pop_front(1);
            in1.pop_front(1);
        }
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(1);
        pack_tile(0, dfb::out);
        out.push_back(1);
        tile_regs_release();
    }
}
```

## Writer

The output tiles come out in row-major tile order; the writer stores tile `(m, n)` at page `m * Nt + n`.

## Check

The result is compared with `matmul_common::golden_matmul` using the Pearson correlation coefficient (PCC), which
must be above 0.97.
