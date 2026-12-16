# TT-Metalium programming examples

Small, self-contained programs that introduce the TT-Metalium runtime. They use only the public API
(`<tt-metalium/...>`) and the Metal 2.0 way of describing work:

- A **`ProgramSpec`** describes a program once: its kernels (`KernelSpec`), the resources they share
  (`DataflowBufferSpec`, `ScratchpadSpec`, `SemaphoreSpec`), the tensors it operates on
  (`TensorParameter`) and where the kernels run (`WorkUnitSpec`). `Program program(*mesh_device, spec)`
  compiles it.
- A **`ProgramRunArgs`** gives the values that may change from run to run: the tensors to operate on and
  the kernels' runtime arguments. `program.set_program_run_args(run_args)` applies them.
- The program runs on a `MeshDevice` (a single device is a 1x1 mesh) as part of a `MeshWorkload`,
  enqueued on a `MeshCommandQueue`. Data moves between host and device as tensors
  (`HostTensor` / `MeshTensor`).

In the kernels, the names given to a kernel's bindings become tokens: `dfb::in0` for a dataflow buffer,
`tensor::src0` for a tensor, `scratch::staging` for a scratchpad, and `args::n_tiles` for a named
argument (`get_arg(args::n_tiles)`).

## Suggested order

| Example | What it shows |
|---|---|
| [hello_world_compute_kernel](hello_world_compute_kernel/hello_world_compute.md) | The smallest program: one compute kernel on one node |
| [hello_world_datamovement_kernel](hello_world_datamovement_kernel/hello_world_data_movement.md) | The two data movement cores of a node |
| [hello_world_datatypes_kernel](hello_world_datatypes_kernel/) | A tensor in DRAM, a scratchpad in L1, floats on a RISC-V core |
| [add_2_integers_in_riscv](add_2_integers_in_riscv/add_2_integers_in_riscv.md) | Tensor bindings and scratchpads: read, add, write back |
| [add_2_integers_in_compute](add_2_integers_in_compute/add_2_integers_in_compute.md) | Reader / compute / writer kernels connected by dataflow buffers |
| [loopback](loopback/dram_loopback.md) | Copying a DRAM tensor tile by tile, named runtime arguments |
| [eltwise_sfpu](eltwise_sfpu/eltwise_sfpu.md) | A unary operation on the vector engine (SFPU) |
| [eltwise_binary](eltwise_binary/eltwise_binary.md) | A binary operation on the matrix engine (FPU), compile-time arguments |
| [vecadd_multi_core](vecadd_multi_core/) | Splitting work across all nodes with per-node runtime arguments |
| [matmul/matmul_single_core](matmul/matmul_single_core/matmul_single_core.md) | Matrix multiplication on one node |
| [matmul/matmul_multi_core](matmul/matmul_multi_core/matmul_multi_core.md) | Matrix multiplication across all nodes |
| [distributed](distributed/README.md) | Running on a mesh of several devices |

## Building and running

```bash
./build_metal.sh --build-programming-examples
./build/programming_examples/metal_example_hello_world_compute_kernel
```

Kernel source paths are relative to the runtime root (the directory containing `tt_metal/`; set
`TT_METAL_RUNTIME_ROOT` if it is not found). The examples that print from kernels need
`TT_METAL_DPRINT_CORES=0,0`.
