# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Two single-tensor Metal 2.0 ProgramSpec programs, both dispatched with a ONE-element io_tensors.

- `toy_spec_fill`: write-only generator. No kernel reads a tensor; the value is materialized in L1
  and NOC-written out. Its only tensor is the output.
- `toy_spec_square_`: true in-place. One TensorParameter is bound by the reader (read) and by the
  writer (write), so the same tensor is the input and the output.

main's `ttnn.experimental.generic_op` (the ProgramSpec form) requires only that io_tensors' LAST element is the
output tensor, which both satisfy with a single element (CL.1: moved off the branch's spec overload of ttnn.generic_op).
"""

from __future__ import annotations

import struct
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

DFB_A = "in_a"
DFB_B = "in_b"
DFB_OUT = "out"
K_FILL = "fill"
K_READER = "reader"
K_COMPUTE = "compute"
K_WRITER = "writer"
# Internal to this module: each factory returns the tensor bindings it built, so these names
# never have to travel to the entry points.
TP_OUT = "out"  # fill program: the generated output
TP_T = "t"  # in-place program: read and written


def bf16_bits(value: float) -> int:
    """The bf16 encoding of `value` = the top 16 bits of its fp32 encoding.

    Truncating rather than rounding, so callers should use exactly representable values.
    """
    return int.from_bytes(struct.pack(">f", value)[:2], "big")


def _split_tiles(num_tiles: int, grid_size):
    """(all_cores, [(core, num_tiles, start_id), ...]), row-major over the grid.

    row_wise=True orders cores along rows; the default orders them along columns, which
    costs roughly 2x the NoC contention on a grid-filling interleaved op.
    """
    (
        _,
        all_cores,
        core_group_1,
        core_group_2,
        tiles_per_core_1,
        tiles_per_core_2,
    ) = ttnn.split_work_to_cores(grid_size, num_tiles, row_wise=True)

    assignment = []
    start = 0
    for group, per_core in ((core_group_1, tiles_per_core_1), (core_group_2, tiles_per_core_2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            assignment.append((core, per_core, start))
            start += per_core
    return all_cores, assignment


def _plan(tensor: ttnn.Tensor):
    num_tiles = tensor.buffer_num_pages()
    tile_bytes = tensor.buffer_page_size()
    core_set, assignment = _split_tiles(num_tiles, tensor.device().compute_with_storage_grid_size())
    num_tiles_by_core = {core: count for core, count, _ in assignment}
    start_id_by_core = {core: start for core, _, start in assignment}
    return tile_bytes, core_set, num_tiles_by_core, start_id_by_core


def _writer_kernel(tensor_parameter: str) -> ttnn.experimental.KernelSpec:
    return ttnn.experimental.KernelSpec(
        unique_id=K_WRITER,
        source=str(KERNEL_DIR / "writer.cpp"),
        hw_config=ttnn.experimental.create_writer_datamovement_config(),
        dfb_bindings=[ttnn.experimental.consumer_of(DFB_OUT, "out")],
        tensor_bindings=[ttnn.experimental.TensorBinding(tensor_parameter_name=tensor_parameter, accessor_name="out")],
        runtime_arg_schema=ttnn.experimental.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_tiles", "start_id"]),
    )


def create_fill_artifacts(out: ttnn.Tensor, value: float):
    """Write-only program: `out` is the only tensor, and no kernel reads a tensor."""
    tile_bytes, core_set, num_tiles_by_core, start_id_by_core = _plan(out)

    fill = ttnn.experimental.KernelSpec(
        unique_id=K_FILL,
        source=str(KERNEL_DIR / "fill.cpp"),
        hw_config=ttnn.experimental.create_reader_datamovement_config(),
        dfb_bindings=[ttnn.experimental.producer_of(DFB_OUT, "out")],
        runtime_arg_schema=ttnn.experimental.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_tiles", "fill_bits"]),
    )

    spec = ttnn.experimental.ProgramSpec(
        name="toy_spec_fill",
        kernels=[fill, _writer_kernel(TP_OUT)],
        dataflow_buffers=[
            ttnn.experimental.DataflowBufferSpec(
                unique_id=DFB_OUT, entry_size=tile_bytes, num_entries=2, data_format_metadata=out.dtype
            )
        ],
        tensor_parameters=[ttnn.experimental.TensorParameter(unique_id=TP_OUT, spec=out.spec)],
        work_units=[ttnn.experimental.WorkUnitSpec(name="main", kernels=[K_FILL, K_WRITER], target_nodes=core_set)],
    )

    fill_bits_by_core = {core: bf16_bits(value) for core in num_tiles_by_core}
    run_args = ttnn.experimental.ProgramRunArgs(
        kernel_run_args=[
            ttnn.experimental.KernelRunArgs(
                kernel=K_FILL,
                runtime_arg_values={"num_tiles": num_tiles_by_core, "fill_bits": fill_bits_by_core},
            ),
            ttnn.experimental.KernelRunArgs(
                kernel=K_WRITER,
                runtime_arg_values={"num_tiles": num_tiles_by_core, "start_id": start_id_by_core},
            ),
        ]
    )

    # io_tensors is the single element [out].
    tensor_indices = {TP_OUT: 0}
    return spec, run_args, tensor_indices


def create_square_artifacts(t: ttnn.Tensor):
    """In-place program: one TensorParameter, read by the reader and written by the writer."""
    tile_bytes, core_set, num_tiles_by_core, start_id_by_core = _plan(t)

    reader = ttnn.experimental.KernelSpec(
        unique_id=K_READER,
        source=str(KERNEL_DIR / "reader.cpp"),
        hw_config=ttnn.experimental.create_reader_datamovement_config(),
        dfb_bindings=[ttnn.experimental.producer_of(DFB_A, "in_a"), ttnn.experimental.producer_of(DFB_B, "in_b")],
        tensor_bindings=[ttnn.experimental.TensorBinding(tensor_parameter_name=TP_T, accessor_name="t")],
        runtime_arg_schema=ttnn.experimental.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_tiles", "start_id"]),
    )

    compute = ttnn.experimental.KernelSpec(
        unique_id=K_COMPUTE,
        source=str(KERNEL_DIR / "compute.cpp"),
        hw_config=ttnn.experimental.ComputeHardwareConfig(),
        dfb_bindings=[
            ttnn.experimental.consumer_of(DFB_A, "in_a"),
            ttnn.experimental.consumer_of(DFB_B, "in_b"),
            ttnn.experimental.producer_of(DFB_OUT, "out"),
        ],
        runtime_arg_schema=ttnn.experimental.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_tiles"]),
    )

    spec = ttnn.experimental.ProgramSpec(
        name="toy_spec_square_inplace",
        kernels=[reader, compute, _writer_kernel(TP_T)],
        dataflow_buffers=[
            ttnn.experimental.DataflowBufferSpec(
                unique_id=name, entry_size=tile_bytes, num_entries=2, data_format_metadata=t.dtype
            )
            for name in (DFB_A, DFB_B, DFB_OUT)
        ],
        tensor_parameters=[ttnn.experimental.TensorParameter(unique_id=TP_T, spec=t.spec)],
        work_units=[
            ttnn.experimental.WorkUnitSpec(name="main", kernels=[K_READER, K_COMPUTE, K_WRITER], target_nodes=core_set)
        ],
    )

    dm_args = {"num_tiles": num_tiles_by_core, "start_id": start_id_by_core}
    run_args = ttnn.experimental.ProgramRunArgs(
        kernel_run_args=[
            ttnn.experimental.KernelRunArgs(kernel=K_READER, runtime_arg_values=dm_args),
            ttnn.experimental.KernelRunArgs(kernel=K_COMPUTE, runtime_arg_values={"num_tiles": num_tiles_by_core}),
            ttnn.experimental.KernelRunArgs(kernel=K_WRITER, runtime_arg_values=dm_args),
        ]
    )

    # io_tensors is the single element [t] -- the same tensor is the input and the output.
    tensor_indices = {TP_T: 0}
    return spec, run_args, tensor_indices


def _check(t: ttnn.Tensor) -> None:
    if t.layout != ttnn.TILE_LAYOUT or t.dtype != ttnn.bfloat16:
        raise NotImplementedError(f"requires TILE_LAYOUT bfloat16, got {t.layout} and {t.dtype}")


def toy_spec_fill(out: ttnn.Tensor, value: float) -> ttnn.Tensor:
    """Fill `out` with `value`. Write-only: io_tensors is just [out]."""
    _check(out)
    io_tensors = [out]
    spec, run_args, tensor_indices = create_fill_artifacts(out, value)
    run_args.tensor_args = {name: io_tensors[i] for name, i in tensor_indices.items()}
    return ttnn.experimental.generic_op(io_tensors, spec, run_args)


def toy_spec_square_(t: ttnn.Tensor) -> ttnn.Tensor:
    """Square `t` in place. io_tensors is just [t]: it is both the input and the output."""
    _check(t)
    io_tensors = [t]
    spec, run_args, tensor_indices = create_square_artifacts(t)
    run_args.tensor_args = {name: io_tensors[i] for name, i in tensor_indices.items()}
    return ttnn.experimental.generic_op(io_tensors, spec, run_args)
