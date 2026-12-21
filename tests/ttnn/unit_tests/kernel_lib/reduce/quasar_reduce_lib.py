# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""One Metal 2.0 program around compute_kernel_lib::reduce on one Quasar cluster, and its torch reference.

kernels/quasar/reader.cpp fills the scaler ring and deals the input to the compute threads a unit at a time through a
STRIDED ring; kernels/quasar/compute.cpp reduces each unit on its thread; kernels/quasar/writer.cpp gathers the results
in unit order. A unit is Ht x Wt tiles. The results of one unit are Ht tiles (REDUCE_ROW), Wt tiles (REDUCE_COL) or
one tile (REDUCE_SCALAR); `values()` picks out of each the elements that hold the reduction.
"""

from dataclasses import dataclass
from pathlib import Path
import struct

import torch

import ttnn

E = ttnn.experimental

KERNELS = Path(__file__).parent / "kernels" / "quasar"
TILE = 32
DEST_AUTO_LIMIT = 4  # tiles of 32-bit, double-buffered DEST, which every program here uses
SENTINEL = -1234.0  # what an output tile holds when nothing wrote it
TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}
TILE_BYTES = {ttnn.bfloat16: 2 * TILE * TILE, ttnn.float32: 4 * TILE * TILE}


@dataclass(frozen=True)
class Reduce:
    dim: str  # REDUCE_ROW, REDUCE_COL or REDUCE_SCALAR
    pool: str = "SUM"  # SUM, MAX or MIN
    policy: str = "WaitAndPopPerTile"
    fp32_mode: str = "Fast"
    dtype: object = ttnn.bfloat16
    threads: int = 1
    Ht: int = 1
    Wt: int = 1
    units: int = 4  # a multiple of threads
    post: object = None  # None, ("mul", factor) or "recip"
    unpack_to_dest: bool = False  # float32 input only: unpack `in` straight to DEST rather than to the source registers

    @property
    def sfpu_path(self):
        """Whether the helper reduces on the SFPU: on Quasar, bfloat16 MIN, and float32 SUM, MAX or MIN in Accurate mode,
        over rows or columns."""
        if self.dim == "REDUCE_SCALAR":
            return False
        if self.dtype == ttnn.bfloat16:
            return self.pool == "MIN"
        return self.fp32_mode == "Accurate" and self.pool in ("SUM", "MAX", "MIN")

    @property
    def col_chunk(self):
        """Columns per chunk the streaming REDUCE_COL policies take, in the order the reader must deal them; 0 for the
        row-major order of every other case. The chunk is DEST_AUTO_LIMIT tiles: 4 with 32-bit, double-buffered DEST,
        one fewer on the SFPU path, which keeps a work tile."""
        if self.dim != "REDUCE_COL" or self.policy not in ("WaitAndPopPerTile", "BulkWaitBulkPop"):
            return 0
        return DEST_AUTO_LIMIT - 1 if self.sfpu_path else DEST_AUTO_LIMIT

    @property
    def tiles_out(self):
        """Result tiles of one unit."""
        return {"REDUCE_ROW": self.Ht, "REDUCE_COL": self.Wt, "REDUCE_SCALAR": 1}[self.dim]


def float_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def one_core():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])


def ring(name, dtype, num_entries):
    return E.DataflowBufferSpec(
        unique_id=name, entry_size=TILE_BYTES[dtype], num_entries=num_entries, data_format_metadata=dtype
    )


def leveled_input(case, spread=0.25, seed=7):
    """[units * Ht * 32, Wt * 32]: unit u holds values around u + 1, so a reduction over another unit's tiles is far
    off its own."""
    torch.manual_seed(seed)
    rows = case.units * case.Ht * TILE
    level = torch.arange(1, case.units + 1, dtype=torch.float32).repeat_interleave(case.Ht * TILE).reshape(-1, 1)
    return (level + spread * torch.randn(rows, case.Wt * TILE)).to(TORCH_DTYPE[case.dtype])


def reference(case, x):
    """The reduced values [units, tiles_out, n] in float64, the post-reduce operation applied."""
    units = x.double().reshape(case.units, case.Ht * TILE, case.Wt * TILE)
    reduce = {
        "SUM": lambda t, dim: t.sum(dim=dim),
        "MAX": lambda t, dim: t.amax(dim=dim),
        "MIN": lambda t, dim: t.amin(dim=dim),
    }[case.pool]
    if case.dim == "REDUCE_ROW":  # column 0 of tile h: one value per row of tile-row h
        out = reduce(units, 2).reshape(case.units, case.Ht, TILE)
    elif case.dim == "REDUCE_COL":  # row 0 of tile w: one value per column of tile-column w
        out = reduce(units, 1).reshape(case.units, case.Wt, TILE)
    else:  # element (0, 0)
        out = reduce(units, (1, 2)).reshape(case.units, 1, 1)
    if case.post == "recip":
        out = 1.0 / out
    elif case.post is not None:
        out = out * case.post[1]
    return out


def values(case, tiles):
    """The same elements out of the result tiles [units, tiles_out, 32, 32]."""
    if case.dim == "REDUCE_ROW":
        return tiles[:, :, :, 0]
    if case.dim == "REDUCE_COL":
        return tiles[:, :, 0, :]
    return tiles[:, :, 0, 0:1]


def run(device, case, x):
    """Run the program on input x ([units * Ht * 32, Wt * 32]); the result tiles [units, tiles_out, 32, 32]."""
    x_dev = ttnn.from_torch(
        x.reshape(1, 1, *x.shape),
        dtype=case.dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out_dev = ttnn.from_torch(
        torch.full((1, 1, case.units * case.tiles_out * TILE, TILE), SENTINEL, dtype=TORCH_DTYPE[case.dtype]),
        dtype=case.dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    reduce_defines = {"REDUCE_OP": f"ckernel::PoolType::{case.pool}", "REDUCE_DIM": f"ckernel::ReduceDim::{case.dim}"}
    compute_defines = {
        **reduce_defines,
        "REDUCE_INPUT_POLICY": f"compute_kernel_lib::ReduceInputPolicy::{case.policy}",
        "REDUCE_FP32_MODE": f"ReduceFp32Mode::{case.fp32_mode}",
    }
    if case.post == "recip":
        compute_defines["REDUCE_POST_RECIP"] = "1"
    elif case.post is not None:
        compute_defines["REDUCE_POST_MULTIPLIER_BITS"] = hex(float_bits(case.post[1]))

    threads, tiles_in = case.threads, case.Ht * case.Wt
    reader = E.KernelSpec(
        unique_id="reader",
        source=str(KERNELS / "reader.cpp"),
        hw_config=E.create_reader_datamovement_config(),
        compiler_options=E.KernelSpec.CompilerOptions(defines=reduce_defines),
        dfb_bindings=[E.producer_of("in", "in"), E.producer_of("scaler", "scaler")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="x", accessor_name="src")],
        compile_time_args={"Ht": case.Ht, "Wt": case.Wt, "col_chunk": case.col_chunk, "compute_threads": threads},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_units"]),
    )
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNELS / "compute.cpp"),
        hw_config=E.ComputeHardwareConfig(
            enable_32_bit_dest=True,
            double_buffer_dest=True,
            # A float32 ring needs an explicit choice. Only the SFPU path's copies can take it straight to DEST.
            unpack_modes=(
                {"in": E.UnpackMode.UnpackToDest if case.unpack_to_dest else E.UnpackMode.UnpackToSrc}
                if case.dtype == ttnn.float32
                else {}
            ),
        ),
        num_threads=threads,
        compiler_options=E.KernelSpec.CompilerOptions(defines=compute_defines),
        dfb_bindings=[E.consumer_of("in", "in"), E.all_consumer_of("scaler", "scaler"), E.producer_of("out", "out")],
        compile_time_args={"rounds": case.units // threads, "Ht": case.Ht, "Wt": case.Wt},
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=str(KERNELS / "writer.cpp"),
        hw_config=E.create_writer_datamovement_config(),
        dfb_bindings=[E.consumer_of("out", "out")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="out", accessor_name="dst")],
        compile_time_args={"tiles_per_unit": case.tiles_out, "compute_threads": threads},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_units"]),
    )
    kernels = [reader, compute, writer]
    tensors = {"x": x_dev, "out": out_dev}
    spec = E.ProgramSpec(
        name="reduce_quasar",
        kernels=kernels,
        # Two units in flight a thread on `in` and `out`; one bfloat16 scaler tile that every thread reads.
        dataflow_buffers=[
            ring("in", case.dtype, 2 * tiles_in * threads),
            ring("scaler", ttnn.bfloat16, 1),
            ring("out", case.dtype, 2 * case.tiles_out * threads),
        ],
        tensor_parameters=[E.TensorParameter(unique_id=n, spec=t.spec) for n, t in tensors.items()],
        work_units=[
            E.WorkUnitSpec(name="reduce_quasar", kernels=[k.unique_id for k in kernels], target_nodes=one_core())
        ],
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel=uid, runtime_arg_values={"num_units": {ttnn.CoreCoord(0, 0): case.units}})
            for uid in ("reader", "writer")
        ],
        tensor_args=tensors,
    )
    E.generic_op(list(tensors.values()), spec, run_args)
    return ttnn.to_torch(out_dev).double().reshape(case.units, case.tiles_out, TILE, TILE)


def mismatches(case, got, expected, rtol, atol):
    """(unit, result tile) pairs whose values are not within the tolerance."""
    close = torch.isclose(values(case, got), expected, rtol=rtol, atol=atol).all(dim=2)
    return [(u, k) for u in range(case.units) for k in range(case.tiles_out) if not close[u, k]]
