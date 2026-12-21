# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""compute_kernel_lib::reduce on Quasar with several compute threads on STRIDED rings.

The compute kernel (kernels/threads_quasar/compute.cpp) runs on C threads of one cluster. The reader deals the input
to them a unit at a time through a STRIDED ring, so a thread's consecutive tiles are C ring entries apart; each thread
reduces its units and the writer gathers the results in unit order. A unit is Ht x Wt tiles.

The indexed input policies (BulkWaitBulkPop, WaitUpfrontNoPop) address a unit's tiles by their position in the
thread's own batch. The unpacker must step that position by the ring's stride: stepping it by one entry reads the
tiles of the other threads, and every thread then reduces a mix of units. WaitAndPopPerTile always reads position 0
and C = 1 has a stride of one entry: those cells are the controls.

Each unit holds values around its own level (unit u around u + 1), so a sum over another unit's tiles misses its
reference by far more than the tolerance.
"""

from pathlib import Path

import pytest
import torch

import ttnn

E = ttnn.experimental

KERNELS = Path(__file__).parent / "kernels" / "threads_quasar"
TILE = 32
TILE_BYTES = 2 * TILE * TILE  # one bfloat16 tile
SENTINEL = -1234.0  # what an output tile holds when nothing wrote it
Ht, Wt = 2, 3  # tiles of one unit
UNITS = 8  # a multiple of every thread count below


@pytest.fixture(autouse=True)
def require_quasar(device):
    if "quasar" not in ttnn.get_arch_name():
        pytest.skip("Quasar only: compute threads on STRIDED rings")


def one_core():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])


def ring(name, num_entries):
    return E.DataflowBufferSpec(
        unique_id=name, entry_size=TILE_BYTES, num_entries=num_entries, data_format_metadata=ttnn.bfloat16
    )


def tiles_out(dim):
    """Result tiles of one unit."""
    return {"REDUCE_ROW": Ht, "REDUCE_COL": Wt, "REDUCE_SCALAR": 1}[dim]


def reference(x, dim):
    """The values of each result tile that hold the reduction: [UNITS, tiles_out(dim), n]."""
    units = x.reshape(UNITS, Ht * TILE, Wt * TILE)
    if dim == "REDUCE_ROW":  # column 0 of tile h: the sums of the 32 rows of tile-row h
        return units.sum(dim=2).reshape(UNITS, Ht, TILE)
    if dim == "REDUCE_COL":  # row 0 of tile w: the sums of the 32 columns of tile-column w
        return units.sum(dim=1).reshape(UNITS, Wt, TILE)
    return units.sum(dim=(1, 2)).reshape(UNITS, 1, 1)  # element (0, 0)


def result(tiles, dim):
    """The same values out of the result tiles [UNITS, tiles_out(dim), 32, 32]."""
    if dim == "REDUCE_ROW":
        return tiles[:, :, :, 0]
    if dim == "REDUCE_COL":
        return tiles[:, :, 0, :]
    return tiles[:, :, 0, 0:1]


def run_reduce(device, dim, policy, threads):
    torch.manual_seed(7)
    level = torch.arange(1, UNITS + 1, dtype=torch.float32).repeat_interleave(Ht * TILE).reshape(-1, 1)
    x = (level + 0.25 * torch.randn(UNITS * Ht * TILE, Wt * TILE)).to(torch.bfloat16)
    x_dev = ttnn.from_torch(
        x.reshape(1, 1, UNITS * Ht * TILE, Wt * TILE),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out_tiles = tiles_out(dim)
    out_dev = ttnn.from_torch(
        torch.full((1, 1, UNITS * out_tiles * TILE, TILE), SENTINEL, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    reduce_defines = {"REDUCE_OP": "ckernel::PoolType::SUM", "REDUCE_DIM": f"ckernel::ReduceDim::{dim}"}
    reader = E.KernelSpec(
        unique_id="reader",
        source=str(KERNELS / "reader.cpp"),
        hw_config=E.create_reader_datamovement_config(),
        compiler_options=E.KernelSpec.CompilerOptions(defines=reduce_defines),
        dfb_bindings=[E.producer_of("in", "in"), E.producer_of("scaler", "scaler")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="x", accessor_name="src")],
        compile_time_args={"tiles_per_unit": Ht * Wt, "compute_threads": threads},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_units"]),
    )
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNELS / "compute.cpp"),
        hw_config=E.ComputeHardwareConfig(enable_32_bit_dest=True, double_buffer_dest=True),
        num_threads=threads,
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={**reduce_defines, "REDUCE_INPUT_POLICY": f"compute_kernel_lib::ReduceInputPolicy::{policy}"}
        ),
        dfb_bindings=[
            E.consumer_of("in", "in"),
            E.all_consumer_of("scaler", "scaler"),
            E.producer_of("out", "out"),
        ],
        compile_time_args={"rounds": UNITS // threads, "Ht": Ht, "Wt": Wt},
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=str(KERNELS / "writer.cpp"),
        hw_config=E.create_writer_datamovement_config(),
        dfb_bindings=[E.consumer_of("out", "out")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="out", accessor_name="dst")],
        compile_time_args={"tiles_per_unit": out_tiles, "compute_threads": threads},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_units"]),
    )
    kernels = [reader, compute, writer]
    tensors = {"x": x_dev, "out": out_dev}
    spec = E.ProgramSpec(
        name="reduce_threads",
        kernels=kernels,
        # Two units in flight a thread on `in` and `out`; one scaler tile that every thread reads.
        dataflow_buffers=[ring("in", 2 * Ht * Wt * threads), ring("scaler", 1), ring("out", 2 * out_tiles * threads)],
        tensor_parameters=[E.TensorParameter(unique_id=n, spec=t.spec) for n, t in tensors.items()],
        work_units=[
            E.WorkUnitSpec(name="reduce_threads", kernels=[k.unique_id for k in kernels], target_nodes=one_core())
        ],
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel=uid, runtime_arg_values={"num_units": {ttnn.CoreCoord(0, 0): UNITS}})
            for uid in ("reader", "writer")
        ],
        tensor_args=tensors,
    )
    E.generic_op(list(tensors.values()), spec, run_args)

    got = result(ttnn.to_torch(out_dev).float().reshape(UNITS, out_tiles, TILE, TILE), dim)
    return got, reference(x.float(), dim)


@pytest.mark.parametrize("threads", [4, 1], ids=["C4", "C1"])
@pytest.mark.parametrize("policy", ["BulkWaitBulkPop", "WaitUpfrontNoPop", "WaitAndPopPerTile"])
@pytest.mark.parametrize("dim", ["REDUCE_ROW", "REDUCE_COL", "REDUCE_SCALAR"])
def test_reduce_reads_its_own_tiles(device, dim, policy, threads):
    got, expected = run_reduce(device, dim, policy, threads)
    close = torch.isclose(got, expected, rtol=0.02, atol=0.5).flatten(1).all(dim=1)
    wrong = [u for u in range(UNITS) if not close[u]]
    assert not wrong, f"units {wrong} (dealt to threads {[u % threads for u in wrong]}) do not match their sums"
