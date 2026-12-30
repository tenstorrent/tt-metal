# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Example of compute_kernel_lib::reduce() with an explicitly chosen ReduceAlgorithm.

The host picks the algorithm (see ttnn/cpp/ttnn/kernel_lib/reduce_algorithm_selection.md) and hands the same
algorithm, pool type, reduce dim and partial-edge size to the compute kernel and to the dataflow kernel that
produces the auxiliary tiles. dataflow_kernel_lib::prepare_reduce_auxiliary_tiles then pushes exactly the tiles
that reduce() call reads. The input's padding along the reduced dim holds garbage, so a partial edge only
passes when its mask or partial scaler is applied."""

from dataclasses import dataclass
import struct

import pytest
import torch

import ttnn

pytestmark = pytest.mark.use_module_device

TILE = 32
CB_INPUT = 0
CB_AUXILIARY = 1
CB_OUTPUT = 16
COL_GROUP = 2
PADDING_VALUE = 1000.0

KERNEL_DIR = "tests/ttnn/unit_tests/kernel_lib/reduce/kernels"

# Enum values of compute_kernel_lib::ReduceAlgorithm, ckernel::PoolType and ckernel::ReduceDim.
ALGORITHM = {"Native": 0, "TileSum": 1}
POOL = {"SUM": 0, "AVG": 1}
DIM = {"REDUCE_ROW": 0, "REDUCE_COL": 1, "REDUCE_SCALAR": 2}


@dataclass(frozen=True)
class Example:
    dim: str
    pool: str
    algorithm: str
    rows: int
    cols: int
    batches: int = 2
    partial: int = 0
    auxiliary_producer: str = "writer"

    @property
    def valid_height(self) -> int:
        return (self.rows - 1) * TILE + self.partial if self.dim == "REDUCE_COL" and self.partial else self.rows * TILE

    @property
    def valid_width(self) -> int:
        return (self.cols - 1) * TILE + self.partial if self.dim == "REDUCE_ROW" and self.partial else self.cols * TILE

    @property
    def reduced_elements(self) -> int:
        if self.dim == "REDUCE_ROW":
            return self.valid_width
        if self.dim == "REDUCE_COL":
            return self.valid_height
        return self.valid_height * self.valid_width

    @property
    def scale(self) -> float:
        return 1.0 / self.reduced_elements if self.pool == "AVG" else 1.0

    @property
    def input_block_tiles(self) -> int:
        if self.dim == "REDUCE_ROW":
            return self.cols
        if self.dim == "REDUCE_COL":
            return self.rows * min(COL_GROUP, self.cols)
        return self.rows * self.cols

    @property
    def output_tiles(self) -> int:
        if self.dim == "REDUCE_ROW":
            return self.batches * self.rows
        if self.dim == "REDUCE_COL":
            return self.batches * self.cols
        return self.batches

    @property
    def output_shape(self) -> tuple[int, int, int]:
        if self.dim == "REDUCE_ROW":
            return self.batches, self.rows * TILE, TILE
        if self.dim == "REDUCE_COL":
            return self.batches, TILE, self.cols * TILE
        return self.batches, TILE, TILE


def _float_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _examples() -> list[Example]:
    shapes = {"REDUCE_ROW": (2, 5), "REDUCE_COL": (5, 4), "REDUCE_SCALAR": (2, 3)}
    examples = []
    for dim, (rows, cols) in shapes.items():
        for partial in (0, 13) if dim != "REDUCE_SCALAR" else (0,):
            for pool in POOL:
                for algorithm in ALGORITHM:
                    examples.append(Example(dim, pool, algorithm, rows, cols, partial=partial))
    for algorithm in ALGORITHM:
        examples.append(Example("REDUCE_ROW", "AVG", algorithm, 2, 5, partial=13, auxiliary_producer="reader"))
    return examples


def _example_id(example: Example) -> str:
    return (
        f"{example.algorithm}-{example.pool}-{example.dim}-partial{example.partial}"
        f"-auxiliary_in_{example.auxiliary_producer}"
    )


def _input(example: Example) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    padded = torch.full((example.batches, example.rows * TILE, example.cols * TILE), PADDING_VALUE)
    valid = torch.rand(example.batches, example.valid_height, example.valid_width) - 0.5
    padded[:, : example.valid_height, : example.valid_width] = valid
    return padded, valid


def _golden(example: Example, valid: torch.Tensor) -> torch.Tensor:
    if example.dim == "REDUCE_ROW":
        reduced = valid.sum(dim=2)
    elif example.dim == "REDUCE_COL":
        reduced = valid.sum(dim=1)
    else:
        reduced = valid.sum(dim=(1, 2))
    return reduced * example.scale


def _meaningful_output(example: Example, output: torch.Tensor) -> torch.Tensor:
    if example.dim == "REDUCE_ROW":
        return output[:, : example.valid_height, 0]
    if example.dim == "REDUCE_COL":
        return output[:, 0, : example.valid_width]
    return output[:, 0, 0]


def _runtime_args(values: list[int]) -> ttnn.RuntimeArgs:
    args = ttnn.RuntimeArgs()
    args[0][0] = values
    return args


def _cb(cb_id: int, dtype: ttnn.DataType, num_tiles: int, core: ttnn.CoreRangeSet) -> ttnn.CBDescriptor:
    tile_bytes = ttnn.tile_size(dtype)
    return ttnn.CBDescriptor(
        total_size=num_tiles * tile_bytes,
        core_ranges=core,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=dtype, page_size=tile_bytes)],
    )


def _run(device, example: Example) -> tuple[torch.Tensor, torch.Tensor]:
    padded, valid = _input(example)
    input_tensor = ttnn.from_torch(
        padded, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(example.output_shape), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])

    # The arguments both sides of the reduction must agree on.
    reduction_args = [ALGORITHM[example.algorithm], POOL[example.pool], DIM[example.dim], example.partial]
    scale_bits = _float_bits(example.scale)
    auxiliary_tiles = 2 if example.partial else 1

    reader = ttnn.KernelDescriptor(
        kernel_source=f"{KERNEL_DIR}/example_reduce_reader.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core,
        compile_time_args=[int(example.auxiliary_producer == "reader"), *reduction_args]
        + [example.rows, example.cols, example.batches, COL_GROUP]
        + ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args(),
        runtime_args=_runtime_args([input_tensor.buffer_address(), scale_bits]),
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=f"{KERNEL_DIR}/example_reduce_writer.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core,
        compile_time_args=[int(example.auxiliary_producer == "writer"), *reduction_args]
        + ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args(),
        runtime_args=_runtime_args([output_tensor.buffer_address(), example.output_tiles, scale_bits]),
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=f"{KERNEL_DIR}/example_reduce_compute.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core,
        compile_time_args=[
            ALGORITHM[example.algorithm],
            POOL[example.pool],
            DIM[example.dim],
            example.rows,
            example.cols,
            example.batches,
            example.partial,
            # TileSum applies the scale in compute; Native reads it from the scaler tile and needs 1.0 here.
            scale_bits if example.algorithm == "TileSum" else _float_bits(1.0),
            COL_GROUP,
        ],
        config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
    )
    cbs = [
        _cb(CB_INPUT, ttnn.bfloat16, 2 * example.input_block_tiles, core),
        _cb(CB_AUXILIARY, ttnn.bfloat16, auxiliary_tiles, core),
        _cb(CB_OUTPUT, ttnn.float32, 2, core),
    ]
    program = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    output = ttnn.to_torch(ttnn.generic_op([input_tensor, output_tensor], program))
    return _meaningful_output(example, output), _golden(example, valid)


@pytest.mark.parametrize("example", _examples(), ids=_example_id)
def test_reduce_algorithm_example(device, example: Example):
    if "QUASAR" in str(device.arch()).upper() and example.algorithm == "Native" and example.partial:
        pytest.skip("Quasar Native reduce rejects partial scalers; use TileSum + Mask")
    actual, expected = _run(device, example)
    tolerance = 0.05 * expected.abs().max().item() + 0.02
    assert torch.allclose(actual, expected, rtol=0.0, atol=tolerance), (actual - expected).abs().max()
