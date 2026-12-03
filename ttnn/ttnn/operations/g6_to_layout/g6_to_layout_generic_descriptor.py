# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_to_layout generic_relayout: the TILE <-> ROW_MAJOR program of every device call the specialised
regimes (g6_to_layout_program_descriptor.py) do not take.

Those regimes are bf16 / bfloat8_b with interleaved outputs, tuned for the models' production forms.
This one takes any element size of 1, 2 or 4 bytes (bfloat16, float32, int32, uint32, uint16, int8,
uint8, fp8_e4m3), any rank, any interleaved / height / width / block / ND-sharded placement of the
input and of the output (both sides addressed by TensorAccessor page ids), any pad value, and a caller's
core set (sub_core_grids). A dtype change (fp8_e4m3 -> float, bfloat8_b -> bfloat16 into a sharded
output, ...) adds one compute kernel that copies each tile from the input format to the output format;
the reorder itself stays on the dataflow RISCs (kernels/g6_to_layout_generic.hpp).

Work unit: one tile-row x at most GENERIC_BLOCK_TILES tile columns; a core takes a contiguous run of units.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# Knobs (single source of truth): tile columns per unit, blocks in flight per CB, L1 the generic CBs may take per core.
GENERIC_BLOCK_TILES = 8
GENERIC_DEPTH = 2
GENERIC_L1_BYTES = 192 * 1024

TILE_HW = 32
PIECE_ALIGN = 64

CB_GENERIC_IN = 0
CB_GENERIC_OUT = 1
CB_GENERIC_BOUNCE = 2

ELEM_BYTES = {
    ttnn.bfloat16: 2,
    ttnn.float32: 4,
    ttnn.int32: 4,
    ttnn.uint32: 4,
    ttnn.uint16: 2,
    ttnn.int8: 1,
    ttnn.uint8: 1,
    ttnn.fp8_e4m3: 1,
}
# Block-float formats exist only as tiles: a TILE side may hold them, a ROW_MAJOR side never.
BLOCK_FLOAT = (ttnn.bfloat8_b, ttnn.bfloat4_b)
FOUR_BYTE = (ttnn.float32, ttnn.int32, ttnn.uint32)


def _div_up(a, b):
    return -(-a // b)


def pad_word(dtype, pad_value):
    """pad_value in dtype's bits, replicated over a 32-bit word."""
    import torch  # only to render a float pad value in bf16 / fp8 bits (ttnn imports no torch at module level)

    value = 0.0 if pad_value is None else pad_value
    if dtype == ttnn.bfloat16:
        bits = torch.tensor([float(value)], dtype=torch.bfloat16).view(torch.int16).item() & 0xFFFF
        return bits | (bits << 16)
    if dtype == ttnn.float32:
        return struct.unpack("<I", struct.pack("<f", float(value)))[0]
    if dtype in (ttnn.int32, ttnn.uint32):
        return int(value) & 0xFFFFFFFF
    if dtype == ttnn.uint16:
        bits = int(value) & 0xFFFF
        return bits | (bits << 16)
    if dtype in (ttnn.int8, ttnn.uint8):
        return (int(value) & 0xFF) * 0x01010101
    if dtype == ttnn.fp8_e4m3:
        bits = torch.tensor([float(value)]).to(torch.float8_e4m3fn).view(torch.uint8).item()
        return bits * 0x01010101
    raise ValueError(f"g6_to_layout: no ROW_MAJOR element form for {dtype}")


def view_dims(shape):
    """(images, H, W) of the folded view: every dim before the last two folds into images."""
    rank = len(shape)
    width = shape[-1] if rank >= 1 else 1
    height = shape[-2] if rank >= 2 else 1
    images = 1
    for d in shape[:-2]:
        images *= d
    return images, height, width


def worker_cores(device, sub_core_grids):
    """(cores row-wise, ranges(n)): the cores a generic program may run on (the caller's sub_core_grids, else the
    compute grid) and the core range set of its first n."""
    if sub_core_grids is not None:
        cores = list(ttnn.corerange_to_cores(sub_core_grids, None, True))
        return cores, lambda n: ttnn.num_cores_to_corerangeset_in_subcoregrids(cores[0], n, sub_core_grids, True)
    grid = device.compute_with_storage_grid_size()
    cores = list(ttnn.grid_to_cores(grid.x * grid.y, grid.x, grid.y, True))
    return cores, lambda n: ttnn.num_cores_to_corerangeset(n, grid, True)


@dataclass(frozen=True)
class GenericPlan:
    to_tile: bool
    elem_bytes: int
    images: int
    height: int
    width: int
    image_rows_tiles: int
    tensor_cols_tiles: int
    row_page_elems: int
    pages_per_row: int
    block_tiles: int
    units_per_tile_row: int
    units: int
    convert: bool
    in_cb_page_bytes: int
    out_cb_page_bytes: int
    bounce_bytes: int

    def report(self, num_cores):
        return {
            "regime": "generic_relayout",
            "num_cores": num_cores,
            "block_tiles": self.block_tiles,
            "units": self.units,
            "convert": self.convert,
        }


def generic_plan(input_tensor, output_tensor, to_tile):
    rm, tiled = (input_tensor, output_tensor) if to_tile else (output_tensor, input_tensor)
    if rm.dtype not in ELEM_BYTES:
        raise ValueError(f"g6_to_layout: no ROW_MAJOR form for {rm.dtype}")
    e = ELEM_BYTES[rm.dtype]
    images, height, width = view_dims(tuple(input_tensor.shape))
    rows_tiles, cols_tiles = _div_up(height, TILE_HW), _div_up(width, TILE_HW)
    padded = tuple(tiled.padded_shape)
    tile_images = 1
    for d in padded[:-2]:
        tile_images *= d
    assert (
        padded[-1] == cols_tiles * TILE_HW and padded[-2] == rows_tiles * TILE_HW and tile_images == images
    ), f"g6_to_layout: TILE padded shape {padded} is not the tile-rounded {tuple(input_tensor.shape)}"
    row_page_elems = rm.buffer_page_size() // e
    pages_per_row = _div_up(width, row_page_elems)
    convert = input_tensor.dtype != output_tensor.dtype
    in_cb_page = 1024 * e if to_tile else input_tensor.buffer_page_size()
    out_cb_page = output_tensor.buffer_page_size() if to_tile else 1024 * e

    block = min(GENERIC_BLOCK_TILES, cols_tiles)
    while True:
        pieces = _div_up(block * TILE_HW, row_page_elems) + 1
        bounce = PIECE_ALIGN + TILE_HW * (block * TILE_HW * e + (PIECE_ALIGN - 1) * pieces)
        cbs = GENERIC_DEPTH * block * (in_cb_page + (out_cb_page if convert else 0)) + bounce
        if cbs <= GENERIC_L1_BYTES or block == 1:
            break
        block //= 2
    units_per_tile_row = _div_up(cols_tiles, block)
    return GenericPlan(
        to_tile=to_tile,
        elem_bytes=e,
        images=images,
        height=height,
        width=width,
        image_rows_tiles=rows_tiles,
        tensor_cols_tiles=cols_tiles,
        row_page_elems=row_page_elems,
        pages_per_row=pages_per_row,
        block_tiles=block,
        units_per_tile_row=units_per_tile_row,
        units=images * rows_tiles * units_per_tile_row,
        convert=convert,
        in_cb_page_bytes=in_cb_page,
        out_cb_page_bytes=out_cb_page,
        bounce_bytes=bounce,
    )


def _cb(index, total_bytes, page_bytes, core_ranges, data_format):
    return ttnn.CBDescriptor(
        total_size=total_bytes,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=data_format, page_size=page_bytes)],
    )


class G6GenericProgram:
    """Program descriptor of one generic call, built once; a later call with the same cache key only rebinds the
    two buffer addresses (common runtime arg 0 of the reader and of the writer)."""

    def __init__(self, input_tensor, output_tensor, to_tile, pad_value, workers):
        plan = generic_plan(input_tensor, output_tensor, to_tile)
        self.plan = plan
        cores, ranges_of = workers
        num_cores = min(plan.units, len(cores))
        self.num_cores = num_cores
        used = cores[:num_cores]
        core_ranges = ranges_of(num_cores)
        per_core, extra = divmod(plan.units, num_cores)
        rt_args = ttnn.RuntimeArgs()
        begin = 0
        for k, c in enumerate(used):
            count = per_core + (1 if k < extra else 0)
            rt_args[c.x][c.y] = [begin, count]
            begin += count
        assert begin == plan.units

        shared = [
            plan.elem_bytes,
            plan.image_rows_tiles,
            plan.tensor_cols_tiles,
            plan.height,
            plan.width,
            plan.row_page_elems,
            plan.pages_per_row,
            plan.block_tiles,
            plan.units_per_tile_row,
        ]
        nominal = GENERIC_DEPTH * plan.block_tiles
        cbs = [
            _cb(CB_GENERIC_IN, nominal * plan.in_cb_page_bytes, plan.in_cb_page_bytes, core_ranges, input_tensor.dtype),
            _cb(CB_GENERIC_BOUNCE, plan.bounce_bytes, plan.bounce_bytes, core_ranges, ttnn.uint8),
        ]
        writer_cb, writer_cb_page = CB_GENERIC_IN, plan.in_cb_page_bytes
        if plan.convert:
            cbs.append(
                _cb(
                    CB_GENERIC_OUT,
                    nominal * plan.out_cb_page_bytes,
                    plan.out_cb_page_bytes,
                    core_ranges,
                    output_tensor.dtype,
                )
            )
            writer_cb, writer_cb_page = CB_GENERIC_OUT, plan.out_cb_page_bytes
        rm_dtype = input_tensor.dtype if to_tile else output_tensor.dtype
        reader_ct = shared + [
            int(to_tile),
            CB_GENERIC_IN,
            CB_GENERIC_BOUNCE,
            pad_word(rm_dtype, pad_value) if to_tile else 0,
            input_tensor.buffer_page_size(),
            plan.in_cb_page_bytes,
        ]
        reader_ct += ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()
        writer_ct = shared + [
            int(to_tile),
            writer_cb,
            CB_GENERIC_BOUNCE,
            output_tensor.buffer_page_size(),
            writer_cb_page,
        ]
        writer_ct += ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()
        self._reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_to_layout_generic_reader.cpp"),
            core_ranges=core_ranges,
            compile_time_args=reader_ct,
            runtime_args=rt_args,
            common_runtime_args=[input_tensor.buffer_address()],
            config=ttnn.ReaderConfigDescriptor(),
        )
        self._writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_to_layout_generic_writer.cpp"),
            core_ranges=core_ranges,
            compile_time_args=writer_ct,
            runtime_args=rt_args,
            common_runtime_args=[output_tensor.buffer_address()],
            config=ttnn.WriterConfigDescriptor(),
        )
        kernels = [self._reader, self._writer]
        if plan.convert:
            # A 32-bit DEST: a 4-byte dtype on either side, or an fp8_e4m3 input (its unpack requires it).
            wide = any(d in FOUR_BYTE or d == ttnn.fp8_e4m3 for d in (input_tensor.dtype, output_tensor.dtype))
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "g6_to_layout_generic_compute.cpp"),
                    core_ranges=core_ranges,
                    compile_time_args=shared + [CB_GENERIC_IN, CB_GENERIC_OUT],
                    runtime_args=rt_args,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4,
                        fp32_dest_acc_en=wide,
                        dst_full_sync_en=False,
                        math_approx_mode=False,
                    ),
                )
            )
        self._kernels = kernels
        self._descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)

    def descriptor_for(self, input_tensor, output_tensor):
        self._reader.common_runtime_args = [input_tensor.buffer_address()]
        self._writer.common_runtime_args = [output_tensor.buffer_address()]
        self._descriptor.kernels = self._kernels
        return self._descriptor
