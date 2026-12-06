# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_write``: the Qwen4 hyper-connection write as one program (B2-HCDENSE pass P2a).

``residual [1, 4, rows, 2048] + block_output [1, 1, rows, 2048] * injection`` (bf16 TILE, whole on the chip, no CCL):
the stock ``permute -> multiply -> add`` chain (``HCStock.write``, 3 programs, 14.6 us) as one program.  Rows 1..32
(one tile row).  Adapted from main ``qwen38_flash_next/ttnn/fused/gr_write`` (TP=1 form: 64 hidden tiles per branch,
256 output tiles).  Two program forms (``variant``):

* ``unit``: main's reader / compute / writer verbatim at HIDDEN = 2048 (one output tile per unit, one barrier per unit,
  SFPU product then FPU add); bitwise equal to the chain; the reference for the other form.
* ``bc`` (default): one core per (branch, run of hidden columns), 64 cores x 4 tiles; all reads of a core in flight at
  once, FPU column-broadcast multiply and FPU add in two passes; fp32 DST (default) or 16-bit DST.

The coefficient operand ``injection`` is either the stock tile ``[1, 1, rows, 4]`` (every core reads that one tile: the
hot spot of a 64-core program) or the coefficient vector ``coef`` = bf16 ROW_MAJOR ``[1, 1, 1, 128]`` (one 256 B page,
element ``branch * 32 + row``), the form the fused ``gr_read`` emits.

``block_output`` may be the PACKED all-reduce payload ``[1, 1, 32, 64 B]`` (``ar_pack``, F-HC PACK; bc form only): the reader
gathers each tile's B live rows (2 reads of B * 32 B) and zeroes the dead rows; the arithmetic is unchanged.
"""

from __future__ import annotations

import ttnn

from .. import ar_pack
from .. import hc_program as fp

NAME = "gr_write"
BRANCHES = 4
HIDDEN = 2048
HIDDEN_TILES = HIDDEN // fp.TILE  # 64
UNITS = BRANCHES * HIDDEN_TILES  # 256 output tiles
COEF_VEC_WIDTH = BRANCHES * fp.TILE  # 128 = branch * 32 + row
VARIANTS = ("unit", "bc")
KERNELS = {
    "unit": {name: fp.kernel_source(NAME, f"{name}.cpp") for name in ("reader", "compute", "writer")},
    "bc": {name: fp.kernel_source(NAME, f"bc_{name}.cpp") for name in ("reader", "compute", "writer")},
}
CBS = (("cb_block", 0), ("cb_res", 1), ("cb_coef", 2), ("cb_upd", 3), ("cb_out", 16))
BF16 = ttnn.bfloat16
TILE_BF16 = fp.TILE_BYTES[BF16]


def _expect(tensor, shape: tuple[int, ...], label: str) -> None:
    got = tuple(int(v) for v in tensor.shape)
    if got != shape or tensor.dtype != BF16 or tensor.layout != ttnn.TILE_LAYOUT:
        raise ValueError(
            f"gr_write {label} must be bf16 TILE {list(shape)}, got {tensor.dtype} {tensor.layout} {list(got)}"
        )


def is_coef_vec(injection) -> bool:
    """Whether the coefficient operand is the vector page (bf16 ROW_MAJOR [1, 1, 1, 128]) instead of the tile."""

    return (
        injection.layout == ttnn.ROW_MAJOR_LAYOUT
        and tuple(int(v) for v in injection.shape) == (1, 1, 1, COEF_VEC_WIDTH)
        and injection.dtype == BF16
    )


def rows_of(block_output, residual, injection) -> int:
    """The valid rows (1..32, one tile row) of the operands, whose shapes must agree."""

    rows = int(residual.shape[2])
    if not 1 <= rows <= fp.TILE or int(residual.padded_shape[2]) != fp.TILE:
        raise ValueError(
            f"gr_write takes one tile row (1..{fp.TILE} rows), got {rows} padded {int(residual.padded_shape[2])}"
        )
    _expect(residual, (1, BRANCHES, rows, HIDDEN), "residual")
    if ar_pack.is_packed(block_output):
        if rows != fp.TILE:
            raise ValueError(f"gr_write takes a packed block output with 32 rows, got {rows}")
        _expect(block_output, (1, 1, fp.TILE, int(block_output.shape[-1])), "packed block output")
    else:
        _expect(block_output, (1, 1, rows, HIDDEN), "block output")
    if not is_coef_vec(injection):
        _expect(injection, (1, 1, rows, BRANCHES), "injection")
    return rows


def _unit_program(block_output, residual, injection, output, *, cores: int):
    k = KERNELS["unit"]
    named = dict(CBS, hidden_tiles=HIDDEN_TILES, branches=BRANCHES)
    work = fp.split_work(UNITS, residual.device(), cores=cores)
    grid = fp.core_rectangle(work, residual.device())
    cbs = [fp.cb_descriptor(index, BF16, TILE_BF16, 2, grid) for _name, index in CBS]
    accessors = fp.accessor_args(block_output) + fp.accessor_args(residual) + fp.accessor_args(injection)
    addrs = [block_output.buffer_address(), residual.buffer_address(), injection.buffer_address()]
    reader = fp.reader_kernel(
        k["reader"], grid, accessors, [(w.core, addrs + [w.start, w.count]) for w in work], named=named
    )
    writer = fp.writer_kernel(
        k["writer"],
        grid,
        fp.accessor_args(output),
        [(w.core, [output.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(k["compute"], grid, [], [(w.core, [w.count]) for w in work], named=named)
    return fp.program_descriptor([reader, writer, compute], cbs=cbs)


def _bc_program(block_output, residual, injection, output, *, cores: int, fp32_dest: bool):
    """``cores`` = 4 x a divisor of 64: core ``i`` takes branch ``i // (cores / 4)`` and a run of ``64 / (cores / 4)`` columns."""

    k = KERNELS["bc"]
    if cores % BRANCHES or HIDDEN_TILES % (cores // BRANCHES):
        raise ValueError(f"gr_write bc form: cores {cores} must be 4 x a divisor of {HIDDEN_TILES}")
    per_branch = cores // BRANCHES
    cols = HIDDEN_TILES // per_branch
    named = dict(CBS, cb_vec=4, hidden_tiles=HIDDEN_TILES, cols=cols, coef_vec=int(is_coef_vec(injection)))
    work = fp.split_work(cores, residual.device(), cores=cores)  # one item per core
    grid = fp.core_rectangle(work, residual.device())
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, cols, grid),
        fp.cb_descriptor(1, BF16, TILE_BF16, cols, grid),
        fp.cb_descriptor(2, BF16, TILE_BF16, 1, grid),
        fp.cb_descriptor(3, BF16, TILE_BF16, cols, grid),
        fp.cb_descriptor(16, BF16, TILE_BF16, cols, grid),
        fp.cb_descriptor(4, BF16, 2 * COEF_VEC_WIDTH, 1, grid),  # the 256 B coefficient page
    ]
    accessors = fp.accessor_args(block_output) + fp.accessor_args(residual) + fp.accessor_args(injection)
    addrs = [block_output.buffer_address(), residual.buffer_address(), injection.buffer_address()]
    item = [(w.core, w.start // per_branch, (w.start % per_branch) * cols) for w in work]
    packed = ar_pack.is_packed(block_output)
    reader = fp.reader_kernel(
        k["reader"],
        grid,
        accessors,
        [(c, addrs + [b, first]) for c, b, first in item],
        defines=[("GW_PACK_USERS", str(packed))] if packed else (),
        named=named,
    )
    writer = fp.writer_kernel(
        k["writer"],
        grid,
        fp.accessor_args(output),
        [(c, [output.buffer_address(), b, first]) for c, b, first in item],
        named=named,
    )
    compute = fp.compute_kernel(k["compute"], grid, [], [], named=named, fp32_dest=fp32_dest)
    return fp.program_descriptor([reader, writer, compute], cbs=cbs)


def gr_write(
    block_output,
    residual,
    injection,
    *,
    variant: str = "bc",
    cores: int | None = None,
    memory_config=None,
    fp32_dest=True,
):
    """The new residual ``[1, 4, rows, 2048]`` bf16 TILE (``memory_config`` defaults to the residual's)."""

    rows = rows_of(block_output, residual, injection)
    mesh = residual.device()
    memory_config = memory_config if memory_config is not None else residual.memory_config()
    output = fp.allocate((1, BRANCHES, rows, HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh, memory_config)
    grid = mesh.compute_with_storage_grid_size()
    if variant == "unit":
        if is_coef_vec(injection) or ar_pack.is_packed(block_output):
            raise ValueError("gr_write unit form takes the injection tile and an unpacked block output")
        program = _unit_program(block_output, residual, injection, output, cores=cores or min(UNITS, grid.x * grid.y))
    else:
        cores = cores or grid.x * grid.y
        cores = BRANCHES * max(d for d in (1, 2, 4, 8, 16, 32, 64) if BRANCHES * d <= cores)
        program = _bc_program(block_output, residual, injection, output, cores=cores, fp32_dest=fp32_dest)
    fp.run_program([block_output, residual, injection, output], program)
    output.update_tensor_topology(residual.tensor_topology())  # generic_op leaves the allocation's placement
    return output


def gr_write_composed(block_output, residual, injection, *, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """The unfused chain (``HCStock.write``): permute, multiply (column broadcast), add."""

    rows_of(block_output, residual, injection)
    coefficient = ttnn.permute(injection, (0, 3, 2, 1), memory_config=memory_config)
    update = ttnn.multiply(block_output, coefficient, memory_config=memory_config)
    ttnn.deallocate(coefficient)
    output = ttnn.add(residual, update, memory_config=memory_config)
    ttnn.deallocate(update)
    return output
