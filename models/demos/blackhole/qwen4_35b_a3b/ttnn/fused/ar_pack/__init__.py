# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``ar_pack``: the packed all-reduce payload of the decode step (F-HC PACK, env ``QWEN4_AR_PACK``).

The stock ring all-reduce of the ``[32, 2048]`` partial moves 128 KB although only the B live rows (B = 2 .. 16 users) carry data
(rows >= B are dead lanes; "B" = LIVE ROWS: the users of a plain step, 2 * users in an MTP k=1 round, i.e. 8 / 16 rows at B = 4 / 8 users,
and 32 rows has no dead rows: never packed): its time scales with the wire payload (pair: 16 KB 9.97 us, 32 KB 12.7, 64 KB 14.0, 128 KB 16.1).  The
packed form is the same elements in ``[1, 1, 32, 64 B]`` bf16 TILE (2 B tiles = 4 KB per user, no dead rows):

    element (user u, hidden h)  ->  packed row R = (h >> 4) * B + u of 16 elements (column h & 15)
    row R = row (R & 15) of face F = R >> 4;  face F = face (F & 3) of tile F >> 2   (faces: 0 = rows 0-15 / cols 0-15, 1 = rows 0-15 /
    cols 16-31, 2 = rows 16-31 / cols 0-15, 3 = rows 16-31 / cols 16-31).

So for ``B | 16`` the B rows of one 16-element group of hidden are B consecutive 32 B rows of ONE face, and a consumer tile (hidden
32 g .. 32 g + 31) takes its rows 0 .. B - 1 of faces 0 / 1 from two such runs: 2 transactions of B * 32 B per tile (``gather_tile``
in ``kernels/ar_pack.h``), the rows B .. 31 zeroed; a producer tile goes out the same way (``scatter_tile``).  The all-reduce only
sums elements at equal positions, so any bijective placement is exact: ``reduce(pack(x_i)) == pack(reduce(x_i))`` bit for bit.
Every chip packs the same way.  Consumers (``gr_write`` bc form, the absorbed ``gr_read``) recognise a packed operand by its
width ``64 B != 2048`` (B = 32 has no gain and is never packed).

Producers: ``pack_copy`` (this module; replaces the trailing copy of the GDN / QSA out projection: reads the live rows of the
projection output, any layout, and scatters them) and, for the MoE block, a packing writer in the R1 tail (``xt_pack_writer``).
No semaphore, no multicast, no cross-core wait: every core reads and writes its own tile; the program end is the join.
"""

from __future__ import annotations

import torch

import ttnn

from .. import hc_program as fp

NAME = "ar_pack"
HIDDEN = 2048
HIDDEN_TILES = HIDDEN // fp.TILE  # 64
USERS = (2, 4, 8, 16)  # B | 16: the B rows of a group never cross a face
BF16 = ttnn.bfloat16
ROW_BYTES, FACE_BYTES = 32, 512
KERNEL = {name: fp.kernel_source(NAME, f"pack_{name}.cpp") for name in ("reader", "writer")}


def supported(users: int) -> bool:
    return users in USERS


def packed_width(users: int) -> int:
    """Columns of the packed ``[1, 1, 32, W]`` tensor (2 * users tiles)."""
    return 2 * users * fp.TILE


def is_packed(tensor) -> int | None:
    """The user count B when ``tensor`` ``[1, 1, 32, W]`` is a packed payload (W = 64 B, B in USERS), else None."""
    width = int(tensor.shape[-1])
    users, rem = divmod(width, 2 * fp.TILE)
    return users if rem == 0 and width != HIDDEN and supported(users) else None


def group(users: int, g: int, f: int) -> tuple[int, int]:
    """(page, byte offset) of the ``users`` rows of group ``2 g + f`` (what ``ar_pack::group`` computes)."""
    first_row = (2 * g + f) * users
    face = first_row >> 4
    return face >> 2, (face & 3) * FACE_BYTES + (first_row & 15) * ROW_BYTES


def layout_index(users: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(row, col) ``[users, 2048]`` int64: the logical position in the ``[32, 64 users]`` tensor of element (user, hidden)."""
    u = torch.arange(users)[:, None]
    h = torch.arange(HIDDEN)[None, :]
    first_row = (h >> 4) * users + u
    face, rho = first_row >> 4, first_row & 15
    tile, f4 = face >> 2, face & 3
    return (f4 >> 1) * 16 + rho, tile * fp.TILE + (f4 & 1) * 16 + (h & 15)


def pack_torch(partial: torch.Tensor, users: int) -> torch.Tensor:
    """``[.., 32, 2048]`` (rows >= users ignored) -> ``[1, 1, 32, 64 users]``."""
    if not supported(users):
        raise ValueError(f"ar_pack users must be one of {USERS}, got {users}")
    x = partial.reshape(-1, HIDDEN)[:users]
    rows, cols = layout_index(users)
    out = torch.zeros(fp.TILE, packed_width(users), dtype=x.dtype)
    out[rows, cols] = x
    return out.reshape(1, 1, fp.TILE, packed_width(users))


def unpack_torch(packed: torch.Tensor, users: int) -> torch.Tensor:
    """``[1, 1, 32, 64 users]`` -> ``[1, 1, 32, 2048]`` with the dead rows (>= users) zero: what a consumer tile holds."""
    rows, cols = layout_index(users)
    out = torch.zeros(fp.TILE, HIDDEN, dtype=packed.dtype)
    out[:users] = packed.reshape(fp.TILE, -1)[rows, cols]
    return out.reshape(1, 1, fp.TILE, HIDDEN)


def pack_copy(src, users: int, memory_config=None):
    """``src`` ``[1, 1, 32, 2048]`` bf16 TILE (any memory layout) -> the packed payload ``[1, 1, 32, 64 users]`` bf16 TILE.

    64 cores, one hidden tile each; replaces the trailing ``to_memory_config`` copy of a projection output."""

    if not supported(users):
        raise ValueError(f"ar_pack users must be one of {USERS}, got {users}")
    if (
        tuple(int(v) for v in src.shape) != (1, 1, fp.TILE, HIDDEN)
        or src.dtype != BF16
        or src.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"pack_copy needs bf16 TILE [1,1,32,{HIDDEN}], got {src.dtype} {src.layout} {list(src.shape)}")
    mesh = src.device()
    memory_config = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    out = fp.allocate((1, 1, fp.TILE, packed_width(users)), BF16, ttnn.TILE_LAYOUT, mesh, memory_config)
    work = fp.split_work(HIDDEN_TILES, mesh, cores=HIDDEN_TILES)
    grid = fp.core_rectangle(work, mesh)
    named = dict(cb_seg=0, users=users)
    cbs = [fp.cb_descriptor(0, BF16, 2 * users * ROW_BYTES, 1, grid)]
    reader = fp.reader_kernel(
        KERNEL["reader"],
        grid,
        fp.accessor_args(src),
        [(w.core, [src.buffer_address(), w.start]) for w in work],
        named=named,
    )
    writer = fp.writer_kernel(
        KERNEL["writer"],
        grid,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start]) for w in work],
        named=named,
    )
    fp.run_program([src, out], fp.program_descriptor([reader, writer], cbs=cbs))
    out.update_tensor_topology(src.tensor_topology())
    return out
