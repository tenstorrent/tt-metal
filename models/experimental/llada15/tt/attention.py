# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""RoPE and bidirectional scaled dot-product attention in one program (``kernels/attention``).

It takes the output of the qkv projection and returns the input of the output projection, so it also replaces the split
into heads and their concatenation. Registers and intermediates are FP32. The tables and the mask belong in L1:
with them in DRAM it takes 0.094 ms instead of 0.086 (768 tokens, 8 heads, BFLOAT16, P300).
"""

import math
import struct
from pathlib import Path

import ttnn
from models.tt_dit.utils.generic_op import accessor_args, cb_descriptor, compute_config, kernel_descriptor

KERNEL_DIR = Path(__file__).parent / "kernels" / "attention"
TILE = 32
FP32_TILE_BYTES = 4096
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}

# As in layout.hpp
QUERY_ROWS = 2
HEAD_TILES = 4
KEY_CHUNK = 3
(
    CB_QK_IN,
    CB_ROPE,
    CB_MASK,
    CB_K,
    CB_K_OWN,
    CB_V,
    CB_Q,
    CB_SCORES,
    CB_WEIGHTS,
    CB_STATS,
    CB_OUT,
) = range(11)


def _rectangles(grid, cores):
    """Disjoint rectangles of ``cores`` cores as (x, y, width, height), greedily from the top left."""
    free = {(x, y) for x in range(grid.x) for y in range(grid.y)}
    shapes = sorted(
        ((w, cores // w) for w in range(1, cores + 1) if cores % w == 0), key=lambda s: (abs(s[0] - s[1]), -s[0])
    )
    found = []
    for y in range(grid.y):
        for x in range(grid.x):
            for w, h in shapes[:2]:  # the squarest shape and its transpose
                covered = {(x + i, y + j) for i in range(w) for j in range(h)}
                if covered <= free:
                    free -= covered
                    found.append((x, y, w, h))
                    break
    return found


def attention(
    qkv: ttnn.Tensor,
    *,
    num_heads: int,
    rope: tuple[ttnn.Tensor, ttnn.Tensor],
    mask: ttnn.Tensor | None = None,
    math_fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi4,
    memory_config: ttnn.MemoryConfig = ttnn.L1_MEMORY_CONFIG,
) -> ttnn.Tensor:
    """Attention of every token to every key that ``mask`` does not hide.

    Args:
        qkv: [1, 1, sequence, 3 * num_heads * 128] BFLOAT16 or BFLOAT8_B tiles, interleaved: q, k and v of all heads
            side by side.
        rope: cos and sin, [1, 1, sequence, 128] FLOAT32 tiles, angles repeated for both halves of a head.
        mask: [1, 1, sequence, sequence] BFLOAT16 tiles to add to the scores. Every row must be the same: the kernels
            read any one of them. The values are read at run time.

    Returns:
        [1, 1, sequence, num_heads * 128] in the format of ``qkv``, heads side by side.
    """
    if qkv.dtype not in TILE_BYTES:
        raise ValueError(f"qkv must be BFLOAT16 or BFLOAT8_B, not {qkv.dtype}")
    device = qkv.device()
    _, _, sequence, width = qkv.shape
    keys, cores_per_head = sequence // TILE, sequence // (QUERY_ROWS * TILE)
    rectangles = _rectangles(device.compute_with_storage_grid_size(), cores_per_head)[:num_heads]
    if (
        width != 3 * num_heads * HEAD_TILES * TILE
        or sequence % (QUERY_ROWS * TILE)
        or keys % KEY_CHUNK
        or len(rectangles) < num_heads
    ):
        raise ValueError(f"cannot split qkv {qkv.shape} with {num_heads} heads over the grid")

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, sequence, width // 3]), qkv.dtype, ttnn.TILE_LAYOUT, device, memory_config
    )
    reader_args, writer_args, compute_args = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for head, (x0, y0, w, h) in enumerate(rectangles):
        cores = [ttnn.CoreCoord(x0 + i % w, y0 + i // w) for i in range(w * h)]
        noc = [device.worker_core_from_logical_core(core) for core in cores]
        start, end = (noc[0].x, noc[0].y), (noc[-1].x, noc[-1].y)
        for i, core in enumerate(cores):
            first = QUERY_ROWS * i
            reader_args[core.x][core.y] = [head, first, *start, *end, int(i == 0)]
            writer_args[core.x][core.y] = [head, first, *end, *start, int(i == len(cores) - 1)]  # NoC 1 runs the other way
            compute_args[core.x][core.y] = [first]

    core_set = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x + w - 1, y + h - 1)) for x, y, w, h in rectangles]
    )
    head_dim = HEAD_TILES * TILE
    scale = struct.unpack("<I", struct.pack("<f", 1 / math.log(2) / math.sqrt(head_dim)))[0]
    masked = mask is not None
    inputs = [qkv, *rope, *([mask] if masked else [])]

    def kernel(name, config, compile_time, tensors, per_core):
        addresses = [t.buffer_address() for t in tensors]
        return kernel_descriptor(
            str(KERNEL_DIR / name), core_set, [*compile_time, *accessor_args(*tensors)], addresses, config, per_core
        )

    def data(cb, tiles):
        return cb_descriptor(cb, tiles, core_set, TILE_BYTES[qkv.dtype], qkv.dtype)

    def fp32(cb, tiles):
        return cb_descriptor(cb, tiles, core_set, FP32_TILE_BYTES, ttnn.float32)

    def shared(cb, other):
        """The memory of ``cb``, also under the index of ``other``."""
        cb.format_descriptors = [*cb.format_descriptors, *other.format_descriptors]
        return cb

    own = QUERY_ROWS * HEAD_TILES
    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                "reader.cpp",
                ttnn.ReaderConfigDescriptor(),
                [keys, cores_per_head, num_heads, int(masked)],
                inputs,
                reader_args,
            ),
            kernel(
                "writer.cpp",
                ttnn.WriterConfigDescriptor(),
                [keys, cores_per_head, num_heads],
                [qkv, out],
                writer_args,
            ),
            kernel(
                "compute.cpp",
                compute_config(
                    full_sync=True,
                    math_fidelity=math_fidelity,
                    unpack_to_dest_fp32=(CB_ROPE, CB_SCORES, CB_STATS),
                ),
                [keys, int(masked), scale],
                [],
                compute_args,
            ),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set, initial_value=0) for i in range(4)],
        cbs=[
            data(CB_QK_IN, 2 * own),
            fp32(CB_ROPE, own),
            cb_descriptor(CB_MASK, keys // KEY_CHUNK, core_set),
            shared(data(CB_K, HEAD_TILES * keys), data(CB_K_OWN, HEAD_TILES * keys)),
            data(CB_V, keys * HEAD_TILES),
            fp32(CB_Q, own),
            shared(fp32(CB_SCORES, QUERY_ROWS * keys), fp32(CB_WEIGHTS, QUERY_ROWS * keys)),
            fp32(CB_STATS, 1),
            data(CB_OUT, own),
        ],
    )
    return ttnn.generic_op([*inputs, out], program)
