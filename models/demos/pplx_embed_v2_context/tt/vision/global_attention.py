# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Unmasked full attention of the vision tower as one ttnn.generic_op (kernels: tt/vision/kernels/global_attention/).

    o = global_attention(q, k, v, dtype=ttnn.bfloat8_b, memory_config=...)

q, k, v  [B, H, S, 64] TILE bfp8 interleaved
o        [1, 1, B * S, H * 64] TILE `dtype`: softmax(q k^T / 8) v with the heads concatenated

What makes it faster than the general SDPA op, for many keys and a head only two tiles wide:
  - No max is subtracted ahead of the exponential: exp((q k^T) / 8) runs in DEST right after the matmul, so the scores
    are packed once instead of twice, and never read back before they are weights. This bounds the scores, see below.
  - The exponential takes one SFPU instruction per 32 values: it writes the bits of the bf16 result as an integer.
  - The row sums are a third output column of the matmul with v (a column of ones next to v).

Range: the weights are exp(s - 30) in bf16. Every score s = q k^T / 8 has to be in LOGIT_RANGE, and the largest score of
every row above -50. The caller has to know that this holds (|q| |k| / 8 bounds s): the scores of the tower's blocks
stay within -51 .. 65 except in block 0, where they reach 5e5.

A core computes up to a few tile rows of one or more heads against all keys, `k_chunk` tile columns at a time."""

from __future__ import annotations

from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _TILE_BYTES, _accessor, _cb

TILE = 32
KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "global_attention"
LOGIT_RANGE = (-110.0, 109.0)  # with the shift of 30 in kernels/global_attention/exp_bits.h, for up to 4096 keys


def _split(num_cores: int, heads: int, st: int, unit: int):
    """-> per core a list of (head, first tile row, tile rows): the rows of all heads in order, spread evenly in groups
    of `unit` rows."""
    total = heads * st // unit
    work, start = [], 0
    for i in range(min(num_cores, total)):
        n = (total // num_cores + (1 if i < total % num_cores else 0)) * unit
        segs = []
        while n:
            h, r = divmod(start, st)
            c = min(n, st - r)
            segs.append((h, r, c))
            start, n = start + c, n - c
        work.append(segs)
    return work


def _split_heads(num_cores: int, heads: int, st: int):
    """The same with every core on one head: num_cores // heads cores per head."""
    n = min(num_cores // heads, st)
    work = []
    for h in range(heads if n else 0):
        start = 0
        for i in range(n):
            c = st // n + (1 if i < st % n else 0)
            work.append([(h, start, c)])
            start += c
    return work


def plan(num_cores: int, heads: int, st: int):
    """The cheapest of: whole heads per core, single rows, row pairs. An odd row costs about half a row more (the kernel
    takes pairs), a further head on a core about two rows (it goes over all keys again)."""
    cost = lambda work: max(sum(n + 0.5 * (n % 2) + 2 for _, _, n in segs) for segs in work)  # noqa: E731
    plans = [_split_heads(num_cores, heads, st), *(_split(num_cores, heads, st, u) for u in (1, 2) if st % u == 0)]
    return min((p for p in plans if p), key=cost)


def supported(q, k_chunk: int = 16) -> bool:
    s = q.shape[-2]
    return q.shape[-1] == 2 * TILE and s % (TILE * k_chunk) == 0


def global_attention(
    q, k, v, dtype=ttnn.bfloat8_b, memory_config=None, k_chunk: int = 16, chain: bool = True, zones: int = 0
):
    device = q.device()
    b, heads, s, d = tuple(q.shape)
    if d != 2 * TILE or s % (TILE * k_chunk) or tuple(k.shape) != tuple(v.shape) or tuple(k.shape) != (b, heads, s, d):
        raise ValueError(f"global_attention: q {tuple(q.shape)}, k {tuple(k.shape)}, v {tuple(v.shape)}")
    st, kc = s // TILE, k_chunk
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, b * s, heads * d]), dtype, ttnn.TILE_LAYOUT, device, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    grid = device.compute_with_storage_grid_size()
    work = plan(grid.x * grid.y, b * heads, st)
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(len(work))]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    if len(work) == grid.x * grid.y:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    rm = max(n for segs in work for _, _, n in segs)
    b16 = ttnn.bfloat16
    weights = ttnn.CBDescriptor(
        total_size=rm * kc * _TILE_BYTES[b16],
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=_TILE_BYTES[b16])
            for i, f in ((3, b16), (4, ttnn.uint16))
        ],
    )
    cbs = [
        _cb(0, 2 * rm, q.dtype, cores),
        _cb(1, 2 * 2 * kc, k.dtype, cores),
        _cb(2, 2 * 3 * kc, v.dtype, cores),
        weights,
        _cb(5, 3 * rm, b16, cores),
        _cb(16, 8, dtype, cores),
    ]

    def kernel(name, ct, rt, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=config,
            defines=[("ZONES", "1")] if zones else [],
        )

    seg_args = [[len(segs), *(x for g in segs for x in g)] for segs in work]
    xy = [(c.x, c.y) for c in coords]
    # Cores with one head each, in order: a head's first core reads the keys and its last core the values, and every
    # core passes the chunks on to its neighbour. Otherwise every core reads for itself.
    head_of = [segs[0][0] for segs in work]
    chain = chain and all(len(segs) == 1 for segs in work)
    noc_xy = [device.worker_core_from_logical_core(c) for c in coords]

    def links(step):
        """-> per core [first key tile, has a sender, x, y, has a receiver, x, y]; chunks move `step` cores on."""
        r = []
        for i in range(len(work)):
            # Heads (without a chain: cores) start at different key chunks, to spread the reads over the pages.
            a = [(head_of[i] if chain else i) % (st // kc) * kc]
            for j in (i - step, i + step):
                on = chain and 0 <= j < len(work) and head_of[j] == head_of[i]
                a += [1, noc_xy[j].x, noc_xy[j].y] if on else [0, 0, 0]
            r.append(a)
        return r

    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(4)]
    kernels = [
        kernel(
            "reader.cpp",
            [st, kc, *_accessor(k)],
            [(c, [k.buffer_address(), *f, *a]) for c, f, a in zip(xy, links(1), seg_args)],
            ttnn.ReaderConfigDescriptor(),
        ),
        kernel(
            "writer.cpp",
            [st, kc, heads, rm, *_accessor(v), *_accessor(out), *_accessor(q)],
            [
                (c, [v.buffer_address(), out.buffer_address(), q.buffer_address(), *f, *a])
                for c, f, a in zip(xy, links(-1), seg_args)
            ],
            ttnn.WriterConfigDescriptor(),
        ),
        kernel(
            "compute.cpp",
            [st, kc, rm],
            [(c, a) for c, a in zip(xy, seg_args)],
            ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False
            ),
        ),
    ]
    ttnn.generic_op([q, k, v, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return out


def ring_supported(device, qkv, batch: int, heads: int) -> bool:
    """rope_attention needs whole heads per core and at least two cores per head."""
    grid, st = device.compute_with_storage_grid_size(), qkv.shape[-2] // batch // TILE
    n, all_heads = grid.x * grid.y, batch * heads
    if n // all_heads < 2 or st < n // all_heads or st > 128:
        return False
    work = plan(n, all_heads, st)
    return all(len(s) == 1 for s in work) and max(s[0][2] for s in work) <= 16


def rope_attention(
    qkv,
    rot,
    batch: int,
    heads: int,
    dtype=ttnn.bfloat8_b,
    memory_config=None,
    read_rows: int = 1,
    math_exp: int = 2,
    zones: int = 0,
):
    """heads_rope and global_attention in one op:

    qkv  [1, 1, B * S, 3 * H * 64] TILE bfp8 interleaved, columns [q heads | k heads | v heads]
    rot  [1, 1, S, 128], see heads_rope.rope_table
    o    [1, 1, B * S, H * 64] TILE `dtype`

    The M cores of a head share its rows. Each rotates its own rows of q, k and v, keeps the queries, and starts on its
    own keys; the key / value chunks then go around the ring of the M cores, so q, k and v never leave for interleaved
    memory. The limits of global_attention on the scores hold here too. See ring_supported()."""
    device = qkv.device()
    rows_all = qkv.shape[-2]
    st = rows_all // batch // TILE
    grid = device.compute_with_storage_grid_size()
    n_heads = batch * heads
    m = min(grid.x * grid.y // n_heads, st)
    work = [segs[0] for segs in _split_heads(grid.x * grid.y, n_heads, st)]
    kc = max(n for _, _, n in work)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows_all, heads * 2 * TILE]),
        dtype,
        ttnn.TILE_LAYOUT,
        device,
        memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(len(work))]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
    noc_xy = [device.worker_core_from_logical_core(c) for c in coords]
    b16, b8 = ttnn.bfloat16, ttnn.bfloat8_b
    weights = ttnn.CBDescriptor(
        total_size=kc * kc * _TILE_BYTES[b16],
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=_TILE_BYTES[b16])
            for i, f in ((3, b16), (4, ttnn.uint16))
        ],
    )
    cbs = [
        _cb(0, 2 * kc, b8, cores),
        _cb(1, 2 * 2 * kc, b8, cores),
        _cb(2, 2 * 3 * kc, b8, cores),
        weights,
        _cb(5, 3 * kc, b16, cores),
        _cb(6, 2 * kc, b8, cores),
        _cb(7, 3 * kc, b8, cores),
        _cb(8, 6 * 2 * read_rows, qkv.dtype, cores),
        _cb(9, 4 * 4 * read_rows, rot.dtype, cores),
        _cb(10, 1, b8, cores),
        _cb(16, 8, dtype, cores),
    ]

    def kernel(name, ct, rt, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=[((c.x, c.y), a) for c, a in zip(coords, rt)],
            config=config,
            defines=[("ZONES", "1")] if zones else [],
        )

    reader, writer, compute = [], [], []
    for i, (h, r0, n) in enumerate(work):
        me = i - h * m
        prev, nxt = noc_xy[h * m + (me - 1) % m], noc_xy[h * m + (me + 1) % m]
        reader.append([qkv.buffer_address(), h, r0, n, prev.x, prev.y, nxt.x, nxt.y])
        writer.append([out.buffer_address(), rot.buffer_address(), h, r0, n])
        compute.append([me])
    kernels = [
        kernel(
            "ring_reader.cpp", [st, m, kc, heads, read_rows, *_accessor(qkv)], reader, ttnn.ReaderConfigDescriptor()
        ),
        kernel(
            "ring_writer.cpp",
            [st, kc, heads, read_rows, *_accessor(out), *_accessor(rot)],
            writer,
            ttnn.WriterConfigDescriptor(),
        ),
        # HiFi4 is for the rotary; the matmuls of phases.h are LoFi.
        kernel(
            "ring_compute.cpp",
            [st, m, kc, math_exp],
            compute,
            ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=True, fp32_dest_acc_en=False
            ),
        ),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(3)]
    ttnn.generic_op([qkv, rot, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return out
