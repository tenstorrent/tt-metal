"""Shape-stable pieces of the MQA prefill (NEMOCHONK_PREFILL_P0_BUCKETS=1).

ttnn and generic_op programs are keyed by shapes and compile-time arguments; the old prefill made both depend on the
start position p0 (prefix gather [p0], concat, K/V slices to p0 + Tp, page-copy core counts and batches, page-table
length, the unaligned row shift by a = p0 % 32), so every served turn (a new cached-prefix length) compiled ~85
programs. Here p0 enters only through runtime arguments and through a bucketed key length:
  * key_bucket(L): 4 steps per octave (2048 x {1, 1.25, 1.5, 1.75} x 2^k), at most 25 % padding of the key side;
  * page tables padded to a power of two >= 16 entries with the sequence's first page (finite, masked rows);
  * page moves (paged_rows.cpp) on a fixed core set with fixed batches: fill, gather of [0, Lb) with zeros past the
    valid positions (stale cache memory may be NaN: a masked key's NaN V still poisons P V), and a row shift with
    runtime offsets (unaligned starts).
"""
from __future__ import annotations

import os

import torch

import ttnn

from ...fused.program import FusedProgram, Role, Variant
from .. import cache as C

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
NCORES = 32
SCRATCH = 16384


def enabled() -> bool:
    return os.environ.get("NEMOCHONK_PREFILL_P0_BUCKETS", "1") != "0"  # default since warmcheck / served_warm


def key_bucket(L: int) -> int:
    """Bucketed key length >= L (multiple of 128 * 4 = 512 for the 1x4 block size and SDPA chunks)."""
    if L <= 2048:
        return 2048
    base = 2048
    while base * 2 < L:
        base *= 2
    for f in (1.25, 1.5, 1.75, 2.0):
        b = int(base * f)
        if b >= L:
            return b
    return base * 2


def pt_entries(n: int) -> int:
    e = 16
    while e < n:
        e *= 2
    return e


def page_table(mesh, page_table_row, n_blocks: int):
    """Replicated int32 RM [1, E], E = pt_entries(n_blocks): the first n_blocks entries of the row (the only blocks
    the call touches), padded with the first page. E depends on n_blocks only, never on the caller's row width (the
    paged_rows programs' pt CB size is part of their program key)."""
    pt = torch.as_tensor(page_table_row, dtype=torch.int32).reshape(1, -1)[:, :n_blocks]
    n = pt.shape[1]
    E = pt_entries(n_blocks)
    if E != n:
        pt = torch.cat([pt, pt[:, :1].expand(1, E - n)], 1)
    return ttnn.from_torch(pt.contiguous(), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def _cores(mesh):
    g = mesh.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(NCORES)]


def _run(mesh, mode, src, dst, pt, *, page_bytes, S, nd, ppos, count, x0=0, x1=0, x2=0):
    if count == 0:
        return
    cores = _cores(mesh)
    batch = SCRATCH // page_bytes
    P = FusedProgram(mesh, f"sp_rows{mode}")
    cb_s = P.cb("scratch", cores, ttnn.bfloat16, pages=1, page=(batch + 1) * page_bytes)
    pt_bytes = int(pt.shape[-1]) * 4 if pt is not None else 64
    cb_pt = P.cb("pt", cores, ttnn.bfloat16, pages=1, page=(pt_bytes + 31) // 32 * 32)
    base = [src.buffer_address(), dst.buffer_address(), pt.buffer_address() if pt is not None else 0, pt_bytes,
            count, x0, x1, x2]
    common = lambda chip: base + [chip[1], NCORES]  # noqa: E731
    gx = mesh.compute_with_storage_grid_size().x
    P.add_role(Role(
        name="rows", source=f"{KDIR}/paged_rows.cpp",
        named=dict(MODE=mode, page_bytes=page_bytes, S=S, ND=nd, PPOS=ppos, batch=batch, cb_scratch=cb_s, cb_pt=cb_pt),
        variants=[Variant(cores=cores)], common={"ncrisc": common},
        per_core={"ncrisc": lambda chip, c: [c.y * gx + c.x]},
    ))
    P.run(extra_tensors=[t for t in (src, dst, pt) if t is not None])


def fill_kv(mesh, cache, kv_rows, pt, start_pos: int, n_rows: int):
    _run(mesh, 0, kv_rows, cache.kv, pt, page_bytes=C.KV_ROW_BYTES, S=C.SUB, nd=cache.nd, ppos=1, count=n_rows,
         x0=start_pos)


def fill_idx(mesh, cache, k_tiles, pt, start_pos: int, n_rows: int):
    assert start_pos % 32 == 0
    _run(mesh, 0, k_tiles, cache.idx, pt, page_bytes=C.IDX_TILE_BYTES, S=4, nd=cache.nd, ppos=0,
         count=(n_rows + 31) // 32 * 4, x0=start_pos // 32 * 4)


PIECE_KEYS = 8192  # largest all_gather piece of _gather (keys)


def gather_pieces() -> bool:
    """NEMOCHONK_MQA_GATHER_PIECES: _gather all-gathers in pieces of fixed sizes (PIECE_KEYS / B blocks, then the binary
    decomposition of the rest), so the set of all_gather programs is bounded (<= 7 sizes per cache kind). Every
    all_gather program in the program cache keeps its global semaphores in L1_SMALL (all_gather_*_factory.cpp:
    create_global_semaphore, parked on the WorkloadDescriptor); one program per key bucket Lb grew L1_SMALL with every
    new prefix length until rc_served4 (fad8742fa3f) died: 'Out of Memory ... L1_SMALL' in this all_gather.
    Default on after job l1small1 (582544b3250): L1_SMALL +512 B per bank in all and +0 over the last 20 calls over
    every key bucket to 192K (off: +6400 B), gathers bit-identical; =0 restores the single all_gather."""
    return os.environ.get("NEMOCHONK_MQA_GATHER_PIECES", "1") != "0"


def _pieces(nb: int, B: int) -> list:
    """nb blocks -> piece sizes in blocks: PIECE_KEYS / B as often as it fits, then powers of two (descending)."""
    big = max(1, PIECE_KEYS // B)
    out = [big] * (nb // big)
    r, p = nb % big, big // 2
    while r:
        if r >= p:
            out.append(p)
            r -= p
        p //= 2
    return out


def _gather_local(mesh, cache, pt, nb, valid, kv, boff):
    if kv:
        local = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nb, C.SUB, C.KV_ROW]), ttnn.bfloat16,
                                               ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        _run(mesh, 1, cache.kv, local, pt, page_bytes=C.KV_ROW_BYTES, S=C.SUB, nd=cache.nd, ppos=1,
             count=nb * C.SUB, x0=valid, x1=boff)
    else:
        local = ttnn.allocate_tensor_on_device(ttnn.Shape([1, nb, C.SUB, C.IDX_D]), C.IDX_DTYPE, ttnn.TILE_LAYOUT,
                                               mesh, ttnn.DRAM_MEMORY_CONFIG)
        _run(mesh, 1, cache.idx, local, pt, page_bytes=C.IDX_TILE_BYTES, S=4, nd=cache.nd, ppos=0, count=nb * 4,
             x0=valid, x1=boff)
    return local


def _gather(mesh, cache, pt, nb: int, valid: int, kv: bool, boff: int = 0):
    if cache.nd == 1:
        return _gather_local(mesh, cache, pt, nb, valid, kv, boff)
    pieces = _pieces(nb, cache.block_size) if gather_pieces() else [nb]
    outs, b = [], boff
    for n in pieces:  # each piece: the chip-local pages of blocks [b, b + n), then their all_gather (dim 2: per block)
        local = _gather_local(mesh, cache, pt, n, valid, kv, b)
        outs.append(ttnn.all_gather(local, dim=2, cluster_axis=1, topology=ttnn.Topology.Linear))
        ttnn.deallocate(local)
        b += n
    if len(outs) == 1:
        return outs[0]
    full = ttnn.concat(outs, dim=1)
    for t in outs:
        ttnn.deallocate(t)
    return full


def gather_kv(mesh, cache, pt, n_rows: int, valid: int):
    """K|V of positions 0..n_rows-1 (n_rows % B == 0) as RM bf16 [n_rows, 512]; rows >= valid are zeros."""
    B = cache.block_size
    assert n_rows % B == 0
    return ttnn.reshape(_gather(mesh, cache, pt, n_rows // B, valid, True), [n_rows, C.KV_ROW])


def gather_idx(mesh, cache, pt, n_rows: int, valid: int):
    """Indexer keys of positions 0..n_rows-1 as TILE bfp8 [1, 1, n_rows, 128]; 32-row tiles from valid on: zeros."""
    B = cache.block_size
    assert n_rows % B == 0
    return ttnn.reshape(_gather(mesh, cache, pt, n_rows // B, valid, False), [1, 1, n_rows, C.IDX_D])


def gather_block(mesh, cache, pt, b: int, kv: bool):
    """All positions of block b (B rows), every row valid: RM bf16 [1, 1, B, 512] (kv) or TILE bfp8 [1, 1, B, 128]."""
    return _gather(mesh, cache, pt, 1, 1 << 30, kv, boff=b)


def shift(mesh, src, shape, dtype, layout, page_bytes: int, dlo: int, slo: int, n: int):
    """-> dst of `shape`: page r <- src page r - dlo + slo for dlo <= r < dlo + n, else zeros (pages: RM rows or
    tiles of src and dst, equal page_bytes)."""
    dst = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, mesh, ttnn.DRAM_MEMORY_CONFIG)
    count = shape[-2] if layout == ttnn.ROW_MAJOR_LAYOUT else (shape[-2] // 32) * (shape[-1] // 32)
    _run(mesh, 2, src, dst, None, page_bytes=page_bytes, S=1, nd=1, ppos=0, count=count, x0=dlo, x1=slo, x2=n)
    return dst


def key_buckets(max_len: int) -> list:
    """Every key_bucket value up to (and covering) max_len."""
    out, L = [], 2048
    while True:
        b = key_bucket(L)
        out.append(b)
        if b >= max_len:
            return out
        L = b + 1
