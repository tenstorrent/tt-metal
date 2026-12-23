# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone Ph1 ST-1 (relpf/pone/PLAN.md, track "store"): rel7's store as P's store, the WRITE path. ``PagedPStore`` is the
P-side protocol (models/demos/deepseek_v41_flash_d_p/tt/store_api.py) over rel7's own state: P's chunk rows go into the
user's pages of rel7's paged pool and its index keys into rel7's decode key slabs, on the device, through the page
table, on the user's mesh row only (SKIP ids on every other row), queued behind the chunk on CQ0: no host read-back,
no sync. It replaces the device hand-off prototype pf_two_node/p7_devhandoff.py (ssinghal/p1d-s1: DevPages.chunk_rows,
build_keys, ring_write), which re-gathered P's slab per chunk and decoded every key at the end.

Per chunk [lo, hi) and KV source layer L (ratio r, entries e0 = lo / r .. e1 = hi / r: complete groups only; the
chunk's rows ``rows`` = [1, 1, S / r, w] bf16 ROW_MAJOR on every chip, natural order from entry e0, rows past the
complete groups zero; S = P's chunk size):

  latents   rel7's ``paged_scatter_rows(pool, rows, ids, base_offset=SRC_OFF[L])`` (bf16 -> fp8 e4m3 in the kernel,
            rel7's own prefill write): ids[i] = page[(e0 + i) // per_page] * 320 + (e0 + i) % per_page for i < e1 - e0
            on the user's mesh row, SKIP elsewhere; the sources of one ratio share one id list (their pages differ by
            the row offset SRC_OFF only).
  keys      rel7's decode key slab of L (``index_owner[L]``: 24 / 28 / 32 / 36 alias 20's). Column-sharded slab (cs,
            DSV41_IDX_KEY_SHARD): entry e on column e % cols at local slot e // cols. Each column picks its own rows
            (``ttnn.embedding`` over a static column-sharded id list: rows c, c + cols, ...; e0 % cols == 0), tiles
            them, fp4 (``pf_fp4.fp4_fused``: rel7's own prefill / decode key format; PONE_STORE_KEYS=bf16 skips it),
            rounds them to bfloat8_b (the slab's dtype; fp4 values are exact in bfp8) and ``kx_raw_copy.row_copy_raw``
            copies the tile pages to local tile rows e0 / cols / 32 + t of the user (SKIP elsewhere). The replicated
            head slab ``k_head`` (entries < n_head) and an unsharded slab take the natural rows the same way.
  carry     ``put_carry(L, rows, end)``: a layer's window rows of positions [end - 128, end) -> its ring slots
            p % ring_rows of the user (pool.ring_base(ring slot) + u * ring_rows), every other slot zero (the
            hand-off at the request's end; pf_two_node/p7_devhandoff.DevPages.ring_write).

Id tables are PERSISTENT device tensors, allocated in ``__init__`` (before rel7's first capture: build the store with
the model) and refreshed by host-to-device copies (small: non-blocking, CQ0-ordered behind the previous chunk's reads);
the deinterleave lists are static. Every temporary of a write is freed before it returns (nothing outlives a replay),
each buffer once (a reshape / full-range slice may alias its parent; the caller's rows are never freed here).

Host id math (``pool_row_ids``, ``tile_row_ids``, ``deinterleave_ids``, ``ring_ids``) is plain torch: G0 CPU tests
(pf_two_node/tests/test_p_store_cpu.py). Reads (ST-2 kv_view / key_view, ST-3 carry) are TODO(D1-D3).
"""

from __future__ import annotations

import os
import time
from collections import OrderedDict

import torch

from models.demos.deepseek_v41_flash_d_p.tt.store_api import Store

PAGE_TOKENS = 128
PAGE_ROWS = 320
SRC_RATIO = {2: 2, 8: 2, 14: 2, 20: 1}
SRC_OFF = {2: 0, 8: 64, 14: 128, 20: 192}
KEY_DIM = 128
BFP8_TILE = 1088  # bytes of one 32 x 32 bfloat8_b tile page
TILES_W = KEY_DIM // 32
SKIP = -1  # 0xFFFFFFFF as int32 (uint32 on the device): the kernels leave that row / page alone
# perf-trace's chunk scalar table (state/pone_trace_to_store.md, store's reply (a)): the store's words 32-63
SRC_ORDER = (2, 8, 14, 20)
W_VIEW_N, W_KEYS_N, W_KEY_BASE, W_CACHE_BASE, W_USER, W_ROW = 32, 36, 40, 48, 50, 51
SKIP_U32 = 0xFFFFFFFF
WINDOW = 128


def _ttnn():
    import ttnn

    return ttnn


# ---- host id math (torch only) ------------------------------------------------------------------------------------------
def user_page_row(pool, b) -> torch.Tensor:
    """The page ids of global user b in order (its row of the page table), int64 (host allocator; no table rebuild)."""
    r, k = pool.user_key(b)
    return torch.as_tensor(pool.allocs[r].pages.get(k, []), dtype=torch.long)


def pool_row_ids(pages: torch.Tensor, ratio: int, e0: int, n_rows: int, n_valid: int) -> torch.Tensor:
    """Pool rows (without the source's row offset SRC_OFF) of entries e0 .. e0 + n_valid - 1 of a ratio-``ratio`` source,
    int64 [n_rows], SKIP past n_valid. = PagedKVPool.phys_rows(b, src, e) - SRC_OFF[src]."""
    per = PAGE_TOKENS // int(ratio)
    out = torch.full((int(n_rows),), SKIP, dtype=torch.long)
    if n_valid <= 0:
        return out
    assert n_valid <= n_rows, (n_valid, n_rows)
    e = int(e0) + torch.arange(int(n_valid))
    need = int(e[-1]) // per + 1
    assert (
        need <= pages.numel()
    ), f"entries up to {int(e[-1])} (ratio {ratio}) need {need} pages, the user holds {pages.numel()}"
    out[: int(n_valid)] = pages[e // per] * PAGE_ROWS + e % per
    return out


def mesh_rows_ids(per_row: torch.Tensor, rows: int, mrow: int) -> torch.Tensor:
    """[rows, N] int32: ``per_row`` on mesh row ``mrow``, SKIP on every other (the host tensor sharded over the mesh rows)."""
    out = torch.full((int(rows), int(per_row.numel())), SKIP, dtype=torch.int32)
    out[int(mrow)] = per_row.to(torch.int32)
    return out


def tile_row_ids(nt_src: int, dst_tr0: int, nt_valid: int, dst_tr_end: int | None = None) -> torch.Tensor:
    """Destination tile pages of a raw tile copy (``row_copy_raw``, page = tile row * 4 + tile column of a [.., 128] TILE
    tensor): source tile rows t < nt_valid -> destination tile row dst_tr0 + t; SKIP for the rest. int64 [nt_src * 4].
    """
    out = torch.full((int(nt_src), TILES_W), SKIP, dtype=torch.long)
    nv = max(0, min(int(nt_valid), int(nt_src)))
    if nv:
        if dst_tr_end is not None:
            assert dst_tr0 + nv <= dst_tr_end, f"tile rows {dst_tr0} + {nv} past the user's slab end {dst_tr_end}"
        tr = int(dst_tr0) + torch.arange(nv)
        out[:nv] = tr[:, None] * TILES_W + torch.arange(TILES_W)[None, :]
    return out.reshape(-1)


def deinterleave_ids(n: int, cols: int) -> torch.Tensor:
    """[1, n] int32, column-sharded over ``cols`` (piece c = rows c, c + cols, ...): column c's rows of a chunk whose first
    entry is a multiple of cols (entry e on column e % cols, the column-sharded key slab)."""
    assert n % cols == 0, (n, cols)
    return torch.stack([torch.arange(c, n, cols) for c in range(cols)], dim=0).reshape(1, -1).to(torch.int32)


def carry_positions(end: int, order: str = "natural") -> torch.Tensor:
    """int64 [128]: the position of each carry row. natural: row i = end - 128 + i. snapshot (P's served window
    snapshot, store_api.snapshot_carry): row k = the position p in [end - 128, end) with p % 128 == k."""
    k = torch.arange(WINDOW)
    if order == "natural":
        return int(end) - WINDOW + k
    assert order == "snapshot", order
    return int(end) - WINDOW + torch.remainder(k - int(end), WINDOW)


def ring_ids(end: int, ring_rows: int, order: str = "natural") -> tuple[torch.Tensor, torch.Tensor]:
    """(carry ids int64 [128], zero ids int64 [ring_rows]) relative to the user's ring base: carry row i (position
    p = carry_positions(end, order)[i]) -> slot p % ring_rows (SKIP for p < 0); every slot no position fills -> zeroed
    (SKIP for the filled)."""
    R = int(ring_rows)
    assert R >= WINDOW, R
    p = carry_positions(end, order)
    car = torch.where(p >= 0, p % R, torch.full_like(p, SKIP))
    filled = torch.zeros(R, dtype=torch.bool)
    filled[car[car >= 0]] = True
    zero = torch.where(filled, torch.full((R,), SKIP, dtype=torch.long), torch.arange(R))
    return car, zero


def key_plan(
    ix, u: int, e0: int, n_rows: int, n_valid: int, cols: int, static: bool = False, fixed_ops: bool = False
) -> dict:
    """Where a chunk's keys go in owner ``ix``'s slabs for local user ``u`` (host): {"cs": (ids, base) or None (the
    column-sharded slab), "nat": (ids, base) or None (an unsharded k_cache, or the cs head slab k_head while e0 < n_head),
    "target_nat": "k_cache" | "k_head" | None}; ids int64 [tile pages of the source], base = the page offset the copy adds.
    ``static`` (PONE_STORE_KEY_IDS=static): when every source tile row lands inside the user's slab (head) region, the ids
    are the static list 0 .. pages - 1 and the chunk's position is the base (``row_copy_raw``'s runtime base_offset: no id
    upload a chunk); the rows past the chunk's complete groups (zeros) then land on the user's own later entries, which
    nothing reads before they are written. Else (a chunk at the region's end, or static off) the exact ids with SKIP past
    the valid rows, base 0. Asserts the alignment the copies need: a cs slab takes starts at multiples of 32 x cols entries
    (32 x cols x r tokens: 512 at ratio 2, 256 at 1)."""
    plan = {"cs": None, "nat": None, "target_nat": None}
    UD, NL = int(ix.k_cache.shape[0]), int(ix.k_cache.shape[2])
    assert 0 <= int(u) < UD, (u, UD)

    def table(nt_src, tr0, nt_valid, tr_end):
        if static and tr0 + nt_src <= tr_end:
            return tile_row_ids(nt_src, 0, nt_src), tr0 * TILES_W
        return tile_row_ids(nt_src, tr0, nt_valid, tr_end), 0

    if ix.cs:
        assert e0 % (32 * cols) == 0, (
            f"column-sharded key slab: the chunk's first entry {e0} must be a multiple of 32 x {cols} "
            f"(chunk starts at multiples of {32 * cols * int(ix.ratio)} tokens)"
        )
        assert n_rows % (32 * cols) == 0, (n_rows, cols)
        nt_valid = -(-int(n_valid) // (32 * cols))
        plan["cs"] = table(n_rows // cols // 32, u * (NL // 32) + e0 // cols // 32, nt_valid, (u + 1) * (NL // 32))
        NH = int(ix.n_head)
        if ix.k_head is not None and e0 < NH:
            nv = -(-min(int(n_valid), NH - e0) // 32)
            plan["nat"] = table(n_rows // 32, u * (NH // 32) + e0 // 32, nv, (u + 1) * (NH // 32))
            plan["target_nat"] = "k_head"
        elif ix.k_head is not None and fixed_ops:
            # (a chunk past the head region under device-data ids: the head write is still issued, every id SKIP, so a captured
            # chunk's op set does not depend on its position: a replay past the head writes nothing to k_head, a replay before it
            # finds the op there; wire g3e 12-03: a stale head table replayed past the head overwrote k_head's last rows)
            plan["nat"] = (torch.full((n_rows // 32 * TILES_W,), SKIP, dtype=torch.long), 0)
            plan["target_nat"] = "k_head"
        return plan
    assert e0 % 32 == 0, f"key slab: the chunk's first entry {e0} must be a multiple of 32"
    nv = -(-min(int(n_valid), NL - e0) // 32)
    plan["nat"] = table(n_rows // 32, u * (NL // 32) + e0 // 32, nv, (u + 1) * (NL // 32))
    plan["target_nat"] = "k_cache"
    return plan


# ---- the LUT latent scatter (PONE_STORE_LAT_KERNEL=lut) -------------------------------------------------------------------
def fp8_lut15() -> torch.Tensor:
    """uint8 [32768]: rel7's bf16 -> fp8 e4m3 conversion of every bf16 MAGNITUDE pattern (sign 0), from pf_two_node/zc_emit's
    copy of row_scatter.cpp's bf16_to_e4m3 (equal on all 65,536 patterns [M pfdec]). The conversion is sign | f(magnitude)
    for every pattern, so e4m3(b) = lut[b & 0x7FFF] | ((b >> 8) & 0x80) (G0: all patterns)."""
    import numpy as np

    from pf_two_node.zc_emit import bf16_to_e4m3_np

    return torch.from_numpy(bf16_to_e4m3_np(np.arange(32768, dtype=np.uint32)).astype(np.uint8))


def scatter_lut(pool, src, row_ids, lut, n_cores=64, base_offset=0):
    """In place: pool[row_ids[i] + base_offset] = e4m3(src[i]) through the 32 KiB table ``lut`` (paged_kernels/row_scatter_lut.cpp):
    rel7's paged_scatter_rows into an fp8 pool with the conversion as table lookups instead of row_scatter.cpp's branchy
    bf16_to_e4m3 (fp8_micro [M .32]: that conversion is ~0.25 us a row on 64 cores, the store's whole per-chunk overhead).
    Same bytes by construction. src: bf16 ROW_MAJOR [.., N, 512]; row_ids: uint32 [1, N] (0xFFFFFFFF = skip); lut: uint8 [1, 32768].
    """
    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import KDIR, _acc

    md = pool.device()
    N = int(src.shape[-2])
    assert src.dtype == ttnn.bfloat16 and src.layout == ttnn.ROW_MAJOR_LAYOUT and row_ids.dtype == ttnn.uint32
    assert pool.dtype == ttnn.fp8_e4m3 and lut.dtype == ttnn.uint8 and int(lut.shape[-1]) == 32768
    n_cores = max(1, min(int(n_cores), N))
    gx = 8 if n_cores <= 64 else int(md.compute_with_storage_grid_size().x)
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(n_cores)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    total = ((N * 4 + 63) // 64) * 64 + 8 * 1024 + 32768  # ids + 8 rows in flight + the table
    cb = ttnn.CBDescriptor(
        total_size=total,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.int32, page_size=total)],
    )
    ct = [N, n_cores, 0] + _acc(src) + _acc(row_ids) + _acc(lut) + _acc(pool)
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [i]
    k = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/row_scatter_lut.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[
            src.buffer_address(),
            row_ids.buffer_address(),
            lut.buffer_address(),
            pool.buffer_address(),
            int(base_offset),
        ],
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
    prog.custom_program_hash = (0x9B1 << 40) | (hash(tuple(ct)) & ((1 << 40) - 1))
    return ttnn.generic_op([src, row_ids, lut, pool], prog)


# ---- pone D7: the per-chunk trace guard ------------------------------------------------------------------------------------
class TraceGuard:
    """pone D7 (DS41_P_TRACE_GUARD=1, tests / gates): around each P chunk, the buffers the allocation tracker
    (TT_METAL_TRACE_ALLOC_TRACKING=1, set before ttnn's import) holds against rel7's traces; any buffer the chunk added and
    left alive is a P allocation made after a capture and alive at the next replay (the replay may overwrite it). The
    C++ query ``get_unsafe_tracked_ids`` is read directly: rel7's tt/trace_alloc_diag.py replaces
    TraceAllocationTracker.verify_before_replay with a logger that filters frames to rel7's own model dir, so a check
    through it never sees P's buffers. ``strict``: raise at the first leak (with the allocating ops), else record it."""

    def __init__(self, mesh, trace_ids, strict=True):
        from ttnn._ttnn.operations.trace import get_unsafe_tracked_ids, trace_allocation_tracking_enabled

        assert trace_allocation_tracking_enabled(), "TT_METAL_TRACE_ALLOC_TRACKING=1 must be set before ttnn's import"
        self._q, self.md, self.trace_ids, self.strict = get_unsafe_tracked_ids, mesh, list(trace_ids), bool(strict)
        self._before = None
        self.leaks = []  # [(label, trace id, {buffer id: allocating op})]
        self.checks = 0

    def snapshot(self):
        return {tid: dict(self._q(self.md, tid)) for tid in self.trace_ids}

    def begin(self):
        self._before = self.snapshot()

    def check(self, label):
        import gc

        assert self._before is not None, "TraceGuard.check without begin"
        gc.collect()  # (unreachable tensors in reference cycles are not leaks)
        after = self.snapshot()
        self.checks += 1
        found = []
        try:  # (TT_METAL_TRACE_ALLOC_TRACEBACKS=1: the tracker keeps each tracked buffer's Python allocation stack)
            from ttnn.tools.trace_allocation_tracker import TraceAllocationTracker as _T

            tbs = dict(_T._tracebacks)
        except Exception:  # noqa: BLE001
            tbs = {}
        for tid in self.trace_ids:
            new = {
                k: (v + ("\n  allocated at:\n" + tbs[k][-1500:] if k in tbs else ""))
                for k, v in after[tid].items()
                if k not in self._before[tid]
            }
            if new:
                found.append((label, tid, new))
        self._before = None
        if found:
            self.leaks += found
            if self.strict:
                raise RuntimeError(
                    f"pone trace guard: P left {sum(len(f[2]) for f in found)} tracked buffer(s) alive after {label}: {found}"
                )
        return found


HDR = 16  # (copy_offs: the id table's header words; word 0 = the source start row)


def lat_once() -> bool:
    """PONE_STORE_LAT_ONCE=1 (fix 2, default off; needs a KVCache attached): a latent write converts the chunk's rows to fp8 ONCE (the
    LUT scatter into the replicated view) and fills the pool by a DMA-only raw copy from the view (copy_offs), instead of a second
    conversion."""
    return os.environ.get("PONE_STORE_LAT_ONCE", "0") == "1"


def copy_offs(dst, src, ids_hdr, n, base=0, n_cores=64, g=8, row_b=512, src_stride=1):
    """dst[ids_hdr[HDR + i] + base] = src[ids_hdr[0] + i x src_stride] for i < n (paged_kernels/row_copy_offs.cpp: bytes as they are;
    the source start is device data, so a captured call replays right). ``src_stride`` 0: every row copies the one source row (read
    once a core; put_carries' zero fill). ids_hdr uint32 [1, HDR + n] per device; one program per (n, cores, stride).
    """
    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import KDIR, _acc

    NT = int(ids_hdr.shape[-1])
    assert NT == HDR + int(n), (NT, n)
    n_cores = max(1, min(int(n_cores), int(n)))
    # (> 64 cores: the grid's width, as paged_scatter_rows / scatter_lut lay them out; 8 wide reached row 10 past 80 cores (rf-pstep2
    #  sa_b8_on [M]: PONE_STORE_SCATTER_CORES=120 -> TT_FATAL 'Persistent L1 core 0-10 is outside the worker grid'))
    gx = 8 if n_cores <= 64 else int(dst.device().compute_with_storage_grid_size().x)
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(n_cores)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    total = ((NT * 4 + 63) // 64) * 64 + g * int(row_b)
    cb = ttnn.CBDescriptor(
        total_size=total,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.int32, page_size=total)],
    )
    assert int(src_stride) in (0, 1), src_stride
    ct = [int(n), n_cores, 0, int(row_b), g, HDR, int(src_stride)] + _acc(ids_hdr) + _acc(src) + _acc(dst)
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [i]
    k = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/row_copy_offs.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[ids_hdr.buffer_address(), src.buffer_address(), dst.buffer_address(), int(base)],
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
    prog.custom_program_hash = (0x9B3 << 40) | (hash(tuple(ct)) & ((1 << 40) - 1))
    return ttnn.generic_op([ids_hdr, src, dst], prog)


def copy_multi(dsts, src, ids, W, base=0, n_cores=64, g=8, row_b=1024, sbase=None):
    """dsts[i // W][ids[HDR + N + i] + base] = src[ids[HDR + i]] for i < N = len(dsts) x W (paged_kernels/row_copy_multi.cpp: bytes as
    they are; every row's source and destination are device data). ``dsts``: K tensors of ONE geometry (P's window rings; pad with
    any of them: the padded blocks' ids SKIP). ids uint32 [1, HDR + 2N] per device; one program per (K, W, cores, geometries).
    ``sbase`` (rebuild lever 3): a uint32 [1, 16] device table; every source row is offset by its word 0 (a value per device).
    """
    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import KDIR, _acc

    K, W = len(dsts), int(W)
    N = K * W
    assert K >= 1 and int(ids.shape[-1]) == HDR + 2 * N, (K, W, ids.shape)
    d0 = dsts[0]
    for t in dsts[1:]:
        assert (tuple(t.shape), t.dtype, t.layout) == (tuple(d0.shape), d0.dtype, d0.layout), (t.shape, d0.shape)
    n_cores = max(1, min(int(n_cores), N))
    cores = [ttnn.CoreCoord(i % 8, i // 8) for i in range(n_cores)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    total = (((HDR + 2 * N) * 4 + 63) // 64) * 64 + (64 if sbase is not None else 0) + g * int(row_b)
    cb = ttnn.CBDescriptor(
        total_size=total,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.int32, page_size=total)],
    )
    ct = [N, n_cores, 0, int(row_b), g, HDR, W, K] + _acc(ids) + _acc(src) + _acc(d0)
    ct += [int(sbase is not None)] + _acc(sbase if sbase is not None else ids)  # (SBASE_DEV + its accessor)
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [i]
    k = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/row_copy_multi.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[ids.buffer_address(), src.buffer_address(), int(base)]
        + [t.buffer_address() for t in dsts]
        + ([sbase.buffer_address()] if sbase is not None else []),
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
    prog.custom_program_hash = (0x9B5 << 40) | (hash(tuple(ct)) & ((1 << 40) - 1))
    io, seen = [ids, src] + ([sbase] if sbase is not None else []), set()
    for t in dsts:  # (each destination once; the last io tensor is generic_op's output)
        if t.buffer_address() not in seen:
            seen.add(t.buffer_address())
            io.append(t)
    return ttnn.generic_op(io, prog)


RUNS_MAX = 32  # (copy_runs: runs a dispatch, a fixed count of runtime args)


def runs_table(runs, jmax=RUNS_MAX):
    """copy_runs' device runs table (runs_t): int32 [1, HDR + 4 jmax]: word 0 = the run count, words [HDR + 4 j ..) = (k, s0, d0, n)"""
    runs = [tuple(int(v) for v in r) for r in runs]
    assert len(runs) <= int(jmax), (len(runs), jmax)
    w = torch.zeros(HDR + 4 * int(jmax), dtype=torch.long)
    w[0] = len(runs)
    for j, r in enumerate(runs):
        w[HDR + 4 * j : HDR + 4 * j + 4] = torch.tensor(r)
    return w.reshape(1, -1).to(torch.int32)


def copy_runs(dsts, src, runs, n_cores=64, g=8, row_b=512, jmax=RUNS_MAX, runs_t=None):
    """dsts[k][d0 + i] = src[s0 + i] for i < n, for every run (k, s0, d0, n) of ``runs`` (paged_kernels/row_copy_runs.cpp: bytes as they
    are, contiguous row runs into K destinations of one accessor geometry, the runs as runtime values: EAGER only, e.g. a bind's view
    rebuild). ``dsts``: a fixed-length list (pad with dsts[0]: one program per K); at most ``jmax`` runs a call.
    ``runs_t`` (rebuild lever 1, PONE_STORE_REBUILD_TRACE=1): the runs from that DEVICE table instead (uint32 [1, HDR + 4 jmax],
    runs_table's layout; ``runs`` ignored): the kernel's RUNS_DEV variant, capturable (a replay copies the table's current runs).
    """
    import ttnn
    from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import KDIR, _acc

    K = len(dsts)
    runs = [] if runs_t is not None else [tuple(int(v) for v in r) for r in runs]
    assert K >= 1 and len(runs) <= int(jmax), (K, len(runs), jmax)
    assert all(0 <= r[0] < K and r[3] >= 0 for r in runs), runs
    if runs_t is not None:
        assert int(runs_t.shape[-1]) == HDR + 4 * int(jmax), (tuple(runs_t.shape), jmax)
    acc = _acc(dsts[0])
    assert all(_acc(t) == acc for t in dsts[1:]), "copy_runs: destinations of one accessor geometry"
    n_cores = max(1, int(n_cores))
    cores = [ttnn.CoreCoord(i % 8, i // 8) for i in range(n_cores)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    dev = runs_t is not None
    tab_b = -(-(HDR + 4 * int(jmax)) * 4 // 64) * 64 if dev else 0
    total = tab_b + int(g) * int(row_b)
    cb = ttnn.CBDescriptor(
        total_size=total,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.int32, page_size=total)],
    )
    # (RUNS_DEV after the accessors, then the runs table's accessor (src's as a stand-in when eager))
    ct = [n_cores, 0, int(row_b), int(g), K, int(jmax)] + _acc(src) + acc + [int(dev)] + _acc(runs_t if dev else src)
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [i]
    if dev:
        common = [src.buffer_address(), runs_t.buffer_address()] + [t.buffer_address() for t in dsts]
    else:
        words = [w for r in runs for w in r] + [0] * (4 * (int(jmax) - len(runs)))
        common = [src.buffer_address(), len(runs)] + [t.buffer_address() for t in dsts] + words
    k = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/row_copy_runs.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=common,
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
    prog.custom_program_hash = (0x9B7 << 40) | (hash(tuple(ct)) & ((1 << 40) - 1))
    io, seen = [src] + ([runs_t] if dev else []), set()
    for t in dsts:
        if t.buffer_address() not in seen:
            seen.add(t.buffer_address())
            io.append(t)
    return ttnn.generic_op(io, prog)


# ---- the store ----------------------------------------------------------------------------------------------------------
class PagedPStore(Store):
    """rel7's paged pool + decode key slabs + rings as P's store (write path, ST-1).

    ``d``: rel7's model (tt/dsv41_model.py) or any object with ``pool`` (tt/paged_ops.PagedKVPool), ``U`` (users per mesh
    row), ``md`` (the mesh), ``index_owner`` {kv source layer: DSV41DecodeIndexer with k_cache / k_head / cs / n_head /
    ratio} (empty: no keys written) and optionally ``attns`` {layer: attention with ``ring_slot``} (else the ring slot
    of layer L is L). ``chunk_sizes``: P's chunk sizes S (one id table set each, allocated here: build the store before
    rel7's first trace capture). ``key_fmt``: "fp4" (rel7's key format, the default) or "bf16" (P's key rounded once).
    """

    name = "paged"

    def __init__(self, d, chunk_sizes=(5120,), key_fmt=None, reserve=None):
        super().__init__()
        ttnn = _ttnn()
        self.ttnn, self.d, self.md = ttnn, d, d.md
        self.pool = d.pool
        self.U = int(d.U)
        self.rows, self.cols = (int(v) for v in tuple(self.md.shape))
        self.key_fmt = key_fmt or os.environ.get("PONE_STORE_KEYS", "fp4")
        assert self.key_fmt in ("fp4", "bf16"), self.key_fmt
        self.reserve = int(os.environ.get("PONE_STORE_RESERVE", "128") if reserve is None else reserve)
        self.owners = {int(L): ix for L, ix in dict(getattr(d, "index_owner", {}) or {}).items()}
        shape_of = {}
        for L, ix in self.owners.items():
            assert (
                ix.k_cache.dtype == ttnn.bfloat8_b
            ), f"layer {L}: key slab {ix.k_cache.dtype}, the raw copy needs bfloat8_b"
            assert int(ix.ratio) == SRC_RATIO[L], (L, ix.ratio)
            # (the owners of one ratio share one id table set: same slab layout)
            lay = (bool(ix.cs), tuple(int(v) for v in ix.k_cache.shape), int(getattr(ix, "n_head", 0) or 0))
            assert shape_of.setdefault(int(ix.ratio), lay) == lay, (L, lay, shape_of[int(ix.ratio)])
        self.sizes = tuple(sorted({int(s) for s in chunk_sizes}))
        self._ids = {}  # (kind, ratio, S) -> persistent uint32 [1, N] per chip
        self._cur = {}  # (kind, ratio, S) -> the (user, lo, hi) its content is for
        self._plans = {}  # (ratio, S) -> ((user, lo, hi), key_plan)
        self._sig = None  # (lo, the chunk's write plan signature): trace_plan
        self._pages = None
        self._emb = {}  # n -> static column-sharded deinterleave ids
        for S in self.sizes:
            for r in (1, 2):
                assert S % (r * 32) == 0, (S, r)
                n = S // r
                self._ids[("lat", r, S)] = self._alloc(n)
                self._ids[("latx", r, S)] = self._alloc(HDR + n)  # (PONE_STORE_LAT_ONCE: [src0 | 15 x 0 | pool rows])
                cs, nat = self._key_pages(r, n)
                if cs:
                    self._ids[("kcs", r, S)] = self._alloc(cs)
                    if n not in self._emb:
                        self._emb[n] = self._upload(deinterleave_ids(n, self.cols), dims=(None, 1))
                if nat:
                    self._ids[("knat", r, S)] = self._alloc(nat)
        R = int(self.pool.ring_rows)
        self._ids[("ring", 0, 0)] = self._alloc(WINDOW)
        self._ids[("ringz", 0, 0)] = self._alloc(R)
        # (the carry hand-off's source buffer: P copies a layer's snapshot rows here, store_api.snapshot_carry; persistent,
        # made before any capture)
        # (the final carry's select ids, store_api.select_carry: persistent, made before any capture; h2d when they change)
        self._sel = self._alloc(WINDOW)
        self._sel_cur = None
        self.key_cache = None  # (PONE_KEYVIEW=cache: attach_key_cache)
        self.kv_cache = None  # (D1 (a): attach_kv_cache)
        # (ST2-P3: attach_key_block; several P sizes (perf-trace 22:35Z: the 1024 lane beside the 5120 one): one BlockKeyCache a
        # chunk grid in key_blocks, key_block = the bound request's size's)
        self.key_block, self.key_blocks = None, {}
        self.ring_loader = None  # (ST-3: attach_ring_loader)
        # (PONE_STORE_VIEW_PREFIX: the binding's keys / src, its views' contents, the chunk whose writes are not yet committed)
        self._vkeys, self._vsrc, self._vcont, self._vpend = None, None, [], None
        self._vlin, self._blin = (
            OrderedDict(),
            None,
        )  # (DSV41_PH_VLIN: rid -> (src, h) of its bind; this binding's chain)
        self._rb_iter, self._rb_done = (
            None,
            lambda: None,
        )  # (rebuild lever 4: a deferred rebuild's pieces, its completion)
        self.switch_halos = None  # (exact user switches: attach_switch_halos)
        self.carry_layers, self.carry_all, self._zrow = None, None, None  # (PONE_STORE_CARRY_BATCH: attach_carry_batch)
        self.load_nl = None  # (PONE_STORE_LOAD_BATCH: attach_load_batch)
        self.scalars = None  # (perf-trace's chunk scalar table: attach_scalars)
        self.carry_buf = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, WINDOW, 512]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.md, ttnn.DRAM_MEMORY_CONFIG
        )
        self._zeros = ttnn.zeros(
            [1, 1, R, 512],
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._lut = (
            None  # (PONE_STORE_LAT_KERNEL=lut: the 32 KiB conversion table, persistent, made before any capture)
        )
        if self.pool.pool.dtype == ttnn.fp8_e4m3:
            self._lut = ttnn.from_torch(
                fp8_lut15().reshape(1, -1),
                device=self.md,
                dtype=ttnn.uint8,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
            )
        self.stats.update(
            h2d=0,
            key_skipped=0,
            host_ms_chunk=0.0,
            host_ms_latents=0.0,
            host_ms_keys=0.0,
            host_ms_carry=0.0,
            host_ms_bind_pages=0.0,
            host_ms_bind_table=0.0,
            host_ms_bind_rebuild=0.0,
            host_ms_rebuild_kv=0.0,
            host_ms_rebuild_keys=0.0,
            host_ms_rebuild_keycache=0.0,
        )

    # ---- device helpers
    def _key_pages(self, r, n):
        """(tile pages of the column-sharded copy, of the natural copy) a chunk of n rows of ratio r needs (0: none)."""
        cs = nat = 0
        for L, ix in self.owners.items():
            if int(ix.ratio) != r:
                continue
            if ix.cs:
                cs = n // self.cols // 32 * TILES_W
                if ix.k_head is not None:
                    nat = n // 32 * TILES_W
            else:
                nat = n // 32 * TILES_W
        return cs, nat

    def _scatter_cores(self):
        """PONE_STORE_SCATTER_CORES: a count, or "max" = the compute grid (paged_scatter_rows lays > 64 cores out over its width)"""
        v = os.environ.get("PONE_STORE_SCATTER_CORES", "64")
        if v == "max":
            g = self.md.compute_with_storage_grid_size()
            return int(g.x) * int(g.y)
        return int(v)

    def _alloc(self, n):
        ttnn = self.ttnn
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, int(n)]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, self.md, ttnn.DRAM_MEMORY_CONFIG
        )

    def _host(self, ids, dims):
        ttnn = self.ttnn
        return ttnn.from_torch(
            ids.to(torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.md, dims=dims, mesh_shape=(self.rows, self.cols)),
        )

    def _host_rep(self, ids):
        """the same ids on every chip (a host tensor replicated to the mesh): lever 1's per-piece tables, where only the user's mesh
        row's result is ever copied (the other rows' gathers read valid rows of their own pool / slabs and are dropped)
        """
        ttnn = self.ttnn
        return ttnn.from_torch(
            ids.to(torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
        )

    def _upload(self, ids, dims):
        ttnn = self.ttnn
        return ttnn.to_device(self._host(ids, dims), self.md, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _refresh(self, key, make, tag):
        """h2d the user's row of ids (``make()``) into the persistent table ``key`` (other mesh rows SKIP), unless it
        holds ``tag`` already."""
        if self._cur.get(key) == tag:
            return self._ids[key]
        b = self._bound()
        host = self._host(mesh_rows_ids(make(), self.rows, b.row), dims=(0, None))
        self.ttnn.copy_host_to_device_tensor(host, self._ids[key])
        self._cur[key] = tag
        self.stats["h2d"] += 1
        return self._ids[key]

    def _free(self, ts, keep):
        """Free each distinct buffer of ``ts`` once, never one of ``keep`` (the caller's tensors)."""
        seen = {t.buffer_address() for t in keep if t is not None and t.is_allocated()}
        for t in ts:
            if t is None or not t.is_allocated():
                continue
            a = t.buffer_address()
            if a in seen:
                continue
            seen.add(a)
            self.ttnn.deallocate(t)

    # ---- protocol
    def bind(
        self,
        user,
        row=None,
        write_from=0,
        total=0,
        in_zone=False,
        tag=None,
        size=None,
        keys=None,
        src=None,
        defer_rebuild=False,
    ):
        """Admit / grow the user's pages to ``total`` + ``reserve`` tokens and upload the page table (once a request,
        before P writes; rel7's decode reads the same table). ``size``: the request's P chunk grid (5120, 1024: P_SIZES lanes); with
        BlockKeyCaches of several grids attached it picks the request's (its appends, its rebuild at h, key_block_view): a request runs
        one size (M1); required then. ``keys`` / ``src`` (PONE_STORE_VIEW_PREFIX, wire 12-03): the request's key tokens (int64 [total]:
        prefix and new suffix, image spans as APC key tokens) and the request whose pool rows its [0, write_from) bytes are (an APC
        hit: the entry's creator; an unpark / a cold request: its own rid); a resume then rebuilds each view past the prefix it keeps.
        ``defer_rebuild`` (rebuild lever 4; needs PONE_STORE_REBUILD_TRACE=1 + REBUILD_BATCH and both views' traces): the rebuild at
        h is only planned here; the caller enqueues it a piece at a time with rebuild_step (between D's replays), and the store's
        first chunk() (or finish()) drains whatever is left before P reads the views.
        """
        t0 = time.perf_counter()
        user = int(user)
        row = user // self.U if row is None else int(row)
        assert (
            row == user // self.U
        ), f"ST-1 (spread mode): P writes the user's own mesh row ({user // self.U}), not {row}"
        b = super().bind(user, row, write_from, total, in_zone, tag)
        try:
            self._select_key_block(size)
            self._bind_views(keys, src, tag, int(write_from))
        except BaseException:
            Store.finish(self)
            raise
        if (
            int(write_from) == 0 and self.switch_halos is not None
        ):  # (a fresh request: the user's old switch halos are not its own)
            self.switch_halos.drop(user)
        r, k = self.pool.user_key(user)
        if k in self.pool.allocs[r].pages:
            self.pool.grow(user, int(total), self.reserve)
        else:
            self.pool.admit(user, int(total), self.reserve)
        t1 = time.perf_counter()
        self.pool.sync_page_table()
        t2 = time.perf_counter()
        self._pages = user_page_row(self.pool, user)
        self._cur, self._plans = {}, {}  # (the id tables hold another request's rows)
        self._sig = None
        if int(write_from) > 0:  # (a resume at h: the views of [0, h) rebuilt from the store before P's first chunk)
            try:
                self.rebuild_views(int(write_from), defer=bool(defer_rebuild))
            except BaseException:  # (dry run 9bb990f18f3: a failed rebuild left the store bound; the next bind failed)
                self.finish()
                raise
        t3 = time.perf_counter()
        # (the request's bind host time, reported by finish: pages, the page table upload, the rebuild at h)
        self.stats["host_ms_bind_pages"] = 1e3 * (t1 - t0)
        self.stats["host_ms_bind_table"] = 1e3 * (t2 - t1)
        self.stats["host_ms_bind_rebuild"] = 1e3 * (t3 - t2)
        return b

    def _bind_views(self, keys, src, tag, write_from):
        """PONE_STORE_VIEW_PREFIX bookkeeping at bind: the binding's keys / src; a fresh request (write_from 0) owns the views' content
        from 0. Off: nothing is tracked (every content None, so a later switch-on never trusts an untracked view)."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_views import ViewContent, view_prefix_mode

        self._vpend, self._vcont = None, []
        self._vkeys = None if keys is None else torch.as_tensor(keys, dtype=torch.int64).reshape(-1)
        self._vsrc = src
        self._blin = None
        from models.demos.blackhole.deepseek_v41_flash.tt.p_views import vlin_on

        if vlin_on() and src is not None:
            if write_from > 0 and tag is not None and src != tag:
                self._vlin[tag] = (src, int(write_from))
                self._vlin.move_to_end(tag)
                while len(self._vlin) > 4096:
                    self._vlin.popitem(last=False)
            self._blin = ((src, 1 << 62),) + self._chain(src, 1 << 62)
        mode = view_prefix_mode()
        if self._vkeys is not None:
            assert int(self._vkeys.shape[0]) >= write_from, (int(self._vkeys.shape[0]), write_from)
        for v in self._prefix_views():
            if mode is None:
                v.content = None
            elif write_from == 0:
                v.content = None if self._vkeys is None else ViewContent(self._vkeys, 0, tag)
                if v.content is not None:
                    self._vcont.append(v.content)

    def _chain(self, rid, cap):
        """(DSV41_PH_VLIN) rid's recorded ancestors: ((parent, p), ...), p = the rows [0, p) rid shares with that parent along the chain"""
        out, seen = [], set()
        while rid is not None and rid not in seen and len(out) < 32:
            seen.add(rid)
            e = self._vlin.get(rid)
            if e is None:
                break
            rid, cap = e[0], min(int(cap), int(e[1]))
            out.append((rid, cap))
        return tuple(out)

    def _content(self, h):
        """the views' content after this binding's rebuild to h (+ its chain under DSV41_PH_VLIN)"""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_views import ViewContent

        tag = self._bound().tag
        lin = self._chain(tag, 1 << 62) if self._blin is not None else ()
        return ViewContent(self._vkeys, h, tag, lin)

    def _prefix_views(self):
        """the views a request's chunks write (the bound size's block cache only)"""
        return [v for v in (self.kv_cache, self.key_block) if v is not None]

    def _commit_views(self):
        """the previous chunk of this binding ran (its writes were enqueued, traced or not): its contents now hold up to its end"""
        p, self._vpend = self._vpend, None
        if p is None:
            return
        lo, hi = p
        for c in self._vcont:
            if lo <= c.end:
                c.end = max(c.end, min(int(hi), int(c.keys.shape[0])))

    def abort(self):
        """finish() for a request whose last chunk failed: that chunk is not committed to the views' contents; a deferred rebuild still
        pending is dropped (its views' contents stay void)"""
        self._vpend = None
        self._rb_iter, self._rb_done = None, lambda: None
        return self.finish()

    def warm_rebuild_traces(self, ag_tp_out=None, ag_sp_out=None, capture=False):
        """lever 1 for every attached view in one call (coordinator 12-04: the per-size key caches, e.g. the 1024 lane's, follow the
        late-capture path too): each view's rebuild pieces warmed (persistent buffers + every program, before rel7's first capture) with
        ``capture`` (default False: capture_rebuild_traces() after rel7's last capture) - the KV cache and EVERY attached block key cache
        (the bound one and the per-size ones). ``ag_tp_out`` / ``ag_sp_out``: P's gathers with out=, set on a view that has none yet.
        Views already warmed are skipped (a key cache warms only its missing groups). -> views warmed"""
        n = 0
        kv = self.kv_cache
        if kv is not None and hasattr(kv, "warm_rebuild_trace") and getattr(kv, "_tr", None) is None:
            if getattr(kv, "_bcast_out", None) is None and ag_sp_out is not None:
                kv.set_broadcast_out(ag_sp_out)
            kv.warm_rebuild_trace(capture=capture)
            n += 1
        seen = set()
        for v in [self.key_block, *self.key_blocks.values()]:
            if v is None or id(v) in seen or not hasattr(v, "warm_rebuild_trace"):
                continue
            seen.add(id(v))
            if getattr(v, "_g_tp_out", None) is None and ag_tp_out is not None and ag_sp_out is not None:
                v.set_gathers_out(ag_tp_out, ag_sp_out)
            k0 = len(v._trs)
            v.warm_rebuild_trace(capture=capture)
            n += int(len(v._trs) > k0 or (capture and k0 > 0))
        return n

    def capture_rebuild_traces(self):
        """lever 1 in the served boot (coordinator 12-04, g4e trackgate F-S10): the attached views' rebuild pieces, warmed with
        warm_rebuild_trace(capture=False) before rel7's first capture, captured NOW: call once after rel7's LAST capture (with P's chunk
        captures), so no program is built after them. Every attached view: the KV cache, the bound block key cache and the per-size
        ones. -> captures made"""
        vs = [self.kv_cache, self.key_block, *self.key_blocks.values()]
        seen, n = set(), 0
        for v in vs:
            if v is not None and id(v) not in seen and hasattr(v, "capture_rebuild_trace"):
                seen.add(id(v))
                n += v.capture_rebuild_trace()
        return n

    def rebuild_step(self, n=1):
        """lever 4: enqueue up to ``n`` more pieces of a deferred rebuild (bind(defer_rebuild=True)); -> True while pieces remain"""
        it = self._rb_iter
        if it is None:
            return False
        for _ in range(int(n)):
            if next(it, None) is None:
                self._rb_done()
                return False
        return True

    def rebuild_pending(self):
        return self._rb_iter is not None

    def _rb_drain(self, where):
        if self._rb_iter is not None:
            self.stats[f"rebuild_drained_in_{where}"] = self.stats.get(f"rebuild_drained_in_{where}", 0) + 1
            while self.rebuild_step(64):
                pass

    def rebuild_views(self, h, defer=False):
        """D1 (a) at bind (an APC resume at h / a user switch): every attached view rebuilt for entries [0, h / r) from rel7's state
        (KVCache from the pool, BlockKeyCache from the key slabs; KeyCache, the natural-order test view, by its load); each in fixed-
        shape pieces, eager (outside P's chunk traces), its programs warmed before rel7's capture (warm_rebuild)."""
        from models.demos.blackhole.deepseek_v41_flash.tt.p_views import rebuild_batch_on, view_prefix_mode

        mode = view_prefix_mode()
        # (PONE_STORE_VIEW_PREFIX: each view's kept prefix (positions); its content is void until its rebuild is done)
        m = {}
        for v in self._prefix_views():
            c = getattr(v, "content", None)
            v.content = None
            k = 0 if c is None else c.prefix(self._vkeys, h, self._vsrc, mode, lin=self._blin)
            m[id(v)] = k // v.prefix_unit() * v.prefix_unit() if k else 0
        if defer:
            from models.demos.blackhole.deepseek_v41_flash.tt.p_views import rebuild_trace_on

            views = [v for v in (self.kv_cache, self.key_block) if v is not None]
            traced = (
                rebuild_trace_on()
                and rebuild_batch_on()
                and all(getattr(v, "_tr", None) or getattr(v, "_trs", None) for v in views)
            )
            assert (
                traced
            ), "bind(defer_rebuild=True): needs PONE_STORE_REBUILD_TRACE=1 + PONE_STORE_REBUILD_BATCH=1 and both views' traces"
            assert (
                self.key_cache is None
            ), "bind(defer_rebuild=True): the natural-order KeyCache (a test view) is not deferred"
            self.stats["rebuild_kv_from"] = m.get(id(self.kv_cache), 0) if self.kv_cache is not None else 0
            self.stats["rebuild_keys_from"] = m.get(id(self.key_block), 0) if self.key_block is not None else 0

            def plan():
                for v, key in ((self.kv_cache, "rebuild_kv_pieces"), (self.key_block, "rebuild_key_pieces")):
                    if v is None or m.get(id(v), 0) >= h:
                        continue
                    for _ in v.rebuild_iter(h, m.get(id(v), 0)):
                        self.stats[key] = self.stats.get(key, 0) + 1
                        yield True

            def done():
                self._rb_iter, self._rb_done = None, lambda: None
                self.stats["rebuild_h"] = int(h)
                if (
                    mode is not None and self._vkeys is not None
                ):  # (complete: the views hold this binding's rows of [0, h))
                    for v in self._prefix_views():
                        v.content = self._content(h)
                        self._vcont.append(v.content)
                self.stats["rebuilds"] = self.stats.get("rebuilds", 0) + 1

            self._rb_iter, self._rb_done = plan(), done
            self.stats["rebuild_deferred"] = 1
            return
        t0 = time.perf_counter()
        if self.kv_cache is not None:
            s = m.get(id(self.kv_cache), 0)
            kw = {"start": s} if s else {}  # (a full rebuild calls the views as before)
            self.stats["rebuild_kv_from"] = s
            if s >= h:
                pass
            elif rebuild_batch_on():  # (PONE_STORE_REBUILD_BATCH: every source packed into shared pieces)
                self.stats["rebuild_kv_pieces"] = self.kv_cache.rebuild_all(h, **kw)
            else:
                for L in sorted(self.kv_cache.buf):
                    self.kv_cache.rebuild(L, h, **kw)
        t1 = time.perf_counter()
        if self.key_block is not None:
            s = m.get(id(self.key_block), 0)
            kw = {"start": s} if s else {}
            self.stats["rebuild_keys_from"] = s
            if s >= h:
                pass
            elif rebuild_batch_on():  # (the owners of a ratio together, pieces sized to what is left)
                self.stats["rebuild_key_pieces"] = self.key_block.rebuild_all(h, **kw)
            else:
                for L in sorted(self.key_block.buf):
                    self.key_block.rebuild(L, h, **kw)
        t2 = time.perf_counter()
        self.stats["rebuild_h"] = int(h)
        if mode is not None and self._vkeys is not None:  # (rebuilt: the views hold this binding's pool rows of [0, h))
            for v in self._prefix_views():
                v.content = self._content(h)
                self._vcont.append(v.content)
        if self.key_cache is not None:
            for L in sorted(self.key_cache.buf):
                self.key_cache.load(L)
        t3 = time.perf_counter()
        # (host time a kind: the KV views, the block key caches, the natural test key view)
        self.stats["host_ms_rebuild_kv"] = 1e3 * (t1 - t0)
        self.stats["host_ms_rebuild_keys"] = 1e3 * (t2 - t1)
        self.stats["host_ms_rebuild_keycache"] = 1e3 * (t3 - t2)
        self.stats["rebuilds"] = self.stats.get("rebuilds", 0) + 1

    def resume_ok(self):
        """Can P start a request at h > 0 from this store (an APC hit)? The store's side: both read views attached with their mesh
        gathers set (rebuild at bind). P's side still needs ST-3 (the window carry at h from rel7's rings) and the tail's carried
        compressor state: until those land this answers True only under PONE_STORE_RESUME=1 (apc's G1 experiments)."""
        # (several P sizes: every grid's cache; resume_ok is asked before the request's bind)
        kbs = list(self.key_blocks.values()) or [self.key_block]
        ready = (
            self.kv_cache is not None
            and self.key_block is not None
            and getattr(self.kv_cache, "_bcast", None) is not None
            and all(getattr(kb, "_g_sp", None) is not None for kb in kbs)
        )
        return bool(ready and os.environ.get("PONE_STORE_RESUME", "0") == "1")

    def _chunk_body(self, lo, hi, chunk_size):
        """Host, before the chunk runs: its id tables (one h2d each; the writes find them current)."""
        self._rb_drain("chunk")  # (lever 4: P never reads a view a deferred rebuild has not finished)
        Store.chunk(self, lo, hi, chunk_size)
        self._commit_views()  # (PONE_STORE_VIEW_PREFIX: the previous chunk ran; this one is committed at the next chunk / finish)
        if self._vcont:
            self._vpend = (int(lo), int(hi))
        S = int(chunk_size)
        assert S in self.sizes, f"chunk size {S} has no id tables (store built for {self.sizes})"
        kb_s = int(self.key_block.S) if len(self.key_blocks) > 1 else S
        assert S == kb_s, f"a chunk of {S} under the BlockKeyCache of grid {kb_s}: bind(size=) the request's size"
        sig = [S]
        for r in (2, 1):
            self._lat_ids(r, S, lo, hi)
            sig.append((r, self._tabs_sig(self._key_ids(r, S, lo, hi))))
            if (
                lat_once()
            ):  # (store 12-03, coordinator: LAT_ONCE's table made current here too, so a later flip of that switch
                # cannot upload inside a capture; write_latents then finds it current)
                self._latx_ids(r, S, lo, hi)
        # pone wire hunk (pb2): the views' append id tables made current here too (inside P's chunk-trace capture an h2d is
        # fatal, and a replay never runs append); their appends only read them
        for v in (self.kv_cache, self.key_block):
            if v is not None:
                v.prepare(lo, hi, S)
        # (perf-trace §11: the attached views and LAT_ONCE in the plan; a view append under IDS_DATA=0 takes the chunk's start as a
        # host base offset, which a capture would bake: not traceable)
        views = tuple(getattr(self, v, None) is not None for v in ("kv_cache", "key_cache", "key_block"))
        ids_data = os.environ.get("PONE_STORE_IDS_DATA", "0") == "1"
        baked = any(x is False for _, x in sig[1:]) or (any(views) and not ids_data)
        sig.append(("views", views, bool(lat_once())))
        self._sig = None if baked else (int(lo), tuple(sig))

    @staticmethod
    def _tabs_sig(tabs):
        """The structure of one ratio's key write (which copies run, into which slab), or False when a copy's base offset
        is a host value (PONE_STORE_KEY_IDS=static: a capture would bake this chunk's position)."""
        if tabs is None:
            return None
        if any(tabs[k] is not None and int(tabs[k][1]) != 0 for k in ("cs", "nat")):
            return False
        return (
            tabs["cs"] is not None,
            tabs["nat"] is not None,
            tabs["target_nat"] if tabs["nat"] is not None else None,
        )

    def trace_plan(self, start=None):
        """pone perf-trace (relpf/pone/audit_trace.md §11): the current chunk's write plan (after ``chunk``) as a hashable
        signature P's chunk trace key carries, so no replay crosses a plan change (wire g3e: without PONE_STORE_IDS_DATA=1 a
        chunk past the head slab issues no head write, a replay of a head chunk's trace does). None: a copy takes a host
        base offset (static key ids: a capture would bake it), or ``chunk`` did not run for ``start`` (its tables are not
        current); the chunk then runs eager. Every other per-chunk input of the writes is device data (id tables, h2d in
        ``chunk``)."""
        if self.binding is None or self._sig is None or (start is not None and int(start) != self._sig[0]):
            return None
        return self._sig[1]

    def _latx_ids(self, r, S, lo, hi):
        """PONE_STORE_LAT_ONCE: the persistent [1, HDR + n] table of copy_offs: header word 0 = the chunk's first entry e0 (the view
        row the copy starts at, on every mesh row), then the pool row of every entry (the user's mesh row; SKIP elsewhere).
        """
        b = self._bound()
        n = S // r
        e0 = int(lo) // r
        nv = int(hi) // r - e0

        def make():
            per = mesh_rows_ids(pool_row_ids(self._pages, r, e0, n, nv), self.rows, b.row)
            hdr = torch.zeros(self.rows, HDR, dtype=torch.int32)
            hdr[:, 0] = e0
            return torch.cat([hdr, per], dim=1)

        key, tag = ("latx", r, S), (b.user, int(lo), int(hi))
        if self._cur.get(key) != tag:
            self.ttnn.copy_host_to_device_tensor(self._host(make(), dims=(0, None)), self._ids[key])
            self._cur[key] = tag
            self.stats["h2d"] += 1
        return self._ids[key]

    def _lat_ids(self, r, S, lo, hi):
        b = self._bound()
        n = S // r
        e0 = int(lo) // r
        nv = int(hi) // r - e0
        return self._refresh(("lat", r, S), lambda: pool_row_ids(self._pages, r, e0, n, nv), (b.user, int(lo), int(hi)))

    def _key_ids(self, r, S, lo, hi):
        """{"cs": table or None, "nat": table or None, "target_nat": slab name} for the owners of ratio r."""
        b = self._bound()
        n = S // r
        e0 = int(lo) // r
        nv = int(hi) // r - e0
        owners = [ix for ix in self.owners.values() if int(ix.ratio) == r]
        if not owners:
            return None
        tag = (b.user, int(lo), int(hi))
        plan = self._plans.get((r, S))
        if plan is None or plan[0] != tag:  # (host math once a chunk and ratio; the owners of a ratio share it)
            kp = key_plan(
                owners[0],
                b.user % self.U,
                e0,
                n,
                nv,
                self.cols,
                static=self._key_ids_static(),
                fixed_ops=os.environ.get("PONE_STORE_IDS_DATA", "0") == "1",
            )
            plan = self._plans[(r, S)] = (tag, kp)
        plan = plan[1]
        out = {"target_nat": plan["target_nat"]}
        for name, kind in (("cs", "kcs"), ("nat", "knat")):
            if plan[name] is None:
                out[name] = None
                continue
            ids, base = plan[name]
            # a static list is the same for every chunk of the mesh row: uploaded once (bind / a switch back from exact ids)
            t = ("static", b.row) if base or self._is_static(ids) else tag
            out[name] = (self._refresh((kind, r, S), lambda ids=ids: ids, t), base)
        return out

    @staticmethod
    def _key_ids_static():
        # (PONE_STORE_IDS_DATA=1, trace-ready: exact key ids as data, base 0; KC-1's static ids put the start in a runtime arg)
        if os.environ.get("PONE_STORE_IDS_DATA", "0") == "1":
            return False
        return os.environ.get("PONE_STORE_KEY_IDS", "static") == "static"

    @staticmethod
    def _is_static(ids):
        v = ids.reshape(-1)
        return bool(torch.equal(v, torch.arange(v.numel(), dtype=v.dtype)))

    @staticmethod
    def _skip(kind):
        """PONE_STORE_SKIP=keys|latents (TIMING ONLY, never a serving setting: the store then misses that half): the cost split"""
        return kind in os.environ.get("PONE_STORE_SKIP", "").split(",")

    def _write_latents_body(self, layer, rows_dev, lo, hi):
        from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import paged_scatter_rows

        if self._skip("latents"):
            return
        b = self._bound()
        r = SRC_RATIO[int(layer)]
        n = int(rows_dev.shape[-2])
        assert int(lo) >= b.write_from and int(hi) <= b.total, (lo, hi, b)
        assert int(rows_dev.shape[-1]) == 512, rows_dev.shape
        if lat_once() and self.kv_cache is not None and self._lut is not None:
            # (fix 2: ONE conversion, the LUT scatter into the replicated view (every chip, e0 .. e0 + n), then the pool from the
            # view by a DMA-only copy whose source start is device data (copy_offs: trace-safe); the same bytes as the scatter)
            self.kv_cache.append(int(layer), rows_dev, int(lo) // r)
            hdr = self._latx_ids(r, n * r, lo, hi)
            copy_offs(
                self.pool.pool,
                self.kv_cache.view(int(layer)),
                hdr,
                n,
                base=SRC_OFF[int(layer)],
                n_cores=self._scatter_cores(),
            )
            self.stats["latent_writes"] += 1
            return
        ids = self._lat_ids(r, n * r, lo, hi)
        cast = os.environ.get("PONE_STORE_LAT_CAST", "off")
        if cast != "off" and self.pool.pool.dtype == self.ttnn.fp8_e4m3:
            # PONE_STORE_LAT_CAST=rm: bf16 -> fp8 e4m3 on the compute cores (ttnn.typecast on the rows as they are; FP8_E4M3
            # exists only ROW_MAJOR [M .32], "tile" raises), then rel7's DMA-only raw row copy (512 B rows) through the same ids.
            # Only valid where the cast is bit-exact with rel7's conversion (tests/test_p_store_fp8_micro.py decides).
            from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw

            ttnn, tmp = self.ttnn, []
            if cast == "rm":
                y = ttnn.typecast(rows_dev, ttnn.fp8_e4m3)
            else:
                t = ttnn.to_layout(rows_dev, ttnn.TILE_LAYOUT)
                f = ttnn.typecast(t, ttnn.fp8_e4m3)
                y = ttnn.to_layout(f, ttnn.ROW_MAJOR_LAYOUT)
                tmp += [t, f]
            tmp.append(y)
            row_copy_raw(self.pool.pool, y, ids, n, base_offset=SRC_OFF[int(layer)])
            self._free(tmp, keep=(rows_dev,))
        elif self._lut is not None and os.environ.get("PONE_STORE_LAT_KERNEL", "stock") == "lut":
            scatter_lut(
                self.pool.pool, rows_dev, ids, self._lut, n_cores=self._scatter_cores(), base_offset=SRC_OFF[int(layer)]
            )
        else:
            # (the fp8 conversion runs on scalar RISC code, ~6 us a row a core (paged_ops): PONE_STORE_SCATTER_CORES, default 64,
            #  spreads a chunk's 5120 / 2560 rows; DSV41_PF_SCATTER_CORES, when set, still overrides it inside paged_scatter_rows)
            paged_scatter_rows(
                self.pool.pool, rows_dev, ids, n_cores=self._scatter_cores(), base_offset=SRC_OFF[int(layer)]
            )
        if self.kv_cache is not None:  # (D1 (a): the replicated view, appended in the same pass, p_views.KVCache)
            self.kv_cache.append(int(layer), rows_dev, int(lo) // r)
        self.stats["latent_writes"] += 1

    def _write_keys_body(self, layer, keys_dev, lo, hi):
        if self._skip("keys"):
            return
        b = self._bound()
        ix = self.owners.get(int(layer))
        if ix is None:  # (no decode key slab for this source: the indexer is off)
            self.stats["key_skipped"] += 1
            return
        r = SRC_RATIO[int(layer)]
        n = int(keys_dev.shape[-2])
        assert int(keys_dev.shape[-1]) == KEY_DIM and int(lo) >= b.write_from, (keys_dev.shape, lo, b)
        # (the key views appended in the same pass: PONE_KEYVIEW=cache's natural KeyCache, ST2-P3's BlockKeyCache)
        kc, kb = self.key_cache, self.key_block
        e0, nv = int(lo) // r, int(hi) // r - int(lo) // r

        def app(t):
            if kc is not None:
                kc.append(int(layer), t, e0)
            if kb is not None:
                kb.append(int(layer), t, e0, nv)

        self._key_ops(ix, keys_dev, n, self._key_ids(r, n * r, lo, hi), append=app if (kc or kb) is not None else None)
        self.stats["key_writes"] += 1

    def select_ids(self, sel):
        """The persistent select id table (uint32 [1, 128], every chip the same: the ring gather is replicated) holding ``sel``
        (int64 [128], store_api.ring_select_ids): h2d only when it changes. -> the device table."""
        key = tuple(int(v) for v in sel)
        if key != self._sel_cur:
            host = self._host(sel.reshape(1, -1).expand(self.rows, -1).contiguous(), dims=(0, None))
            self.ttnn.copy_host_to_device_tensor(host, self._sel)
            self._sel_cur = key
            self.stats["h2d"] += 1
        return self._sel

    def attach_scalars(self, table):
        """perf-trace's chunk scalar table (uint32 [1, 64] on the device, allocated by P's load before rel7's capture): the store's
        kernels will read their per-chunk values from words 32-63 (``scalar_words``) once perf-trace's ``pone_word`` header lands.
        """
        self.scalars = table

    def scalar_words(self, lo, hi, chunk_size):
        """The store's 32 words (table words 32-63) for the bound request's chunk [lo, hi) of ``chunk_size``: host only (perf-trace
        merges them into its one h2d a chunk). word - 32:
          0-3    KVView entries n of source SRC_ORDER[i]: hi // r (the entries complete by the chunk's end)
          4-7    key entries of that source (0: no index owner)
          8-15   (cs, nat) key write base of that source's owner: KC-1's base_offset (tile pages) when the static ids apply,
                 SKIP_U32 when the chunk needs exact ids (a chunk at the slab / head end) or the slab is not written
          16-17  KeyCache append base, ratio 2 / ratio 1: (lo / r) / 32 x 4 tile pages
          18-19  the local user, the mesh row;  20-31  0 (reserved)"""
        b = self._bound()
        lo, hi, S = int(lo), int(hi), int(chunk_size)
        w = [0] * 32
        for i, L in enumerate(SRC_ORDER):
            r = SRC_RATIO[L]
            w[i] = hi // r
            ix = self.owners.get(L)
            if ix is None:
                w[8 + 2 * i] = w[9 + 2 * i] = SKIP_U32
                continue
            w[4 + i] = hi // r
            e0 = lo // r
            kp = key_plan(ix, b.user % self.U, e0, S // r, hi // r - e0, self.cols, static=True)
            for j, name in enumerate(("cs", "nat")):
                v = kp[name]
                w[8 + 2 * i + j] = int(v[1]) if v is not None and self._is_static(v[0]) else SKIP_U32
        for j, r in enumerate((2, 1)):
            w[16 + j] = (lo // r) // 32 * TILES_W
        w[18], w[19] = b.user % self.U, int(b.row)
        return w

    def attach_kv_cache(self, kc):
        """p_views.KVCache (D1 (a)): every latent write also appends the chunk's rows to the source's replicated fp8 view.
        None: off."""
        self.kv_cache = kc

    def kv_view(self, layer, lo=0, hi=None):
        """The KV source ``layer``'s replicated natural-order fp8 view (entries [0, n) current: P's attention reads rows < n by
        its top-k ids). TODO(D1 rebuild): a resume needs KVCache.rebuild first."""
        assert self.kv_cache is not None, "kv_view: no KVCache attached (attach_kv_cache)"
        return self.kv_cache.view(int(layer))

    def key_view(self, layer, lo=0, hi=None):
        """The index owner ``layer``'s natural-order bfp8 key view (KeyCache)."""
        assert self.key_cache is not None, "key_view: no KeyCache attached (attach_key_cache)"
        return self.key_cache.view(int(layer))

    def attach_switch_halos(self, sh):
        """p_views.SwitchHalos (PONE_STORE_SWITCH_HALO=1): every put_carry also keeps the bf16 rows per user, and a resume of that user at
        that point loads P's window from them (store_api.load_window_carry). None: off."""
        self.switch_halos = sh
        self._wire_carry_batch()
        self._wire_load_batch()

    def attach_load_batch(self, nl):
        """PONE_STORE_LOAD_BATCH=1 (store_api.load_window_carry): a resume's carry loads ``nl`` layers a dispatch set (the ring loader:
        one exact gather + one mesh gather + one copy_multi a set; the switch halos: one copy_multi a set). The buffers are allocated
        by the attached loader / halos (whichever is attached, now or later), before rel7's first capture; warm_load_batch builds the
        programs. None: off."""
        self.load_nl = None if nl is None else int(nl)
        self._wire_load_batch()

    def _wire_load_batch(self):
        if self.load_nl is None:
            return
        if self.ring_loader is not None:
            self.ring_loader.ensure_batch(self.load_nl)
        if self.switch_halos is not None:
            self.switch_halos.ensure_load_batch(self.load_nl)

    def warm_load_batch(self, ring_t):
        """the batched loads' programs (all ids SKIP: nothing moves), before rel7's first capture; ``ring_t``: any P ring tensor"""
        if self.load_nl is None:
            return
        if self.ring_loader is not None:
            self.ring_loader.warm_batch(ring_t)
        if self.switch_halos is not None:
            self.switch_halos.warm_load_batch(ring_t)

    def attach_carry_batch(self, layers):
        """PONE_STORE_CARRY_BATCH=1 (``put_carries``): a request's final carries of ``layers`` (P's carried layers, this order: layer
        ``layers[k]``'s 128 rows at rows [128 k, 128 k + 128) of ``carry_all``) as ONE pool scatter (bf16 -> the pool's format: rel7's
        conversion, as put_carry), ONE zero fill of every other ring slot (copy_offs broadcasting one zero row of the pool's format) and,
        with switch halos, ONE save: 2-3 dispatches a request instead of 2-3 a layer. Persistent, allocated here (before rel7's first
        capture; warm() builds the programs): carry_all [1, 1, 128 NL, 512] bf16, the carry ids [1, 128 NL], the zero ids [1, HDR + R NL],
        the zero row. Size a chip: NL x (128 KiB + 1.6 KiB of ids) (NL 40: 5.1 MiB)."""
        ttnn = self.ttnn
        layers = [int(L) for L in layers]
        assert layers and len(set(layers)) == len(layers), layers
        R = int(self.pool.ring_rows)
        nl = len(layers)
        self.carry_layers = layers
        self._carry_k = {L: k for k, L in enumerate(layers)}
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.carry_all = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, nl * WINDOW, 512]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.md, dram
        )
        self._ids[("carries", 0, 0)] = self._alloc(nl * WINDOW)
        self._ids[("carriesz", 0, 0)] = self._alloc(HDR + nl * R)
        self._zrow_b = 512 * (1 if self.pool.pool.dtype == ttnn.fp8_e4m3 else 2)
        self._zrow = ttnn.from_torch(
            torch.zeros(1, 1, 1, self._zrow_b, dtype=torch.uint8),
            device=self.md,
            dtype=ttnn.uint8,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=dram,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
        )
        self._wire_carry_batch()

    def _wire_carry_batch(self):
        """the switch halos' batched save table (whichever of attach_carry_batch / attach_switch_halos comes second)"""
        if self.carry_layers is not None and self.switch_halos is not None:
            self.switch_halos.ensure_batch(len(self.carry_layers))

    def carry_index(self, layer):
        """layer -> its 128-row block k of ``carry_all`` (attach_carry_batch)"""
        assert self.carry_layers is not None, "carry_index: no carry batch attached (attach_carry_batch)"
        return self._carry_k[int(layer)]

    def _ring_base_of(self, layer, user):
        attns = getattr(self.d, "attns", None)
        slot = int(attns[int(layer)].ring_slot) if attns is not None else int(layer)
        return int(self.pool.ring_base(slot)) + (int(user) % self.U) * int(self.pool.ring_rows)

    def carry_batch_ids(self, user, end, orders):
        """host: (carry ids int64 [128 NL], zero ids int64 [HDR + R NL]) of put_carries: carry row i of block k -> the absolute pool row
        ring_base(layer k) + slot (SKIP for positions < 0 and layers not in ``orders``); every slot of a carried layer's ring no position
        fills -> zeroed (put_carry's rule; the filled slots do not depend on the order)."""
        R = int(self.pool.ring_rows)
        nl = len(self.carry_layers)
        car_all = torch.full((nl, WINDOW), SKIP, dtype=torch.long)
        zero_all = torch.full((nl, R), SKIP, dtype=torch.long)
        for k, L in enumerate(self.carry_layers):
            o = orders.get(L)
            if o is None:
                continue
            base = self._ring_base_of(L, user)
            car, zero = ring_ids(int(end), R, o)
            car_all[k] = torch.where(car >= 0, car + base, car)
            zero_all[k] = torch.where(zero >= 0, zero + base, zero)
        return car_all.reshape(-1), torch.cat([torch.zeros(HDR, dtype=torch.long), zero_all.reshape(-1)])

    def attach_ring_loader(self, ld):
        """p_views.RingCarryLoader (ST-3): P's window carry at a resume point read from the user's rings on device. None: off."""
        self.ring_loader = ld
        self._wire_load_batch()

    def attach_key_block(self, kb):
        """p_views.BlockKeyCache (ST2-P3, INDEX_K_SOURCE=store): every key write also places the chunk's tiles in P's block-cyclic
        layout. None: off (every size). Several P sizes (P_SIZES=5120,1024 sharing this store): attach one BlockKeyCache a chunk
        grid (kb.S); a request's bind(size=S) makes S's the active one: its writes place the request's keys there (only there: the
        other grid's cache holds another request's keys and is rebuilt at its next resume bind), key_block_view reads it. Each
        cache is warmed (warm, warm_rebuild, warm_rebuild_all) before rel7's capture as before."""
        if kb is None:
            self.key_block, self.key_blocks = None, {}
            return
        self.key_blocks[int(kb.S)] = kb
        self.key_block = kb

    def _select_key_block(self, size):
        """bind's choice of the active BlockKeyCache (see attach_key_block)"""
        if len(self.key_blocks) <= 1:
            assert size is None or not self.key_blocks or int(size) in self.key_blocks, (size, sorted(self.key_blocks))
            return
        grids = sorted(self.key_blocks)
        assert size is not None, f"bind: BlockKeyCaches of grids {grids} attached: the request's size is required"
        assert int(size) in self.key_blocks, f"bind: no BlockKeyCache of grid {size} (attached: {grids})"
        self.key_block = self.key_blocks[int(size)]

    def key_block_view(self, layer):
        assert self.key_block is not None, "key_block_view: no BlockKeyCache attached (attach_key_block)"
        return self.key_block.view(int(layer))

    def attach_key_cache(self, kc):
        """p_views.KeyCache (PONE_KEYVIEW=cache): every key write also appends the chunk's tiles to the owner's view. None: off."""
        self.key_cache = kc

    def _key_ops(self, ix, keys_dev, n, tabs, append=None):
        """The device ops of a key write with the given id tables (``write_keys``; ``warm`` with all-SKIP tables). ``append``:
        called with the chunk's natural-order bfp8 tiles before they are freed (the key view cache)."""
        from models.demos.blackhole.deepseek_v41_flash.tt.kx_raw_copy import row_copy_raw

        ttnn = self.ttnn
        tmp = []
        if tabs["cs"] is not None:
            ids, base = tabs["cs"]
            tab2 = ttnn.reshape(keys_dev, [n, KEY_DIM])
            # [1, n / cols, 128] this column's rows; PONE_STORE_EMB_TILE (default 1): written as tiles by the embedding itself
            lay = ttnn.TILE_LAYOUT if os.environ.get("PONE_STORE_EMB_TILE", "1") == "1" else ttnn.ROW_MAJOR_LAYOUT
            emb = ttnn.embedding(self._emb[n], tab2, layout=lay)
            tmp += [tab2, emb]
            src = self._key_tiles(ttnn.reshape(emb, [1, 1, n // self.cols, KEY_DIM]), tmp)
            row_copy_raw(
                ix.k_cache, src, ids, int(ids.shape[-1]), base_offset=base, dst_page_b=BFP8_TILE, row_b=BFP8_TILE
            )
        nat = None
        if tabs["nat"] is not None:
            ids, base = tabs["nat"]
            src = nat = self._key_tiles(keys_dev, tmp)
            dst = ix.k_head if tabs["target_nat"] == "k_head" else ix.k_cache
            row_copy_raw(dst, src, ids, int(ids.shape[-1]), base_offset=base, dst_page_b=BFP8_TILE, row_b=BFP8_TILE)
        if append is not None:  # (the natural-order tiles: the head write's, else made here)
            append(nat if nat is not None else self._key_tiles(keys_dev, tmp))
        self._free(tmp, keep=(keys_dev,))

    def warm(self):
        """Build every program the writes use, with every id table SKIP (nothing is written): call it before rel7's first trace capture
        (no program build on the request path, PLAN item D). Unbound only; the tables are left SKIP (the next request refreshes them).
        """
        from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import paged_scatter_rows

        ttnn = self.ttnn
        assert self.binding is None, "warm() before a request is bound"
        for key, t in self._ids.items():  # (all SKIP, every mesh row)
            ttnn.copy_host_to_device_tensor(
                self._host(torch.full((self.rows, int(t.shape[-1])), SKIP), dims=(0, None)), t
            )
        self._cur, self._plans = {}, {}
        tmp = []
        for S in self.sizes:
            for r in (2, 1):
                n = S // r
                rows = ttnn.zeros([1, 1, n, 512], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md)
                tmp.append(rows)
                paged_scatter_rows(
                    self.pool.pool, rows, self._ids[("lat", r, S)], n_cores=self._scatter_cores(), base_offset=0
                )
                if self._lut is not None:  # (both latent kernels warm: PONE_STORE_LAT_KERNEL may switch per call)
                    scatter_lut(
                        self.pool.pool, rows, self._ids[("lat", r, S)], self._lut, n_cores=self._scatter_cores()
                    )
                owners = [ix for ix in self.owners.values() if int(ix.ratio) == r]
                if owners:
                    keys = ttnn.zeros(
                        [1, 1, n, KEY_DIM], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md
                    )
                    tmp.append(keys)
                    ix = owners[0]
                    tabs = {
                        k: (self._ids[(kind, r, S)], 0) if (kind, r, S) in self._ids else None
                        for k, kind in (("cs", "kcs"), ("nat", "knat"))
                    }
                    tabs["target_nat"] = "k_head" if ix.cs else "k_cache"
                    if ix.cs and ix.k_head is None:
                        tabs["nat"] = None
                    self._key_ops(ix, keys, n, tabs)
        carry = ttnn.zeros([1, 1, WINDOW, 512], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.md)
        tmp.append(carry)
        paged_scatter_rows(
            self.pool.pool, carry, self._ids[("ring", 0, 0)], n_cores=self._scatter_cores(), base_offset=0
        )
        paged_scatter_rows(
            self.pool.pool, self._zeros, self._ids[("ringz", 0, 0)], n_cores=self._scatter_cores(), base_offset=0
        )
        if self.carry_layers is not None:  # (PONE_STORE_CARRY_BATCH: put_carries' scatter, zero fill and switch save)
            nl, R = len(self.carry_layers), int(self.pool.ring_rows)
            paged_scatter_rows(
                self.pool.pool,
                self.carry_all,
                self._ids[("carries", 0, 0)],
                n_cores=self._scatter_cores(),
                base_offset=0,
            )
            copy_offs(
                self.pool.pool,
                self._zrow,
                self._ids[("carriesz", 0, 0)],
                nl * R,
                base=0,
                n_cores=64,
                row_b=self._zrow_b,
                src_stride=0,
            )
            if self.switch_halos is not None:
                self.switch_halos.warm_batch(self.carry_all)
        self._free(tmp, keep=())

    def _key_tiles(self, rows_rm, tmp):
        """[1, 1, m, 128] bf16 ROW_MAJOR -> bfloat8_b TILE (fp4 first under key_fmt fp4); temporaries into ``tmp``."""
        ttnn = self.ttnn
        t = rows_rm if rows_rm.layout == ttnn.TILE_LAYOUT else ttnn.to_layout(rows_rm, ttnn.TILE_LAYOUT)
        tmp += [rows_rm, t]
        if self.key_fmt == "fp4":
            from models.demos.blackhole.deepseek_v41_flash.tt import pf_fp4

            t = pf_fp4.fp4_fused(t)
            tmp.append(t)
        out = ttnn.typecast(t, ttnn.bfloat8_b)
        tmp.append(out)
        return out

    def _put_carry_body(self, layer, rows, end, order="natural"):
        """A layer's window rows of positions [end - 128, end) ([1, 1, 128, 512] bf16 ROW_MAJOR on every chip, rows of
        positions < 0 ignored; ``order``: natural or snapshot, see carry_positions) -> the user's ring slots of that
        layer; every other slot zero."""
        from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import paged_scatter_rows

        b = self._bound()
        assert (int(rows.shape[-2]), int(rows.shape[-1])) == (WINDOW, 512), rows.shape  # (ttnn.Shape: no slices)
        R = int(self.pool.ring_rows)
        car, zero = ring_ids(end, R, order)
        tag = (b.user, "ring", int(end), order)
        ids_c = self._refresh(("ring", 0, 0), lambda: car, tag)
        ids_z = self._refresh(("ringz", 0, 0), lambda: zero, tag)
        attns = getattr(self.d, "attns", None)
        slot = int(attns[int(layer)].ring_slot) if attns is not None else int(layer)
        base = int(self.pool.ring_base(slot)) + (b.user % self.U) * R
        paged_scatter_rows(self.pool.pool, rows, ids_c, n_cores=self._scatter_cores(), base_offset=base)
        if bool((zero >= 0).any()):
            paged_scatter_rows(self.pool.pool, self._zeros, ids_z, n_cores=self._scatter_cores(), base_offset=base)
        self.stats["carries"] += 1

    def _put_carries_body(self, end, orders):
        from models.demos.blackhole.deepseek_v41_flash.tt.paged_ops import paged_scatter_rows

        assert self.carry_layers is not None, "put_carries: no carry batch attached (attach_carry_batch)"
        b = self._bound()
        end = int(end)
        orders = {int(L): str(o) for L, o in dict(orders).items()}
        bad = sorted(set(orders) - set(self._carry_k))
        assert not bad, f"put_carries: layers {bad} are not carry layers {self.carry_layers}"
        assert all(o in ("natural", "snapshot") for o in orders.values()), orders
        tag = (b.user, "carries", end, tuple(orders.get(L) for L in self.carry_layers))
        made = {}

        def make(i):
            if not made:
                made["v"] = self.carry_batch_ids(b.user, end, orders)
            return made["v"][i]

        ids_c = self._refresh(("carries", 0, 0), lambda: make(0), tag)
        ids_z = self._refresh(("carriesz", 0, 0), lambda: make(1), tag)
        nl, R = len(self.carry_layers), int(self.pool.ring_rows)
        paged_scatter_rows(self.pool.pool, self.carry_all, ids_c, n_cores=self._scatter_cores(), base_offset=0)
        copy_offs(self.pool.pool, self._zrow, ids_z, nl * R, base=0, n_cores=64, row_b=self._zrow_b, src_stride=0)
        sh = self.switch_halos
        if sh is not None:
            from models.demos.blackhole.deepseek_v41_flash.tt.p_views import switch_halo_on

            if switch_halo_on():
                sh.save_all(b.user, self.carry_layers, self.carry_all, end, orders, tag=b.tag)
        self.stats["carries"] += len(orders)
        self.stats["carry_batches"] = self.stats.get("carry_batches", 0) + 1
        return len(orders)

    # host time of each entry point (stats; the device work is enqueued, not waited for)
    def chunk(self, lo, hi, chunk_size):
        t = time.perf_counter()
        try:
            return self._chunk_body(lo, hi, chunk_size)
        finally:
            self.stats["host_ms_chunk"] += 1e3 * (time.perf_counter() - t)

    def write_latents(self, layer, rows_dev, lo, hi):
        t = time.perf_counter()
        try:
            return self._write_latents_body(layer, rows_dev, lo, hi)
        finally:
            self.stats["host_ms_latents"] += 1e3 * (time.perf_counter() - t)

    def write_keys(self, layer, keys_dev, lo, hi):
        t = time.perf_counter()
        try:
            return self._write_keys_body(layer, keys_dev, lo, hi)
        finally:
            self.stats["host_ms_keys"] += 1e3 * (time.perf_counter() - t)

    def put_carry(self, layer, rows, end, order="natural"):
        t = time.perf_counter()
        try:
            sh = self.switch_halos  # (PONE_STORE_SWITCH_HALO: the same bf16 rows kept for an exact switch back)
            if sh is not None:
                from models.demos.blackhole.deepseek_v41_flash.tt.p_views import switch_halo_on

                if switch_halo_on():
                    b = self._bound()
                    sh.save(b.user, int(layer), rows, int(end), order, tag=b.tag)
            return self._put_carry_body(layer, rows, end, order)
        finally:
            self.stats["host_ms_carry"] += 1e3 * (time.perf_counter() - t)

    def put_carries(self, end, orders):
        """PONE_STORE_CARRY_BATCH=1: the request's final carries at ``end`` of every layer in ``orders`` ({layer: natural | snapshot},
        p_store.carry_positions), whose rows the caller put in ``carry_all`` (store_api.final_carries) -> their ring slots, every other
        slot of those rings zero; carry layers not in ``orders`` are left alone. The same pool bytes as put_carry a layer (G0). -> layers.
        """
        t = time.perf_counter()
        try:
            return self._put_carries_body(end, orders)
        finally:
            self.stats["host_ms_carry"] += 1e3 * (time.perf_counter() - t)

    def finish(self):
        self._rb_drain("finish")
        self._commit_views()
        self._vkeys, self._vsrc, self._vcont = None, None, []
        out = super().finish()
        self._pages = None
        self._sig = None
        for k in [k for k in out if k.startswith("host_ms_")]:
            out[k] = round(out[k], 2)
        return out

    def free(self):
        """The store's persistent tensors (process end / tests)."""
        for t in (
            list(self._ids.values())
            + list(self._emb.values())
            + [self._zeros, self.carry_buf, self._sel]
            + ([self._lut] if self._lut is not None else [])
            + [t for t in (self.carry_all, self._zrow) if t is not None]
        ):
            if t.is_allocated():
                self.ttnn.deallocate(t)
        self._ids, self._emb = {}, {}
