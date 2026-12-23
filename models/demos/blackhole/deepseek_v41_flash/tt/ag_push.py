# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Push-gather in place of all_gather_async(dim=3, cluster_axis=1) (``DSV41_RFL_AGPUSH=1``, call time, default off).

Two programs instead of the stock CCL op: the push of tt/idx_push.Push (qp_comm.cpp: each chip sends its pages to the 7 peers of its mesh
row with a fused flag increment, own slot copied locally; the program returns at once) and ``ag_wait.cpp`` (W cores wait for the 8 per-source
flags, then write a fresh output tensor laid out exactly as all_gather_async(dim=3)). Data movement only: bit-identical outputs.
Landing instances rotate per shape (DSV41_RFL_AGPUSH_N, default 2): an instance is rewritten only after every chip of the row has passed the
next call's wait, which runs after its own copy out of the previous use.
"""

import os

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import idx_push as IP

_POOL = {}
_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.uint16: 2048, ttnn.uint32: 4096}
_ELEM = {ttnn.bfloat16: 2, ttnn.float32: 4, ttnn.uint16: 2, ttnn.uint32: 4}


def enabled():
    return os.environ.get("DSV41_RFL_AGPUSH", "0") == "1"


def _geometry(t):
    """(mode, NR source pages, PB page bytes, N tile columns, TR tile rows / R rows) or None when not covered"""
    sh = [int(v) for v in t.shape]
    if len(sh) != 4 or sh[0] != 1 or sh[1] != 1 or t.dtype not in _ELEM:
        return None
    mc = t.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return None
    R, w = sh[2], sh[3]
    if t.layout == ttnn.TILE_LAYOUT:
        if w % 32:
            return None
        n, tr = w // 32, -(-R // 32)
        return 0, tr * n, _TILE_BYTES[t.dtype], n, tr
    pb = w * _ELEM[t.dtype]
    if pb % 64 or pb > 4352:
        return None
    return 1, R, pb, 0, R


def covers(t, dim, axis, md):
    """DSV41_RFL_AGPUSH_MAXB (default 8192): only gathers of at most this many bytes per chip take the push (f11: the push unicasts each
    shard to 7 peers, so a 40-200 KB shard is bandwidth-bound and slower than the ring all_gather: [*,640] bf16 20 -> 22 us, [*,3200]
    56 -> 93 us; 1-tile shards 10-12.6 -> 5.3-7.4 us)"""
    if dim != 3 or axis != 1 or tuple(md.shape) != (4, 8):
        return False
    g = _geometry(t)
    return g is not None and g[1] * g[2] <= int(os.environ.get("DSV41_RFL_AGPUSH_MAXB", "8192"))


_SEMS = (
    {}
)  # id(mesh) -> [(8 flag GlobalSemaphores, counter GlobalSemaphore)] per instance slot, shared by every gather shape
_SLOT = {}  # id(mesh) -> calls so far (the slot of a call is calls % N over ALL shapes)


def prealloc(md):
    """create the shared semaphore sets (the only persistent L1 of the push-gather: N slots x 9 global semaphores on the worker grid)
    at model build, before any eager pass or transient buffer (lazily created first-call L1 left pockets that broke the B=8 boot)
    """
    if id(md) in _SEMS:
        return
    grid = md.compute_with_storage_grid_size()
    allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    n = int(os.environ.get("DSV41_RFL_AGPUSH_N", "2"))
    _SEMS[id(md)] = [
        ([ttnn.create_global_semaphore(md, allc, 0) for _ in range(IP.NC)], ttnn.create_global_semaphore(md, allc, 0))
        for _ in range(n)
    ]


def _instance(md, key, nr, pb, rp):
    """the Push of this call: slot = (calls so far over all shapes) % N; one landing tensor (DRAM) per (shape, slot), the slot's shared
    semaphores. A slot is reused only every N-th gather of any shape, after every chip of the row has passed the next call's wait.
    """
    prealloc(md)
    sems = _SEMS[id(md)]
    slot = _SLOT.get(id(md), 0) % len(sems)
    _SLOT[id(md)] = _SLOT.get(id(md), 0) + 1
    ent = _POOL.setdefault((id(md),) + key, {})
    if slot not in ent:
        ent[slot] = IP.Push(md, nr, pb, rp, links=2, sems=sems[slot])
    return ent[slot]


def gather(t):
    """t [1,1,R,w] per chip (DRAM interleaved, TILE or ROW_MAJOR) -> [1,1,R,8w] = all_gather_async(t, dim=3, cluster_axis=1)"""
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _cb, _hash

    md = t.device()
    mode, nr, pb, n, tr = _geometry(t)
    rp = max(1, min(nr, 4352 // pb))
    push = _instance(md, (mode, nr, pb, rp, str(t.dtype)), nr, pb, rp)
    push(t)  # (fire and forget: the wait program below gates on the flags)
    R, w = int(t.shape[2]), int(t.shape[3])
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, 8 * w]), t.dtype, t.layout, md, ttnn.DRAM_MEMORY_CONFIG)
    n_out = tr * 8 * n if mode == 0 else R
    grid = md.compute_with_storage_grid_size()
    # the SAME W cores in every call of every shape: each keeps its launch counter in the slot's shared counter semaphore (a core with no
    # page still waits and counts)
    W = max(1, min(int(os.environ.get("DSV41_RFL_AGPUSH_W", "16")), int(grid.x) * (int(grid.y) - 1)))
    per, extra = n_out // W, n_out % W
    cores = [(i % int(grid.x), i // int(grid.x)) for i in range(W)]
    fx, fy = push._phys(*push.fcore)
    flag_args = [fx, fy] + list(push.flag_addrs) + [push.cnt_addr]
    rt = ttnn.RuntimeArgs()
    o = 0
    for i, (x, y) in enumerate(cores):
        k = per + (1 if i < extra else 0)
        rt[x][y] = [o, k] + flag_args
        o += k
    BATCH = 8
    ct = [0, push.np, rp, pb, mode, n, BATCH] + IP._acc(push.land) + IP._acc(out)
    cs = IP._cores(cores)
    kern = ttnn.KernelDescriptor(
        kernel_source=f"{IP.KDIR}/ag_wait.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cs,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[push.land.buffer_address(), out.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    buf = (BATCH * pb if mode == 0 else 8 * pb) + 128
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=[_cb(cs, 0, 1, buf, ttnn.uint32)])
    prog.custom_program_hash = _hash(0xA6F, W, tuple(ct), n_out)
    ttnn.generic_op([push.land, out], prog)
    return out
