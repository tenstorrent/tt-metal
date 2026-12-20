"""Mesh, tensor and CCL helpers shared by the model's prefill glue (ttnn ops), TP=4 on a 1x4 QB2 mesh."""
from __future__ import annotations

import os

import torch

import ttnn

MESH_SHAPE = (1, 4)
TP = 4


def fabric_router_config(payload_bytes=8192):
    r = ttnn.FabricRouterConfig()
    r.max_packet_payload_size_bytes = payload_bytes
    return r


BH_DEFAULT_WORKER_L1 = 1460288  # Blackhole: 1536 KB L1 minus MEM_MAP_END and the default 69 KB kernel-config ring
KCFG_EXTRA_KB = 64  # REPORT "Choices": the default ring cannot stage the next fused program's binaries (15.5 us gap)


def default_worker_l1():
    """Worker L1 with the kernel-config ring enlarged by NEMOCHONK_KCFG_EXTRA_KB (default 64 KB; 0 = stock)."""
    extra = int(os.environ.get("NEMOCHONK_KCFG_EXTRA_KB", KCFG_EXTRA_KB))
    return None if extra == 0 else BH_DEFAULT_WORKER_L1 - extra * 1024


def open_mesh(trace_region_size=400_000_000, l1_small_size=24576, worker_l1_size=None):
    # l1_small_size: CCL semaphores go to L1_SMALL instead of fragmenting L1 (static-CB clash, ttnn-traps)
    """Open the 1x4 mesh with a 1D ring fabric (QB2 supports a ring over its 4 chips)."""
    ring = os.environ.get("NEMOCHONK_MESH", "1x4") == "1x4"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING if ring else ttnn.FabricConfig.FABRIC_1D,
                           router_config=fabric_router_config())
    kw = dict(trace_region_size=trace_region_size, l1_small_size=l1_small_size)
    if worker_l1_size is None:
        worker_l1_size = default_worker_l1()
    if worker_l1_size is not None:
        kw["worker_l1_size"] = worker_l1_size
    shape = tuple(int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape), **kw)
    return mesh


def close_mesh(mesh):
    _CCL_SEMS.pop(id(mesh), None)
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def replicate(mesh, t: torch.Tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        t, dtype=dtype, layout=layout, device=mesh, memory_config=mem, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )


def shard(mesh, t: torch.Tensor, dim: int, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
    """Split `t` along `dim` into TP chunks, chunk i on chip i."""
    return ttnn.from_torch(
        t, dtype=dtype, layout=layout, device=mesh, memory_config=mem, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=dim)
    )


def to_torch_chip(t, chip=0) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[chip]).float()


def to_torch_concat(t, dim) -> torch.Tensor:
    return torch.cat([ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(t)], dim=dim)


def all_reduce(t, mem=ttnn.DRAM_MEMORY_CONFIG):
    """Sum of the per-chip partials, replicated on every chip.

    ttnn.all_reduce on a tile tensor whose last dim splits into 4 tile groups is reduce_scatter(dim 3) then
    all_gather(dim 3) (all_reduce_async.cpp, plain path); its reduce_scatter allocates 4 global semaphores per
    program in L1, not L1_SMALL (use_l1_small_for_semaphores defaults to False and all_reduce does not pass it).
    Each new prefill shape leaves 4 x 64 B per bank below the decode residents, inside the decode programs' CB
    region: the served decode build threw the static-CB clash on them after the prefill warm-up (compile_all2,
    l1dump), and without the warm-up they land there after the decode build, unchecked. Same two ops, so the
    result is the same; semaphores in L1_SMALL. NEMOCHONK_ALLREDUCE_STOCK=1 restores ttnn.all_reduce."""
    if _ROWINV and not _AR_STOCK and t.layout == ttnn.TILE_LAYOUT:
        return _all_reduce_ordered(t, mem)
    if not _AR_STOCK and t.layout == ttnn.TILE_LAYOUT and t.padded_shape[-1] % (32 * 4) == 0 and \
            _ring_rs(t):
        if AR_SEMS:
            return _all_reduce_sems(t, mem)
        rs = ttnn.reduce_scatter(t, 3, cluster_axis=1, memory_config=mem, topology=ttnn.Topology.Ring,
                                 use_l1_small_for_semaphores=True)
        out = ttnn.all_gather(rs, 3, cluster_axis=1, memory_config=mem)
        ttnn.deallocate(rs)
        return out
    return ttnn.all_reduce(t, cluster_axis=1, memory_config=mem, topology=ttnn.Topology.Ring)


def _all_reduce_ordered(t, mem):
    """Row-invariant all-reduce (NEMOCHONK_PREFILL_ROWINV): every chip gathers the 4 partials (a pure copy) and sums
    them in chip order 0+1+2+3 in fp32, elementwise, so each element's sum does not depend on T or on where its row
    sits in the call. The ring reduce-scatter's per-tile reduction order depends on the tile's index in the whole
    tensor: pbatch_diag6 found block 0's all-reduce output differing (max|d| 0.0625) for bit-identical inputs on
    every chip, the first batched-vs-per-row divergence. Costs a 4x all-gather instead of reduce-scatter +
    all-gather (prefill only; decode reduces inside its fused programs)."""
    D = t.shape[-1]
    n = _mesh_cols(t)
    g = ttnn.all_gather(t, 3, cluster_axis=1, memory_config=mem)
    acc = None
    for i in range(n):
        part = ttnn.slice(g, [0, 0, 0, i * D], [t.shape[0], t.shape[1], t.shape[2], (i + 1) * D], memory_config=mem)
        p32 = ttnn.typecast(part, ttnn.float32) if part.dtype != ttnn.float32 else part
        if p32 is not part:
            ttnn.deallocate(part)
        if acc is None:
            acc = p32
        else:
            nxt = ttnn.add(acc, p32, memory_config=mem)
            ttnn.deallocate(acc)
            ttnn.deallocate(p32)
            acc = nxt
    ttnn.deallocate(g)
    if t.dtype != ttnn.float32:
        out = ttnn.typecast(acc, t.dtype, memory_config=mem)
        ttnn.deallocate(acc)
        return out
    return acc


def _mesh_cols(t):
    return t.device().shape[1]


_AR_STOCK = os.environ.get("NEMOCHONK_ALLREDUCE_STOCK", "0") == "1"
# NEMOCHONK_AR_SEMS=1 (opt-in; l1s_bound1): the ring all-reduce above as the same two programs with caller-owned
# semaphores (reduce_scatter_minimal_async: the ring program ttnn.reduce_scatter builds; all_gather_async), created
# once per mesh in L1_SMALL and rotated over 3 sets per op (a call may start before the previous one's semaphores
# are back at 0; the in-tree async callers rotate too). The stock ops create theirs at every program build and keep
# them for the process lifetime: 256 + 128 B per bank per prefill T bucket and dtype, 11 KB of the 20.2 KB after the
# served warm-up. With fixed semaphores L1_SMALL no longer grows with the number of T buckets.
# NEMOCHONK_AR_SEMS=rs: only the reduce_scatter on fixed semaphores, the stock all_gather (its own faster program;
# 128 B per bank per shape stays).
# Default rs since rc_cand (12-20 12:03Z, served: L1_SMALL 14144 B vs 20224 B with 0; bit-equal, ar_sems3); =0 stock.
_ARS = os.environ.get("NEMOCHONK_AR_SEMS", "rs")
AR_SEMS = False if _ARS == "0" else ("rs" if _ARS == "rs" else True)
_CCL_SEMS = {}
_NSETS = 3


def _ccl_sems(mesh):
    """Per mesh: NSETS sets of (3 op semaphores + barrier) for reduce_scatter_minimal_async and of (2 + barrier) for
    all_gather_async, on every worker core (the stock ops' core set), in L1_SMALL; a rotating cursor per op."""
    st = _CCL_SEMS.get(id(mesh))
    if st is None or st["mesh"] is not mesh:
        g = mesh.compute_with_storage_grid_size()
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})

        def mk():
            return ttnn.create_global_semaphore(mesh, crs, 0, ttnn.BufferType.L1_SMALL)

        st = {"mesh": mesh, "rs": [([mk() for _ in range(3)], mk()) for _ in range(_NSETS)],
              "ag": [([mk() for _ in range(2)], mk()) for _ in range(_NSETS)], "i": {"rs": 0, "ag": 0}}
        _CCL_SEMS[id(mesh)] = st
    return st


def _next_sems(st, op):
    i = st["i"][op]
    st["i"][op] = (i + 1) % _NSETS
    return st[op][i]


def _all_reduce_sems(t, mem):
    st = _ccl_sems(t.device())
    sems, bar = _next_sems(st, "rs")
    rs = ttnn.experimental.reduce_scatter_minimal_async(
        t, persistent_output_buffers=None, dim=3, multi_device_global_semaphore=sems, barrier_semaphore=bar,
        memory_config=mem, topology=ttnn.Topology.Ring, cluster_axis=1)
    if AR_SEMS == "rs":
        out = ttnn.all_gather(rs, 3, cluster_axis=1, memory_config=mem)
        ttnn.deallocate(rs)
        return out
    sems, bar = _next_sems(st, "ag")
    out = ttnn.experimental.all_gather_async(
        rs, persistent_output_buffer=None, dim=3, multi_device_global_semaphore=sems, memory_config=mem,
        topology=ttnn.Topology.Ring, cluster_axis=1, barrier_semaphore=bar)
    ttnn.deallocate(rs)
    return out
# NEMOCHONK_PREFILL_ROWINV=1 (opt-in): prefill results per token independent of how many tokens share the call (batched
# rows == rows one by one): the all-reduce as gather + fixed-order fp32 sum (_all_reduce_ordered; the ring
# reduce-scatter at every size was not enough, pbatch_diag6), and the token-wise matmuls on configs whose K blocking does not depend on T
# (glue.pinned_linear). prefill_batch_diag: without it block 0's FFN input already differs by bf16 rounding (from the
# all-reduce), which MoE routing then amplifies (KL up to 6.7e-3, a greedy flip).
_ROWINV = os.environ.get("NEMOCHONK_PREFILL_ROWINV", "0") != "0"
_ELEM = {ttnn.bfloat16: 2, ttnn.float32: 4}


def _ring_rs(t):
    """True where the stock reduce_scatter takes its ring program (the one with L1 semaphores): per-device input
    above 512 KB (reduce_scatter.cpp k_direct_rs_max_input_bytes). Smaller inputs take the direct one-shot program,
    whose semaphores already go to L1_SMALL (ar_l1s2: 0 L1 bytes left) and which use_l1_small_for_semaphores=True
    would turn off (a different reduction order: not bit-identical at T=32), so those keep the stock call."""
    e = _ELEM.get(t.dtype)
    if e is None:
        return False
    n = e
    for d in t.padded_shape:
        n *= d
    return n > (512 << 10)


def all_gather(t, dim, mem=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.all_gather(t, dim=dim, cluster_axis=1, memory_config=mem, topology=ttnn.Topology.Ring)


def compute_cfg(fidelity="hifi2", fp32_acc=True, packer_l1_acc=False):
    f = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3,
         "hifi4": ttnn.MathFidelity.HiFi4}[fidelity]
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=f, math_approx_mode=False, fp32_dest_acc_en=fp32_acc, packer_l1_acc=packer_l1_acc
    )


class heartbeat:
    """Print a line every `every` s while host-side work (weight conversion) runs, so the job runner's stall
    watchdog does not kill legitimate long host phases. Use only around host work, not device execution."""

    def __init__(self, what, every=60):
        self.what, self.every = what, every

    def __enter__(self):
        import threading
        import time

        self._stop = threading.Event()
        t0 = time.time()

        def run():
            while not self._stop.wait(self.every):
                print(f"[heartbeat] {self.what}: {time.time() - t0:.0f}s", flush=True)

        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()


def cached(mesh, name, make_torch, mapper, dtype, layout=ttnn.TILE_LAYOUT, mem=ttnn.DRAM_MEMORY_CONFIG):
    """ttnn.as_tensor with an on-disk cache under ckpt.CACHE/ttnn/<name>; `make_torch` is called only on a miss."""
    from . import ckpt

    path = os.path.join(ckpt.CACHE, "ttnn", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import glob

    with heartbeat(f"load {name}"):
        t = ttnn.as_tensor(
            make_torch() if not _cache_hit(path) else torch.zeros(1),
            dtype=dtype,
            layout=layout,
            device=mesh,
            memory_config=mem,
            mesh_mapper=mapper,
            cache_file_name=path,
        )
    evict_page_cache(*glob.glob(path + "*.tensorbin"))
    return t


def evict_page_cache(*paths):
    """Drop these files' pages from the host page cache (posix_fadvise DONTNEED; the files are unchanged). Weights are
    read once per process and live on the device after: keeping them cached only thrashes. Each whole-model load reads
    117.6 GB of weight cache, more than the inactive file LRU (~105 GB), so back-to-back loads refaulted their own
    pages (1.15M refaults / 10 s) and pushed the session's memory pressure to 47-55 % (systemd-oomd kills at 50 %)."""
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def _cache_hit(path):
    import glob

    return bool(glob.glob(path + "*.tensorbin"))


def dram_free_bytes(mesh):
    """Free DRAM per chip (bytes): min(free, largest contiguous) per bank x banks."""
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    banks = mesh.dram_grid_size().x
    return min(view.total_bytes_free_per_bank, view.largest_contiguous_bytes_free_per_bank) * banks
