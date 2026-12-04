# jw: static-replica EPLB for the V4.1 prefill MoE (JW_EPLB=1). Every chip gets SPARE extra routed-expert slots per layer that
# hold, from load time, exact copies of experts that are frequently hot (JW_EPLB_PLACE: {layer: {device: original expert}},
# built offline from routing dumps). The MoE runs in a renumbered expert space of n_dev * (12 + SPARE) ids: original expert e
# (device d = e // 12, local j = e % 12) -> d * (12 + SPARE) + j; a replica of e on device t -> t * (12 + SPARE) + 12. The gate
# still scores the 384 original experts; a tiny remap kernel (dm_jw_eplb_remap.cpp) rewrites its top-k ids: even token rows ->
# home slot, odd rows -> the replica slot when the expert has one (splitting the hot experts' tokens 50/50 across two chips).
# Replicas are exact weight copies, so every token sees the same expert weights.
import os
from collections.abc import Sequence

import torch

import ttnn

KDIR = "ttnn/cpp/ttnn/operations/experimental/jw_mhc/kernels/"
EPC0 = 12
E0 = 384
SPARE = int(os.environ.get("JW_EPLB_SPARE", "1"))  # spare replica slots per chip per layer
TBLW = 512


def enabled() -> bool:
    return os.environ.get("JW_EPLB", "0") == "1"


def epc() -> int:
    return EPC0 + SPARE


def new_id(e: int) -> int:
    return (e // EPC0) * epc() + e % EPC0


_PLACE = [None]


def placement(layer: int) -> dict:
    """{device: [original experts]} (at most SPARE per device) for this layer; the file may hold one int per device."""
    if _PLACE[0] is None:
        p = os.environ.get("JW_EPLB_PLACE")
        _PLACE[0] = torch.load(p) if p else {}
    out = {}
    for d, e in _PLACE[0].get(int(layer), {}).items():
        es = [int(x) for x in (e if isinstance(e, (list, tuple)) else [e])][:SPARE]
        out[int(d)] = es
    return out


class ReplicaExperts(Sequence):
    """The renumbered expert list for TtRoutedExpert: slot d*(12+SPARE)+j -> original d*12+j; the spare slot of device d ->
    the replicated expert placed there (its own local expert 0 when the device has no replica: never routed to)."""

    def __init__(self, base, layer: int, n_dev: int):
        self.base, self.layer, self.n_dev = base, int(layer), int(n_dev)
        self.place = placement(layer)

    def __len__(self):
        return self.n_dev * epc()

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self)))]
        d, j = divmod(int(i), epc())
        if j < EPC0:
            return self.base[d * EPC0 + j]
        es = self.place.get(d, [])
        return self.base[es[j - EPC0] if j - EPC0 < len(es) else d * EPC0]


def table(layer: int, n_dev: int) -> torch.Tensor:
    """[2, TBLW] uint16-valued: row 0 (even tokens) / row 1 (odd tokens) id maps; index E0 (the gate's sentinel) -> the new
    sentinel n_dev * (12 + SPARE)."""
    e1 = n_dev * epc()
    t = torch.full((2, TBLW), e1, dtype=torch.int32)
    for e in range(E0):
        t[0, e] = t[1, e] = new_id(e)
    for d, es in placement(layer).items():
        for s, e in enumerate(es):
            t[1, e] = d * epc() + EPC0 + s
    return t


class Remap:
    """indices -> remapped indices (same spec), one small dataflow program; the table is a persistent device tensor."""

    def __init__(self, mesh_device, layer: int):
        self.dev, self.layer = mesh_device, int(layer)
        n_dev = mesh_device.get_num_devices()
        t = table(layer, n_dev).to(torch.int16).view(1, 1, 1, 2 * TBLW)
        mm = ttnn.ReplicateTensorToMesh(mesh_device)
        self.tbl = ttnn.from_torch(t, device=mesh_device, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm)
        self.n_replicas = len(placement(layer))
        self._progs = {}

    def _program(self, ind, out):
        key = (ind.buffer_address(), out.buffer_address(), tuple(ind.shape))
        if key in self._progs:
            return self._progs[key]
        shape = tuple(int(s) for s in ind.shape)
        rows = 1
        for s in shape[:-1]:
            rows *= s
        assert ind.dtype == ttnn.uint16, ind.dtype
        tile = ind.layout == ttnn.TILE_LAYOUT
        if tile:  # pages = 32x32 uint16 tiles, one column of tiles (k <= 32)
            assert shape[-1] <= 32 and rows % 32 == 0, shape
            row_bytes, rows = 32 * 32 * 2, rows // 32
        else:
            row_bytes = shape[-1] * 2
        g = self.dev.compute_with_storage_grid_size()
        nc = max(1, min(8, rows // (2 if tile else 64)))
        cores = [(x, 0) for x in range(nc)] if nc <= g.x else [(i % g.x, i // g.x) for i in range(nc)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])
        rb = 4 if tile else 32
        rbytes = max(32, row_bytes)

        def cb(idx, nbytes):
            return ttnn.CBDescriptor(total_size=nbytes, core_ranges=crs,
                                     format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.uint16, page_size=nbytes)])

        cbs = [cb(0, rb * rbytes), cb(1, 2 * TBLW * 2)]
        acc = []
        for z in (ind, out, self.tbl):
            acc += list(ttnn.TensorAccessorArgs(z).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        base, extra = divmod(rows, nc)
        r0 = 0
        for i, (x, y) in enumerate(cores):
            n = base + (1 if i < extra else 0)
            rt[x][y] = [ind.buffer_address(), out.buffer_address(), self.tbl.buffer_address(), r0, n]
            r0 += n
        k = ttnn.KernelDescriptor(kernel_source=KDIR + "dm_jw_eplb_remap.cpp", core_ranges=crs,
                                  compile_time_args=[0, 1, 6, row_bytes, TBLW, E0, rb, 1 if tile else 0] + acc, runtime_args=rt,
                                  config=ttnn.ReaderConfigDescriptor())
        prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs)
        if len(self._progs) > 64:
            self._progs.clear()
        self._progs[key] = prog
        return prog

    def __call__(self, ind):
        out = ttnn.allocate_tensor_on_device(ind.spec, self.dev)
        ttnn.generic_op([ind, out, self.tbl], self._program(ind, out))
        return out
