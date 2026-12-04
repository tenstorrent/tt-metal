# jw: exact on-device Engram row dequant (V41_ENGRAM_FP8UP=1): the host uploads the table's raw fp8 e4m3 codes and e8m0
# scale codes (1 + 1/32 bytes per value instead of bf16's 2) and dm_jw_fp8deq.cpp writes the bf16 TILE rows the Engram
# consumes -- bit-identical to the host's _dequant (bf16(e4m3) * bf16(e8m0)) whenever every scale code is in [10, 246]
# and no code is NaN (gather_raw checks that and falls back to the host bf16 rows otherwise).
import numpy as np
import torch

import ttnn

KDIR = "ttnn/cpp/ttnn/operations/experimental/jw_mhc/kernels/"
SC_LO, SC_HI = 10, 246
CBT = 8
_CORES, _PROGS, _LUT = {}, {}, {}


class RawRows:
    """Host Engram rows as raw table bytes: codes [L, K] uint8 (fp8 e4m3), scales [L, K / 32] uint8 (e8m0)."""

    __slots__ = ("codes", "scales")

    def __init__(self, codes: torch.Tensor, scales: torch.Tensor):
        self.codes, self.scales = codes, scales

    @property
    def shape(self):
        return tuple(self.codes.shape)


def lut_host() -> torch.Tensor:
    """[256] int32: bf16 bits of each e4m3 code (torch's own conversion, as the host's _dequant) | mask << 16."""
    v = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF
    v[128] = 0  # -0 -> +0: the bf16 upload path this replaces stores the host's -0 rows as +0 (ttnn from_torch)
    finite_nz = ((v & 0x7FFF) != 0) & ((v & 0x7F80) != 0x7F80)
    e = v | torch.where(finite_nz, torch.tensor(0xFFFF << 16), torch.tensor(0))
    return e.to(torch.int64).apply_(lambda z: z - (1 << 32) if z >= (1 << 31) else z).to(torch.int32)


def _lut(device):
    """Persistent: allocate it before any trace capture (prepare(device) in the Engram's constructor) -- a buffer allocated
    after a capture can sit in the islands' intermediates and be overwritten by the next replay."""
    k = id(device)
    if k not in _LUT:
        mm = ttnn.ReplicateTensorToMesh(device) if isinstance(device, ttnn.MeshDevice) else None
        _LUT[k] = ttnn.from_torch(lut_host().view(1, 1, 1, 256), device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm)
    return _LUT[k]


def prepare(device):
    _lut(device)


def _cores(device):
    k = id(device)
    if k not in _CORES:
        g = device.compute_with_storage_grid_size()
        _CORES[k] = [(x, y) for y in range(g.y) for x in range(g.x)]
    return _CORES[k]


def _program(device, codes, sc, lut, out):
    S, K = int(codes.shape[-2]), int(codes.shape[-1])
    key = (id(device), S, K, codes.buffer_address(), sc.buffer_address(), lut.buffer_address(), out.buffer_address())
    if key in _PROGS:
        return _PROGS[key]
    if len(_PROGS) > 256:
        _PROGS.clear()
    Wt = K // 32
    assert S % 32 == 0 and Wt % CBT == 0 and Wt % 64 == 0, (S, K)  # scale rows: whole 64 B DRAM-aligned pages
    NCB = Wt // CBT
    units = (S // 32) * NCB
    cores = _cores(device)
    nc = min(len(cores), -(-units // 2))
    used = cores[:nc]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in used])
    workers = 2 * nc
    base, extra = divmod(units, workers)
    sizes = {"c": 32 * CBT * 32, "s": 32 * Wt, "l": 1024, "o": CBT * 2048}

    def cb(idx, nbytes):
        return ttnn.CBDescriptor(total_size=nbytes, core_ranges=crs,
                                 format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=nbytes)])

    cbs = [cb(0, sizes["c"]), cb(1, sizes["s"]), cb(2, sizes["l"]), cb(3, sizes["o"]),
           cb(4, sizes["c"]), cb(5, sizes["s"]), cb(6, sizes["l"]), cb(7, sizes["o"])]
    acc = []
    for z in (codes, sc, lut, out):
        acc += list(ttnn.TensorAccessorArgs(z).get_compile_time_args())
    addrs = [codes.buffer_address(), sc.buffer_address(), lut.buffer_address(), out.buffer_address()]
    ra, rb = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    u = 0
    for i, (x, y) in enumerate(used):
        for j, rt in enumerate((ra, rb)):
            w = 2 * i + j
            n = base + (1 if w < extra else 0)
            rt[x][y] = addrs + [u, n]
            u += n
    assert u == units
    kernels = [
        ttnn.KernelDescriptor(kernel_source=KDIR + "dm_jw_fp8deq.cpp", core_ranges=crs,
                              compile_time_args=[0, 1, 2, 3, K, NCB, CBT] + acc, runtime_args=ra,
                              config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=KDIR + "dm_jw_fp8deq.cpp", core_ranges=crs,
                              compile_time_args=[4, 5, 6, 7, K, NCB, CBT] + acc, runtime_args=rb,
                              config=ttnn.WriterConfigDescriptor()),
    ]
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    _PROGS[key] = prog
    return prog


def dequant_(codes, sc, out):
    """codes [1, 1, S, K] uint8 RM, sc [1, 1, S, K/32] uint8 RM -> writes out [1, 1, S, K] bf16 TILE (DRAM, interleaved)."""
    dev = codes.device()
    lut = _lut(dev)
    ttnn.generic_op([codes, sc, lut, out], _program(dev, codes, sc, lut, out))
    return out


def gather_raw(e, lid: int, idx: np.ndarray):
    """``EngramHost._gather`` without the dequant: RawRows of codes [n, 256] / scales [n, 8] in idx order, or the host's
    bf16 rows when the exact device path can't reproduce them (a scale code outside [10, 246] or a NaN code)."""
    uniq, inv = np.unique(idx, return_inverse=True)
    remote = lid in e._remote and lid not in e._tables
    if not remote and lid not in e._tables and lid not in e._advised:
        e._advise_random(lid)
    from blaze.models.deepseek_v4_1_flash_4_GLX import engram_host as EH

    n_threads = 1 if e._pool is None else min(EH.GATHER_THREADS, len(uniq) // EH.GATHER_MIN_ROWS)
    if remote:
        parts_n = max(1, min(EH.REMOTE_PARTS, len(uniq) // EH.GATHER_MIN_ROWS)) if e._pool is not None else 1
        if parts_n <= 1:
            vals, scales = e._read_remote(lid, uniq)
        else:
            got = list(e._pool.map(lambda part: e._read_remote(lid, part), np.array_split(uniq, parts_n)))
            vals, scales = np.concatenate([v for v, _ in got]), np.concatenate([s for _, s in got])
    elif n_threads <= 1:
        vals, scales = e._read(lid, uniq)
    else:
        parts = list(e._pool.map(lambda part: e._read(lid, part), np.array_split(uniq, n_threads)))
        vals, scales = np.concatenate([v for v, _ in parts]), np.concatenate([s for _, s in parts])
    inv = inv.reshape(-1)
    if int(scales.min()) < SC_LO or int(scales.max()) > SC_HI or bool(((vals & 0x7F) == 0x7F).any()):
        return EH._dequant(vals, scales, inv)
    return RawRows(torch.from_numpy(np.ascontiguousarray(vals[inv])), torch.from_numpy(np.ascontiguousarray(scales[inv])))


def rows_raw(e, lid: int, ix: np.ndarray, dead):
    """The prefetch's per-layer rows, raw when possible: RawRows codes [L, K] / scales [L, K/32], dead rows zero."""
    r = gather_raw(e, lid, ix.reshape(-1))
    L = ix.shape[0]
    if not isinstance(r, RawRows):
        r = r.reshape(L, e.row_elems)
        if dead is not None:
            r[dead] = 0
        return r
    c = r.codes.reshape(L, e.row_elems)
    s = r.scales.reshape(L, e.row_elems // 32)
    if dead is not None:
        c[dead] = 0
        s[dead] = 127
    return RawRows(c, s)
