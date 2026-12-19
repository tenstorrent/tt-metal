"""Runtime-indexed copies for the GDP state (one compiled program each, whatever the slot / index / n_valid).

ttnn.slice and ttnn.experimental.slice_write key their programs on the slice start, so each new slot, snapshot-pool
index or prompt length compiled new programs at request time. These generic_op programs take every index as a
runtime arg (generic_op's program hash leaves runtime values out).

  EntryCopy(mesh)(src, i, dst, j): dst[j] <- src[i] for DRAM-interleaved tensors whose dim 0 indexes entries and
      whose other dims match (pages per entry, page size): GdpState.conv [slots, 3, 4224] bf16 ROW_MAJOR (3 pages of
      8448 B per entry), GdpState.rec [slots, 6, 128, 64] fp32 TILE (48 tiles per entry), and pools of the same
      layouts. In place, on every chip of the mesh (same addresses per chip).
  RangeCopy(mesh)(src, s0, dst, d0, count, wrap=0): dst pages [d0, d0 + count) <- src pages [s0, s0 + count) (wrap > 0:
      src page s0 + p % wrap) for DRAM-interleaved tensors of one page size; the batched-row prefill's per-row segments
      of TILE activations (tile_rows()) without a program per segment offset (ttnn.slice) or per row-shape set
      (ttnn.concat).
  ConvTail(mesh)(proj, old, conv, slot, n_valid): conv[slot] <- the last 3 raw rows of [old (3 rows); proj rows
      0 .. n_valid - 1] (proj [1, 1, T, PROJ_W] bf16 TILE, columns 0..4223; old [1, 3, 4224] bf16 ROW_MAJOR).
"""
from __future__ import annotations

import math
from pathlib import Path

import ttnn

from ..fused.program import crs

KDIR = Path(__file__).resolve().parent / "kernels" / "rt"
MAX_PAGE = 8448  # bytes per L1 slot of EntryCopy (2 slots)
QKV_W = 4224
_ESZ = {ttnn.bfloat16: 2, ttnn.float32: 4, ttnn.uint32: 4, ttnn.int32: 4}
_TSZ = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}


def _dram_interleaved(t):
    mc = t.memory_config()
    return mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def entry_pages(t):
    """(pages per dim-0 entry, page bytes) of a DRAM-interleaved tensor."""
    s = list(t.padded_shape)
    if t.layout == ttnn.TILE_LAYOUT:
        assert s[-2] % 32 == 0 and s[-1] % 32 == 0
        pages = math.prod(s[:-2]) * (s[-2] // 32) * (s[-1] // 32)
        psz = _TSZ[t.dtype]
    else:
        pages = math.prod(s[:-1])
        psz = s[-1] * _ESZ[t.dtype]
    assert pages % s[0] == 0
    return pages // s[0], psz


def _cores(mesh, n):
    g = mesh.compute_with_storage_grid_size()
    return [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)][:n]


def _kd(name, cores, rt, common):
    kd = ttnn.KernelDescriptor(kernel_source=str(KDIR / name), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                               core_ranges=crs(cores), compile_time_args=[], runtime_args=rt,
                               config=ttnn.ReaderConfigDescriptor())
    kd.common_runtime_args = common
    return kd


def _cb(cores, size):
    return [ttnn.CBDescriptor(total_size=size, core_ranges=crs(cores), format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=size)])]


class EntryCopy:
    NCORES = 12

    def __init__(self, mesh):
        self.mesh = mesh
        self.cores = _cores(mesh, self.NCORES)
        self.rt = [(c, [k, len(self.cores)]) for k, c in enumerate(self.cores)]

    def __call__(self, src, i: int, dst, j: int):
        per, psz = entry_pages(src)
        assert (per, psz) == entry_pages(dst), "src and dst entries differ in layout"
        assert _dram_interleaved(src) and _dram_interleaved(dst)
        assert psz <= MAX_PAGE and psz % 64 == 0, psz
        assert 0 <= i < src.padded_shape[0] and 0 <= j < dst.padded_shape[0]
        common = [src.buffer_address(), dst.buffer_address(), i, j, per, psz, MAX_PAGE]
        desc = ttnn.ProgramDescriptor(kernels=[_kd("entry_copy.cpp", self.cores, self.rt, common)], semaphores=[],
                                      cbs=_cb(self.cores, 2 * MAX_PAGE))
        ttnn.generic_op([src, dst], desc)
        return dst


def page_size(t):
    """Bytes per page of a DRAM-interleaved tensor (a tile, or a row-major row)."""
    if t.layout == ttnn.TILE_LAYOUT:
        return _TSZ[t.dtype]
    return list(t.padded_shape)[-1] * _ESZ[t.dtype]


def total_pages(t):
    per, _ = entry_pages(t)
    return per * list(t.padded_shape)[0]


def tile_rows(t):
    """(tile rows, pages per tile row) of a TILE tensor [..., T, W] with every leading dim 1."""
    s = list(t.padded_shape)
    assert t.layout == ttnn.TILE_LAYOUT and math.prod(s[:-2]) == 1, s
    return s[-2] // 32, s[-1] // 32


class RangeCopy:
    NCORES = 64

    def __init__(self, mesh):
        self.mesh = mesh
        self.cores = _cores(mesh, self.NCORES)
        self.rt = [(c, [k, len(self.cores)]) for k, c in enumerate(self.cores)]

    def __call__(self, src, s0: int, dst, d0: int, count: int, wrap: int = 0):
        psz = page_size(src)
        assert psz == page_size(dst), "src and dst page sizes differ"
        assert _dram_interleaved(src) and _dram_interleaved(dst)
        assert psz <= MAX_PAGE and psz % 64 == 0, psz
        ns, nd = total_pages(src), total_pages(dst)
        assert count >= 1 and 0 <= d0 and d0 + count <= nd, (d0, count, nd)
        assert 0 <= s0 and (s0 + (wrap if wrap else count)) <= ns, (s0, count, wrap, ns)
        common = [src.buffer_address(), dst.buffer_address(), s0, d0, count, psz, MAX_PAGE, wrap]
        desc = ttnn.ProgramDescriptor(kernels=[_kd("range_copy.cpp", self.cores, self.rt, common)], semaphores=[],
                                      cbs=_cb(self.cores, 2 * MAX_PAGE))
        ttnn.generic_op([src, dst], desc)
        return dst


class ConvTail:
    NCORES = 12

    def __init__(self, mesh):
        self.mesh = mesh
        ntiles = QKV_W // 32  # 132
        self.cores = _cores(mesh, self.NCORES)
        base, extra = divmod(ntiles, len(self.cores))
        self.rt, tc = [], 0
        for k, c in enumerate(self.cores):
            n = base + (1 if k < extra else 0)
            self.rt.append((c, [tc, n]))
            tc += n
        nmax = base + (1 if extra else 0)
        self.cb = 64 + 3 * ((nmax * 64 + 63) // 64 * 64) + nmax * 128

    def __call__(self, proj, old, conv, slot: int, n_valid: int):
        T = proj.padded_shape[-2]
        assert 1 <= n_valid <= T and proj.layout == ttnn.TILE_LAYOUT and proj.dtype == ttnn.bfloat16
        assert old.layout == ttnn.ROW_MAJOR_LAYOUT and conv.layout == ttnn.ROW_MAJOR_LAYOUT
        assert list(old.padded_shape)[-2:] == [3, QKV_W] and list(conv.padded_shape)[-2:] == [3, QKV_W]
        assert all(_dram_interleaved(t) for t in (proj, old, conv))
        assert 0 <= slot < conv.padded_shape[0]
        common = [proj.buffer_address(), proj.padded_shape[-1] // 32, old.buffer_address(), conv.buffer_address(),
                  slot, n_valid]
        desc = ttnn.ProgramDescriptor(kernels=[_kd("conv_tail.cpp", self.cores, self.rt, common)], semaphores=[],
                                      cbs=_cb(self.cores, self.cb))
        ttnn.generic_op([proj, old, conv], desc)
        return conv


_INST = {}


def entry_copy(mesh):
    key = ("copy", id(mesh))
    if key not in _INST:
        _INST[key] = EntryCopy(mesh)
    return _INST[key]


def conv_tail(mesh):
    key = ("tail", id(mesh))
    if key not in _INST:
        _INST[key] = ConvTail(mesh)
    return _INST[key]


def range_copy(mesh):
    key = ("range", id(mesh))
    if key not in _INST:
        _INST[key] = RangeCopy(mesh)
    return _INST[key]
