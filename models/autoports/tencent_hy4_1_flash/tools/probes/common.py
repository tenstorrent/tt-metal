# SPDX-License-Identifier: Apache-2.0
"""Helpers of the platform probes: mesh open / close, kernels from inline text, per-core result words, AICLK."""
import contextlib
import glob
import os
import threading
import time

import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = 256  # u32 result words per core (default)


def aiclk():
    return [int(open(p).read()) for p in sorted(glob.glob("/sys/class/tenstorrent/*/tt_aiclk"))]


class Clock:
    """samples AICLK in a thread while a load runs"""

    def __enter__(self):
        self.s, self.stop = [], False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def _run(self):
        while not self.stop:
            self.s.append(aiclk())
            time.sleep(0.005)

    def __exit__(self, *a):
        self.stop = True
        self.t.join()

    def summary(self):
        return [(min(c), max(c)) for c in zip(*self.s)]


@contextlib.contextmanager
def mesh(fabric=None, trace=0, shape=(1, 4), payload=None, **kw):
    if fabric:
        rc = ttnn._ttnn.fabric.FabricRouterConfig()
        if payload:
            rc.max_packet_payload_size_bytes = payload
        ttnn.set_fabric_config(getattr(ttnn.FabricConfig, fabric), router_config=rc)
    d = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*shape), trace_region_size=trace, **kw)
    try:
        yield d
    finally:
        ttnn.close_mesh_device(d)
        if fabric:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def rect(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def noc(m, c):
    v = m.worker_core_from_logical_core(ttnn.CoreCoord(*c))
    return int(v.x), int(v.y)


def l1(m, cores, words=WORDS):
    """u32 [words] on every core of `cores` (same address), zeroed"""
    cores = list(cores)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(crs(cores), [1, words], ttnn.ShardOrientation.ROW_MAJOR))  # fmt: skip
    return ttnn.from_torch(torch.zeros(len(cores), words, dtype=torch.int32), dtype=ttnn.uint32,
                           layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(m))  # fmt: skip


def read(t):
    """[chip][core index, words] int64"""
    return [ttnn.to_torch(s).to(torch.int64) & 0xFFFFFFFF for s in ttnn.get_device_tensors(t)]


def kernel(src, cores, rt=None, ct=(), risc=0, noc_id=None, defines=()):
    """risc 0 = BRISC, 1 = NCRISC; src: file under kernels/ or inline text; rt {core: [args]}"""
    if src.endswith(".cpp"):
        src = open(f"{HERE}/kernels/{src}").read()
        for h in glob.glob(f"{HERE}/kernels/*.hpp"):
            src = src.replace(f'#include "{os.path.basename(h)}"', open(h).read().replace("#pragma once", ""))
    ra = ttnn.RuntimeArgs()
    for (x, y), a in (rt or {}).items():
        ra[x][y] = [int(v) for v in a]
    # generic_op's cached program is reused for equal kernels: a longer argument list than the cached one is fatal, so
    # the longest list is part of the kernel
    defines = list(defines) + [("NARGS_MAX", max([len(a) for a in (rt or {}).values()] + [0]))]
    P = ttnn.DataMovementProcessor
    N = ttnn.NOC
    cfg = ttnn.DataMovementConfigDescriptor(processor=P.RISCV_1 if risc else P.RISCV_0,
                                            noc=[N.NOC_0, N.NOC_1][(0 if risc else 1) if noc_id is None else noc_id])  # fmt: skip
    return ttnn.KernelDescriptor(kernel_source=src, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                                 core_ranges=cores if isinstance(cores, ttnn.CoreRangeSet) else crs(cores),
                                 compile_time_args=[int(v) for v in ct], runtime_args=ra, config=cfg,
                                 defines=[(k, str(v)) for k, v in defines])  # fmt: skip


def run(m, build, io):
    """build(r, c) -> ProgramDescriptor per chip"""
    d = ttnn.MeshProgramDescriptor()
    for c in range(m.shape[1]):
        k = ttnn.MeshCoordinate(0, c)
        d[ttnn.MeshCoordinateRange(k, k)] = build(0, c)
    ttnn.generic_op(io, d)
    return d
