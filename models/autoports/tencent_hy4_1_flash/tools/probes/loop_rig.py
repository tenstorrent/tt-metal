# SPDX-License-Identifier: Apache-2.0
"""One core per chip that runs kernels/g_loop.cpp against the host's TokenLoop; used by g_loop.py (latency) and by
tests/test_engram_loop.py (values)."""
import os

import numpy as np

import ttnn
from models.autoports.tencent_hy4_1_flash.tools.probes import common as P
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E

HPP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tt/kernels/engram_loop.hpp")


def checksum(b):
    """of [4 layers][bytes], as the kernel's sum()"""
    s = 0
    for l in range(3, -1, -1):
        for w in b[l].view(np.uint32)[::-1].tolist():
            s = (((s << 5) | (s >> 27)) & 0xFFFFFFFF) ^ w
    return s


class Rig:
    def __init__(self, m, tables, fmt, pull=False, slots=1, ordering=2, cpus=(-1, -1), core=(5, 4), checks=0, tokens=0, **kw):
        self.m, self.fmt, self.pull, self.slots, self.core = m, fmt, pull, slots, core
        n = m.shape[1]
        rb = E.TokenLoop.region_bytes(fmt, slots)
        self.region_bytes = rb
        self.t_region = P.l1(m, [core], 4 * rb // 4 + 16)
        self.t_res = P.l1(m, [core], 4624 + checks + 1 + 16 + 192)
        self.t_list = P.l1(m, [core], max(16, tokens * 16))
        up = lambda t: (t.buffer_address() + 63) // 64 * 64
        self.region, self.res = up(self.t_region), self.t_res.buffer_address()
        self.line = (self.res + (4624 + checks + 1) * 4 + 63) // 64 * 64
        x, y = P.noc(m, core)
        dest = [(x, y, x, y, self.region + l * rb) for l in range(4)]
        ids = list(m.get_device_ids())
        self.loop = E.TokenLoop(tables, ids, dest, fmt, pull, slots, ordering=ordering, cpus=cpus, **kw)
        self.loop.mark(0x5A5A0000)  # chip c of the mesh must be /dev/tenstorrent/<ids[c]>
        off = (self.region - self.t_region.buffer_address()) // 4
        for l in range(4):
            got = [int(w[0, off + l * rb // 4 + 1]) for w in P.read(self.t_region)]
            assert got == [0x5A5A0000 + c for c in range(n)], (ids, [hex(g) for g in got])
        self.seq = 0

    def start(self, steps, gap_us, users, last3, mode=None, publisher=0, check=False, tokens=None):
        """reload + `steps` feeds published by the device; returns at once"""
        self.seq += 1
        self.loop.reload(self.seq, last3, mode or [1] * users)
        used = (3072 if self.fmt else 1568) * users
        if tokens is not None:
            import torch

            h = ttnn.from_torch(torch.from_numpy(tokens.astype(np.int32)).view(1, -1), dtype=ttnn.uint32,
                                layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.m))  # fmt: skip
            ttnn.copy_host_to_device_tensor(h, self.t_list)

        def build(r, c):
            a = self.loop.host_addr(c)
            rt = [steps, int(gap_us * 1350), c == publisher, self.region, self.region_bytes, self.loop.layer_bytes, self.slots,
                  used, users, a & 0xFFFFFFFF, a >> 32, self.res,
                  self.t_list.buffer_address() if tokens is not None else 0, self.pull, self.seq, check, self.line, c,
                  self.m.shape[1]]  # fmt: skip
            src = open(f"{P.HERE}/kernels/g_loop.cpp").read()
            src = src.replace('#include "engram_loop.hpp"', open(HPP).read().replace("#pragma once", ""))
            return ttnn.ProgramDescriptor(kernels=[P.kernel(src, [self.core], {self.core: rt})], semaphores=[], cbs=[])

        self.zero()
        P.run(self.m, build, [self.t_region, self.t_res, self.t_list])
        self.first = self.seq
        self.seq += steps

    def zero(self):
        import torch

        h = ttnn.from_torch(torch.zeros(tuple(self.t_res.shape), dtype=torch.int32), dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.m))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, self.t_res)

    def result(self):
        """waits for the program; [chip] result words"""
        return [r[0] for r in P.read(self.t_res)]

    def close(self):
        self.loop.close()
