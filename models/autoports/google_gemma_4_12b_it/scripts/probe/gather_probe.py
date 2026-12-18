# SPDX-License-Identifier: Apache-2.0
"""All-gather among the 16 M cores: unicast vs column multicast, NOC0 vs NOC1, by payload. Run via devjob.sh."""
import os
import sys

import torch

import ttnn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
from models.autoports.google_gemma_4_12b_it.tt.cores import m_cores  # noqa: E402

K = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gather_kernel.cpp")
dev = ttnn.open_device(device_id=0)
try:
    mc = m_cores(dev)
    g = dev.compute_with_storage_grid_size()
    cols = sorted({c.x for c in mc})
    colcores = [ttnn.CoreCoord(x, y) for x in cols for y in range(g.y)]
    W = 160000
    mcfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in colcores]), [1, W], ttnn.ShardOrientation.ROW_MAJOR
        ),
    )
    buf = ttnn.from_torch(
        torch.zeros(len(colcores), W, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=mcfg,
    )
    base = buf.buffer_address()
    xy = []
    for c in mc:
        v = dev.worker_core_from_logical_core(c)
        xy.append((v.x << 16) | v.y)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in mc])
    out_off = 600 * 1024
    for noc in (ttnn.NOC.NOC_1, ttnn.NOC.NOC_0):
        mcrect = []
        for cx in cols:
            vs = [dev.worker_core_from_logical_core(ttnn.CoreCoord(cx, y)) for y in range(g.y)]
            ys = sorted(v.y for v in vs)
            s_, e_ = (ys[-1], ys[0]) if noc == ttnn.NOC.NOC_1 else (ys[0], ys[-1])
            mcrect += [vs[0].x, s_, e_, g.y]
        for mode in (0, 1):
            for nbytes in (2048, 8192, 32768):
                rt = ttnn.RuntimeArgs()
                for o, c in enumerate(mc):
                    rt[c.x][c.y] = (
                        [o] + xy + mcrect + [cols.index(c.x), mode, nbytes, 20, base, base + 32768, base + out_off]
                    )
                kd = ttnn.KernelDescriptor(
                    kernel_source=K,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    runtime_args=rt,
                    config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=noc),
                )
                sem = ttnn.SemaphoreDescriptor(
                    id=0, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in colcores]), initial_value=0
                )
                pd = ttnn.ProgramDescriptor(kernels=[kd], cbs=[], semaphores=[sem])
                ttnn.generic_op([buf, buf], pd)
                ttnn.synchronize_device(dev)
                r = ttnn.to_torch(buf)
                cyc = [int(r[colcores.index(c), out_off // 4]) for c in mc]
                us = [cy / 1350 for cy in cyc]
                print(
                    f"noc={'NOC1' if noc == ttnn.NOC.NOC_1 else 'NOC0'} mode={'mcast' if mode else 'ucast'} bytes={nbytes}: "
                    f"per round max {max(us):.2f} us, min {min(us):.2f} us",
                    flush=True,
                )
finally:
    ttnn.close_device(dev)
