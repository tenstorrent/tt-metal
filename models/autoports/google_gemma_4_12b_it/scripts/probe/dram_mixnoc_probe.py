# SPDX-License-Identifier: Apache-2.0
"""DRAM read rate with the 8 NOC0 bank workers plus 8 more readers: partners on NOC0 (current M cores), partners on
NOC1, or the NOC1-optimal bank workers on NOC1. Run via devjob.sh."""
import os
import sys
import time

import torch

import ttnn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
from models.autoports.google_gemma_4_12b_it.tt.cores import m_cores  # noqa: E402

K = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dram_read_kernel.cpp")


def kd(cores, buf, nbytes, noc, slot, CH, RING):
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [i % 8, buf.buffer_address() + slot * nbytes, nbytes, 1]
    k = ttnn.KernelDescriptor(
        kernel_source=K,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[CH, RING],
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1 if noc == 0 else ttnn.DataMovementProcessor.RISCV_0,
            noc=ttnn.NOC.NOC_0 if noc == 0 else ttnn.NOC.NOC_1,
        ),
    )
    cb = ttnn.CBDescriptor(
        total_size=RING,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=RING)],
    )
    return k, cb


dev = ttnn.open_device(device_id=0)
try:
    nbytes = 16 * 1024 * 1024
    buf = ttnn.from_torch(
        torch.zeros(8 * 2 * nbytes // 2 // 1024, 1024, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
    )
    mc = m_cores(dev)
    bankc, partners = mc[0::2], mc[1::2]
    opt1 = list(dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1))
    print("NOC1 optimal workers", [(c.x, c.y) for c in opt1], flush=True)
    taken = {(c.x, c.y) for c in bankc}
    configs = [
        ("bank NOC0 only", [(bankc, 0)]),
        ("bank NOC0 + partners NOC0", [(bankc, 0), (partners, 0)]),
        ("bank NOC0 + partners NOC1", [(bankc, 0), (partners, 1)]),
    ]
    if not ({(c.x, c.y) for c in opt1} & taken):
        configs.append(("bank NOC0 + NOC1-optimal NOC1", [(bankc, 0), (opt1, 1)]))
    for CH, RING in ((8192, 65536), (16384, 131072)):
        for name, groups in configs:
            ks, cbs = [], []
            for slot, (cores, noc) in enumerate(groups):
                k, cb = kd(cores, buf, nbytes // 2 if len(groups) == 2 else nbytes, noc, slot, CH, RING)
                ks.append(k)
                cbs.append(cb)
            pd = ttnn.ProgramDescriptor(kernels=ks, cbs=cbs, semaphores=[])
            ttnn.generic_op([buf, buf], pd)
            ttnn.synchronize_device(dev)
            t = time.perf_counter()
            for _ in range(5):
                ttnn.generic_op([buf, buf], pd)
            ttnn.synchronize_device(dev)
            dt = (time.perf_counter() - t) / 5
            tot = 8 * nbytes
            print(f"CH={CH} {name}: {tot / dt / 1e9:.1f} GB/s", flush=True)
finally:
    ttnn.close_device(dev)
