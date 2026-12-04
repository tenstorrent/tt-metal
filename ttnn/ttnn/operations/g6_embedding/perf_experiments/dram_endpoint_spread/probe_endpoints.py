# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Read-only DRAM endpoint probe: does each of the 3 NoC endpoints of a bank return the bank's data on NoC0 / NoC1?
Run: scripts/run_safe_pytest.sh <this file>   (env TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES optional)"""
import os
from pathlib import Path

import pytest
import ttnn

K = str(Path(__file__).parent / "kernels" / "endpoint_probe.cpp")
PAGE = 2048


def _run(device, riscv):
    import torch  # local: no global torch import under ttnn/

    torch.manual_seed(0)
    src_t = torch.randint(0, 2**31 - 1, (8, PAGE // 4), dtype=torch.int64).to(torch.int32)
    src = ttnn.from_torch(
        src_t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    dst = ttnn.from_torch(
        torch.zeros((25, PAGE // 4), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    cb = ttnn.CBDescriptor(
        total_size=PAGE,
        core_ranges=core,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=PAGE)],
    )
    ct = (
        [0, PAGE]
        + list(ttnn.TensorAccessorArgs(src).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
    )
    rt = ttnn.RuntimeArgs()
    rt[0][0] = [src.buffer_address(), dst.buffer_address()]
    cfg = ttnn.ReaderConfigDescriptor() if riscv == "ncrisc" else ttnn.WriterConfigDescriptor()
    kd = ttnn.KernelDescriptor(kernel_source=K, core_ranges=core, compile_time_args=ct, runtime_args=rt, config=cfg)
    ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[cb]))
    out = ttnn.to_torch(dst).to(torch.int64) & 0xFFFFFFFF
    ref = src_t.to(torch.int64) & 0xFFFFFFFF
    noc = 0 if riscv == "ncrisc" else 1
    dbg = out[24]
    for n in range(2):
        xs = [(int(v) & 63, int(v) >> 6) for v in dbg[n * 8 : (n + 1) * 8]]
        print(f"PROBE table noc{n} bank->(x,y): {xs}")
    print(f"PROBE bank_to_dram_offset: {[int(v) for v in dbg[16:24]]}")
    print(f"PROBE env DRISC={os.environ.get('TT_METAL_ENABLE_BLACKHOLE_DRAM_PROGRAMMABLE_CORES', 'unset')}")
    for b in range(8):
        row = []
        for s in range(3):
            o = out[b * 3 + s]
            if torch.equal(o, ref[b]):
                row.append("DRAM")
            elif bool((o == 0xDEADBEEF).all()):
                row.append("untouched")
            else:
                row.append(f"OTHER(first={int(o[0]):#x})")
        print(f"PROBE noc{noc} bank{b} sub0..2: {row}")


@pytest.mark.parametrize("riscv", ["ncrisc", "brisc"])
def test_probe(device, riscv):
    _run(device, riscv)
