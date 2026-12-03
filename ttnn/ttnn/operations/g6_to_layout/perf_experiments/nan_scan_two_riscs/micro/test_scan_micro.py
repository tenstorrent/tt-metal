# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""nan_scan_two_riscs micro-benchmark: RISC load cost and bfp8 NaN scan cycles on one core (BRISC and NCRISC),
L1 data cache off / on. Prints MICRO lines; the numbers are wall-clock cycles (1350 MHz).

    scripts/run_safe_pytest.sh <this file> --import-mode=prepend
"""

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

pytestmark = pytest.mark.use_module_device

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent / "cand" / "kernels"
SPECIALS = (0x8000, 0x0001, 0x8001, 0x007F, 0x7F80, 0xFF80, 0x7FC1)


def _c29s_input():
    g = torch.Generator()
    g.manual_seed(1234)
    shape = (1, 32, 64, 256)
    x = torch.randn(shape, dtype=torch.bfloat16, generator=g)
    flat = x.reshape(-1).view(torch.int16)
    count = int(flat.numel() * 0.01)
    pos = torch.randint(0, flat.numel(), (count,), generator=g)
    table = torch.tensor([b - 0x10000 if b >= 0x8000 else b for b in SPECIALS], dtype=torch.int16)
    flat[pos] = table[torch.randint(0, len(SPECIALS), (count,), generator=g)]
    return x


NAMES = ["ld_indep256", "ld_dep256", "scan5_local", "nan_count", "scan5_l1list", "exp_only5"]


@pytest.mark.parametrize("risc", ["brisc", "ncrisc"])
def test_scan_micro(device, risc):
    x = _c29s_input()
    t = ttnn.from_torch(
        x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    out = ttnn.from_torch(
        torch.zeros((1, 1, 32, 512), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    n_tiles = 5
    cbs = [
        ttnn.CBDescriptor(
            total_size=n_tiles * 1088,
            core_ranges=core,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat8_b, page_size=1088)],
        ),
        ttnn.CBDescriptor(
            total_size=4096,
            core_ranges=core,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=4096)],
        ),
    ]
    # Geometry args 0..6 (unused here but read by the shared header): cols 8, image rows 2, H, W, 1, 5, 32.
    ct = [8, 2, 64, 256, 1, 5, 32, 0, 1, n_tiles]
    ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    ct += ttnn.TensorAccessorArgs(out).get_compile_time_args()
    rt = ttnn.RuntimeArgs()
    rt[0][0] = [t.buffer_address(), out.buffer_address(), 16]
    config = ttnn.WriterConfigDescriptor() if risc == "brisc" else ttnn.ReaderConfigDescriptor()
    k = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "scan_micro.cpp"),
        core_ranges=core,
        compile_time_args=ct,
        runtime_args=rt,
        defines=[(d, "1") for d in os.environ.get("MICRO_DEFINES", "").split(",") if d],
        config=config,
    )
    desc = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs)
    # The kernel includes the candidate headers.
    ttnn.generic_op([t, out], desc)
    r = ttnn.to_torch(out).reshape(-1)[:16].tolist()
    for p, tag in ((0, "cache_off"), (1, "cache_on")):
        vals = r[p * 6 : (p + 1) * 6]
        print(f"MICRO {risc} {tag} " + " ".join(f"{n}={v}" for n, v in zip(NAMES, vals)))
