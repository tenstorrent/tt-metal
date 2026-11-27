# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Stage 1 (a_round_latency): raw multicast capability on the 11x10 rectangle, 256 KB per iteration.

Run: scripts/run_safe_pytest.sh <this file> -s     (timestamps from the device wall clock, no profiler needed)
Prints per-config median per-iteration us and effective GB/s (bytes landed on every core / time)."""

import statistics
from pathlib import Path

import pytest
import ttnn

K = Path(__file__).parent / "kernels" / "mcast_bw.cpp"
NB = 256 * 1024
ITERS = 10
GX, GY = 11, 10
CLK = 1.35e3  # cycles per us

# name -> list of senders (x, y, risc, noc, nbytes, offset, chunk, posted, linked, start_delay[, split0])
CFGS = {
    "posted_two_noc_same_core": [
        (0, 0, 0, 1, NB // 2, 0, 16384, 1, 1, 0),
        (0, 0, 1, 0, NB // 2, NB // 2, 16384, 1, 1, 0),
    ],
    "brisc_split_noc0_nonposted": [(0, 0, 0, 1, NB // 2, 0, 16384, 0, 1, 0, NB // 2)],
    "brisc_split_noc0_posted": [(0, 0, 0, 1, NB // 2, 0, 16384, 1, 1, 0, NB // 2)],
    "brisc_split_noc0_posted_3_3": [(3, 3, 0, 1, NB // 2, 0, 16384, 1, 1, 0, NB // 2)],
    "base_noc1_16k": [(0, 0, 0, 1, NB, 0, 16384, 0, 1, 0)],
    "posted_noc1": [(0, 0, 0, 1, NB, 0, 16384, 1, 1, 0)],
    "unlinked_noc1": [(0, 0, 0, 1, NB, 0, 16384, 0, 0, 0)],
    "chunk8k_noc1": [(0, 0, 0, 1, NB, 0, 8192, 0, 1, 0)],
    "chunk4k_noc1": [(0, 0, 0, 1, NB, 0, 4096, 0, 1, 0)],
    "noc0_single": [(0, 0, 1, 0, NB, 0, 16384, 0, 1, 0)],
    "inj_3_3_noc1": [(3, 3, 0, 1, NB, 0, 16384, 0, 1, 0)],
    "inj_7_6_noc1": [(7, 6, 0, 1, NB, 0, 16384, 0, 1, 0)],
    "two_noc_same_core": [(0, 0, 0, 1, NB // 2, 0, 16384, 0, 1, 0), (0, 0, 1, 0, NB // 2, NB // 2, 16384, 0, 1, 0)],
    "two_cores_noc1": [(0, 0, 0, 1, NB // 2, 0, 16384, 0, 1, 0), (3, 3, 0, 1, NB // 2, NB // 2, 16384, 0, 1, 0)],
    "two_cores_noc1_far": [(0, 0, 0, 1, NB // 2, 0, 16384, 0, 1, 0), (7, 6, 0, 1, NB // 2, NB // 2, 16384, 0, 1, 0)],
    "half_noc1_alone": [(0, 0, 0, 1, NB // 2, 0, 16384, 0, 1, 0)],
}


def _virt(device, x, y):
    v = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    return v.x, v.y


def _run(device, senders):
    import torch  # local: no global torch import under ttnn/

    allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, GY - 1))])
    cb = ttnn.CBDescriptor(
        total_size=NB + 4096,
        core_ranges=allc,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
    )
    out = ttnn.from_torch(
        torch.zeros(8, 32, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    o_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    lo, hi = _virt(device, 0, 0), _virt(device, GX - 1, GY - 1)
    kernels = []
    for i, sd in enumerate(senders):
        x, y, risc, noc, nb, off, chunk, posted, linked, delay = sd[:10]
        split0 = sd[10] if len(sd) > 10 else 0
        s, e = (lo, hi) if noc == 0 else (hi, lo)
        rt = ttnn.RuntimeArgs()
        rt[x][y] = [s[0], s[1], e[0], e[1], out.buffer_address(), i, lo[0], lo[1], hi[0], hi[1]]
        cfg = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0 if risc == 0 else ttnn.DataMovementProcessor.RISCV_1,
            noc=ttnn.NOC.NOC_0 if noc == 0 else ttnn.NOC.NOC_1,
        )
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(K),
                core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))]),
                compile_time_args=[
                    nb,
                    ITERS,
                    chunk,
                    posted,
                    linked,
                    GX * GY - 1,
                    off,
                    0,
                    NB + 256 * (1 + i),
                    delay,
                    0,
                    split0,
                ]
                + o_ct,
                runtime_args=rt,
                config=cfg,
            )
        )
    desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb])
    ttnn.generic_op([out], desc)
    res = ttnn.to_torch(out).to(torch.int64) & 0xFFFFFFFF
    return res


@pytest.mark.parametrize("cfg", list(CFGS))
def test_mcast_bw(device, cfg):
    senders = CFGS[cfg]
    res = _run(device, senders)
    rows = []
    for i, s in enumerate(senders):
        per = [int(v) for v in res[i, 2 : 2 + ITERS]]
        med = statistics.median(per[1:]) / CLK
        rows.append((i, s[4], med, int(res[i, 0]) / CLK / ITERS, int(res[i, 1])))
    starts = [r[4] for r in rows]
    skew = (max(starts) - min(starts)) / CLK
    total_bytes = sum(s[4] + (s[10] if len(s) > 10 else 0) for s in senders)
    worst = max(r[2] for r in rows)
    print(
        f"\nMCBW {cfg}: per-sender median us/iter "
        + " ".join(f"[{r[0]}:{r[1]//1024}KB {r[2]:.2f}us avg {r[3]:.2f}]" for r in rows)
        + f" start-skew {skew:.2f}us  -> {total_bytes / 1e3 / worst:.1f} GB/s landed"
    )
