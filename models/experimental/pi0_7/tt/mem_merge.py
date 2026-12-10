# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""MEM temporal merge (one ttnn.generic_op): folds the same-patch earlier-frame keys into the spatial SDPA output.

The SDPA ran over each frame's own keys plus one marker key of score mu whose value is e[marker dim], so the output's
marker dim is m = e^mu / (Z + e^mu): the softmax normaliser comes for free. Per query (p, t), the kernel computes
  w_j = valid_j * exp(scale * q(p,t) . k(p,j) - mu + ln m),   j < t
  out = (o + sum_j w_j v(p,j)) / (1 - m + sum_j w_j)
in place over o. One core per (head, tile row) unit (16 heads x 32 tile rows = 512 units over the grid).
"""

import struct
from pathlib import Path

import ttnn

_K = Path(__file__).resolve().parent / "kernels"


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def mem_merge(qs, ks, vs, os_, valid, *, num_frames, scale, mu, marker_dim):
    """qs / ks / vs / os_: per-chunk [B, H, P, dp] interleaved bf16 tile tensors (frame t = chunk t // B, batch t % B).
    valid: [1, 1, 32, 32 * K] bf16 tile tensor, tile j all 1.0 (frame j valid) or 0.0. Writes the result into os_."""
    K, NC = num_frames, len(qs)
    B, H, P, dp = (int(x) for x in qs[0].shape)
    assert B * NC == K and P % 32 == 0 and dp % 32 == 0 and marker_dim // 32 == dp // 32 - 1
    Rt, Dt = P // 32, dp // 32
    dev = qs[0].device()
    units = [(h, r) for h in range(H) for r in range(Rt)]
    g = dev.compute_with_storage_grid_size()
    nc = min(len(units), g.x * g.y)
    cores = [(i % g.x, i // g.x) for i in range(nc)]
    core_set = ttnn.num_cores_to_corerangeset(nc, g, True)
    addr = lambda ts: [t.buffer_address() for t in ts]  # noqa: E731
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(cores):
        mine = units[i::nc]
        flat = [v for hr in mine for v in hr]
        rd[x][y] = [valid.buffer_address(), len(mine), *addr(qs), *addr(ks), *addr(vs), *addr(os_), *flat]
        wr[x][y] = [len(mine), *addr(os_), *flat]
        cp[x][y] = [len(mine)]

    def cb(idx, n, dtype=ttnn.bfloat16):
        page = 2048 if dtype == ttnn.bfloat16 else 4096
        return ttnn.CBDescriptor(
            total_size=n * page,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
        )

    f32 = ttnn.float32
    cbs = [cb(0, 2 * Dt), cb(1, 2 * Dt), cb(2, K * Dt), cb(3, K * Dt), cb(4, K), cb(5, 1), cb(6, 1)]
    cbs += [cb(7, 1, f32), cb(8, Dt, f32), cb(16, 2 * Dt), cb(24, 1), cb(25, 1, f32), cb(26, 1, f32)]
    cbs += [cb(27, 2, f32), cb(28, Dt), cb(29, 1, f32), cb(30, 1, f32), cb(31, 2 * Dt, f32)]
    ta = list(ttnn.TensorAccessorArgs(qs[0]).get_compile_time_args())
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    u2d = [ttnn.UnpackToDestMode.Default] * 64
    for i in (25, 26, 27, 29, 31):  # copied into DST and combined on the SFPU in fp32
        u2d[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    ccfg.unpack_to_dest_mode = u2d
    desc = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "mem_merge_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[K, B, H, Rt, Dt, marker_dim % 32, *ta],
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "mem_merge_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[K, B, H, Rt, Dt, *ta],
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "mem_merge_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[K, Dt, _bits(scale), _bits(-mu)],
                runtime_args=cp,
                config=ccfg,
            ),
        ],
        cbs=cbs,
        semaphores=[],
    )
    ttnn.generic_op([*qs, *ks, *vs, valid, *os_], desc)
    return os_
