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


def mem_merge(kv, qo, valid, *, scale, mu, marker_dim):
    """kv: per window frame t (oldest first, K frames) a (k, v, b) triple: batch b of [B, H, P, dp] interleaved tile
    tensors, all bf16 or all bf8; or (kv, None, b): batch b of a [B, 1, P, 2 * H * dp] kv linear output (K | V). qo: (q, o, b) for the last len(qo) frames only (earlier frames only provide keys, e.g. received
    from another chip). valid: [1, 1, 32, 32 * K] bf16, tile j all 1.0 (frame j valid) or 0.0.
    Writes the result into the o tensors."""
    K, T0 = len(kv), len(kv) - len(qo)
    _, H, P, dp = (int(x) for x in qo[0][0].shape)
    assert 0 <= T0 and P % 32 == 0 and dp % 32 == 0 and marker_dim // 32 == dp // 32 - 1
    Rt, Dt = P // 32, dp // 32
    dev = kv[0][0].device()
    units = [(h, r) for h in range(H) for r in range(Rt)]
    g = dev.compute_with_storage_grid_size()
    nc = min(len(units), g.x * g.y)
    cores = [(i % g.x, i // g.x) for i in range(nc)]
    core_set = ttnn.num_cores_to_corerangeset(nc, g, True)

    def kv_arg(k, v, b):  # v None: k is [B, 1, P, 2 * H * dp], every head's K then every head's V (a kv linear)
        if v is None:
            base = b * Rt * 2 * H * Dt
            return k.buffer_address(), k.buffer_address(), base, base + H * Dt, Dt, 2 * H * Dt
        return k.buffer_address(), v.buffer_address(), b * H * Rt * Dt, b * H * Rt * Dt, Rt * Dt, Dt

    kv_args = [x for e in kv for x in kv_arg(*e)]
    qo_args = [x for q, o, b in qo for x in (q.buffer_address(), o.buffer_address(), b)]
    o_args = [x for _, o, b in qo for x in (o.buffer_address(), b)]
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(cores):
        mine = units[i::nc]
        flat = [v for hr in mine for v in hr]
        rd[x][y] = [valid.buffer_address(), len(mine), *kv_args, *qo_args, *flat]
        wr[x][y] = [len(mine), *o_args, *flat]
        cp[x][y] = [len(mine)]

    kvdt = kv[0][0].dtype
    assert all(t.dtype == kvdt for k, v, _ in kv for t in (k, v) if t is not None) and kvdt in (
        ttnn.bfloat16,
        ttnn.bfloat8_b,
    )

    def cb(idx, n, dtype=ttnn.bfloat16):
        page = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.float32: 4096}[dtype]
        return ttnn.CBDescriptor(
            total_size=n * page,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)],
        )

    f32 = ttnn.float32
    qdt = qo[0][0].dtype  # q / o (and the merged output, written over o) bf16 or bf8
    assert all(t.dtype == qdt for q, o, _ in qo for t in (q, o)) and qdt in (ttnn.bfloat16, ttnn.bfloat8_b)
    cbs = [cb(0, 2 * Dt, qdt), cb(1, 2 * Dt, qdt), cb(2, K * Dt, kvdt), cb(3, K * Dt, kvdt), cb(4, K), cb(5, 1)]
    cbs += [cb(6, 1), cb(7, 1, f32), cb(8, Dt, f32), cb(16, 2 * Dt, qdt), cb(24, 1), cb(25, 1, f32), cb(26, 1, f32)]
    cbs += [cb(27, 2, f32), cb(28, Dt), cb(29, 1, f32), cb(30, 1, f32), cb(31, 2 * Dt, f32)]
    ta = list(ttnn.TensorAccessorArgs(kv[0][0]).get_compile_time_args())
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
                compile_time_args=[K, H, Rt, Dt, marker_dim % 32, T0, *ta],
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "mem_merge_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[K, H, Rt, Dt, T0, *ta],
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "mem_merge_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=core_set,
                compile_time_args=[K, Dt, _bits(scale), _bits(-mu), T0],
                runtime_args=cp,
                config=ccfg,
            ),
        ],
        cbs=cbs,
        semaphores=[],
    )
    ins = list(
        {id(t): t for t in [x for k, v, _ in kv for x in (k, v) if x is not None] + [q for q, _, _ in qo]}.values()
    )
    outs = list({id(o): o for _, o, _ in qo}.values())
    ttnn.generic_op([*ins, valid, *outs], desc)
