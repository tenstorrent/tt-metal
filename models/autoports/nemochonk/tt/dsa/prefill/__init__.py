# SPDX-License-Identifier: Apache-2.0
"""Paged, chunked prefill from projected queries. One sequence per program."""

from pathlib import Path

import ttnn

KERNELS = Path(__file__).resolve().parent


def bind(
    mesh,
    projected,
    out,
    pos,
    table,
    kv,
    ik_cache,
    block_size,
    tokens=None,
    selected=None,
    timing=None,
    params=None,
    worker_limit=110,
    queries=4,
):
    """Return a prefill invocation. The first absolute position comes from pos[0,0]."""
    tokens = projected.shape[-2] if tokens is None else tokens
    assert 0 < tokens <= min(projected.shape[-2], out.shape[-2])
    assert projected.shape[-1] == 2304 and out.shape[-1] == 1024
    assert kv.shape[-1] == 512 and ik_cache.shape[-1] == 128
    assert block_size > 0 and pos.shape[-1] <= 512
    assert timing is None or (timing.shape[-1] == 16 and timing.shape[-2] >= tokens)
    assert selected is None or (selected.shape[-1] == 2048 and selected.shape[-2] >= tokens)
    grid = mesh.compute_with_storage_grid_size()
    assert queries in (1, 2, 4)
    queries = min(queries, 2 if tokens < 440 else 4)
    n = min(110, worker_limit, grid.x * grid.y, (tokens + queries - 1) // queries)
    workers = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n)]
    physical = [mesh.worker_core_from_logical_core(c) for c in workers]
    peers = [(c.x << 16) | c.y for c in physical]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in workers])
    sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in range(2)]

    def cb(index, tiles, fp=False):
        page = 4096 if fp else 2048
        fmt = ttnn.CBFormatDescriptor(
            buffer_index=index, data_format=ttnn.float32 if fp else ttnn.bfloat16, page_size=page
        )
        return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=cores, format_descriptors=[fmt])

    pt_bytes = table.shape[-1] * 4
    stripe = (16384 if pt_bytes <= 131072 else 8192) * 2 // queries
    cbs = [
        cb(0, 1),
        cb(1, 4 + (pt_bytes + 2047) // 2048),
        cb(2, 4),
        cb(3, 4),
        cb(4, 1),
        cb(5, 8),
        cb(6, 4),
        cb(7, 2, True),
        cb(8, queries * (stripe + 2048) * 8 // 2048 + 8 + 4 * queries),
        cb(9, 4 * queries),
        cb(10, 8),
        cb(11, 8),
        cb(12, 16),
        cb(13, 64),
        cb(14, 1),
        cb(15, 1),
        cb(16, 64, True),
        cb(17, 1, True),
        cb(18, 64),
        cb(19, 1, True),
        cb(20, 16, True),
        cb(21, 8),
        cb(22, 1),
        cb(23, 8),
    ]
    if params is not None:
        cbs.extend(cb(i, 1, 28 <= i <= 31) for i in range(24, 33))
    tensors = [projected, pos, table, kv, ik_cache, out]
    rt = ttnn.RuntimeArgs()
    cr = ttnn.RuntimeArgs()
    for i, c in enumerate(workers):
        rt[c.x][c.y] = [
            i,
            *(a.buffer_address() for a in tensors),
            selected.buffer_address() if selected is not None else 0,
            timing.buffer_address() if timing is not None else 0,
            *peers,
            params.buffer_address() if params is not None else 0,
        ]
        cr[c.x][c.y] = [i]
    ct = [
        tokens,
        n,
        stripe,
        pos.shape[-1] * 4,
        pt_bytes,
        block_size,
        int(timing is not None),
        int(params is not None),
        queries,
    ]
    for a in tensors:
        ct.extend(ttnn.TensorAccessorArgs(a).get_compile_time_args())

    def kernel(name, args, config, grid=cores):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / name), core_ranges=grid, compile_time_args=ct, runtime_args=args, config=config
        )

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    kernels = [kernel("compute.cpp", cr, cfg)]
    for group in (0, 1):
        active = [c for c in workers if int((c.x + c.y) % 3 != 0) == group]
        if not active:
            continue
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in active])
        nocs = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
        read, write = nocs[group], nocs[1 - group]
        dm = ttnn.DataMovementConfigDescriptor
        kernels.extend(
            [
                kernel("read.cpp", rt, dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=read), grid),
                kernel("write.cpp", rt, dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=write), grid),
            ]
        )
    program = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
    if selected is not None:
        tensors.insert(-1, selected)
    if timing is not None:
        tensors.insert(-1, timing)
    if params is not None:
        tensors.insert(-1, params)
    return lambda: ttnn.generic_op(tensors, program)
