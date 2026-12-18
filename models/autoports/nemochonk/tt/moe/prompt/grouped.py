# SPDX-License-Identifier: Apache-2.0
"""Build and execute grouped M8 expert tiles in device routing order."""

from pathlib import Path

import ttnn

from ...dense import BF16, args, coords, stream
from ...terminal.head import compute
from .. import ranges

HERE = Path(__file__).resolve().parent


def placement(mesh):
    grid = mesh.compute_with_storage_grid_size()
    free = {(x, y) for x in range(grid.x) for y in range(grid.y)} - {(0, 1), (0, 2)}
    groups = []
    banks = stream.bank_workers(mesh)
    for n in [4, 3, 4]:
        group = []
        for bank in banks:
            for _ in range(n):
                xy = min(free, key=lambda p: (2 * abs(p[1] - bank.y) + abs(p[0] - bank.x), p))
                free.remove(xy)
                group.append(ttnn.CoreCoord(*xy))
        groups.append(group)
    return (*groups, [ttnn.CoreCoord(*c) for c in sorted(free)])


def raw(cores, index, size):
    return ttnn.CBDescriptor(
        total_size=size,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.uint32, page_size=32)],
    )


def kernel(name, grid, config, ct, rt):
    return ttnn.KernelDescriptor(
        kernel_source=str(HERE / name), core_ranges=grid, compile_time_args=ct, runtime_args=rt, config=config
    )


def expert_parts(layer, rows, ids, latent, out):
    assert 1 <= rows <= 256
    mesh = layer.mesh
    up, down, _, other = placement(mesh)
    plan = other[0]
    planner = ranges([plan])
    workers = ranges(up + down)
    grid = workers.merge(planner)
    # One incomplete tile per expert, plus eight rows per additional tile.
    groups = min(10 * rows, (10 * rows + 7 * 512) // 8)
    cbs = [raw(grid, 20, (groups + 1) * 32), raw(planner, 22, 128 * rows + 2048)]
    common = stream._BankStreamOp.__new__(stream._BankStreamOp)
    common.cores = workers
    cbs.append(raw(workers, 24, 32 * 16))
    cbs.append(common._cb(16, BF16, 512, groups, tiny=True, rows=8))
    kernels = [
        kernel(
            "plan.cpp",
            planner,
            ttnn.ReaderConfigDescriptor(),
            [rows, *ttnn.TensorAccessorArgs(ids).get_compile_time_args()],
            args(plan, [ids.buffer_address(), *coords(mesh, up + down)]),
        )
    ]
    for group, peers, weights in [(up, down, layer.up), (down, up, layer.down)]:
        k = len(peers)
        readers = 96 // k
        wr, rd = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        common.cores = cores = ranges(group)
        cb = common._cb
        cbs.extend([cb(0, BF16, 512, k * 4, tiny=True, rows=8), cb(1, ttnn.bfloat8_b, 1088, k * 4)])
        if k == 32:
            cbs.append(raw(cores, 23, rows * 64))
            cbs.append(cb(17, BF16, 512, 4, tiny=True, rows=8))
        address = coords(mesh, [plan])[0]
        endpoints = coords(mesh, peers)
        for i, c in enumerate(group):
            rd[c.x][c.y] = [*divmod(i, readers), *[w.buffer_address() for w in weights]]
            wr[c.x][c.y] = [i, address, latent.buffer_address(), out.buffer_address(), *endpoints]
        kernels.extend(
            [
                kernel("weights.cpp", cores, ttnn.ReaderConfigDescriptor(), [k], rd),
                kernel(
                    "exchange.cpp",
                    cores,
                    ttnn.WriterConfigDescriptor(),
                    [k, groups, rows, *ttnn.TensorAccessorArgs(latent).get_compile_time_args()],
                    wr,
                ),
                kernel("experts.cpp", cores, compute(), [k], []),
            ]
        )
    sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, grid, 0) for i in [1, 2, 3]]
    return kernels, cbs, sems, [ids, latent, *layer.up, *layer.down, out]


def bind_experts(layer, rows, ids, latent):
    out = ttnn.empty(
        [10 * rows, 1024],
        device=layer.mesh,
        dtype=BF16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    kernels, cbs, sems, tensors = expert_parts(layer, rows, ids, latent, out)
    pd = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
    return lambda: ttnn.generic_op(tensors, pd), out
