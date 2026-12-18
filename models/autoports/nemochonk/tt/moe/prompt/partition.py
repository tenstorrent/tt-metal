# SPDX-License-Identifier: Apache-2.0
"""Round-robin group assignment with 3 complete W1/W2 pipelines."""
import ttnn

from ...dense import BF16, args, coords, stream
from ...terminal.head import compute
from .. import ranges
from .grouped import Pipeline, kernel, placement, raw


def parts(layer, rows, ids, latent, out, m):
    assert m in (16, 32)
    assert not Pipeline.multicast and not Pipeline.combined_writes
    mesh = layer.mesh
    up, down, _, other = placement(mesh)
    up = [c for i, c in enumerate(up) if i % 4 < 3]
    planner = other[0]
    plan = ranges([planner])
    workers = ranges(up + down)
    grid = workers.merge(plan)
    capacity = min(10 * rows, (10 * rows + (m - 1) * 512) // m)
    size = (capacity + 1) * 32 * ((m + 17) // 16)
    page = m * 64
    lead = Pipeline.ahead
    assert 2 <= lead <= 16
    common = stream._BankStreamOp.__new__(stream._BankStreamOp)
    common.cores = workers
    cb = common._cb
    # CB16 has the same address on every producer and consumer. W2 uses
    # it as a latent staging area. W1 wraps after 2*lead output groups.
    cbs = [
        raw(grid, 20, size),
        raw(plan, 22, 128 * rows + 2048),
        raw(workers, 24, 8 * 16),
        cb(16, BF16, page, 8 * lead, tiny=True, rows=m),
        cb(1, ttnn.bfloat8_b, 1088, 2 * 96),
    ]
    kplan = kernel(
        "plan.cpp",
        plan,
        ttnn.ReaderConfigDescriptor(),
        [rows, 0, *ttnn.TensorAccessorArgs(ids).get_compile_time_args()],
        args(planner, [ids.buffer_address(), *coords(mesh, up + down)]),
        group_rows=m,
    )
    kplan.defines = [*kplan.defines, ("NEMO_PLAN_WORKERS", "48")]
    kernels = [kplan]
    address = coords(mesh, [planner])[0]
    for cores, peers, weights, k in [(up, down, layer.up, 24), (down, up, layer.down, 32)]:
        common.cores = active = ranges(cores)
        cbs.append(cb(0, BF16, page, 2 * k, tiny=True, rows=m))
        if k == 32:
            cbs.extend([raw(active, 23, rows * 192), cb(17, BF16, page, 6, tiny=True, rows=m)])
        rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        endpoints = coords(mesh, peers)
        for i, c in enumerate(cores):
            bank, lane = divmod(i, 3)
            rd[c.x][c.y] = [bank, lane, *[w.buffer_address() for w in weights]]
            wr[c.x][c.y] = [bank, lane, address, latent.buffer_address(), out.buffer_address(), *endpoints[lane::3]]
        ct = [k, capacity, rows]
        kernels.extend(
            [
                kernel("partition_weights.cpp", active, ttnn.ReaderConfigDescriptor(), ct, rd, group_rows=m),
                kernel(
                    "partition_io.cpp",
                    active,
                    ttnn.WriterConfigDescriptor(),
                    [*ct, *ttnn.TensorAccessorArgs(latent).get_compile_time_args()],
                    wr,
                    group_rows=m,
                ),
                kernel("partition_compute.cpp", active, compute(), ct, [], group_rows=m),
            ]
        )
    sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, grid, 0) for i in [1, 2, 5]]
    return kernels, cbs, sems, [ids, latent, *layer.up, *layer.down, out]
