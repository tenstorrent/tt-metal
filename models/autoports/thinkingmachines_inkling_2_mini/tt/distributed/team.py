# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Independent Q/K/V controller groups feeding paired-column projection workers."""

import ttnn

from ..fabric import LINKS, TRANSPORT, fp32_cb
from ..layer import buffer, kernel

SOURCES = 72
PER_LINK = SOURCES // LINKS


def consumers():
    """Assign each worker two adjacent channels from the same controller."""
    for group, (first, end) in enumerate(((0, 52), (52, 61), (61, 70))):
        width = (end - first + 1) // 2
        for local, column in enumerate(range(first, end, 2)):
            yield group, local, width, column, min(2, end - column)


def project(exchange, flags, tensors, sources, out, qkv, ctrl, controlled, blocks, compute):
    from . import _banks

    def rect(a, b, c, d):
        return ttnn.CoreRange(ttnn.CoreCoord(a, b), ttnn.CoreCoord(c, d))

    if exchange.multicast or out.shape[0] % 128:
        raise ValueError("Expected complete 128-row steps on the standard workers")
    f = exchange.fabric
    writers = ttnn.CoreRangeSet([rect(0, 0, 10, 5), rect(0, 6, 5, 6)])
    readers = ttnn.CoreRangeSet([rect(6, 6, 10, 6), rect(0, 7, 10, 8), rect(2, 9, 10, 9)])
    all_cores = ttnn.CoreRangeSet([rect(0, 0, 10, 9)])
    consumers_xy = [ttnn.CoreCoord(i % 11, i // 11) for i in range(72, 110) if i not in (99, 100)]
    dest = [f.mesh.worker_core_from_logical_core(c) for c in consumers_xy]
    dstxy = [c.x | (c.y << 8) for c in dest]
    allocation = list(consumers())
    assert len(allocation) == len(dest) == 36
    origins = [0, 26, 31]
    cbs = _banks(writers, all_cores, producer=True)
    cbs.extend(
        (
            buffer(readers, 0, ttnn.bfloat16, 288),
            buffer(readers, 1, ttnn.bfloat16, 144),
            fp32_cb(17, 4, readers),
            fp32_cb(18, 4, readers),
        )
    )
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in range(8)]
    flags = [
        v
        for v in flags
        if v[0]
        not in (
            "INK_ROW_SQUARE",
            "INK_WIDE_SHARE_W",
            "INK_ROW_SPLIT",
            "INK_ROW_OWNER",
            "INK_ROW_PREFETCH",
            "INK_ROW_CAST",
        )
    ]
    active = {name for name, _ in flags}
    required = ("INK_ROW_STREAM", "INK_ROW_PULL", "INK_ROW_PRODUCER")
    flags.extend((v, "1") for v in required if v not in active)
    routes = [(step, link) for step in range(2) for link in range(LINKS)]
    addresses = [t.buffer_address() for t in sources]
    for start in range(0, out.shape[0], 1024):
        tiles = min(out.shape[0] - start, 1024) // 32
        slots = tiles // 4
        program = ttnn.MeshProgramDescriptor()
        for rank, coord in enumerate(f.coords):
            read, write, math = [], [], []
            for i, c in enumerate(exchange.coords[:SOURCES]):
                group, local = divmod(i, 24)
                port = f.ports[i // PER_LINK]
                args = [local, group, tiles, blocks, int(controlled), 0, 3, rank, start]
                members = exchange.xy[group * 24 : (group + 1) * 24]
                first = origins[group]
                read.append((c, [*args, qkv.buffer_address(), ctrl.buffer_address(), *addresses]))
                write.append(
                    (
                        c,
                        [
                            *args,
                            *addresses,
                            out.buffer_address(),
                            out.buffer_address(),
                            *members,
                            port.x,
                            port.y,
                            *exchange.addresses,
                            *dstxy[first : first + 3],
                        ],
                    )
                )
                math.append((c, args))
            pulls, stores, products = [], [], []
            for c, (group, local, size, col, valid) in zip(consumers_xy, allocation, strict=True):
                header = [local, size, slots, rank, start // 32, col, valid]
                members = exchange.xy[group * 24 : (group + 1) * 24]
                first = origins[group]
                pulls.append((c, [*header, qkv.buffer_address(), *members, *dstxy[first : first + size]]))
                stores.append((c, [*header, out.buffer_address()]))
                products.append((c, header))
            kernels = [
                kernel(
                    "../distributed/reader.cpp", writers, [qkv, sources[0]], ttnn.ReaderConfigDescriptor(), read, flags
                ),
                kernel(
                    "../distributed/writer.cpp", writers, [sources[0], out], ttnn.WriterConfigDescriptor(), write, flags
                ),
                kernel("../distributed/compute.cpp", writers, [], compute, math, flags),
                kernel("../distributed/consumer_reader.cpp", readers, [qkv], ttnn.ReaderConfigDescriptor(), pulls),
                kernel("../distributed/consumer_writer.cpp", readers, [out], ttnn.WriterConfigDescriptor(), stores),
                kernel("../distributed/consumer_compute.cpp", readers, [], compute, products),
            ]
            seed = ttnn.ProgramDescriptor(
                kernels=kernels + [exchange._transport(rank, step, link, slots, [], flags) for step, link in routes],
                cbs=cbs,
                semaphores=sems,
            )
            for step, link in routes:
                peer = rank ^ (1 if step == 0 else 3)
                conn = ttnn.setup_fabric_connection(f.mesh, f.nodes[rank], f.nodes[peer], link, seed, TRANSPORT[link])
                kernels.append(exchange._transport(rank, step, link, slots, conn, flags))
            program[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=kernels, cbs=cbs, semaphores=list(seed.semaphores)
            )
        ttnn.generic_op(tensors, program)
    return out
