# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TP4 FP32 sum in one program with two pipelined pair exchanges."""

import ttnn

from ..fabric import (
    LINKS,
    PARTICIPANTS,
    PER_LINK,
    TRANSPORT,
    WORKER_SET,
    Fabric,
    fp32_cb,
    fp32_compute_config,
)
from ..layer import kernel, workers


class WideReduce:
    """Keep the object alive across trace capture and replays, including the associated fabric semaphores."""

    def __init__(self, mesh):
        if ttnn.get_tt_fabric_max_payload_size_bytes() < 4096:
            raise ValueError("The 1D fabric must support FP32 tiles in a single 4096-byte packet")
        self.fabric = Fabric(mesh, valid_rows=32, phases=1)
        self.counters = [ttnn.create_global_semaphore(mesh, WORKER_SET, 0) for _ in range(2)]
        self.counter_addrs = [int(ttnn.get_global_semaphore_address(s)) for s in self.counters]
        self.coords, _ = workers(72)

    def _transport(self, step, link, blocks, connection):
        physical = self.fabric.workers[link * PER_LINK : (link + 1) * PER_LINK]
        args = [
            self.fabric.sems[step],
            self.counter_addrs[step],
            *[c.x | (c.y << 8) for c in physical],
            *connection,
        ]
        core = TRANSPORT[link]
        return kernel(
            "../wide_reduce/transport.cpp",
            ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
            [],
            ttnn.WriterConfigDescriptor() if step == 0 else ttnn.ReaderConfigDescriptor(),
            [(core, [blocks, *args])],
        )

    def _workers(self, rank, x, out, blocks):
        compute = fp32_compute_config(
            unpack_to_dest_fp32=(0, 1, 2, 16), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
        )
        args = []
        for i, coord in enumerate(self.coords):
            link, slot = divmod(i, PER_LINK)
            port = self.fabric.ports[link]
            args.append((coord, [x.buffer_address(), i, blocks, slot, port.x, port.y, *self.counter_addrs]))
        return [
            kernel("../wide_reduce/worker.cpp", WORKER_SET, [x], ttnn.ReaderConfigDescriptor(), args),
            kernel(
                "../wide_reduce/worker.cpp",
                WORKER_SET,
                [out],
                ttnn.WriterConfigDescriptor(),
                [(c, [out.buffer_address(), i, blocks]) for i, c in enumerate(self.coords)],
            ),
            kernel("../wide_reduce/worker.cpp", WORKER_SET, [], compute, [(c, [rank, blocks]) for c in self.coords]),
        ]

    def program(self, x, out):
        rows, width = x.shape
        if rows < 32 or rows > 2048 or rows % 32 or width != 2304 or tuple(out.shape) != tuple(x.shape):
            raise ValueError((x.shape, out.shape))
        if any(t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT for t in (x, out)):
            raise ValueError("Expected FP32 tile tensors")
        blocks = rows // 32
        # Transport cores address the same slots on the source and target workers.
        # Give them the same CB map, so every offset is identical.
        cbs = [fp32_cb(i, blocks, PARTICIPANTS) for i in (0, 1, 2, 16)]
        cbs += [fp32_cb(i, n, PARTICIPANTS) for i, n in ((3, 1), (5, 16), (6, 16), (17, 2), (18, 1))]
        sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, PARTICIPANTS, 0) for i in (0, 1)]
        program = ttnn.MeshProgramDescriptor()
        f = self.fabric
        for rank, coord in enumerate(f.coords):
            local = self._workers(rank, x, out, blocks)
            paths = [(step, link) for step in (0, 1) for link in range(LINKS)]
            seed = ttnn.ProgramDescriptor(
                kernels=local + [self._transport(step, link, blocks, []) for step, link in paths],
                cbs=cbs,
                semaphores=sems,
            )
            for step, link in paths:
                peer = rank ^ (1 if step == 0 else 3)
                conn = ttnn.setup_fabric_connection(f.mesh, f.nodes[rank], f.nodes[peer], link, seed, TRANSPORT[link])
                local.append(self._transport(step, link, blocks, conn))
            program[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=local, cbs=cbs, semaphores=list(seed.semaphores)
            )
        return program

    def run(self, x, out):
        ttnn.generic_op([x, out], self.program(x, out))
        return out
