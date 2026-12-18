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
from .projected import all_cores, producers


class WideReduce:
    """Keep the object alive across trace capture and replays, including the associated fabric semaphores."""

    def __init__(
        self, mesh, *, group=0, coalesce=False, block=False, share=False, packed=False, vector=False, signs=False
    ):
        if group not in (0, 4, 8, 16, 32):
            raise ValueError("Use 4, 8, 16 or 32 tiles per group, or 0 for whole stripes")
        self.group = group
        self.block, self.share = block, share
        self.flags = [("INK_SUM_GROUP", str(group))] if group else []
        if signs:
            self.flags.append(("INK_TP_SIGNS", "1"))
        if vector:
            self.flags.append(("INK_SUM_VECTOR", "1"))
        if packed:
            self.flags.append(("INK_PACK_PROMPTS", "1"))
        if coalesce:
            if not group:
                raise ValueError("Only grouped sums have a final acknowledgement per group")
            self.flags.append(("INK_SUM_COALESCE", "1"))
        if ttnn.get_tt_fabric_max_payload_size_bytes() < 4096:
            raise ValueError("The 1D fabric must support FP32 tiles in a single 4096-byte packet")
        self.fabric = Fabric(mesh, valid_rows=32, phases=1)
        self.counters = [ttnn.create_global_semaphore(mesh, WORKER_SET, 0) for _ in range(2)]
        self.counter_addrs = [int(ttnn.get_global_semaphore_address(s)) for s in self.counters]
        self.coords, _ = workers(72)

    def _transport(self, step, link, blocks, connection, extra):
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
            self.flags + extra,
        )

    def _workers(self, rank, x, out, blocks, aux, conv, extra):
        compute = fp32_compute_config(
            unpack_to_dest_fp32=(0, 1, 2, 16), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False
        )
        flags = self.flags + ([("INK_WIDE_CONV", "1")] if aux else [])
        compute.enable_trisc2_rvv = bool(aux)
        addresses = [t.buffer_address() for t in aux]
        args = []
        for i, coord in enumerate(self.coords):
            link, slot = divmod(i, PER_LINK)
            port = self.fabric.ports[link]
            args.append((coord, [x.buffer_address(), i, blocks, slot, port.x, port.y, *self.counter_addrs]))
        return [
            kernel(
                "../wide_reduce/worker.cpp", WORKER_SET, [x], ttnn.ReaderConfigDescriptor(), args, self.flags + extra
            ),
            kernel(
                "../wide_reduce/worker.cpp",
                WORKER_SET,
                [out, *aux],
                ttnn.WriterConfigDescriptor(),
                [(c, [out.buffer_address(), i, blocks, *addresses, *conv]) for i, c in enumerate(self.coords)],
                flags,
            ),
            kernel(
                "../wide_reduce/worker.cpp",
                WORKER_SET,
                [],
                compute,
                [(c, [rank, blocks, *conv]) for c in self.coords],
                flags,
            ),
        ]

    def program(
        self,
        x,
        out,
        *,
        base=None,
        history=None,
        taps=None,
        pages=None,
        start=0,
        valid_rows=None,
        add_base=False,
        dynamic=False,
        projection=None,
    ):
        rows, width = x.shape
        if rows < 32 or rows > 2048 or rows % 32 or width != 2304 or tuple(out.shape) != tuple(x.shape):
            raise ValueError((x.shape, out.shape))
        if x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT or out.dtype != ttnn.float32:
            raise ValueError("Expected FP32 tiled input and FP32 output")
        aux, conv = [], []
        if history is None:
            if any(t is not None for t in (base, taps, pages, valid_rows)) or add_base or start or dynamic:
                raise ValueError("Convolution requires a history ring")
            if out.layout != ttnn.TILE_LAYOUT:
                raise ValueError("Expected tiled sum")
        else:
            if dynamic:
                start, valid_rows = 0, rows
            valid = rows if valid_rows is None else int(valid_rows)
            if not 1 <= valid <= rows or start < 0:
                raise ValueError((start, valid, rows))
            if pages is None or pages.layout != ttnn.ROW_MAJOR_LAYOUT or pages.dtype != ttnn.int32:
                raise ValueError("Expected the decoder's int32 page table")
            if len(pages.shape) != 2 or pages.shape[1] % 8 or start + valid > 128 * pages.shape[1]:
                raise ValueError((pages.shape, start, valid))
            if dynamic and (pages.shape[1] % 16 or pages.shape[1] < 32):
                raise ValueError("Dynamic convolution requires 16 spare entries after the padded page table")
            if base is None and not add_base:
                base = out
            if any(
                t is None or t.layout != ttnn.ROW_MAJOR_LAYOUT or t.dtype != ttnn.float32
                for t in (out, base, history, taps)
            ):
                raise ValueError("Expected row-major FP32 base, history, taps and output")
            if tuple(base.shape) != tuple(x.shape) or tuple(taps.shape) != (72, 128):
                raise ValueError((base.shape, taps.shape))
            if len(history.shape) != 2 or history.shape[0] % 3 or history.shape[1] != 2304:
                raise ValueError(history.shape)
            aux = [base, history, taps, pages]
            conv = [int(start), valid, int(add_base), int(pages.shape[1]) if dynamic else 0]
        blocks = rows // 32
        # Transport cores address the same slots on the source and target workers.
        # Give them the same CB map, so every offset is identical.
        cbs = [fp32_cb(i, blocks, PARTICIPANTS) for i in (0, 1, 2, 16)]
        cbs += [fp32_cb(i, n, PARTICIPANTS) for i, n in ((3, 1), (5, 16), (6, 16), (17, 2), (18, 1))]
        if aux:
            cbs.extend(fp32_cb(i, n, PARTICIPANTS) for i, n in ((19, 2), (20, 1), (21, 4)))
        sems = [ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, PARTICIPANTS, 0) for i in (0, 1)]
        extra = []
        producer_kernels = []
        if projection is not None:
            if self.group not in (4, 8):
                raise ValueError("Projection requires four- or eight-tile reduction groups")
            extra = [("INK_SUM_PROJECT", "1")]
            producer_kernels, banks = producers(
                self.fabric.mesh, self.fabric.workers, blocks, *projection, block=self.block, share=self.share
            )
            # CB0 spans the full grid. The writer's local base is the remote
            # address of CB0 on each of the two target reduction workers.
            cbs[0] = fp32_cb(0, blocks, all_cores())
            cbs.extend(banks)
            sems.append(ttnn.SemaphoreDescriptor(2, ttnn.CoreType.WORKER, all_cores(), 0))
            if self.share:
                sems.extend(ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, all_cores(), 0) for i in (3, 4))
        program = ttnn.MeshProgramDescriptor()
        f = self.fabric
        for rank, coord in enumerate(f.coords):
            local = self._workers(rank, x, out, blocks, aux, conv, extra) + producer_kernels
            paths = [(step, link) for step in (0, 1) for link in range(LINKS)]
            seed = ttnn.ProgramDescriptor(
                kernels=local + [self._transport(step, link, blocks, [], extra) for step, link in paths],
                cbs=cbs,
                semaphores=sems,
            )
            for step, link in paths:
                peer = rank ^ (1 if step == 0 else 3)
                conn = ttnn.setup_fabric_connection(f.mesh, f.nodes[rank], f.nodes[peer], link, seed, TRANSPORT[link])
                local.append(self._transport(step, link, blocks, conn, extra))
            program[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=local, cbs=cbs, semaphores=list(seed.semaphores)
            )
        return program

    def run(
        self,
        x,
        out,
        *,
        base=None,
        history=None,
        taps=None,
        pages=None,
        start=0,
        valid_rows=None,
        add_base=False,
        dynamic=False,
        projection=None,
    ):
        """Reduce to a tiled sum or, with history, a row-major convolved residual."""
        program = self.program(
            x,
            out,
            base=base,
            history=history,
            taps=taps,
            pages=pages,
            start=start,
            valid_rows=valid_rows,
            add_base=add_base,
            dynamic=dynamic,
            projection=projection,
        )
        aux = [] if history is None else [base if base is not None else out, history, taps, pages]
        ttnn.generic_op([x, *(projection or ()), *aux, out], program)
        return out
