# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Partition residual and gate work by row, then gather and project in one program."""

import ttnn

from ..fabric import LINKS, TRANSPORT, TRANSPORT_SET, Fabric, fp32_cb
from ..layer import buffer, kernel
from ..rectangles import cover
from ..roofline import VISITS
from ..stripe.program import buffers

PER_LINK = 48


def _banks(cores, participants, owner=False, prefetch=False, *, producer=False, up_input=False):
    def alias(kib, a, b, dtype, size):
        return ttnn.CBDescriptor(
            total_size=kib * 1024,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=a, data_format=ttnn.bfloat16, page_size=2048),
                ttnn.CBFormatDescriptor(buffer_index=b, data_format=dtype, page_size=size),
            ],
        )

    stripes = buffers(cores)
    # Keep two banks of live inputs. Give CB6 five banks so 11-page
    # advances wrap evenly within the projection weight allocation.
    stripes[0] = alias(176 if producer else 352 if owner else 440, 1, 6, ttnn.float32, 8192)
    stripes[-1] = alias(72 if producer else 576 if prefetch else 288, 0, 15, ttnn.bfloat16, 2048)
    stripes[-3] = buffer(cores, 13, ttnn.bfloat16, 6)
    if up_input:
        from ..stripe.program import alias_up_inputs

        alias_up_inputs(cores, stripes)
    return [
        fp32_cb(20, 96 if producer else 36 if prefetch else 72, participants),
        *stripes,
        fp32_cb(16, 1, cores),
        fp32_cb(17, 3, cores),
        fp32_cb(18, 2, cores),
        buffer(cores, 19, ttnn.bfloat16, 2),
        fp32_cb(21, 16, TRANSPORT_SET),
        fp32_cb(22, 16, TRANSPORT_SET),
    ]


class RowExchange:
    """Hold the two arrival and payload counters for all traced calls."""

    def __init__(self, mesh, *, multicast=False):
        if ttnn.get_tt_fabric_max_payload_size_bytes() < 4096:
            raise ValueError("Need 4096-byte packets")
        self.fabric = Fabric(mesh, valid_rows=32, phases=1)
        self.multicast = multicast
        if multicast:
            self.coords = [ttnn.CoreCoord(x, y) for y in range(9) for x in range(8)]
            self.coords.extend(ttnn.CoreCoord(x, y) for y in range(8) for x in range(8, 11))
            ranges = ((0, 71), (72, 95))
        else:
            self.coords = [ttnn.CoreCoord(i % 11, i // 11) for i in range(96)]
            ranges = ((0, 87), (88, 95))
        self.physical = [mesh.worker_core_from_logical_core(c) for c in self.coords]
        self.xy = [c.x | (c.y << 8) for c in self.physical]
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(self.coords[a], self.coords[b]) for a, b in ranges])
        self.participants = ttnn.CoreRangeSet([*self.cores.ranges(), *TRANSPORT_SET.ranges()])
        self.regions = []
        for g in range(4):
            group = self.physical[g * 24 : g * 24 + 24]
            rectangles = cover([(c.x, c.y) for c in group]) if multicast else []
            self.regions.append([len(rectangles), *(int.from_bytes(bytes(r), "little") for r in rectangles)])
        self.counters = [ttnn.create_global_semaphore(mesh, self.cores, 0) for _ in range(2)]
        self.addresses = [int(ttnn.get_global_semaphore_address(t)) for t in self.counters]

    def _transport(self, rank, step, link, slots, connection, flags):
        count = 36 if ("INK_ROW_PRODUCER", "1") in flags else PER_LINK
        coords = self.xy[link * count : (link + 1) * count]
        args = [3 * slots, self.fabric.sems[step], self.addresses[step], rank, *coords, *connection]
        core = TRANSPORT[link]
        return kernel(
            "../distributed/transport.cpp",
            ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
            [],
            ttnn.WriterConfigDescriptor() if step == 0 else ttnn.ReaderConfigDescriptor(),
            [(core, args)],
            [
                f
                for f in flags
                if f[0] in ("INK_ROW_STREAM", "INK_ROW_ACK", "INK_ROW_SQUARE", "INK_ROW_PAIRS", "INK_ROW_PRODUCER")
            ],
        )

    def front(self, visit, w, states, prior, out, *, mlp, variant, low_x=None, counters=None):
        if ("INK_ROW_CAST" in variant) != self.multicast:
            raise ValueError("Inconsistent multicast topology")
        if self.multicast and "INK_ROW_PULL" in variant:
            raise ValueError("Choose one QKV distribution mode")
        index = VISITS[visit]
        controlled = 18 <= visit < 42
        groups = 3 if not mlp and (controlled or index % 6 == 5) else 1
        rows = out.shape[0]
        if not {"INK_WIDE_PIPE", "INK_CORRECT_CTRL", "INK_LOW_QKV", "INK_MOE_LOW_X", "INK_TILED_PAIR"}.issubset(
            variant
        ):
            raise ValueError("Distributed activation exchange requires two terms and pipelined inputs")
        if mlp != (low_x is not None) or len(prior) != 2 * int(controlled):
            raise ValueError("Wrong plane or previous-pass inputs")
        if (
            rows % 32
            or not 32 <= rows <= 2048
            or not 1 <= len(states) <= 5
            or any(tuple(x.shape) != (rows, 2304) for x in (*states, *prior))
        ):
            raise ValueError("Expected 32–2048 rows of full-width states")
        params = w["message" if controlled else "post" if mlp else "front"]
        sources = [*states, *prior, *([states[-1]] * (7 - len(states) - len(prior))), params]
        qkv, ctrl = w["qkv"], w["controllers"]
        flags = [(v, "1") for v in variant if v != "INK_LOW_QKV" or not mlp]
        local_qkv = "INK_LOCAL_QKV" in variant and not mlp
        local_ctrl = "INK_LOCAL_CTRL" in variant and controlled
        if "INK_SIX_QKV" in variant and "INK_HALF_QKV" not in variant:
            raise ValueError("Six-bit QKV leading terms need binary16 operands")
        if "INK_HALF_QKV" in variant or "half_qkv" in w or "INK_QKV_SIGNS" in variant or "qkv_signs" in w:
            from ..decoder.planes import validate_half

            validate_half(w, variant)
        if local_qkv or local_ctrl:
            if "INK_ROW_LOCAL" not in variant:
                raise ValueError("Select INK_ROW_LOCAL to exchange locally masked projections")
            if not mlp and {"INK_ROW_TEAM", "INK_ROW_PREFETCH"}.intersection(variant):
                raise ValueError("Mask slots require the single-buffer projection grid")
        if local_qkv and ("qkv_planes" in w or tuple(qkv.shape) != (70, 2304, 32) or qkv.dtype != ttnn.bfloat16):
            raise ValueError("Local QKV masks need the original dense BF16 columns")
        if local_ctrl:
            from ..controller.planes import validate_local_controller

            validate_local_controller(w, variant)
        else:
            flags = [f for f in flags if f[0] != "INK_LOCAL_CTRL"]
        if mlp:
            flags = [f for f in flags if f[0] not in ("INK_LOCAL_QKV", "INK_HALF_QKV")]
        tensors = [qkv, ctrl, *sources, out]
        if mlp:
            tensors.append(low_x)
        clock = [] if counters is None else [counters]
        if clock and (tuple(counters.shape) != (192, 128) or counters.dtype != ttnn.int32):
            raise ValueError("Expected a [192,128] int32 timeline")
        tensors.extend(clock)
        compute = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )
        compute.enable_trisc2_rvv = True
        if local_qkv:
            compute.dst_full_sync_en = True
        f = self.fabric
        if groups == 3 and rows % 128 == 0 and "INK_ROW_TEAM" in variant:
            from .team import project

            if (
                clock
                or self.multicast
                or set(("INK_ROW_SQUARE", "INK_ROW_SPLIT", "INK_ROW_OWNER")).intersection(variant)
            ):
                raise ValueError("Separate column workers require standard streaming and uninstrumented output")
            return project(self, flags, tensors, sources, out, qkv, ctrl, controlled, len(states), compute)
        paths = [(step, link) for step in range(2) for link in range(LINKS)]
        owner = not mlp and "INK_ROW_OWNER" in variant
        prefetch = owner and "INK_ROW_PREFETCH" in variant
        if "INK_ROW_PREFETCH" in variant and "INK_ROW_OWNER" not in variant:
            raise ValueError("Prefetch requires distributed projection ownership")
        if owner and (self.multicast or counters is not None):
            raise ValueError("Global owners require pull layout and uninstrumented output")
        if owner and "INK_ROW_PULL" not in variant:
            flags.append(("INK_ROW_PULL", "1"))
        if mlp:
            flags = [f for f in flags if f[0] not in ("INK_ROW_OWNER", "INK_ROW_PREFETCH")]
        split = not mlp and "INK_ROW_SPLIT" in variant
        if split and (owner or self.multicast or "INK_ROW_PULL" not in variant):
            raise ValueError("Split-network reads require single-buffer group pulls")
        if mlp:
            flags = [f for f in flags if f[0] != "INK_ROW_SPLIT"]
        chunk = 512 if prefetch else 1024
        up_input = local_ctrl and "INK_CTRL_UP_INPUT" in variant
        cbs = _banks(self.cores, self.participants, owner, prefetch, up_input=up_input)
        if local_qkv or local_ctrl:
            cbs.append(buffer(self.cores, 60, ttnn.bfloat16, 16))
        if split:
            cbs.extend(buffer(self.cores, i, ttnn.bfloat16, 1) for i in (23, 24))
        if clock:
            cbs.append(buffer(self.cores, 39, ttnn.uint32, 1))
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=self.participants, initial_value=0) for i in range(8)]
        addresses = [t.buffer_address() for t in sources]
        combined = bool({"INK_ROW_SQUARE", "INK_ROW_PAIRS"}.intersection(variant))
        if combined and "INK_ROW_STREAM" not in variant:
            raise ValueError("Balanced and paired transfers require slot publication")
        for start in range(0, rows, chunk):
            tiles = min(rows - start, chunk) // 32
            slots = (tiles * groups + 15) // 16
            stream = "INK_ROW_STREAM" in variant and (combined or slots > 1)
            if stream and slots + 1 > len(sems):
                raise ValueError("Each slot and the final arrival require distinct port semaphores")
            active_flags = [r for r in flags if stream or r[0] != "INK_ROW_STREAM"]
            program = ttnn.MeshProgramDescriptor()
            for rank, coord in enumerate(f.coords):
                readers, writers, math = [], [], []
                for i, c in enumerate(self.coords):
                    group = i // 24
                    port = f.ports[i // PER_LINK]
                    args = [i % 24, group, tiles, len(states), int(controlled), int(mlp), groups, rank, start]
                    peer_args = self.xy[i % 24 :: 24] if "INK_WIDE_SHARE_W" in variant and not (owner or mlp) else []
                    members = self.xy[group * 24 : (group + 1) * 24]
                    readers.append(
                        (
                            c,
                            [
                                *args,
                                qkv.buffer_address(),
                                ctrl.buffer_address(),
                                *addresses,
                                *(members if split else []),
                                *peer_args,
                            ],
                        )
                    )
                    writers.append(
                        (
                            c,
                            [
                                *args,
                                *addresses,
                                out.buffer_address(),
                                (low_x if mlp else out).buffer_address(),
                                *members,
                                port.x,
                                port.y,
                                *self.addresses,
                                *self.regions[group],
                                *(self.xy if owner else []),
                                *[t.buffer_address() for t in clock],
                            ],
                        )
                    )
                    math.append((c, args))
                local = [
                    kernel(
                        "../distributed/reader.cpp",
                        self.cores,
                        [qkv, states[0]],
                        ttnn.ReaderConfigDescriptor(),
                        readers,
                        active_flags,
                    ),
                    kernel(
                        "../distributed/writer.cpp",
                        self.cores,
                        [states[0], out, *clock],
                        ttnn.WriterConfigDescriptor(),
                        writers,
                        active_flags + ([("INK_STRIPE_COUNTERS", "1")] if clock else []),
                    ),
                    kernel("../distributed/compute.cpp", self.cores, [], compute, math, active_flags),
                ]
                seed = ttnn.ProgramDescriptor(
                    kernels=local
                    + [self._transport(rank, step, link, slots, [], active_flags) for step, link in paths],
                    cbs=cbs,
                    semaphores=sems,
                )
                for step, link in paths:
                    peer = rank ^ (1 if step == 0 else 3)
                    conn = ttnn.setup_fabric_connection(
                        f.mesh, f.nodes[rank], f.nodes[peer], link, seed, TRANSPORT[link]
                    )
                    local.append(self._transport(rank, step, link, slots, conn, active_flags))
                program[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                    kernels=local, cbs=cbs, semaphores=list(seed.semaphores)
                )
            ttnn.generic_op(tensors, program)
        return out
