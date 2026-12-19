# SPDX-License-Identifier: Apache-2.0
"""Multirow residual workspaces and TP4 exchange within fused decode programs."""

from pathlib import Path

import torch

import ttnn

from ..dense import BF16, KERNELS, args, coords, flat, ring, routed_rms

HERE = Path(__file__).resolve().parent
PAGE = 2048


def placement(mesh, capacity=16):
    """Leader first, followed in shard order by workers on the east edge."""
    grid = mesh.compute_with_storage_grid_size()
    candidates = [(x, y) for x in reversed(range(4, grid.x)) for y in range(1, grid.y)]
    rows = [ring.BOUNDARY_CORE, *sorted(candidates[: capacity - 1], key=lambda p: (p[1], p[0]))]
    if len(rows) != capacity:
        raise ValueError("Insufficient east-side workers")
    return tuple(rows)


def ranges(workers):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in workers])


class Boundary:
    """Shared nonoverlapping CQ0 workspace for B2, B4, B8 and B16."""

    # B16 only. Use the selected single-row retention modes for ordinary
    # layers (bit 0) and expert layers (bit 1) independently.
    retain_decode = 0
    mixed_w1 = "control"
    batch_next_w1 = 0

    def __init__(self, mesh, capacity=16, links=2, *, wide_fp32=False, early_experts=False):
        if tuple(mesh.shape) != (1, 4) or capacity not in (2, 4, 8, 16) or links not in (1, 2):
            raise ValueError("Expected a TP4 mesh, 1 or 2 links and a decode capacity of 2, 4, 8 or 16")
        self.mesh_device = mesh
        self.capacity = capacity
        self.links = links
        self.exclude = placement(mesh, capacity)
        self.workers = [ttnn.CoreCoord(*p) for p in self.exclude]
        self.core = self.workers[0]
        self.cores = ranges(self.workers)
        self.rows = coords(mesh, self.workers)
        self.noc_xy = (self.rows[0] >> 16, self.rows[0] & 65535)
        self.residuals = [self.alloc(9, dtype=ttnn.float32 if wide_fp32 else BF16) for _ in range(3)]
        if wide_fp32:
            self.endpoint = self.alloc(9)
        self.x, self.update = self.alloc(3), self.alloc(3)
        # MoE writes 768 values into the last page. Keep the other 256 zero.
        self.partial = self.alloc(4, torch.zeros(capacity, 4096))
        self.routed, self.normed = self.alloc(3), self.alloc(1)
        size = mesh.compute_with_storage_grid_size()
        all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(size.x - 1, size.y - 1))])
        self.sites = [(self.alloc(16), ttnn.create_global_semaphore(mesh, all_cores, 0)) for _ in range(2)]
        self._extra = {}
        self._edge = None
        # 4704 projected GDP values per row, rounded up to five pages.
        # CQ0 can use these same pages for the vocabulary head's input.
        if early_experts:
            # Only the leader owns projection data. Other workers can hold
            # immutable columns of the immediately following expert layer.
            from ..moe.ahead import PAGES, workspace

            assert 5 * capacity <= PAGES
            self.projection = workspace(mesh)
        else:
            self.projection = flat(mesh, 5 * capacity)

    @property
    def edge(self):
        if self._edge is None:
            self._edge = flat(self.mesh_device, 9 * self.capacity)
        return self._edge

    def alloc(self, pages, value=None, *, dtype=BF16):
        """One contiguous flat shard of the supplied page count per row."""
        cfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.cores, (32, 32 * pages), ttnn.ShardOrientation.ROW_MAJOR),
        )
        shape = [1, 1, 32, 32 * pages * self.capacity]
        kwargs = dict(dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh_device, memory_config=cfg)
        if value is None:
            return ttnn.empty(shape, **kwargs)
        if value.numel() > pages * self.capacity * 1024:
            raise ValueError("Sharded initializer too large")
        packed = ring.flat_to_tile_rows(value.contiguous(), pages * self.capacity).reshape(shape)
        return ttnn.from_torch(packed, **kwargs, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device))

    def scratch(self, key, pages):
        slot = (key, pages)
        if slot not in self._extra:
            self._extra[slot] = self.alloc(pages)
        return self._extra[slot]

    @property
    def gdp_input(self):
        if not hasattr(self, "_gdp_input"):
            self._gdp_input = self.alloc(3, dtype=ttnn.float32)
        return self._gdp_input

    def tensors(self, site, moe=False, *, gdp_input=False):
        result = [self.gdp_input if gdp_input else self.x, self.update, self.partial, self.sites[site][0]]
        if moe:
            result += [self.routed, self.normed]
        return result

    def program(
        self,
        wide,
        site,
        peers,
        res,
        out,
        batch,
        mixer=(),
        done=0,
        gamma=None,
        *,
        split_expansion=False,
        routed_tp=False,
        ffn_tp=False,
        gdp_tp=False,
        gdp_input=False,
    ):
        """Add one row-local wide compute and NCRISC per active row. BRISCs run the senders."""
        if batch not in (2, 4, 8, 16) or batch > self.capacity:
            raise ValueError("Invalid wide batch")
        if mixer and gamma is not None:
            raise ValueError("Mixer and MoE phases cannot share one boundary")
        assert not (mixer and ffn_tp)
        assert not gdp_tp or (mixer and gamma is None)
        recv, sem = self.sites[site]
        active = ranges(self.workers[:batch])
        moe = gamma is not None
        assert self.retain_decode in range(4)
        retain = 0
        if batch == 16 and self.retain_decode & (2 if moe else 1):
            retain = wide.moe_retain_mode if moe else wide.retain_mode
        incoming = res is self._edge
        outgoing = out is self._edge

        def cb(index, pages, tensor=None, dtype=BF16):
            page = PAGE if dtype == BF16 else 2 * PAGE
            if tensor is not None:
                return ttnn.cb_descriptor_from_sharded_tensor(index, tensor, 0, pages * page, active)
            return ttnn.CBDescriptor(
                total_size=pages * page,
                core_ranges=active,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
            )

        cbs = [
            cb(3, 9, None if incoming else res, res.dtype),
            cb(4, 16 if moe else 12, recv),
            cb(5, 3),
            cb(6, 1),
            cb(7, 3, dtype=ttnn.float32 if wide.precise else BF16),
            cb(8, 1, dtype=ttnn.float32),
            cb(9, 1, dtype=ttnn.float32),
            cb(10, 3, self.gdp_input, ttnn.float32) if gdp_input else cb(10, 3, self.x),
            cb(11, 3, dtype=ttnn.float32),
            cb(12, 9, None if outgoing else out, out.dtype),
            cb(13, 3, self.update),
        ]
        if moe:
            subtotal = cb(17, 1, dtype=ttnn.float32 if routed_tp else BF16)
            cbs.extend([cb(14, 3, self.routed), cb(15, 1, self.normed), cb(16, 1), subtotal])
        if retain:
            assert wide.direct_unpack and wide.accum_update
            cbs.append(cb(18, 9, dtype=ttnn.float32))
        rd, cm = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for r, core in enumerate(self.workers[:batch]):
            rd[core.x][core.y] = [
                wide.gamma.buffer_address(),
                ttnn.get_global_semaphore_address(sem),
                res.buffer_address(),
                out.buffer_address(),
                gamma.buffer_address() if moe else 0,
                r,
                *self.rows[:batch],
                *peers,
                *mixer,
                *([wide.substep if r == 0 else 0] if wide.substep else []),
            ]
            cm[core.x][core.y] = wide.scalars
        reader = ttnn.KernelDescriptor(
            kernel_source=str(HERE / "wide_reader.cpp"),
            defines=([("NEMO_SUBSTEP", "1")] if wide.substep else [])
            + ([("NEMO_SPLIT_EXPANSION", "1")] if split_expansion else []),
            core_ranges=active,
            compile_time_args=[
                batch,
                len(peers),
                len(mixer),
                done,
                int(moe),
                int(incoming),
                int(outgoing),
                *ttnn.TensorAccessorArgs(wide.gamma).get_compile_time_args(),
            ],
            runtime_args=rd,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        mix = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "wide_compute.cpp"),
            core_ranges=active,
            compile_time_args=[],
            runtime_args=cm,
            config=wide.compute(res, moe=moe, retain=retain),
            defines=([("MOE", "1")] if moe else [])
            + wide.formats(res, out)
            + ([("NEMO_ROUTED_TP", "1")] if moe and routed_tp else [])
            + ([("NEMO_ROUTED_RMS", "1")] if moe and routed_rms("decode") else [])
            + ([("NEMO_FFN_TP", "1")] if ffn_tp or gdp_tp else [])
            + ([("NEMO_GDP_INPUT", "1")] if gdp_input else [])
            + ([("NEMO_RETAIN", str(retain))] if retain else []),
        )
        return cbs, [reader, mix]

    def sending_program(self, build, site, producers, batch, moe=False, *, release=0, early_tp=0):
        """Complete a worker program with a two-link all-gather. Alternate sites across all branches."""
        assert not early_tp or (
            batch == 16 and moe and self.links == 2 and producers.num_cores() == 56 and early_tp in range(1, 8)
        )
        assert not release or (batch == 16 and not moe and self.links == 2)
        payload = 8192 if moe else 6144
        packet = min(payload, int(ttnn.get_tt_fabric_max_payload_size_bytes()) // PAGE * PAGE)
        if packet < PAGE:
            raise ValueError("Fabric packet size below one BF16 page")
        recv, sem = self.sites[site]
        sources = self.workers[: self.links]
        mesh_program = ttnn.MeshProgramDescriptor()
        for rank in range(4):
            coord = ttnn.MeshCoordinate(0, rank)
            target = recv.buffer_address() + rank * payload
            partial = target if release else self.partial.buffer_address()
            program = build(partial) if release else build()
            program.semaphores = [
                *program.semaphores,
                ttnn.SemaphoreDescriptor(0, ttnn.CoreType.WORKER, producers.merge(self.cores), 0),
            ]
            # With a single final barrier each row retains a payload and 1 KiB for packet headers.
            staging = ttnn.CBDescriptor(
                total_size=(batch // self.links) * (payload + 1024) if release >= 2 else 2 * payload,
                core_ranges=ranges(sources),
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=19, data_format=BF16, page_size=PAGE)],
            )
            # Push variants address the first static CB from the disjoint
            # projection grid. The other layers keep the previous CB order.
            program.cbs = [staging, *program.cbs] if release >= 4 else [*program.cbs, staging]
            for link, worker in enumerate(sources):
                params = [
                    partial,
                    target,
                    ttnn.get_global_semaphore_address(sem),
                    *self.rows[:batch],
                ]
                sender = ttnn.KernelDescriptor(
                    kernel_source=str(HERE / "wide_send.cpp"),
                    core_ranges=ranges([worker]),
                    compile_time_args=[batch, payload, packet, producers.num_cores(), link, self.links],
                    runtime_args=args(worker, params),
                    defines=([("NEMO_DIRECT_TP", str(release))] if release else [])
                    + ([("NEMO_EARLY_TP", str(early_tp))] if early_tp else []),
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                    ),
                )
                _Port(self.mesh_device, worker)._add_sender(coord, program, sender, link)
            mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = program
        return mesh_program


class _Port:
    _add_sender = ring.DecodeBoundary._add_sender
    _neighbor = ring.DecodeBoundary._neighbor
    cluster_axis = 1
    ring = 4
    fwd_hops = 2
    bwd_hops = 1

    def __init__(self, mesh, worker):
        self.mesh_device = mesh
        self.core = worker
