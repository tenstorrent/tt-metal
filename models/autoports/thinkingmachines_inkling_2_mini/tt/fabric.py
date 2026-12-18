# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Two in-program FP32 all-reduces over a QB2 1x4 logical mesh.

Workers own CB16 and CB17 (one FP32 tile each), mapping tile i to logical
(i % 9, i // 9). Append worker_args to both DM kernel runtime args. Each
phase consumes the previous phase's reduction before publishing another CB16.
Keep the Fabric instance alive for the lifetime of any captured programs.
"""

from pathlib import Path

import ttnn

from .rectangles import cover

KERNELS = Path(__file__).with_name("kernels")
WORKERS = 72
LINKS = 2
PER_LINK = WORKERS // LINKS
WORKER_SET = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(8, 7))])
TRANSPORT = [ttnn.CoreCoord(i, 9) for i in range(LINKS)]
TRANSPORT_SET = ttnn.CoreRangeSet([ttnn.CoreRange(TRANSPORT[0], TRANSPORT[-1])])
PARTICIPANTS = ttnn.CoreRangeSet([*WORKER_SET.ranges(), *TRANSPORT_SET.ranges()])


def fp32_compute_config(*, unpack_to_dest_fp32=(), **kwargs):
    """Add exact CB4 -> DST copies to the layer compute config."""
    config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, **kwargs)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for cb in (4, *unpack_to_dest_fp32):
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    vector = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
        ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
    )
    config.unpack_to_dest_mode = vector(modes) if vector else modes
    return config


def fp32_cb(index, pages=1, cores=WORKER_SET):
    return ttnn.CBDescriptor(
        total_size=4096 * pages,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.float32, page_size=4096)],
    )


class Fabric:
    def __init__(self, mesh, valid_rows, phases=2):
        if tuple(mesh.shape) != (1, 4) or valid_rows not in (1, 2, 4, 8, 16, 32) or phases not in (1, 2):
            raise ValueError("Expected TP4, 1/2/4/8/16/32 valid rows and one or two reductions")
        self.mesh, self.valid_rows, self.phases = mesh, valid_rows, phases
        self.coords = [ttnn.MeshCoordinate(0, rank) for rank in range(4)]
        self.nodes = [mesh.get_fabric_node_id(c) for c in self.coords]
        # Auto-discovery embeds the logical mesh as the four corners of a
        # square, ordered around the perimeter. Validate the complete mapping
        # before opening any connection. Each hop uses one 1D sender.
        paths = [(r, r ^ delta) for r in range(4) for delta in (1, 3)]
        directions = {(a, b): ttnn.get_eth_forwarding_direction(mesh, self.nodes[a], self.nodes[b]) for a, b in paths}
        if len(set(directions.values())) != 4 or any(
            directions[a, b] is None
            or directions[a, b] != directions[b ^ 2, a ^ 2]
            or directions[a, b] == directions[b, a]
            for a, b in paths
        ):
            raise ValueError(f"Expected two pairs of parallel, bidirectional edges on QB2: {directions}")
        for a, b in paths:
            links = ttnn.get_forwarding_link_indices(mesh, self.nodes[a], self.nodes[b])
            if not set(range(LINKS)).issubset(links):
                raise ValueError(f"The transport requires links 0,1 on every edge, got {links} for {a}->{b}")
        # Each link uses its local word of the same global semaphore. The
        # program resets every word before exit, including under trace replay.
        self.handles = [ttnn.create_global_semaphore(mesh, TRANSPORT_SET, 0) for _ in range(3 * phases)]
        self.sems = [int(ttnn.get_global_semaphore_address(s)) for s in self.handles]
        self.ports = [mesh.worker_core_from_logical_core(c) for c in TRANSPORT]
        self.workers = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(i % 9, i // 9)) for i in range(WORKERS)]

    def worker_args(self, rank, i):
        """Append these six words to both the reader's and writer's runtime args."""
        if not 0 <= i < WORKERS or not 0 <= rank < 4:
            raise ValueError("Invalid TP rank or all-reduce worker")
        link, slot = divmod(i, PER_LINK)
        coord = self.ports[link]
        return [coord.x, coord.y, slot, rank, self.valid_rows * 128, self.phases]

    def _transport(self, rank, link, reader, connection, flags):
        core = TRANSPORT[link]
        workers = self.workers[link * PER_LINK : (link + 1) * PER_LINK]
        routes = [v for c in workers for v in (c.x, c.y)]
        if ("INK_TP_FANOUT", "1") in flags:
            regions = cover([(c.x, c.y) for c in workers])
            routes = [len(regions), *[int.from_bytes(bytes(r), "little") for r in regions]]
        args = [rank, *self.sems, *routes, *connection]
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "fabric_transport.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
            defines=flags,
            compile_time_args=[PER_LINK, self.valid_rows * 128, self.phases],
            runtime_args=[(core, args)],
            config=ttnn.ReaderConfigDescriptor() if reader else ttnn.WriterConfigDescriptor(),
        )

    def program(self, kernels_for_rank, cbs, semaphores, *, extra_semaphores=(), variant=()):
        """Return a mesh program with the caller's CB16/17 and semaphores 0..2."""
        if len(semaphores) != 3:
            raise ValueError("Pass program semaphore descriptors 0..2, fabric adds 3 and 4")
        semaphores = list(semaphores) + [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=PARTICIPANTS, initial_value=0) for i in (3, 4)
        ]
        semaphores.extend(extra_semaphores)
        stages = ("INK_TP_EARLY", "INK_TP_LATE")
        if set(stages).issubset(variant) or (set(stages).intersection(variant) and "INK_TP_FANOUT" not in variant):
            raise ValueError("Choose at most one staged release and supply the broadcast cover")
        if "INK_TP_FORWARD" in variant and set(stages).intersection(variant):
            raise ValueError("A half-stripe arrival cannot release all direct peer inputs")
        flags = [
            (k, "1")
            for k in ("INK_TP_PHASES", "INK_TP_BURST", "INK_TP_ACK", "INK_TP_FANOUT", "INK_TP_FORWARD", *stages)
            if k in variant
        ]
        copies = self.phases if "INK_TP_PHASES" in variant else 1
        pages = (copies * 4 * PER_LINK * self.valid_rows * 128 + 4095) // 4096
        if "INK_TP_FANOUT" in variant:
            pages += 1  # Dedicated, immutable completion word outside all phase banks.
        cbs = [*cbs, fp32_cb(4, 4), fp32_cb(5, pages, TRANSPORT_SET)]
        program = ttnn.MeshProgramDescriptor()
        for rank, (coord, node) in enumerate(zip(self.coords, self.nodes)):
            workers = list(kernels_for_rank(rank))
            paths = [(reader, link) for reader in (True, False) for link in range(LINKS)]
            seed = ttnn.ProgramDescriptor(
                kernels=workers + [self._transport(rank, link, reader, [], flags) for reader, link in paths],
                cbs=cbs,
                semaphores=semaphores,
            )
            # The calls append fabric semaphores to the seed. Keep one open
            # sender per link per direction for the whole program.
            kernels = list(workers)
            for reader, link in paths:
                neighbour = rank ^ (3 if reader else 1)
                args = ttnn.setup_fabric_connection(self.mesh, node, self.nodes[neighbour], link, seed, TRANSPORT[link])
                kernels.append(self._transport(rank, link, reader, args, flags))
            program[ttnn.MeshCoordinateRange(coord, coord)] = ttnn.ProgramDescriptor(
                kernels=kernels, cbs=cbs, semaphores=list(seed.semaphores)
            )
        return program
