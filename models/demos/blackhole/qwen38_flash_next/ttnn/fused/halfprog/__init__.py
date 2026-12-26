# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``halfprog``: host-side framework for fused decode programs that run a whole layer half on every core.

A half program is one ``MeshProgramDescriptor`` (one ProgramDescriptor per TP rank) whose phases sync point to point
and whose cross-chip exchanges run inside the kernels (``kernels/halfprog.h`` states the device-side protocol). This
module supplies the pieces a half builder composes:

- ``Group``: the TP group as the fabric sees it, ``"line"`` (FABRIC_1D) or ``"torus"`` (FABRIC_2D_TORUS_X over a RING
  mesh dimension: the wrap link is usable, each peer at most devices / 2 hops away; tt-metal's 1D fabrics give workers
  no wrap-around connection, #22524). ``route(rank)`` = per RISC the peers it serves (the kernels' route blocks).
- ``Placement``: nearest-DRAM-bank weight workers (``workers_per_bank`` per bank), named role cores, the remaining cores
  as fillers so a full-grid multicast only reaches cores in the program.
- ``RoundBuffers``: one exchange round's persistent landing buffer and never-reset arrival counter on one core.
- ``CastBuffer``: a persistent L1 region at one address on every core (multicast targets, resident state).
- ``CoreBuffer``: persistent L1 on one core (an outbox other cores write into).
- ``Stamps``: the per-core stage-stamp tensor and its reader (critical path per phase from one chip's clock).
- ``L1Budget``: per-core L1 accounting of a program's circular buffers and resident regions against the free L1.
- ``mesh_program``: assembles the per-rank programs, opening the exchange core's fabric connections (forward on BRISC,
  backward on NCRISC; wrap-around neighbours on a ring).

Persistent objects must be created before any trace capture (their addresses go into captured runtime arguments).
"""

from __future__ import annotations

import os
import statistics
from dataclasses import dataclass, field

import torch

import ttnn

from .. import program as fp

NAME = "halfprog"
HEADER = "models/demos/blackhole/qwen38_flash_next/ttnn/fused/halfprog/kernels/halfprog.h"
IDLE = fp.kernel_source(NAME, "idle.cpp")
TOPOLOGIES = {"line": 0, "torus": 2}
# "line" (default) or "torus"; torus needs the mesh opened with FABRIC_2D_TORUS_X over a RING mesh dimension
TOPOLOGY_ENV = "QWEN38_HALFPROG_TOPOLOGY"
STAMP_ROW_WORDS = 16


def rectangles(cores) -> list[tuple[int, int, int, int]]:
    """``cores`` as few rectangles (x0, y0, x1, y1): row runs of consecutive x, then runs of rows with the same span
    merged; program setup is paid per rectangle, so roles should be contiguous."""

    rows: dict[int, list[int]] = {}
    for x, y in set(tuple(c) for c in cores):
        rows.setdefault(y, []).append(x)
    runs = []  # (x0, x1, y)
    for y in sorted(rows):
        xs = sorted(rows[y])
        start = prev = xs[0]
        for x in xs[1:]:
            if x != prev + 1:
                runs.append((start, prev, y))
                start = x
            prev = x
        runs.append((start, prev, y))
    out: list[list[int]] = []
    for x0, x1, y in runs:
        for r in out:
            if r[0] == x0 and r[2] == x1 and r[3] == y - 1:
                r[3] = y
                break
        else:
            out.append([x0, y, x1, y])
    return [tuple(r) for r in out]


def core_set(cores) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)) for x0, y0, x1, y1 in rectangles(cores)]
    )


class Group:
    """Rank r -> (mesh coordinate, fabric node) along the mesh's TP axis, and the exchange topology."""

    def __init__(self, mesh, topology: str | None = None) -> None:
        shape = tuple(int(v) for v in mesh.shape)
        if len(shape) != 2 or 1 not in shape:
            raise ValueError(f"halfprog needs a 1 x N or N x 1 mesh, got {shape}")
        self.mesh = mesh
        self.devices = max(shape)
        axis = 1 if shape[0] == 1 else 0
        self.coordinates = [
            ttnn.MeshCoordinate(0, r) if axis == 1 else ttnn.MeshCoordinate(r, 0) for r in range(self.devices)
        ]
        self.nodes = [mesh.get_fabric_node_id(c) for c in self.coordinates]
        self.topology = topology or os.environ.get(TOPOLOGY_ENV, "line")
        if self.topology not in TOPOLOGIES:
            raise ValueError(f"{TOPOLOGY_ENV} must be one of {tuple(TOPOLOGIES)}, got {self.topology!r}")
        if self.topology == "torus":
            config = ttnn.get_fabric_config()
            if config != ttnn.FabricConfig.FABRIC_2D_TORUS_X:
                raise RuntimeError(f"torus exchanges need FABRIC_2D_TORUS_X, the mesh runs {config}")
        for r in range(self.devices):
            for peer in self.neighbours(r):
                if (
                    peer is not None
                    and ttnn.get_eth_forwarding_direction(self.mesh, self.nodes[r], self.nodes[peer]) is None
                ):
                    raise RuntimeError(f"rank {r} cannot forward to rank {peer} ({self.topology})")

    @property
    def code(self) -> int:
        return TOPOLOGIES[self.topology]

    def defines(self) -> list:
        """The kernel defines of the exchange kernels (the 2D fabric API is compiled only for a torus group)."""

        torus = [("HALFPROG_TORUS", "1"), ("FABRIC_2D", "1")] if self.topology == "torus" else []
        return [("HALFPROG_FABRIC", "1")] + torus

    def neighbours(self, rank: int) -> tuple[int | None, int | None]:
        """(backward, forward) fabric neighbours: wrap-around on a ring, None at a line's ends."""

        n = self.devices
        if self.topology == "torus":
            return (rank - 1) % n, (rank + 1) % n
        return (rank - 1 if rank > 0 else None), (rank + 1 if rank + 1 < n else None)

    def ranks(self):
        return list(enumerate(zip(self.coordinates, self.nodes)))

    def route(self, rank: int) -> tuple[list[int], list[int]]:
        """The (NCRISC/backward, BRISC/forward) route blocks: mesh id, peer count, then (rank, fabric chip id) per peer,
        nearest first.  Line: the ranks below / above.  Torus: each peer on the side its forwarding direction names."""

        n = self.devices
        backward, forward = self.neighbours(rank)
        if self.topology == "torus":
            node = self.nodes[rank]
            to_forward = ttnn.get_eth_forwarding_direction(self.mesh, node, self.nodes[forward])
            sides = ([], [])
            for hops in range(1, n):
                for peer, side in (((rank + hops) % n, 1), ((rank - hops) % n, 0)):
                    if peer == rank or any(peer in s for s in sides):
                        continue
                    direction = ttnn.get_eth_forwarding_direction(self.mesh, node, self.nodes[peer])
                    sides[1 if direction == to_forward else 0].append(peer)
            back_peers, fwd_peers = sides
        else:
            back_peers = list(range(rank - 1, -1, -1))
            fwd_peers = list(range(rank + 1, n))

        def block(peers):
            mesh_id = int(self.nodes[rank].mesh_id)
            return [mesh_id, len(peers)] + [v for p in peers for v in (p, int(self.nodes[p].chip_id))]

        return block(back_peers), block(fwd_peers)


def rectangle(mesh, count: int, near: tuple, taken: set) -> list:
    """``count`` free cores (row-major) as one rectangle within one side of the grid (a multicast rectangle may not cross
    the DRAM columns), the nearest to the core ``near``."""

    grid = mesh.compute_with_storage_grid_size()
    shapes = [(w, count // w) for w in range(count, 0, -1) if count % w == 0]
    best = None
    for width, height in sorted(shapes, key=lambda s: abs(s[0] - s[1])):
        for y in range(int(grid.y) - height + 1):
            for x in range(int(grid.x) - width + 1):
                cells = [(x + i, y + k) for k in range(height) for i in range(width)]
                noc = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c)) for c in (cells[0], cells[-1])]
                if noc[1].x - noc[0].x != width - 1 or noc[1].y - noc[0].y != height - 1:
                    continue
                if any(c in taken for c in cells):
                    continue
                distance = sum(abs(cx - near[0]) + abs(cy - near[1]) for cx, cy in cells)
                if best is None or distance < best[0]:
                    best = (distance, cells)
    if best is None:
        raise RuntimeError(f"no free {count}-core rectangle on the {grid.x} x {grid.y} grid")
    return best[1]


def strip_cells(origin: tuple, width: int, gx: int, gy: int, used: set) -> list | None:
    """A bank's strip: ``width`` row-contiguous free cells, starting at its nearest worker ``origin`` when that fits (the
    p150 layouts), else on the nearest row and start that fit inside the gx x gy grid (p300c: some banks' nearest
    workers sit too close to the right edge). None when no row has room."""

    x0, y0 = origin
    best = None
    for y in range(gy):
        for start in range(0, gx - width + 1):
            cells = [(start + i, y) for i in range(width)]
            if any(c in used for c in cells):
                continue
            key = (abs(y - y0), abs(start - x0), y, start)
            if best is None or key < best[0]:
                best = (key, cells)
    return None if best is None else best[1]


@dataclass
class Placement:
    """Weight workers next to their DRAM banks, then named roles, then fillers (every other core)."""

    mesh: object
    workers_per_bank: int
    # name -> a core count (exclusive cores nearest the grid centre) or an explicit core list (may overlap the workers
    # and other roles: such cores run phase-sequenced kernels, one role after the other)
    roles: dict = field(default_factory=dict)
    # the NoC the weight readers use: the bank -> nearest worker assignment is per NoC (NCRISC readers run on NoC 1)
    reader_noc: int = 0
    # strip layout (program setup cost: few rectangles per role): > 0 = each bank's workers are one 1 x
    # workers_per_bank strip in its reader core's row, followed by a 1 x strip_out strip of second workers
    # (``out_workers``); the role cores and then every remaining core (``fillers``, contiguous row runs) follow
    strip_out: int = 0
    # strip layout: cells no strip may take (another program's cores that must stay free for this one's workers)
    avoid: tuple = ()
    # the strip layout without second workers (strip_out = 0)
    strips: bool = False

    def __post_init__(self) -> None:
        if self.strip_out or self.strips:
            self._strips()
            return
        grid = self.mesh.compute_with_storage_grid_size()
        self.gx, self.gy = int(grid.x), int(grid.y)
        cores = [(x, y) for y in range(self.gy) for x in range(self.gx)]
        self.banks = int(self.mesh.dram_grid_size().x)
        assignment = self.mesh.get_optimal_dram_bank_to_logical_worker_assignment(
            ttnn.NOC.RISCV_1_default if self.reader_noc else ttnn.NOC.RISCV_0_default, ttnn.MeshCoordinate(0, 0)
        )
        used: set = set()
        self.workers = []  # (core, bank, index within the bank)
        for bank in range(self.banks):
            origin = (int(assignment[bank].x), int(assignment[bank].y))
            near = sorted(
                (c for c in cores if c not in used),
                key=lambda c: (abs(c[0] - origin[0]) + abs(c[1] - origin[1]), abs(c[1] - origin[1])),
            )
            for index, core in enumerate(near[: self.workers_per_bank]):
                used.add(core)
                self.workers.append((core, bank, index))
        if len(self.workers) != self.banks * self.workers_per_bank:
            raise RuntimeError(f"{len(cores)} cores for {self.banks} x {self.workers_per_bank} bank workers")
        cx, cy = (self.gx - 1) / 2, (self.gy - 1) / 2
        self.role_cores = {}
        self.shared_roles = {}  # explicit core lists: may overlap workers and each other (phase-sequenced kernels)
        for name, spec in self.roles.items():
            if isinstance(spec, int):
                free = sorted((c for c in cores if c not in used), key=lambda c: abs(c[0] - cx) + abs(c[1] - cy))
                if len(free) < spec:
                    raise RuntimeError(f"{name}: {spec} cores asked, {len(free)} free")
                self.role_cores[name] = free[:spec]
                used.update(free[:spec])
            else:
                self.role_cores[name] = [tuple(c) for c in spec]
                self.shared_roles[name] = self.role_cores[name]
        shared = {c for cores_ in self.shared_roles.values() for c in cores_}
        self.fillers = [c for c in cores if c not in used and c not in shared]
        self.ncores = self.gx * self.gy

    def _strips(self) -> None:
        grid = self.mesh.compute_with_storage_grid_size()
        self.gx, self.gy = int(grid.x), int(grid.y)
        self.banks = int(self.mesh.dram_grid_size().x)
        self.ncores = self.gx * self.gy
        assignment = self.mesh.get_optimal_dram_bank_to_logical_worker_assignment(
            ttnn.NOC.RISCV_1_default if self.reader_noc else ttnn.NOC.RISCV_0_default, ttnn.MeshCoordinate(0, 0)
        )
        used: set = set()
        self.workers, self.out_workers = [], []
        width = self.workers_per_bank + self.strip_out
        for bank in range(self.banks):
            origin = (int(assignment[bank].x), int(assignment[bank].y))
            cells = strip_cells(origin, width, self.gx, self.gy, used | set(self.avoid))
            if cells is None:
                raise RuntimeError(f"strip layout: no free run of {width} cells near bank {bank}'s worker {origin}")
            used.update(cells)
            self.workers += [(cells[i], bank, i) for i in range(self.workers_per_bank)]
            self.out_workers += [(cells[self.workers_per_bank + i], bank, i) for i in range(self.strip_out)]
        free = [(x, y) for y in range(self.gy) for x in range(self.gx) if (x, y) not in used]
        cx, cy = (self.gx - 1) / 2, (self.gy - 1) / 2
        self.role_cores = {}
        for name, count in self.roles.items():
            if len(free) < count:
                raise RuntimeError(f"{name}: {count} cores asked, {len(free)} free")
            pick = sorted(free, key=lambda c: abs(c[0] - cx) + abs(c[1] - cy))[:count]
            self.role_cores[name] = pick
            free = [c for c in free if c not in pick]
        self.shared_roles = {}
        self.fillers = free  # row-major: contiguous row runs

    def add_workers(self, per_bank: int) -> list:
        """Another nearest-bank worker set from the fillers: [(core, bank, index)]."""

        assignment = self.mesh.get_optimal_dram_bank_to_logical_worker_assignment(
            ttnn.NOC.RISCV_1_default if self.reader_noc else ttnn.NOC.RISCV_0_default, ttnn.MeshCoordinate(0, 0)
        )
        if len(self.fillers) < self.banks * per_bank:
            raise RuntimeError(f"{self.banks} x {per_bank} cores asked, {len(self.fillers)} free")
        out = []
        for bank in range(self.banks):
            origin = (int(assignment[bank].x), int(assignment[bank].y))
            near = sorted(
                self.fillers, key=lambda c: (abs(c[0] - origin[0]) + abs(c[1] - origin[1]), abs(c[1] - origin[1]))
            )
            for index, core in enumerate(near[:per_bank]):
                self.fillers.remove(core)
                out.append((core, bank, index))
        return out

    def take(self, count: int) -> list:
        """``count`` filler cores (linear order) for a role."""

        if count > len(self.fillers):
            raise RuntimeError(f"{count} cores asked, {len(self.fillers)} free")
        out, self.fillers = self.fillers[:count], self.fillers[count:]
        return out

    @property
    def worker_cores(self):
        return [c for c, _, _ in self.workers]

    @property
    def full(self) -> ttnn.CoreRangeSet:
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.gx - 1, self.gy - 1))])

    def page(self, core) -> int:
        return core[1] * self.gx + core[0]

    def noc(self, core):
        return self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(*core))

    def full_rect_args(self) -> list[int]:
        """The five runtime words of halfprog::rect_arg for the whole grid."""

        start, end = self.noc((0, 0)), self.noc((self.gx - 1, self.gy - 1))
        return [start.x, start.y, end.x, end.y, self.ncores]

    def filler_kernel(self, ready_semaphore: int, caster) -> list:
        """``kernels/idle.cpp`` on the fillers: raise the caster's ready flag, exit (they stay in the program)."""

        if not self.fillers:
            return []
        xn = self.noc(caster)
        runtime = [(ttnn.CoreCoord(*c), [xn.x, xn.y]) for c in self.fillers]
        return [fp.writer_kernel(IDLE, core_set(self.fillers), [ready_semaphore], runtime)]


def _replicated_zeros(mesh, shape, dtype, layout, memory_config, torch_dtype=torch.bfloat16):
    return ttnn.from_torch(
        torch.zeros(*shape, dtype=torch_dtype),
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


class RoundBuffers:
    """One round's landing buffer (two slots of ``slot_bytes`` + the instance words) and arrival counter on ``core``."""

    def __init__(self, mesh, core, slot_bytes: int) -> None:
        if slot_bytes % 64:
            raise ValueError(f"a round slot is a multiple of 64 B, got {slot_bytes}")
        words = (2 * slot_bytes + 64) // 2
        config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(core_set([core]), [1, words], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.core, self.slot_bytes = core, slot_bytes
        self.land = _replicated_zeros(mesh, (1, 1, 1, words), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, config)
        self.counter = ttnn.create_global_semaphore(mesh, core_set([core]), 0)

    def args(self) -> list[int]:
        """land address, slot bytes, counter address: halfprog::Round::begin's arguments."""

        return [self.land.buffer_address(), self.slot_bytes, int(ttnn.get_global_semaphore_address(self.counter))]


class CoreBuffer:
    """``nbytes`` of persistent L1 on one core, at one address on every device (an outbox other cores write into)."""

    def __init__(self, mesh, core, nbytes: int) -> None:
        if nbytes % 64:
            raise ValueError(f"a core buffer is a multiple of 64 B, got {nbytes}")
        config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(core_set([core]), [1, nbytes // 2], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.core = core
        self.tensor = _replicated_zeros(mesh, (1, 1, 1, nbytes // 2), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, config)

    def address(self) -> int:
        return self.tensor.buffer_address()


class CastBuffer:
    """``bytes_per_core`` of L1 at one address on every core of ``placement``'s grid; with ``transient`` (a
    ``transient_l1.TransientL1``) the buffer is that group's: ``tensor`` is set while the group is allocated."""

    def __init__(self, placement: Placement, bytes_per_core: int, transient=None) -> None:
        if bytes_per_core % 32:
            raise ValueError(f"a cast buffer row is a multiple of 32 B, got {bytes_per_core}")
        width = bytes_per_core // 2
        config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(placement.full, [1, width], ttnn.ShardOrientation.ROW_MAJOR),
        )
        shape = (1, 1, placement.ncores, width)
        if transient is None:
            self.tensor = _replicated_zeros(placement.mesh, shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, config)
        else:
            make = lambda: fp.allocate(
                shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, placement.mesh, config
            )  # noqa: E731
            transient.add(make, lambda tensor: setattr(self, "tensor", tensor))
            self.tensor = None

    def address(self) -> int:
        return self.tensor.buffer_address()


class Stamps:
    """One 64 B row per core (halfprog::Stamps::flush) in DRAM, and the per-phase reading of the last instance."""

    def __init__(self, placement: Placement) -> None:
        self.placement = placement
        self.tensor = _replicated_zeros(
            placement.mesh,
            (1, 1, placement.ncores, STAMP_ROW_WORDS),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.DRAM_MEMORY_CONFIG,
            torch_dtype=torch.int32,
        )

    def accessor_args(self) -> list[int]:
        return fp.accessor_args(self.tensor)

    def address(self) -> int:
        return self.tensor.buffer_address()

    def read(self, groups: dict, aiclk_mhz: float = 1350.0) -> list[dict]:
        """Per device: for each named core group, per mark the median and max µs after the earliest first mark on
        the chip (one clock per chip)."""

        out = []
        for device in ttnn.get_device_tensors(self.tensor):
            rows = (ttnn.to_torch(device).reshape(-1, STAMP_ROW_WORDS).to(torch.int64) & 0xFFFFFFFF).tolist()
            firsts = [r[0] for r in rows if r[15] > 0]
            t0 = min(firsts) if firsts else 0
            report = {}
            for name, cores in groups.items():
                marks = [rows[self.placement.page(c)] for c in cores if rows[self.placement.page(c)][15] > 0]
                if not marks:
                    continue
                count = min(r[15] for r in marks)
                report[name] = [
                    (
                        statistics.median((r[i] - t0) / aiclk_mhz for r in marks),
                        max((r[i] - t0) / aiclk_mhz for r in marks),
                    )
                    for i in range(count)
                ]
            out.append(report)
        return out


class L1Budget:
    """Per-core bytes of a program's circular buffers and resident regions, checked against the free L1 per core."""

    def __init__(self, mesh) -> None:
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
        self.free = int(view.largest_contiguous_bytes_free_per_bank)
        self.items: list[tuple[str, int, int]] = []  # (name, bytes per core, cores)

    def add(self, name: str, bytes_per_core: int, cores: int) -> None:
        self.items.append((name, int(bytes_per_core), int(cores)))

    def per_core_max(self) -> int:
        return sum(b for _, b, _ in self.items)

    def check(self, label: str) -> None:
        if self.per_core_max() > self.free:
            raise RuntimeError(
                f"{label}: {self.per_core_max()} B of L1 per core asked, {self.free} B free: {self.items}"
            )


# Ready on global semaphores (kernels/halfprog.h): per (mesh, key), the casters' started count and call count, persistent
# L1 that no launch re-initialises. Every program sharing a key must have the same caster and the same raiser count.
_READY: dict[tuple, tuple] = {}


def ready_globals(mesh, key: tuple, cores) -> tuple[int, int]:
    """(started, calls) global semaphore addresses over ``cores`` (every core of the program) for ``key``."""

    k = (id(mesh), *key)
    if k not in _READY:
        _READY[k] = (ttnn.create_global_semaphore(mesh, cores, 0), ttnn.create_global_semaphore(mesh, cores, 0))
    return tuple(int(ttnn.get_global_semaphore_address(sem)) for sem in _READY[k])


def _with_ready(kernels: list, ready) -> list:
    if ready is None:
        return kernels
    extra = [("HALFPROG_READY_STARTED", str(ready[0])), ("HALFPROG_READY_CALLS", str(ready[1]))]
    for k in kernels:
        defines = list(k.defines)
        if not any(name == "HALFPROG_READY_STARTED" for name, _ in defines):
            k.defines = defines + extra
    return kernels


def mesh_program(
    group: Group,
    fixed: list,
    cbs: list,
    semaphores: list,
    *,
    exchange_core=None,
    exchange_kernels=None,
    link: int = 0,
    exchanges: list | None = None,
    ready: tuple[int, int] | None = None,
):
    """One ProgramDescriptor per rank: ``fixed`` kernels plus, per exchange core, ``kernels(rank, backward_args,
    forward_args)`` (that core's NCRISC and BRISC kernels; append the args to their runtime args: each is the RISC's
    route block (Sender::open) followed by its fabric connection words). ``exchanges`` = [(core, link, kernels)]; two
    exchange cores of one program take different links (a link has one worker sender per direction). The single-core
    form (``exchange_core``, ``exchange_kernels``, ``link``) is one entry. ``ready`` = ``ready_globals(...)``: every
    kernel's Ready runs on those global semaphores."""

    if exchanges is None:
        exchanges = [(exchange_core, link, exchange_kernels)]
    if len({lk for _, lk, _ in exchanges}) != len(exchanges):
        raise ValueError("each exchange core of a program needs its own fabric link")
    mesh_program_descriptor = ttnn.MeshProgramDescriptor()
    for rank, (coordinate, node) in group.ranks():
        backward_rank, forward_rank = group.neighbours(rank)
        seed = fp.program_descriptor(
            fixed + [k for _, _, fn in exchanges for k in fn(rank, [], [])], cbs=cbs, semaphores=semaphores
        )
        connection_args = []
        for core, lk, _ in exchanges:
            c = ttnn.CoreCoord(*core)
            backward = (
                ttnn.setup_fabric_connection(group.mesh, node, group.nodes[backward_rank], lk, seed, c)
                if backward_rank is not None
                else []
            )
            forward = (
                ttnn.setup_fabric_connection(group.mesh, node, group.nodes[forward_rank], lk, seed, c)
                if forward_rank is not None
                else []
            )
            connection_args.append((backward, forward))
        back_route, fwd_route = group.route(rank)
        kernels = list(fixed)
        for (_, _, fn), (backward, forward) in zip(exchanges, connection_args):
            kernels += fn(rank, back_route + list(backward), fwd_route + list(forward))
        kernels = _with_ready(kernels, ready)
        mesh_program_descriptor[ttnn.MeshCoordinateRange(coordinate, coordinate)] = ttnn.ProgramDescriptor(
            kernels=kernels, semaphores=list(seed.semaphores), cbs=list(cbs)
        )
    return mesh_program_descriptor


def block_weight(host, mesh, *, k: int, n: int, bank_tiles: int, readers: int, nc: int, dtype=ttnn.bfloat8_b):
    """A decode weight in the bank-blocked layout: ``host`` [1, 1, k, devices x n] (device d's columns at d x n),
    each device's columns padded to banks x bank_tiles tiles, bank b holding tiles b x bank_tiles .. as today's
    width-sharded layout, but each bank's shard stored (reader, chunk, k, nc tiles) major, so a reader's kb x nc block is
    one contiguous DRAM run.  Readers per bank ``readers``; each reader owns bank_tiles / readers tiles in chunks of
    ``nc``.  Read it with the readers' ``blocked`` mode."""

    banks = int(mesh.dram_grid_size().x)
    devices = host.shape[-1] // n
    per = bank_tiles // readers
    chunks = per // nc
    if bank_tiles % readers or per % nc or k % 32:
        raise ValueError(f"cannot block {bank_tiles} tiles over {readers} readers in {nc}-tile chunks")
    t = 32
    pieces = []
    for d in range(devices):
        w = host[0, 0, :, d * n : (d + 1) * n]
        w = torch.nn.functional.pad(w, (0, banks * bank_tiles * t - n))
        banks_out = []
        for b in range(banks):
            wb = w[:, b * bank_tiles * t : (b + 1) * bank_tiles * t]
            rows = []
            for r in range(readers):
                for c in range(chunks):
                    first = (r * per + c * nc) * t
                    rows.append(wb[:, first : first + nc * t])
            banks_out.append(torch.cat(rows, dim=0))
        pieces.append(torch.cat(banks_out, dim=1))
    blocked = torch.cat(pieces, dim=1).reshape(1, 1, readers * chunks * k, devices * banks * nc * t)
    shard = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))}),
        (readers * chunks * k, nc * t),
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, shard)
    return ttnn.from_torch(
        blocked,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=config,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3),
    )
