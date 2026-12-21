# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Build the two-wave Engram program for the 8 × 4 Galaxy.

A slot is a single (n-gram length, hash head) within one layer. The chip
consuming a token groups its rows by table owner and remembers each reply's
position in L1. Owners return exactly that order, with no indices on the wire.

One request packet per peer contains four lists (two layers × two slot
parities). Each list can hold all tokens, even for identical inputs. An owner
can intersect two adjacent slots. A slot can intersect three consecutive
owners, so owner modulo three identifies a unique list on a planning core.

All peers, including self, signal both waves even for empty lists. The first
completion releases packing for the first three tile rows. The last two
overlap neither the first reply buffer nor its completion counter.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

import ttnn

from .engram_cache import engram_artifact
from .input import FlashInput

ROW = 272  # packed bfloat8_b table row
ROWS_PER_PAGE = 64
PAGE = ROW * ROWS_PER_PAGE  # 17408 B
PAGE_WORDS = PAGE // 4
STAGE = 320  # staging row stride (64 B aligned DRAM pages)
BLOCK_ROWS = 1 << 19  # upload block a chip
TMAP_PAGE = 16  # token map entries a 64 B page
TIMEOUT = 1 << 22


_KERNELS = Path(__file__).with_name("engram_kernels")
_PREFIX_TOKENS = 96
_PLAN_OFFSET = 8192
_LAYERS = 2


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _xy(mesh, cc) -> int:
    v = mesh.worker_core_from_logical_core(cc)
    return (int(v.x) << 16) | int(v.y)


def _dm(proc: int = 0):
    return ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0 if proc == 0 else ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.RISCV_0_default if proc == 0 else ttnn.NOC.RISCV_1_default,
    )


def chips(mesh) -> int:
    return int(mesh.shape[0]) * int(mesh.shape[1])


# ==================================================================================================== tables
class DeviceTable:
    """One engram layer's packed bfp8 table on the mesh: chip q holds rows [q nc, (q + 1) nc) as int32 pages of 64
    rows ([pages, 4352] int32 ROW_MAJOR DRAM interleaved, a page = 17408 B), uploaded once (``load``)."""

    def __init__(self, mesh, num_rows: int, layer: int):
        self.mesh, self.layer, self.num_rows = mesh, int(layer), int(num_rows)
        n = chips(mesh)
        self.nc = -(-self.num_rows // n)
        self.pages = -(-self.nc // ROWS_PER_PAGE)
        self.tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, self.pages, PAGE_WORDS]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        self.load_s = None

    @classmethod
    def from_cache(cls, mesh, cache: Path, layer: int, num_rows: int, checkpoint):
        """Load one prepared table, with no numerical conversion inside the device lock."""
        path = engram_artifact(checkpoint, cache, layer).verify()
        if path.stat().st_size != num_rows * ROW:
            raise ValueError(f"Incorrect packed table size for {path}")
        packed = np.memmap(path, mode="r", dtype=np.uint8, shape=(num_rows, ROW))
        table = cls(mesh, num_rows, layer)

        def fill(lo, hi, out):
            np.copyto(out, packed[lo:hi])

        table.load(fill)
        return table

    def rows_of(self, q: int) -> tuple[int, int]:
        lo = q * self.nc
        return lo, min(lo + self.nc, self.num_rows)

    def load(self, source) -> float:
        """Every chip's rows from ``source(lo, hi, out)`` (packed rows [hi - lo, 272] uint8 written into ``out``),
        uploaded a block of BLOCK_ROWS rows a chip at a time -> seconds."""
        t0 = time.time()
        n = chips(self.mesh)
        block_pages = BLOCK_ROWS // ROWS_PER_PAGE
        host = torch.zeros(n, min(self.pages, block_pages) * PAGE, dtype=torch.uint8)
        copier = _Copy(self.mesh)
        for b in range(-(-self.nc // BLOCK_ROWS)):
            pages = min(block_pages, self.pages - b * block_pages)
            shards = []
            for q in range(n):
                lo, hi = self.rows_of(q)
                a0 = lo + b * BLOCK_ROWS
                a1 = min(a0 + pages * ROWS_PER_PAGE, hi)
                buf = host[q, : pages * PAGE]
                if a1 > a0:
                    source(a0, a1, buf[: (a1 - a0) * ROW].view(a1 - a0, ROW).numpy())
                if a1 - a0 < pages * ROWS_PER_PAGE:
                    buf[max(0, a1 - a0) * ROW :].zero_()
                shards.append(ttnn.from_torch(buf.view(torch.int32).view(1, 1, pages, PAGE_WORDS), dtype=ttnn.int32))
            tmp = ttnn.to_device(ttnn.from_host_shards(shards, self.mesh.shape), self.mesh, ttnn.DRAM_MEMORY_CONFIG)
            copier(tmp, self.tensor, pages, b * block_pages)
            ttnn.deallocate(tmp)
            # Each host shard borrows storage that the next block will overwrite.
            ttnn.synchronize_device(self.mesh)
        # Upload is complete when the last block fence returns.
        self.load_s = time.time() - t0
        return self.load_s


class _Copy:
    """Pages [0, n) of a [n, 4352] int32 tensor -> pages [p0, p0 + n) of the table (every chip its own)."""

    CORES = 16

    def __init__(self, mesh):
        self.mesh = mesh

    def __call__(self, src, dst, n: int, p0: int):
        cores = [ttnn.CoreCoord(i % 8, i // 8) for i in range(self.CORES)]
        ct = list(ttnn.TensorAccessorArgs(src).get_compile_time_args())
        ct += list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        for i, cc in enumerate(cores):
            rt[cc.x][cc.y] = [
                int(src.buffer_address()),
                int(dst.buffer_address()),
                n * i // len(cores),
                n * (i + 1) // len(cores),
                int(p0),
            ]
        crs = _crs(cores)
        prog = ttnn.ProgramDescriptor()
        prog.kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(_KERNELS / "upload.cpp"),
                defines=[("ROW_PAGE", str(PAGE) + "u")],
                core_ranges=crs,
                compile_time_args=ct,
                runtime_args=rt,
                config=_dm(0),
            )
        ]
        prog.cbs = [
            ttnn.CBDescriptor(
                total_size=PAGE + 64,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint8, PAGE + 64)],
            )
        ]
        md = ttnn.MeshProgramDescriptor()
        R, C = tuple(self.mesh.shape)
        md[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(R - 1, C - 1))] = prog
        ttnn.generic_op([src, dst], md)


def _barrett(p: int) -> tuple[int, int]:
    m = ((1 << 64) - 1) // int(p)
    return m & 0xFFFFFFFF, m >> 32


def _first_hop(chip, target, rows, cols):
    r, c = chip
    dy = (target[0] - r) % rows
    if dy:
        return "Y+" if 2 * dy < rows or (2 * dy == rows and (c + target[1]) % 2) else "Y-"
    return "X+" if 2 * ((target[1] - c) % cols) <= cols else "X-"


def _ports(mesh):
    rows, cols = tuple(mesh.shape)

    def node(chip):
        return mesh.get_fabric_node_id(ttnn.MeshCoordinate(*chip))

    ports = {}
    for r in range(rows):
        for c in range(cols):
            ports[r, c] = {}
            for key, dy, dx in (("X+", 0, 1), ("X-", 0, -1), ("Y+", 1, 0), ("Y-", -1, 0)):
                peer = ((r + dy) % rows, (c + dx) % cols)
                links = ttnn.get_forwarding_link_indices(mesh, node((r, c)), node(peer))
                if len(links) < 2:
                    raise ValueError(f"Need two Galaxy links from {(r,c)} to {peer}")
                ports[r, c][key] = dict(peer=peer, links=links[:2])
    return ports


class EngramLookup:
    """Gather both layers into persistent local [1, 1, 160, 6144] BFP8 tiles.

    Bind a single FlashInput and reuse its stable buffers across replay.
    Invoke the input stage first, then the lookup on the same command queue.
    """

    @classmethod
    def from_cache(cls, stage: FlashInput, hasher, cache: Path, checkpoint):
        tables = {}
        for i, layer in enumerate(hasher.layer_ids):
            tables[layer] = DeviceTable.from_cache(stage.mesh, cache, layer, int(hasher.primes[i].sum()), checkpoint)
        return cls(stage, hasher, tables)

    def __init__(self, stage: FlashInput, hasher, tables: dict):
        mesh = stage.mesh
        self.mesh, self.hasher = mesh, hasher
        self.layers = sorted(tables)
        if len(tables) != 2 or hasher.n_heads != 8 or hasher.max_ngram_size != 4:
            raise ValueError("Expected two layers, eight heads and 2/3/4-grams")
        self.Q = 160
        self.tables = tables
        self.R, self.C = tuple(mesh.shape)
        self.n = self.R * self.C
        self.heads = int(hasher.n_heads)
        assert hasher.max_ngram_size == 4 and hasher.tail_len == 3, "the kernel's hash is for 4-grams"
        self.slots = 3 * self.heads
        self.width = self.slots * 256
        self.vocab = int(hasher.token_map.shape[0])
        dram = ttnn.DRAM_MEMORY_CONFIG
        rm = ttnn.ROW_MAJOR_LAYOUT
        # token map [vocab] -> [ceil(vocab / 16), 16] int32, replicated
        tm = hasher.token_map.to(torch.int32)
        pad = (-tm.numel()) % TMAP_PAGE
        tm = torch.cat([tm, torch.zeros(pad, dtype=torch.int32)]).view(1, 1, -1, TMAP_PAGE)
        self.tmap = ttnn.from_torch(tm, dtype=ttnn.int32, layout=rm, device=mesh, memory_config=dram)
        alloc = lambda shape, dt, lay=rm: ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dt, lay, mesh, dram)  # noqa

        self.links = 2
        self.ports = _ports(mesh)
        # Keep the tested Engram layout when another op requests a larger fabric payload.
        self.rpp = 13
        self.pkt = self.rpp * STAGE
        if self.pkt > int(ttnn.get_tt_fabric_max_payload_size_bytes()):
            raise ValueError(f"Galaxy Engram needs at least {self.pkt} bytes per packet")
        self._plan = RequestPlan(self)
        self.meta_p = self._plan.groups
        self.region = self._plan.region
        self.inbox = alloc([1, 1, self.n * self.region, self.pkt // 4], ttnn.int32)
        self.out = {i: alloc([1, 1, self.Q, self.width], ttnn.bfloat8_b, ttnn.TILE_LAYOUT) for i in self.layers}
        self.status = alloc([1, 1, 1, 16], ttnn.uint32)
        hub = ttnn.CoreCoord(0, 0)
        hcrs = _crs([hub])
        self.rows_sem = ttnn.create_global_semaphore(mesh, hcrs, 0, ttnn.BufferType.L1_SMALL)

        self.req_sem = ttnn.create_global_semaphore(mesh, hcrs, 0, ttnn.BufferType.L1_SMALL)
        self.early_sem = ttnn.create_global_semaphore(mesh, hcrs, 0, ttnn.BufferType.L1_SMALL)
        self.io = [stage.tokens, stage.preceding, *self.out.values(), self.status]
        self.program = self._plan.build(self, self.io)

    def __call__(self):
        ttnn.generic_op([*self.io, self.tmap, self.inbox, *(self.tables[i].tensor for i in self.layers)], self.program)
        return self.out

    def owned(self, q: int, layer: int) -> list:
        """(slot, prime, barrett lo, hi, offset) of the (n, head) sub-tables whose rows overlap chip q's range."""
        h = self.hasher
        li = h.layer_ids.index(layer)
        lo, hi = self.tables[layer].rows_of(q)
        out = []
        for slot in range(self.slots):
            p = int(h.primes[li].reshape(-1)[slot])
            off = int(h.offsets[li][slot])
            if off < hi and off + p > lo:
                out.append((slot, p, *_barrett(p), off))
        return out

    def _node(self, ch) -> int:
        nd = self.mesh.get_fabric_node_id(ttnn.MeshCoordinate(*ch))
        return (int(nd.mesh_id) << 16) | int(nd.chip_id)


def _ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


def _accessors(*tensors: ttnn.Tensor) -> list[int]:
    return [word for tensor in tensors for word in ttnn.TensorAccessorArgs(tensor).get_compile_time_args()]


def _buffer(index: int, cores, page: int, depth: int = 1) -> ttnn.CBDescriptor:
    return ttnn.CBDescriptor(
        total_size=page * depth,
        core_ranges=_crs(cores),
        format_descriptors=[ttnn.CBFormatDescriptor(index, ttnn.uint8, page)],
    )


def _senders(chip: tuple[int, int], rows: int, cols: int, links: int):
    """Group peers by first hop. Split opposite-row ties by column parity."""
    r, c = chip
    groups = {}
    counts = {}
    for dest in range(rows * cols):
        target = divmod(dest, cols)
        if target == chip:
            port = None
        else:
            direction = _first_hop(chip, target, rows, cols)
            lane = counts.get(direction, 0) % links
            counts[direction] = counts.get(direction, 0) + 1
            # Alternate vertical links across rows to spread forwarded traffic.
            if direction in ("Y-", "Y+"):
                lane ^= r & 1
            port = (direction, lane)
        groups.setdefault(port, []).append(dest)
    for port, peers in groups.items():
        # Send far vertical replies first, including across the ring boundary.
        peers.sort(
            key=lambda d: ((d // cols - r) % rows, (d % cols - c) % cols), reverse=port is not None and port[0] == "Y+"
        )
    return groups


class RequestPlan:
    """Immutable placement and packet geometry shared by all invocations."""

    groups = _LAYERS * 2

    def __init__(self, op: EngramLookup):
        # A list holds the count, up to Q addresses and the first-wave count.
        self.request_bytes = _ceil_div((op.Q + 2) * 4, 64) * 64
        prefix_rows = _ceil_div(_PREFIX_TOKENS, op.rpp) * op.rpp
        response_rows = prefix_rows + _ceil_div(op.Q - _PREFIX_TOKENS, op.rpp) * op.rpp
        # One page per request group reserved before the grouped responses.
        # A separate last page carries completions, even for empty groups.
        self.region = self.groups + self.groups * (response_rows // op.rpp) + 1
        self.defines = [
            (key, str(value) + "u")
            for key, value in dict(
                ROW_BYTES=ROW,
                ROWS_PER_PAGE=ROWS_PER_PAGE,
                ROW_PAGE=PAGE,
                STAGE_BYTES=STAGE,
                TMAP_PAGE=TMAP_PAGE,
                POLL_LIMIT=TIMEOUT,
                PREFIX_TOKENS=_PREFIX_TOKENS,
                PREFIX_ROWS=prefix_rows,
                RESPONSE_ROWS=response_rows,
                REQUEST_BYTES=self.request_bytes,
                PLAN_OFFSET=_PLAN_OFFSET,
                TOKEN_COUNT=op.Q,
            ).items()
        ]
        self.routes = []
        self.slot_args = {}
        self.owner_slots = [set() for _ in range(op.n)]
        self.multipliers = {}
        for layer in op.layers:
            li = op.hasher.layer_ids.index(layer)
            if int(op.hasher.primes[li].sum()) != op.tables[layer].num_rows:
                raise ValueError(f"Engram table size does not match hash buckets for layer {layer}")
            self.multipliers[layer] = [
                (int(v) >> shift) & 0xFFFFFFFF for v in op.hasher.multipliers[li] for shift in (0, 32)
            ]
        for owner in range(op.n):
            # Six chip bits followed by two records of 2 count + 2 × 5 slot bits.
            descriptor = owner
            for li, layer in enumerate(op.layers):
                entries = op.owned(owner, layer)
                if not 1 <= len(entries) <= 2:
                    raise ValueError(f"Engram owner {owner} must intersect one or two slots per layer")
                descriptor |= len(entries) << (6 + li * 12)
                for j, entry in enumerate(entries):
                    slot, prime, _, _, offset = entry
                    nc = op.tables[layer].nc
                    if (offset + prime - 1) // nc - offset // nc >= 3:
                        raise ValueError(f"Engram slot {slot} spans more than three owners")
                    descriptor |= slot << (8 + li * 12 + j * 5)
                    self.slot_args[layer, slot] = entry
                    self.owner_slots[owner].add(slot)
            self.routes.append(descriptor)

    def _kernel(self, name, cores, args, runtime, processor=0):
        return ttnn.KernelDescriptor(
            kernel_source=str(_KERNELS / f"{name}.cpp"),
            defines=self.defines + [("LANE", str(processor) + "u")],
            core_ranges=_crs(cores),
            compile_time_args=args,
            runtime_args=runtime,
            config=_dm(processor),
        )

    def build(self, op: EngramLookup, io: list[ttnn.Tensor]) -> ttnn.MeshProgramDescriptor:
        """Bind the hub, planners, packers and paired reader/senders."""
        mesh = op.mesh
        hub = ttnn.CoreCoord(0, 0)
        planners = [ttnn.CoreCoord(i % 8, 1 + i // 8) for i in range(op.slots)]
        packers = [ttnn.CoreCoord(i % 10, 5 + i // 10) for i in range(op.slots * _LAYERS)]
        nodes = [op._node(divmod(q, op.C)) for q in range(op.n)]
        md = ttnn.MeshProgramDescriptor()
        op.cores = 0
        for q in range(op.n):
            chip = divmod(q, op.C)
            groups = _senders(chip, op.R, op.C, op.links)
            senders = [ttnn.CoreCoord(1 + i, 0) for i in range(len(groups))]
            workers = [hub] + planners + packers + senders
            op.cores = max(op.cores, len(workers))
            prog = ttnn.ProgramDescriptor()
            prog.semaphores = [
                ttnn.SemaphoreDescriptor(id=i, core_ranges=_crs(workers), initial_value=0) for i in range(2)
            ]
            # Buffer 0 has the same L1 address on all workers. Buffer 1 is private
            # scratch. Buffer 2 holds two pairs of groups so the reader can fill
            # one pair while the sender drains the other. Buffer 3 is filled once.
            prog.cbs = [
                _buffer(0, workers, _PLAN_OFFSET + _LAYERS * op.Q * 4),
                _buffer(1, [hub], 128),
                _buffer(1, planners, 2 * 12288),
                _buffer(1, packers, 2 * (32 * STAGE + 8 * 1088 + 128) + 64),
                _buffer(1, senders, self.groups * self.request_bytes + 64),
                _buffer(2, senders, _PREFIX_TOKENS * STAGE + 128, 4),
                _buffer(3, senders, max(map(len, groups.values())) * self.groups * self.request_bytes + 64),
            ]
            prog.kernels = self._kernels(op, io, prog, q, nodes, hub, planners, packers, senders, groups)
            coord = ttnn.MeshCoordinate(*chip)
            md[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return md

    def _kernels(self, op, io, prog, q, nodes, hub, planners, packers, senders, groups):
        ids, tail, out0, out1, status = io
        chip = divmod(q, op.C)

        def address(tensor: ttnn.Tensor) -> int:
            return int(tensor.buffer_address())

        def semaphore(counter) -> int:
            return int(ttnn.get_global_semaphore_address(counter))

        plan_xy = [_xy(op.mesh, core) for core in planners]
        pack_xy = [_xy(op.mesh, core) for core in packers]
        hub_xy = _xy(op.mesh, hub)
        send_xy = [_xy(op.mesh, c) for c in senders]
        rt = ttnn.RuntimeArgs()
        rt[hub.x][hub.y] = [
            address(status),
            semaphore(op.rows_sem),
            0,
            len(plan_xy),
            *plan_xy,
            len(pack_xy),
            *pack_xy,
            semaphore(op.req_sem),
            len(senders),
            *send_xy,
            semaphore(op.early_sem),
        ]
        kernels = [self._kernel("coordinator", [hub], [op.n] + _accessors(status), rt)]
        # Each planner publishes only to senders that consume its slot. Both
        # lanes signal the union of consumers even if one layer has no requests.
        needed = [set().union(*(self.owner_slots[d] for d in peers)) for peers in groups.values()]
        rt = ttnn.RuntimeArgs()
        for slot, core in enumerate(planners):
            notify = [xy for xy, slots in zip(send_xy, needed) if slot in slots]
            args = [address(ids), address(op.tmap), address(tail), 0, 1, len(notify), *notify]
            for layer in op.layers:
                args.extend([*self.multipliers[layer], op.tables[layer].nc, *self.slot_args[layer, slot]])
            rt[core.x][core.y] = args
        args = [op.Q, op.heads, op.vocab, int(op.hasher.pad_id)] + _accessors(ids, op.tmap, tail)
        kernels.extend(self._kernel("plan", planners, args, rt, lane) for lane in range(2))

        rt = ttnn.RuntimeArgs()
        tile_rows = op.Q // 32
        for i, core in enumerate(packers):
            rt[core.x][core.y] = [
                address(tail),
                address(op.inbox),
                address(out0),
                address(out1),
                0,
                tile_rows * i,
                tile_rows * (i + 1),
                *plan_xy[: op.slots],
            ]
        args = [op.Q, op.slots, _LAYERS, op.pkt, op.meta_p, op.region, op.n] + _accessors(op.inbox, out0, out1, tail)
        kernels.extend(self._kernel("pack", packers, args, rt, lane) for lane in range(2))

        rt = ttnn.RuntimeArgs()
        tables = [op.tables[layer].tensor for layer in op.layers]
        for core, peers in zip(senders, groups.values()):
            rt[core.x][core.y] = [*map(address, tables), address(op.inbox), len(peers), *peers]
        args = [op.pkt, op.region] + _accessors(*tables, op.inbox)
        kernels.append(self._kernel("read", senders, args, rt, 1))

        for k, (port, peers) in enumerate(groups.items()):
            core = senders[k]
            args = [
                address(op.inbox),
                q,
                hub_xy,
                semaphore(op.rows_sem),
                1,
                len(plan_xy),
                semaphore(op.req_sem),
                semaphore(op.early_sem),
                len(needed[k]),
                *plan_xy,
                op.n,
                *nodes,
                len(peers),
                *(self.routes[d] for d in peers),
            ]
            if port is not None:
                direction, lane = port
                connection = op.ports[chip][direction]
                args.extend(
                    ttnn.setup_fabric_connection(
                        op.mesh,
                        op.mesh.get_fabric_node_id(ttnn.MeshCoordinate(*chip)),
                        op.mesh.get_fabric_node_id(ttnn.MeshCoordinate(*connection["peer"])),
                        connection["links"][lane],
                        prog,
                        core,
                    )
                )
            rt = ttnn.RuntimeArgs()
            rt[core.x][core.y] = args
            compile_args = [int(port is not None), op.rpp, op.pkt, op.meta_p, op.region]
            kernels.append(self._kernel("send", [core], compile_args + _accessors(op.inbox), rt))
        return kernels
