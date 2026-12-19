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
from pathlib import Path

from ttnn.bringup.combine_rf.sparse_combine_l1 import route

import ttnn

from .engram_device import (
    HASH_CORES,
    HIST_PAGE,
    PAGE,
    ROW,
    ROWS_PER_PAGE,
    STAGE,
    TIMEOUT,
    TMAP_PAGE,
    EngramLookup,
    _crs,
    _dm,
    _xy,
)

_KERNELS = Path(__file__).with_name("engram_kernels")
_PREFIX_TOKENS = 96
_PLAN_OFFSET = 8192  # bytes, after six cache-line aligned request lists
_LAYERS = 2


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
            direction = route(chip, target, rows, cols, True, True, 0, ytie=True)[0][1]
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
                HIST_PAGE=HIST_PAGE,
                HIST_PAGE_BYTES=HIST_PAGE * 4,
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
        """Bind the five value-patched kernels first, then the reader and senders."""
        mesh = op.mesh
        hub = ttnn.CoreCoord(0, 0)
        planners = [ttnn.CoreCoord(i % 8, 1 + i // 8) for i in range(HASH_CORES)]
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
                _buffer(1, [hub], op.chunk * 4 + op.W * 4 + 128),
                _buffer(1, planners, _LAYERS * 32768),
                _buffer(1, packers, 2 * (32 * STAGE + 8 * 1088 + 128) + 64),
                _buffer(1, senders, max(op.W * 4, self.groups * self.request_bytes) + 64),
                _buffer(2, senders, _PREFIX_TOKENS * STAGE + 128, 4),
                _buffer(3, senders, max(map(len, groups.values())) * self.groups * self.request_bytes + 64),
            ]
            prog.kernels = self._kernels(op, io, prog, q, nodes, hub, planners, packers, senders, groups)
            coord = ttnn.MeshCoordinate(*chip)
            md[ttnn.MeshCoordinateRange(coord, coord)] = prog
        return md

    def _kernels(self, op, io, prog, q, nodes, hub, planners, packers, senders, groups):
        ids, history, tail, out0, out1, emb, status = io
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
            0,
            0,
            address(ids),
            address(op.ids_all),
            address(emb),
            address(status),
            address(tail),
            chip[0],
            semaphore(op.ids_sem),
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
        args = [op.W, op.R, op.chunk, op.vocab, op.n]
        kernels = [self._kernel("coordinator", [hub], args + _accessors(ids, op.ids_all, emb, status, tail), rt)]

        # Each planner publishes only to senders that consume its slot. Both
        # lanes signal the union of consumers even if one layer has no requests.
        needed = [set().union(*(self.owner_slots[d] for d in peers)) for peers in groups.values()]
        rt = ttnn.RuntimeArgs()
        step = op.chunk // len(planners)
        for slot, core in enumerate(planners):
            notify = [xy for xy, slots in zip(send_xy, needed) if slot in slots]
            args = [
                0,
                0,
                address(op.ids_all),
                address(history),
                address(op.tmap),
                address(tail),
                slot * step,
                (slot + 1) * step,
                0,
                1,
                len(notify),
                *notify,
                q,
            ]
            # The last eight workers only update history.
            if slot < op.slots:
                for layer in op.layers:
                    args.extend([*self.multipliers[layer], op.tables[layer].nc, *self.slot_args[layer, slot]])
            rt[core.x][core.y] = args
        args = [op.W, op.R, op.chunk, op.Q, _LAYERS, op.heads, op.vocab, int(op.hasher.pad_id)]
        args += _accessors(op.ids_all, history, op.tmap, tail)
        kernels.extend(self._kernel("plan", planners, args, rt, lane) for lane in range(2))

        rt = ttnn.RuntimeArgs()
        tile_rows = op.Q // 32
        for i, core in enumerate(packers):
            rt[core.x][core.y] = [
                0,
                0,
                address(op.inbox),
                address(out0),
                address(out1),
                q,
                0,
                tile_rows * i,
                tile_rows * (i + 1),
                *plan_xy[: op.slots],
            ]
        args = [op.Q, op.slots, _LAYERS, op.pkt, op.meta_p, op.region, op.n] + _accessors(op.inbox, out0, out1)
        kernels.extend(self._kernel("pack", packers, args, rt, lane) for lane in range(2))

        rt = ttnn.RuntimeArgs()
        tables = [op.tables[layer].tensor for layer in op.layers]
        for core, peers in zip(senders, groups.values()):
            rt[core.x][core.y] = [*map(address, tables), address(op.inbox), len(peers), *peers]
        args = [op.pkt, op.region] + _accessors(*tables, op.inbox)
        kernels.append(self._kernel("read", senders, args, rt, 1))

        for k, (port, peers) in enumerate(groups.items()):
            core = senders[k]
            column = [d for d in peers if d != q and d % op.C == chip[1]]
            args = [
                address(ids),
                address(op.ids_all),
                address(op.inbox),
                q,
                chip[0],
                hub_xy,
                semaphore(op.ids_sem),
                semaphore(op.rows_sem),
                1,
                len(plan_xy),
                semaphore(op.req_sem),
                semaphore(op.early_sem),
                len(needed[k]),
                *plan_xy,
                op.n,
                *nodes,
                len(column),
                *column,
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
            compile_args = [op.W, _LAYERS, int(port is not None), op.ids_seg, op.rpp, op.pkt, op.meta_p, op.region]
            kernels.append(self._kernel("send", [core], compile_args + _accessors(ids, op.ids_all, op.inbox), rt))
        return kernels
