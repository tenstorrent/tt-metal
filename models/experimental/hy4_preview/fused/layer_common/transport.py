# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The two cross-chip steps every fused layer program has (fused/README.md section 2), as parts of a per-chip program:

    broadcast   the layer input x [8, hidden] BF16 from the root chip into the hub core's x buffer of every chip
                (X1 of the attention program, X1' of the MLP program)
    reduce      the sum of the chips' partial outputs [8, hidden] BF16 to the root chip (X5, X6), in two stages:
                the chips of a mesh row to the row's chip in the root's column (the row's "head"), then the heads to
                the root. Each head sums on `parts` reduce cores, core k owning part k of the payload.

Roles on a chip (logical cores; the same on every chip unless said):
    hub          one core, the caller's kernel. It waits for word W_X, runs or releases the chip's compute, and hands
                 the chip's partial output on with hy4l::feed_reduce (kernels/layer_common.hpp): to the sender on a
                 chip that is not a head, into its own reduce cores' stage-1 landing on a head.
    sender       one core, the collective's sender kernel with an explicit op table (sender.py):
                 the root: one op, x from its staging into every chip's hub x buffer, counting W_X there (this chip
                 by a NoC copy); a chip that is not a head: `parts` ops into its head's stage-1 landing, counting
                 W_S1; a head that is not the root: `parts` ops into the root's stage-2 landing, counting W_S2.
    reduce       `parts` cores on the heads: kernels/reduce_dm.cpp and reduce_sum.cpp. The root's write the sum, the
                 layer output F, to the cores the caller names (the iHC site cores).

Measured on the board (layer_mlp/tests/test_transport.py, 98,304 B, 4 reduce cores): exact on 1, 2, 4, 8 and 32
chips; on 32 chips 62.1 us per call traced for both steps with nothing between them: the broadcast's send side
11.9 us, stage 1 landed on the root at 20.6 us, stage 2 at 43.5 us, F written at 57.0 us (the stage-2 sum of 8 slots
x 12 tiles a core is 13.5 us of it).

Persistent state (allocated once; alive across programs and trace replays): the words (16 uint32 on every core),
the sender's staging (one payload), the two landings (cols and rows slots of one part per reduce core).

Why one landing per stage is enough (the collective alternates two): a chip sends its partial of step n + 1 only
after x of step n + 1 has reached it, the root sends that only when its program of step n has ended, and that ends
only after the root has summed stage 2 of step n, which needs every head's stage-1 sum of step n. So nothing of step
n + 1 can land while a landing of step n is still being read. The same argument covers the hub's x buffer: its
readers (the chip's compute) have finished before the chip's partial exists.

Waits and who ends them (the wait graph of the two steps; a caller adds its compute between W_X and feed_reduce):
    root x source  -> nothing cross-chip (its payload is local)
    sender         -> its own routers (fabric open / close); the ready bits of its ops, set by this chip's x
                      source (root), hub (not a head) or reduce cores (a head that is not the root)
    hub            -> W_X: the root's sender (which waits only for the root's x source)
    reduce stage 1 -> W_S1: this chip's hub and the senders of the other chips of the row (each waits for its hub)
    reduce stage 2 -> W_S2: the root's own stage 1 and the other heads' senders (each waits for its stage 1)
Order: x source < root sender < every hub < senders of chips that are not heads < stage 1 of every head < senders
of the heads < stage 2. Every wait depends only on earlier entries: no cycle. A fabric packet is a plain L1 write
on arrival, so no chip has to be running its program to receive, and a landing never pushes back.
Every wait on a word is bounded (HY4L_WAIT_LIMIT polls, the sender's HY4_COLLECTIVE_WAIT_LIMIT): a wait that runs
out leaves a code in the core's status word (Transport.status) and the kernel carries on, so the program ends. The
fabric's own open / close handshakes are not bounded. After any status: Transport.reset() with the mesh idle.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

import ttnn
from models.experimental.hy4_preview.fused.collective import collective as cl
from models.experimental.hy4_preview.fused.layer_common.sender import Sender, mesh_branches, unicast

KERNEL_DIR = Path(__file__).parent / "kernels"
TILE_BYTES = 2048  # a 32 x 32 BF16 tile: the unit the reduce cores sum
W_X, W_S1, W_S2, W_GATHER, W_READY, W_STATUS, W_RUNS, W_FED, W_STAMP = 0, 1, 2, 3, 4, 5, 6, 7, 8
W_SENDER_STATUS = 12  # .. 14: an op of counter W_X / W_S1 / W_S2 that was never handed over (see layer_common.hpp)
WORDS = 16
CB_S1, CB_SUM, CB_S2, CB_F = 24, 25, 26, 27  # on the reduce cores


def is_mock() -> bool:
    return bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))


def core_set(cores):
    out = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*cores[0]), ttnn.CoreCoord(*cores[0]))])
    for c in cores[1:]:
        out = out.merge(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))]))
    return out


def grid_set(mesh_device):
    grid = mesh_device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])


def core_buffer(mesh_device, cores, nbytes, dtype=ttnn.bfloat16, width=256):
    """A zeroed L1 buffer of ``nbytes`` on each of ``cores`` (one shard per core; a CoreRangeSet is taken as it
    is), on every chip: a row-major [nbytes / item / width, width] shard. Its address is the same on every core of
    every chip, whichever cores it is sharded on."""
    item = {ttnn.bfloat16: 2, ttnn.uint16: 2, ttnn.uint32: 4, ttnn.float32: 4}[dtype]
    assert nbytes % (width * item) == 0, (nbytes, width, item)
    shape = [nbytes // (width * item), width]
    crs = cores if isinstance(cores, ttnn.CoreRangeSet) else core_set(sorted(set(cores)))
    count = crs.num_cores()
    shard = ttnn.ShardSpec(crs, shape, ttnn.ShardOrientation.ROW_MAJOR)
    floating = dtype in (ttnn.bfloat16, ttnn.float32)
    zeros = torch.zeros(count * shape[0], width, dtype=torch.float32 if floating else torch.int32)
    return ttnn.from_torch(
        zeros,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard),
    )


def address(tensor) -> int:
    return ttnn.get_device_tensors(tensor)[0].buffer_address()


class Topology:
    """Which chips take part, the root, and the two reduce stages. ``chips``: (row, col) coordinates (default the
    whole mesh); every mesh row that has a chip must have its chip of the root's column (its head)."""

    def __init__(self, mesh_shape, root=(0, 0), chips=None):
        self.mesh_shape = tuple(mesh_shape)
        rows, cols = self.mesh_shape
        self.root = tuple(root)
        self.chips = (
            sorted(tuple(c) for c in chips) if chips is not None else [(r, c) for r in range(rows) for c in range(cols)]
        )
        assert self.root in self.chips
        self.rows = sorted({r for r, _ in self.chips})
        self.members = {r: [c for c in self.chips if c[0] == r] for r in self.rows}
        for r in self.rows:
            assert (r, self.root[1]) in self.members[r], f"mesh row {r} has no chip in the root's column"
        self.whole_mesh = len(self.chips) == rows * cols

    def chip(self, coord) -> int:
        return coord[0] * self.mesh_shape[1] + coord[1]

    def head(self, coord):
        return (coord[0], self.root[1])

    def is_head(self, coord) -> bool:
        return coord[1] == self.root[1]

    def n1(self, coord) -> int:
        return len(self.members[coord[0]])

    def idx1(self, coord) -> int:
        return self.members[coord[0]].index(tuple(coord))

    @property
    def n2(self) -> int:
        return len(self.rows)

    def idx2(self, coord) -> int:
        return self.rows.index(coord[0])

    def x_routes(self):
        """The broadcast's routes from the root: the four mesh branches when every chip takes part, else one
        unicast per other chip."""
        rows, cols = self.mesh_shape
        if self.whole_mesh and rows > 1 and cols > 1:
            return mesh_branches(self.mesh_shape, self.root)
        others = [c for c in self.chips if c != self.root]
        assert len(others) <= cl.PACKET_HEADERS_PER_RISC, "part of the mesh: at most 12 unicast routes"
        return [unicast(c) for c in others]


class Transport:
    """Persistent state and per-chip program parts of the broadcast and the reduce (module docstring).

    ``hub_core``, ``sender_core``, ``reduce_cores`` (``parts`` of them): logical cores, the same on every chip;
    ``root_sender_core`` / ``root_reduce_cores``: the root's, when its core layout differs. ``x``: the hub's x buffer
    (a tensor of ``payload_bytes`` on the hub core; made here when None). ``payload_bytes``: [8, hidden] BF16."""

    def __init__(
        self,
        mesh_device,
        topology: Topology,
        hub_core,
        sender_core,
        reduce_cores,
        payload_bytes=98304,
        x=None,
        root_sender_core=None,
        root_reduce_cores=None,
        wait_limit=cl.DEFAULT_WAIT_LIMIT,
        timing=False,
        arena=None,
        x_address=None,
        served_word=None,
        parse_page=None,
        pair_sum=False,
        sender2_core=None,
        x_sender2_core=None,
    ):
        """sender2_core: a second sender core of the chips that are not the root (set_plane2: the reduce over the
        fabric's two links; a caller that has the staging in an arena may call set_plane2 later instead).
        x_sender2_core: the root's second sender core for the broadcast (set_x_plane2), likewise.
        pair_sum: the reduce cores sum a landing's slots two at a time through the FPU (kernels/reduce_pairs.hpp)
        instead of slot by slot in the SFPU: the same sum up to the order of its Float32 additions.
        arena: (tensor, {"staging": offset, "landing1": offset, "landing2": offset}): the staging and the two
        landings are ranges of that L1 tensor (one over the whole worker grid, so that each core uses its copy for
        its own role and the address space taken is the largest role instead of the sum: layer_attn/PLAN.md section
        4) instead of tensors made here. x_address: the hub's x buffer as an L1 address on the hub core (a range of
        the caller's own tensor) instead of a tensor. served_word: the index of a transport word the chip's sender
        reports its served ops in (Sender(served=...); bit k = op k), or None: the sender as it always was."""
        self.served_word = served_word
        self.pair_sum = bool(pair_sum)
        # parse_page: an L1 address on the sender core: the senders are built parse-only (Sender(parse_page=...)) and
        # send nothing; parsed[coord] is what each chip's page must hold after a run
        self.parse_page, self.parsed = parse_page, {}
        self.mesh_device, self.topo = mesh_device, topology
        self.hub_core = tuple(hub_core)
        self._sender = {False: tuple(sender_core), True: tuple(root_sender_core or sender_core)}
        self._reduce = {
            False: [tuple(c) for c in reduce_cores],
            True: [tuple(c) for c in (root_reduce_cores or reduce_cores)],
        }
        self.parts = len(reduce_cores)
        assert len(self._reduce[True]) == self.parts
        self.payload_bytes = int(payload_bytes)
        self.part_bytes = self.payload_bytes // self.parts
        assert self.part_bytes * self.parts == self.payload_bytes and self.part_bytes % TILE_BYTES == 0
        self.tiles = self.part_bytes // TILE_BYTES
        self.wait_limit, self.timing = int(wait_limit), timing
        max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
        self.chunk = max_payload - max_payload % 64
        # HY4_FABRIC_CHUNK (bytes, a multiple of 64; unset: the fabric's largest payload, 12,352 B): the packet of every
        # op a program builds from this transport's ``chunk`` (the broadcast, the reduce's parts, and what the
        # attention half's program sends with it). A packet is stored and forwarded whole at every hop, so a payload
        # of several hops arrives one packet's time a hop later than it leaves: smaller packets overlap the hops, at
        # the price of more packets for the sender and the routers to handle. Measured before it is used anywhere.
        env_chunk = int(os.environ.get("HY4_FABRIC_CHUNK", "0"))
        if env_chunk:
            assert 64 <= env_chunk <= self.chunk and env_chunk % 64 == 0, env_chunk
            self.chunk = env_chunk
        # HY4_REDUCE_CHUNK (bytes, a multiple of 64; unset: ``chunk``): the packet of the REDUCE's ops only (a part
        # to its head, a row sum to the root: one route each, so a packet more costs the sender 0.14 us and not four
        # times that as in the broadcast). Measured 2026-11-28 with every op at 6,144 B: the reduce 1.6 us shorter
        # (the hops overlap), the broadcast 3.6 us longer: this is the first without the second. Off by default.
        self.reduce_chunk = self.chunk
        env_reduce = int(os.environ.get("HY4_REDUCE_CHUNK", "0"))
        if env_reduce:
            assert 64 <= env_reduce <= self.chunk and env_reduce % 64 == 0, env_reduce
            self.reduce_chunk = env_reduce
        rows, cols = topology.mesh_shape
        grid = mesh_device.compute_with_storage_grid_size()
        self.grid = (grid.x, grid.y)
        self.words = core_buffer(mesh_device, grid_set(mesh_device), 4 * WORDS, ttnn.uint32, width=WORDS)
        self._arena = arena is not None
        self._offset = {"staging": 0, "landing1": 0, "landing2": 0}
        if self._arena:
            tensor, offsets = arena
            self.staging = self.landing1 = self.landing2 = tensor
            self._offset = {k: int(offsets[k]) for k in self._offset}
            assert all(v % 64 == 0 for v in self._offset.values())
        else:
            senders = list(self._sender.values()) + [tuple(c) for c in (sender2_core, x_sender2_core) if c is not None]
            self.staging = core_buffer(mesh_device, senders, self.payload_bytes)
            all_reduce = self._reduce[False] + self._reduce[True]
            self.landing1 = core_buffer(mesh_device, all_reduce, cols * self.part_bytes)
            self.landing2 = core_buffer(mesh_device, all_reduce, rows * self.part_bytes)
        if x_address is not None:
            self.x = None
        else:
            self.x = x if x is not None else core_buffer(mesh_device, [self.hub_core], self.payload_bytes)
        self._words_zero = ttnn.from_torch(
            torch.zeros(grid.x * grid.y, WORDS, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        ttnn.synchronize_device(mesh_device)
        self.words_address = address(self.words)
        self.staging_address = address(self.staging) + self._offset["staging"]
        self.landing1_address = address(self.landing1) + self._offset["landing1"]
        self.landing2_address = address(self.landing2) + self._offset["landing2"]
        self.x_address = int(x_address) if x_address is not None else address(self.x)
        self.defines = [
            ("HY4L_WORDS", f"{self.words_address}u"),
            ("HY4L_WAIT_LIMIT", f"{self.wait_limit}u"),
            ("HY4L_TIMING", "1" if timing else "0"),
        ]
        self.include_paths = [str(KERNEL_DIR), str(cl.KERNEL_DIR)]
        self.sender2 = self.staging2_address = None
        self.split = self.parts
        self.heads2 = None  # (set_heads2: {mesh row: the column of the row's second head})
        self.x_sender2 = self.x_staging2_address = None
        self.x_half = self.payload_bytes // 2
        if sender2_core is not None:
            self.set_plane2(sender2_core)
        if x_sender2_core is not None:
            # (the tensor form: the second half is staged where it lies in the first sender's staging)
            self.set_x_plane2(x_sender2_core, self.staging_address + self.x_half)

    # ------------------------------------------------------------------------------------------ the second plane
    def set_plane2(self, sender2_core, staging2_address=None):
        """The reduce over the fabric's TWO links (the lead's rule of 2026-11-27: a second core of a chip may run the
        collective's sender kernel unchanged on link 1 while the first holds only link 0). ``sender2_core``: a core
        of every chip but the root that is free in the caller's program; ``staging2_address``: where its half of
        the parts is staged on it (default: the staging's own address, i.e. the same range of that core's copy of
        the arena / staging tensor). Nothing changes until a caller asks for ``planes=2`` in feed_args,
        reduce_ops / reduce_ops2, add_reduce and add_sender (all four of a program, or none): parts [0, split)
        then go through the first sender (link 0), parts [split, parts) through the second (link 1), each part
        still ONE op into its own reduce core, counted there as before: the landings, the counters and the reduce
        cores' kernels do not know which link a part came by. The hub's kernel is built with feed_defines(2)."""
        assert self.parts >= 2 and self.parse_page is None
        self.sender2 = tuple(sender2_core)
        assert self.sender2 not in self._sender.values(), "the second sender is a core of its own"
        self.staging2_address = int(self.staging_address if staging2_address is None else staging2_address)
        assert self.staging2_address % 16 == self.staging_address % 16
        self.split = self.parts // 2

    def set_heads2(self, cols=None):
        """The reduce's stage 2 over ALL FOUR links of the root (with set_plane2, and only where a caller asks for
        ``planes=2``): a mesh row other than the root's gets a SECOND head, ``cols[row]`` (default: the root's east
        neighbour column for the rows an odd number of rows from the root, its west neighbour column for the
        others). The parts are two groups: group A, parts [0, parts / 2), is reduced at the row's chip in the root's
        column as ever; group B, the others, at the second head, on the same logical reduce cores a head uses for
        those parts, and the second head's unicasts to the root go along its own column first and reach the root by a
        ROW link. Within a group the parts alternate planes (part k: plane k % 2), so each sender core has half of
        the parts in each stage:
            a chip that is no head      sender p: its parts of plane p, group A's to the first head, group B's to
                                        the second (stage 1)
            the first head              group A into its own reduce cores, group B through its senders to the
                                        second head (stage 1); its reduce cores hand the row sums of group A to the
                                        sender of their part's plane (stage 2, to the root)
            the second head             the mirror image
        The root's row is as it was (the root is its only head), and so are the root's kernels, landings and
        counts: a part's row sum lands in the slot of its mesh row whichever chip sends it. A row whose second
        head is not among the chips (a part of the mesh) stays in the two-plane form. The hub hands its partial
        over part by part (feed_reduce mode 3: a kernel built with feed_defines(2))."""
        assert self.sender2 is not None, "heads2: set_plane2 first (both sender cores carry both stages)"
        assert self.parts % 4 == 0, "heads2: two groups of parts, each over the two planes"
        rows, ncols = self.topo.mesh_shape
        root_r, root_c = self.topo.root
        if cols is None:
            cols = {r: (root_c + (1 if (r - root_r) % 2 else ncols - 1)) % ncols for r in self.topo.rows}
        self.heads2 = {
            int(r): int(c)
            for r, c in cols.items()
            if r != root_r and c != root_c and (r, c) in self.topo.chips
        }

    def head2(self, coord, planes=2):
        """heads2: the second head of the chip's mesh row, or None (no heads2, one plane, the root's row, a row
        without one)."""
        if self.heads2 is None or planes != 2 or coord[0] not in self.heads2:
            return None
        return (coord[0], self.heads2[coord[0]])

    def _h2_head(self, coord, k):
        """heads2: the chip that reduces part k of ``coord``'s mesh row."""
        return self.topo.head(coord) if k < self.parts // 2 else self.head2(coord)

    def _h2_place(self, k):
        """heads2: (plane, op index on that plane's sender = staging slot there) of part k."""
        return k % 2, k // 2

    def _h2_sender(self, coord, plane):
        """heads2: (sender core, its staging address) of a plane."""
        return (self.sender2, self.staging2_address) if plane else (self.sender_core(coord), self.staging_address)

    def is_reducer(self, coord, planes=1) -> bool:
        """The chip has reduce cores: a head, or (heads2) a row's second head."""
        coord = tuple(coord)
        return self.topo.is_head(coord) or self.head2(coord, planes) == coord

    def set_x_plane2(self, sender2_core, staging2_address=None):
        """The BROADCAST over the fabric's two links: ``sender2_core``: a core of the ROOT that is free in the
        caller's program; it runs the collective's sender on link 1 with ONE op, the second half of x from
        ``staging2_address`` on it (default: the staging's own address on that core) into the second half of every
        hub's x buffer, counting W_X there as the first sender's op (the first half) does. With ``x_planes=2`` in
        broadcast_op / add_sender / xfer_program: the x source stages the two halves on the two cores and adds both
        ready bits (x_source_args, x_source2_args), and every hub waits for TWO counts of W_X (a hub kernel built
        with x_defines(2): HY4L_X_PARTS)."""
        assert self.parse_page is None and self.x_half % 64 == 0 and 2 * self.x_half == self.payload_bytes
        self.x_sender2 = tuple(sender2_core)
        assert self.x_sender2 != self._sender[True], "the second sender is a core of its own"
        self.x_staging2_address = int(self.staging_address if staging2_address is None else staging2_address)
        assert self.x_staging2_address % 16 == (self.staging_address + self.x_half) % 16

    def x_defines(self, x_planes=1):
        """What a hub kernel's defines need besides ``defines`` when the broadcast comes as two ops."""
        return [("HY4L_X_PARTS", "2")] if x_planes == 2 else []

    def x_source2_args(self):
        """x_planes=2: (the second sender core's NoC x | y << 16, its staging address, its ready word address, its
        op's ready bit): the source writes the SECOND half of the payload (``x_half`` bytes on) there and adds
        the bit, besides the first half and bit of x_source_args."""
        assert self.x_sender2 is not None, "x_planes=2: set_x_plane2 first"
        return [self.noc_word(self.x_sender2), self.x_staging2_address, self.word_address(W_READY), Sender.bit(0)]

    def broadcast_op2(self, sender2):
        """x_planes=2: the second half of x as the FIRST op of the root's SECOND Sender (link=1)."""
        assert tuple(sender2.sender_core) == self.x_sender2 and sender2.link == 1
        rest = self.payload_bytes - self.x_half
        op = sender2.op(
            self.x_staging2_address,
            rest,
            min(self.chunk, rest),
            self.hub_core,
            self.x_address + self.x_half,
            self.word_address(W_X),
            self.topo.x_routes(),
            own=True,
        )
        assert op == 0
        return op

    def feed_defines(self, planes=1):
        """What the hub kernel's defines need besides ``defines`` for feed_args(coord, planes)."""
        return ([("HY4L_FEED2", "1")] if planes == 2 else []) + (
            [("HY4L_FEED3", "1")] if planes == 2 and self.heads2 else []
        )

    def _planes(self, planes, coord):
        assert planes in (1, 2)
        assert planes == 1 or self.sender2 is not None, "planes=2: set_plane2 first"
        return planes if tuple(coord) != self.topo.root else 1

    # ------------------------------------------------------------------------------------------ cores
    def sender_core(self, coord):
        return self._sender[tuple(coord) == self.topo.root]

    def reduce_cores(self, coord):
        return self._reduce[tuple(coord) == self.topo.root]

    def noc(self, core):
        return self.mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(*core))

    def noc_word(self, core) -> int:
        v = self.noc(core)
        return v.x | (v.y << 16)

    def word_address(self, index) -> int:
        return self.words_address + 4 * index

    def io(self):
        if self._arena:
            return [self.words, self.staging] + ([self.x] if self.x is not None else [])
        return [self.words, self.staging, self.landing1, self.landing2, self.x]

    def l1_bytes(self) -> int:
        """L1 address space this transport takes on every core (the hub's x buffer aside)."""
        rows, cols = self.topo.mesh_shape
        return 4 * WORDS + self.payload_bytes + (rows + cols) * self.part_bytes

    # ------------------------------------------------------------------------------------------ program parts
    X_OP = 0  # the root's broadcast op

    def x_source_args(self):
        """What the root's x source needs to hand the layer input to the sender: (sender NoC x | y << 16, staging
        address, ready word address, the broadcast op's ready bit). The source writes ``payload_bytes`` (in any
        number of pieces, from any cores) to the staging and then adds the bit once."""
        core = self.sender_core(self.topo.root)
        return [self.noc_word(core), self.staging_address, self.word_address(W_READY), Sender.bit(self.X_OP)]

    def feed_args(self, coord, planes=1):
        """The hub's arguments for hy4l::feed_reduce on the chip at ``coord``. planes=2 (set_plane2): a chip that is
        not a head hands parts [0, split) to its first sender and the others to its second (mode 2: the hub kernel
        needs feed_defines(2)); a head's arguments are as ever."""
        coord = tuple(coord)
        topo = self.topo
        if self.head2(coord, self._planes(planes, coord)) is not None:
            # (heads2: mode 3, four words a part: the destination core, the address there, the word to add to on
            # that core, what to add: a reduce core of this chip with its stage-1 slot and count, or a sender core
            # with the op's staging and ready bit)
            out = [3, self.parts, self.part_bytes]
            slot = self.landing1_address + topo.idx1(coord) * self.part_bytes
            for k in range(self.parts):
                if self._h2_head(coord, k) == coord:
                    out += [self.noc_word(self.reduce_cores(coord)[k]), slot, self.word_address(W_S1), 1]
                else:
                    plane, j = self._h2_place(k)
                    core, staging = self._h2_sender(coord, plane)
                    out += [self.noc_word(core), staging + j * self.part_bytes, self.word_address(W_READY), Sender.bit(j)]
            return out
        if not topo.is_head(coord) and self._planes(planes, coord) == 2:
            return [
                2,
                self.parts,
                self.part_bytes,
                self.noc_word(self.sender_core(coord)),
                self.staging_address,
                self.word_address(W_READY),
                sum(Sender.bit(k) for k in range(self.split)),
                self.split,
                self.noc_word(self.sender2),
                self.staging2_address,
                self.word_address(W_READY),
                sum(Sender.bit(k) for k in range(self.parts - self.split)),
            ]
        if not topo.is_head(coord):
            bits = sum(Sender.bit(k) for k in range(self.parts))
            return [
                0,
                self.parts,
                self.part_bytes,
                self.noc_word(self.sender_core(coord)),
                self.staging_address,
                self.word_address(W_READY),
                bits,
            ]
        slot = self.landing1_address + topo.idx1(coord) * self.part_bytes
        return [1, self.parts, self.part_bytes, slot, self.word_address(W_S1)] + [
            self.noc_word(c) for c in self.reduce_cores(coord)
        ]

    def add_sender(self, desc, coord, planes=1, x_planes=1):
        """Append the chip's sender kernel with its ops (planes=2: and its second sender's, on link 1; x_planes=2:
        the root's second sender with the second half of the broadcast)."""
        coord = tuple(coord)
        served = None if self.served_word is None else self.word_address(self.served_word)
        planes = self._planes(planes, coord)
        if x_planes == 2 and coord == self.topo.root:
            second = Sender(
                self.mesh_device, coord, self.x_sender2, self.word_address(W_READY), self.wait_limit, link=1, served=served
            )
            self.broadcast_op2(second)
            second.finish(desc)
        if planes == 2:
            second = Sender(
                self.mesh_device, coord, self.sender2, self.word_address(W_READY), self.wait_limit, link=1, served=served
            )
            self.reduce_ops2(second, coord)
            second.finish(desc)
        sender = Sender(
            self.mesh_device,
            coord,
            self.sender_core(coord),
            self.word_address(W_READY),
            self.wait_limit,
            served=served,
            parse_page=self.parse_page,
        )
        if coord == self.topo.root:
            self.broadcast_op(sender, x_planes)
        else:
            self.reduce_ops(sender, coord, planes)
        index = sender.finish(desc)
        self.parsed[coord] = sender.parsed
        return index

    def broadcast_op(self, sender, x_planes=1):
        """The root's broadcast as the FIRST op of a caller's Sender (a program whose sender has further ops).
        x_planes=2 (set_x_plane2): the first half of x only; the second half is broadcast_op2's."""
        topo = self.topo
        assert x_planes == 1 or self.x_sender2 is not None, "x_planes=2: set_x_plane2 first"
        nbytes = self.x_half if x_planes == 2 else self.payload_bytes
        op = sender.op(
            self.staging_address,
            nbytes,
            min(self.chunk, nbytes),
            self.hub_core,
            self.x_address,
            self.word_address(W_X),
            topo.x_routes(),
            own=True,
        )
        assert op == self.X_OP
        return op

    def reduce_ops(self, sender, coord, planes=1):
        """The reduce's ops of a chip that is not the root as the FIRST ``parts`` ops of a caller's Sender: a chip
        that is not a head sends its partial to its head, a head its row sum to the root. planes=2: the first
        ``split`` parts only (the FIRST ``split`` ops); the others are reduce_ops2's, on the second sender."""
        if self.head2(tuple(coord), self._planes(planes, coord)) is not None:
            return self._reduce_ops_h2(sender, tuple(coord), 0)
        self._reduce_ops(sender, coord, 0, self.split if self._planes(planes, coord) == 2 else self.parts)

    def reduce_ops2(self, sender2, coord):
        """planes=2: parts [split, parts) as the FIRST ``parts - split`` ops of the chip's SECOND Sender (a Sender on
        ``sender2`` with link=1), from ``staging2_address`` on its core."""
        assert self.sender2 is not None and tuple(sender2.sender_core) == self.sender2 and sender2.link == 1
        if self.head2(tuple(coord)) is not None:
            return self._reduce_ops_h2(sender2, tuple(coord), 1)
        self._reduce_ops(sender2, coord, self.split, self.parts)

    def _reduce_ops_h2(self, sender, coord, plane):
        """heads2: the ops of one plane's sender of a chip whose row has a second head: its parts of that plane in
        ascending order, each from its own staging slot: the row sum to the root (stage 2) for a part this chip
        reduces, the chip's partial to the part's head (stage 1) for the others."""
        topo = self.topo
        _, staging = self._h2_sender(coord, plane)
        for k in range(plane, self.parts, 2):
            head = self._h2_head(coord, k)
            mine = head == coord
            target = topo.root if mine else head
            base = (
                self.landing2_address + topo.idx2(coord) * self.part_bytes
                if mine
                else self.landing1_address + topo.idx1(coord) * self.part_bytes
            )
            op = sender.op(
                staging + (k // 2) * self.part_bytes,
                self.part_bytes,
                min(self.reduce_chunk, self.part_bytes),
                self.reduce_cores(target)[k],
                base,
                self.word_address(W_S2 if mine else W_S1),
                [unicast(target)],
                own=False,
            )
            assert (plane, op) == self._h2_place(k)

    def _reduce_ops(self, sender, coord, first, end):
        coord = tuple(coord)
        topo = self.topo
        assert coord != topo.root
        head = topo.is_head(coord)
        target = topo.root if head else topo.head(coord)
        base = (
            self.landing2_address + topo.idx2(coord) * self.part_bytes
            if head
            else (self.landing1_address + topo.idx1(coord) * self.part_bytes)
        )
        counter = self.word_address(W_S2 if head else W_S1)
        staging = self.staging2_address if first else self.staging_address
        cores = self.reduce_cores(target)
        for k in range(first, end):
            op = sender.op(
                staging + (k - first) * self.part_bytes,
                self.part_bytes,
                min(self.reduce_chunk, self.part_bytes),
                cores[k],
                base,
                counter,
                [unicast(target)],
                own=False,
            )
            assert op == k - first

    def add_reduce(self, desc, coord, f_targets=None, f_address=0, f_split=None, planes=1):
        """Append the reduce cores' kernels and buffers of a head (planes=2: a head that is not the root hands the
        row sums of parts [split, parts) to its second sender; the kernels are the same). The root's write F to ``f_targets``: per reduce
        core the logical cores that take its part in equal pieces, at ``f_address`` on each (one address, or a list
        with one per reduce core: parts that go to different buffers).
        f_split (a payload of [16, 32] row tiles: 16 token rows): ((cores of block 0, address), (cores of block 1,
        address)): the root writes F as TWO 8-row payloads of [8, 32] row tiles, rows 0..7 to the first core list
        and rows 8..15 to the second (each list in payload order, equal shares: the layer's two sites, 6,144 B a
        core with 16 cores), every tile's four half faces by a write of their own (kernels/reduce_dm.cpp
        HY4L_F_SPLIT). In place of f_targets / f_address."""
        coord = tuple(coord)
        topo = self.topo
        h2 = self.head2(coord, self._planes(planes, coord))
        assert topo.is_head(coord) or h2 == coord
        root = coord == topo.root
        cores = self.reduce_cores(coord)
        # (heads2: a head of a row with a second head has reduce cores for its group of parts only)
        held = [k for k in range(self.parts) if h2 is None or self._h2_head(coord, k) == coord]
        crs = core_set([cores[k] for k in held])
        chip = topo.chip(coord)
        n1, n2 = topo.n1(coord), topo.n2
        landing1 = ttnn.get_device_tensors(self.landing1)[chip]
        landing2 = ttnn.get_device_tensors(self.landing2)[chip]

        def over(cb, tensor, offset, size):
            d = ttnn.cb_descriptor_from_sharded_tensor(cb, tensor, address_offset=offset, total_size=size)
            d.core_ranges = crs
            d.format_descriptors = [
                ttnn.CBFormatDescriptor(buffer_index=cb, data_format=ttnn.bfloat16, page_size=TILE_BYTES)
            ]
            return d

        def scratch(cb):
            return ttnn.CBDescriptor(
                total_size=self.part_bytes,
                core_ranges=crs,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=cb, data_format=ttnn.bfloat16, page_size=TILE_BYTES)
                ],
            )

        o1, o2 = self._offset["landing1"], self._offset["landing2"]
        cbs = [over(CB_S1, landing1, o1, n1 * self.part_bytes)]
        if root:
            cbs += [
                over(CB_SUM, landing2, o2 + topo.idx2(coord) * self.part_bytes, self.part_bytes),
                over(CB_S2, landing2, o2, n2 * self.part_bytes),
                scratch(CB_F),
            ]
        else:
            cbs.append(scratch(CB_SUM))
        ct = [CB_S1, CB_SUM, CB_S2, CB_F, self.tiles, n1, n2, int(root)]
        rt = ttnn.RuntimeArgs()
        split = root and f_split is not None
        if split:
            (cores0, address0), (cores1, address1) = f_split
            part_tiles = self.part_bytes // 1024  # [16, 32] row tiles of a part
            assert len(cores0) == len(cores1) and (self.payload_bytes // 1024) % len(cores0) == 0
            shard = self.payload_bytes // 1024 // len(cores0)  # [8, 32] tiles of a block a target core holds
        for k, (x, y) in enumerate(cores):
            if k not in held:
                continue
            if h2 is not None:  # (heads2: the row sum of part k to the sender of the part's plane, its op's slot)
                plane, j = self._h2_place(k)
                core, staging = self._h2_sender(coord, plane)
                rt[x][y] = [
                    self.noc_word(core),
                    staging + j * self.part_bytes,
                    self.word_address(W_READY),
                    Sender.bit(j),
                    self.part_bytes,
                ]
            elif split:
                first = k * part_tiles
                mine = range(first // shard, (first + part_tiles - 1) // shard + 1)
                rt[x][y] = (
                    [part_tiles, shard, first, int(address0), int(address1)]
                    + [self.noc_word(tuple(cores0[j])) for j in mine]
                    + [self.noc_word(tuple(cores1[j])) for j in mine]
                )
            elif root:
                targets = list(f_targets[k]) if f_targets else []
                piece = self.part_bytes // len(targets) if targets else 0
                assert not targets or piece * len(targets) == self.part_bytes
                address = f_address[k] if isinstance(f_address, (list, tuple)) else f_address
                rt[x][y] = [len(targets), piece, address] + [self.noc_word(t) for t in targets]
            elif self._planes(planes, coord) == 2 and k >= self.split:
                rt[x][y] = [
                    self.noc_word(self.sender2),
                    self.staging2_address + (k - self.split) * self.part_bytes,
                    self.word_address(W_READY),
                    Sender.bit(k - self.split),
                    self.part_bytes,
                ]
            else:
                rt[x][y] = [
                    self.noc_word(self.sender_core(coord)),
                    self.staging_address + k * self.part_bytes,
                    self.word_address(W_READY),
                    Sender.bit(k),
                    self.part_bytes,
                ]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "reduce_dm.cpp"),
                core_ranges=crs,
                compile_time_args=ct,
                runtime_args=rt,
                defines=self.defines + ([("HY4L_F_SPLIT", "1")] if split else []),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                ),
                compiler_include_paths=self.include_paths,
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "reduce_sum.cpp"),
                core_ranges=crs,
                compile_time_args=ct,
                defines=self.defines + ([("HY4L_SUM_PAIRS", "1")] if self.pair_sum else []),
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
                ),
                compiler_include_paths=self.include_paths,
            ),
        ]
        desc.cbs = list(desc.cbs) + cbs
        desc.kernels = list(desc.kernels) + kernels

    def reduce_sends(self, planes=1):
        """Every fabric send of the reduce as the programs build it: [(stage 1 | 2, source coord, target coord, plane,
        bytes)] (host side: tests and the link-load table)."""
        out = []
        topo = self.topo
        for coord in topo.chips:
            if coord == topo.root:
                continue
            two = self._planes(planes, coord) == 2
            for k in range(self.parts):
                if self.head2(coord, 2 if two else 1) is not None:
                    head, plane = self._h2_head(coord, k), self._h2_place(k)[0]
                else:
                    head, plane = topo.head(coord), int(two and k >= self.split)
                stage, target = (2, topo.root) if head == coord else (1, head)
                out.append((stage, coord, target, plane, self.part_bytes))
        return out

    # ------------------------------------------------------------------------------------------ the transport alone
    def xfer_program(self, source, partial, f_targets=None, f_address=0, f_split=None, planes=1, x_planes=1):
        """The MeshProgramDescriptor of the two steps with no compute between them (kernels/xfer_hub.cpp):
        ``source`` (on the root's hub core) is broadcast into every chip's x buffer, and every chip's ``partial`` (on
        its hub core, filled by the host) is summed to the root. Returns (io tensors, descriptor). planes=2: the
        reduce over the two fabric links (set_plane2); x_planes=2: the broadcast (set_x_plane2)."""
        mesh_desc = ttnn.MeshProgramDescriptor()
        topo = self.topo
        hx, hy = self.hub_core
        for coord in topo.chips:
            desc = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
            rt = ttnn.RuntimeArgs()
            rt[hx][hy] = (
                [int(coord == topo.root), address(source), self.x_half if x_planes == 2 else self.payload_bytes]
                + self.x_source_args()
                + [address(partial)]
                + (self.x_source2_args() + [self.payload_bytes - self.x_half] if x_planes == 2 else [])
                + self.feed_args(coord, planes)
            )
            desc.kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "xfer_hub.cpp"),
                    core_ranges=core_set([self.hub_core]),
                    compile_time_args=[],
                    runtime_args=rt,
                    defines=self.defines + self.feed_defines(planes) + self.x_defines(x_planes),
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                    ),
                    compiler_include_paths=self.include_paths,
                )
            ]
            if self.is_reducer(coord, planes):
                self.add_reduce(desc, coord, f_targets, f_address, f_split=f_split, planes=planes)
            self.add_sender(desc, coord, planes, x_planes)
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
        return self.io() + [source, partial], mesh_desc

    # ------------------------------------------------------------------------------------------ host side
    def read_words(self) -> dict:
        """{(row, col): [cores, 16] int64} of the chips that take part; core (x, y) is row y * grid_x + x."""
        ttnn.synchronize_device(self.mesh_device)
        tensors = ttnn.get_device_tensors(self.words)
        return {
            c: ttnn.to_torch(tensors[self.topo.chip(c)]).reshape(-1, WORDS).to(torch.int64) & 0xFFFFFFFF
            for c in self.topo.chips
        }

    def core_words(self, words, core):
        return words[core[1] * self.grid[0] + core[0]]

    def status(self) -> dict:
        """Everything that is not at rest: {(coord, (x, y)): {word index: value}} over the counters, the ready word,
        the status word and the sender's status words of every core. Empty when the last run completed."""
        out = {}
        for coord, words in self.read_words().items():
            for i in range(words.shape[0]):
                row = words[i]
                bad = {
                    w: hex(int(row[w]))
                    for w in (W_X, W_S1, W_S2, W_GATHER, W_READY, W_STATUS, 12, 13, 14)
                    if int(row[w])
                }
                if bad:
                    out[(coord, (i % self.grid[0], i // self.grid[0]))] = bad
        return out

    def stamps(self, core_of) -> dict:
        """{coord: [4 stamps]} of the core ``core_of(coord)`` gives (None: skip the chip)."""
        out = {}
        for coord, words in self.read_words().items():
            core = core_of(coord)
            if core is not None:
                out[coord] = [int(v) for v in self.core_words(words, core)[W_STAMP : W_STAMP + 4]]
        return out

    def reset(self):
        """Zero every core's words on every chip. Call it with the mesh idle, after a run that left a status."""
        ttnn.synchronize_device(self.mesh_device)
        ttnn.copy_host_to_device_tensor(self._words_zero, self.words)
        ttnn.synchronize_device(self.mesh_device)

    def release(self):
        for t in (self.words,) if self._arena else (self.words, self.staging, self.landing1, self.landing2):
            ttnn.deallocate(t)
