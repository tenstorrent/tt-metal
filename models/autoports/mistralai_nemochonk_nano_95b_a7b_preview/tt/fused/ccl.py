"""CCL role, host side: the in-program all-reduce of a sublayer's partial update over the 1x4 line (kernels/ccl.hpp).

All-gather of partials, reduced by the consumer: every chip's partial lands in its own slot of the hub cores' Z
landing on every chip (local: written by the producers; remote: line-multicast fabric packets from this chip's CCL
core, one fused write + semaphore increment per packet), and the hub sums the four slots in fp32.
"""
from __future__ import annotations

import ttnn

from .mesh import line
from .program import KERNEL_DIR, Role, Variant, crs
from .streamer import Dest, noc_xy
from .kernels_layout import PACKET_WORDS
from .resident import LANDING_MODE, LOCAL_LANDINGS

import os

# packet headers per CCL sender used in turn (kernels/ccl.hpp NHDR): 1 flushes before every packet (one in flight)
CCL_HDRS = int(os.environ.get("NCF_CCL_HDRS", "1"))
# fabric links per sublayer all-gather (opt-in 2: SplitAllGather, one CCL core per link, each sending half the hub
# slices; one link moved 192 KB in 7.46 us = 25.7 GB/s at B=16, link-bound: job hub_red2)
CCL_LINKS = int(os.environ.get("NCF_CCL_LINKS", "1"))


_STAGING = {}


def scratch(mesh, nbytes):
    """The decode step's shared L1 scratch: one grid-wide tensor (same address on every core), at least `nbytes` per
    core. L1 buffers are allocated in lockstep (a buffer on one core reserves its address range on all cores), so
    every staging area of a program (the sublayer all-reduce's, the MQA stage's CCL) takes from this one region
    instead of adding its own; users are programs that run one after another, and within a program stagings whose
    lifetimes do not overlap. A request larger than the current region allocates a bigger one (earlier programs
    keep theirs; the L1 contract check in DecodeStep reports the total)."""
    key = id(mesh)
    t = _STAGING.get(key)
    if t is not None and t[1] >= nbytes:
        return t[0]
    from .resident import grid_cores

    cores = grid_cores(mesh)
    rows = -(-nbytes // 1024)
    shard = ttnn.ShardSpec(crs(cores), [rows, 256], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
    buf = ttnn.allocate_tensor_on_device(ttnn.Shape([rows * len(cores), 256]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)
    if t is not None:
        print(f"[ccl] scratch grown {t[1]} -> {rows * 1024} B per core (the old region stays allocated)", flush=True)
    _STAGING[key] = (buf, rows * 1024)
    return buf


class LineAllGather:
    """One CCL core per chip sending this chip's partial (an L1 buffer on the CCL core, laid out like the hub slots,
    [h][rt][f] flat fp32 tiles) to the hub cores of the other chips."""

    def __init__(self, prog, core, hub, *, link=0, hubs=None):
        """hubs: the hub core indices whose slices this CCL core sends (SplitAllGather); default all."""
        self.prog = prog
        self.mesh = prog.mesh
        self.core = core
        self.hub = hub
        self.link = link
        p = hub.plan
        self.plan = p
        self.hubs = list(range(p.H)) if hubs is None else list(hubs)
        self.slot = {h: i for i, h in enumerate(self.hubs)}
        self.slot_bytes = p.RT * p.F * 4096  # one hub core's share of the partial
        # this chip's partial, on the CCL core: written by this chip's producers, read by the CCL core, inside this
        # program only (remote chips write their partials to the hub Z resident, not here) -> a program landing
        nb = len(self.hubs) * p.RT * p.F * 4096
        if LANDING_MODE == "cb" and LOCAL_LANDINGS:  # one-core landing on the CCL core (resolved at first use)
            self._local = prog.local_landing(f"ccl.stage.{core.x}.{core.y}", core, nb)
            self._buf_base = None
        elif LANDING_MODE == "cb":
            self._local, self._buf_base = None, prog.landing("ccl.stage", ttnn.uint32, nb // 4096, page=4096)[1]
        else:
            self.buf = scratch(self.mesh, nb)
            prog.io_tensors.append(self.buf)
            self._local, self._buf_base = None, self.buf.buffer_address()
        self.sem = prog.sem("ccl.ready", [core])
        self.ready_count = None  # set by the block builder: producer signals expected
        self.tile = 4096
        self.max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
        self.per_packet = max(1, self.max_payload // self.tile)

    @property
    def buf_base(self):
        if self._buf_base is None:
            self._buf_base = self.prog.landing_addr(self._local)
        return self._buf_base

    def buf_addr(self, h, rt=0, byte_off=0):
        return self.buf_base + self.slot[h] * self.slot_bytes + rt * self.plan.F * 4096 + byte_off

    def xy(self, h):
        """NOC coordinates of the CCL core holding hub slice h."""
        return noc_xy(self.mesh, self.core)

    def sem_of(self, h):
        return self.sem

    def set_ready(self, entries):
        """entries[h]: producer signals into hub slice h's CCL buffer."""
        self.ready_count = sum(entries[h] for h in self.hubs)

    def packets(self, rank):
        """[(src, bytes, x, y, dst, sem)] for this chip: every hub core's share, chunked by the payload limit."""
        p = self.plan
        out = []
        for h in self.hubs:
            x, y = noc_xy(self.mesh, p.cores[h])
            base_src = self.buf_addr(h)
            base_dst = self.hub.z_slot_addr(rank)
            nt = p.RT * p.F
            for t0 in range(0, nt, self.per_packet):
                n = min(self.per_packet, nt - t0)
                out.append((base_src + t0 * self.tile, n * self.tile, x, y, base_dst + t0 * self.tile, self.hub.zsem))
        return out

    def packets_per_hub(self):
        p = self.plan
        nt = p.RT * p.F
        return (nt + self.per_packet - 1) // self.per_packet

    def role(self):
        geo = line(self.mesh)
        TP = len(geo.nodes)
        assert self.ready_count is not None

        def args(chip, core, direction):
            r = chip[1]
            rng = (TP - 1 - r) if direction == "fwd" else r
            pk = self.packets(r)
            w = [rng, self.sem, self.ready_count, len(pk)]
            for e in pk:
                w += list(e)
            return w

        def fabric(chip, seed):
            r = chip[1]
            out = {"ncrisc": {}, "brisc": {}}
            key = (self.core.x, self.core.y)
            if r + 1 < TP:
                out["brisc"][key] = ttnn.setup_fabric_connection(
                    self.mesh, geo.nodes[r], geo.nodes[r + 1], self.link, seed, self.core)
            if r > 0:
                out["ncrisc"][key] = ttnn.setup_fabric_connection(
                    self.mesh, geo.nodes[r], geo.nodes[r - 1], self.link, seed, self.core)
            return out

        role = Role(
            name="ccl",
            source=f"{KERNEL_DIR}/ccl_role.cpp",
            named={"ccl_hdrs": CCL_HDRS},
            variants=[Variant(cores=[self.core])],
            per_core={"brisc": lambda chip, c: args(chip, c, "fwd"), "ncrisc": lambda chip, c: args(chip, c, "bwd")},
            fabric=fabric,
        )
        return self.prog.add_role(role)


class SplitAllGather:
    """The sublayer all-gather over two fabric links: CCL core k (link k) sends the slices of hub cores
    [k H/2, (k+1) H/2). Same interface as LineAllGather for the block builders (buf_addr, xy, sem_of, set_ready,
    packets_per_hub, role)."""

    def __init__(self, prog, cores, hub):
        p = hub.plan
        half = (p.H + 1) // 2
        groups = [list(range(0, half)), list(range(half, p.H))]
        self.parts = [LineAllGather(prog, c, hub, link=k, hubs=g) for k, (c, g) in enumerate(zip(cores, groups)) if g]
        self.of = {h: part for part in self.parts for h in part.hubs}
        self.hub = hub

    def buf_addr(self, h, rt=0, byte_off=0):
        return self.of[h].buf_addr(h, rt, byte_off)

    def xy(self, h):
        return self.of[h].xy(h)

    def sem_of(self, h):
        return self.of[h].sem

    def set_ready(self, entries):
        for part in self.parts:
            part.set_ready(entries)

    def packets_per_hub(self):
        return self.parts[0].packets_per_hub()

    def role(self):
        for part in self.parts:
            part.role()


def all_gather(prog, core, hub, *, link=0):
    """The block's sublayer all-gather: `core` a CCL core, or [core, core2] (layouts with NCF_CCL_LINKS=2): two
    links (SplitAllGather) when the line has them, else core[0] alone."""
    cores = list(core) if isinstance(core, (list, tuple)) else [core]
    if len(cores) > 1 and line(prog.mesh).links > 1:
        return SplitAllGather(prog, cores[:2], hub)
    return LineAllGather(prog, cores[0], hub, link=link)


def ccl_cores(core):
    """[core] or the layout's [core, core2]."""
    return list(core) if isinstance(core, (list, tuple)) else [core]


def second_ccl(free):
    """Layouts: the second CCL core (NCF_CCL_LINKS=2) from the free cores, else None."""
    return free[0] if CCL_LINKS > 1 and free else None
